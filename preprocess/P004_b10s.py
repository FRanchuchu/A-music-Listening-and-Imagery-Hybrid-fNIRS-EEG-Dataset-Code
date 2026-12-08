# -*- coding: utf-8 -*-
r"""
P004_b10s.py — EEG 等时长版（只取前 10 秒），输出到 eeg_b10s

做法：复用主目录 P004.py 的 process_eeg_and_save_with_windows（内部完成
预处理、滑窗、113 维特征、写 Feature_data/Process_data），
只把它的加载函数替换成"裁到前 10 秒"的版本；不足 10 s 的段直接跳过。

输出：
  Process_Data_Features/eeg_b10s/N1_0/Feature_data/songX_task/*_features.json
  Process_Data_Features/eeg_b10s/N1_0/Process_data/songX_task/*_data3.json
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]

sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

_spec = importlib.util.spec_from_file_location("P004_base_b10s", HERE / "P004.py")
P004 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P004)

CROP_SEC = 10.0
_orig_loader = P004.minilab_music_imagery_segment_data


def _cropped_loader(path):
    """加载后立刻裁到前 10 秒；不足 10 s 抛 ValueError('too-short')"""
    d = _orig_loader(str(path))
    fs = float(d.get("srate", 1000))
    n = int(round(CROP_SEC * fs))
    arr = d["data"]
    n_t = len(arr[0]) if isinstance(arr, list) else arr.shape[1]
    if n_t < n:
        raise ValueError(f"too-short:{n_t / fs:.1f}s")
    if isinstance(arr, list):
        d["data"] = [row[:n] for row in arr]
    else:
        d["data"] = arr[:, :n]
    return d


P004.minilab_music_imagery_segment_data = _cropped_loader

OUTPUT_ROOT = BASE / "Process_Data_Features" / "eeg_b10s"
FEATURE_ROOT = OUTPUT_ROOT / "N1_0" / "Feature_data"
PROCESS_ROOT = OUTPUT_ROOT / "N1_0" / "Process_data"
FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
PROCESS_ROOT.mkdir(parents=True, exist_ok=True)

ROOT_DIR = BASE / "Data" / "EEG"


def process_one(mat_path, N=1, overlap_mode="0%"):
    mat_path = Path(mat_path)
    rel = mat_path.relative_to(ROOT_DIR)
    name = rel.with_suffix("").name
    feat = FEATURE_ROOT / rel.parent / f"{name}_features.json"
    proc = PROCESS_ROOT / rel.parent / f"{name}_data3.json"
    P004.process_eeg_and_save_with_windows(mat_path, feat, proc, N=N, overlap_mode=overlap_mode)
    return feat, proc
