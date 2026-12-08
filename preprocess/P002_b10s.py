# -*- coding: utf-8 -*-
r"""
P002_b10s.py — fNIRS 等时长版（只取前 10 秒），输出到 fnirs_b10s

复用主目录 P002.py 的处理与保存逻辑，只把预处理函数换成
aicode/P002_fun_b10s.py（新流程 + 前 10 s 裁剪；不足 10 s 的段抛错跳过）。
"""

import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]

sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

_spec = importlib.util.spec_from_file_location("P002_base_b10s", HERE / "P002.py")
P002 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(P002)

import P002_fun_b10s

P002.fnirs_preprocessing_by_raw_repair = P002_fun_b10s.fnirs_preprocessing_by_raw_repair

OUTPUT_ROOT = BASE / "Process_Data_Features" / "fnirs_b10s"
P002.FEATURE_ROOT = OUTPUT_ROOT / "N1_0" / "Feature_data"
P002.PROCESS_ROOT = OUTPUT_ROOT / "N1_0" / "Process_data"
P002.FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
P002.PROCESS_ROOT.mkdir(parents=True, exist_ok=True)

ROOT_DIR = str(BASE / "Data" / "fNIRS")


def process_one(fif_path, N=1, overlap_mode="0%"):
    fif_path = Path(fif_path)
    rel = fif_path.relative_to(Path(ROOT_DIR))
    name = rel.with_suffix("").name
    feat = P002.FEATURE_ROOT / rel.parent / f"{name}_features.json"
    d3 = P002.PROCESS_ROOT / rel.parent / f"{name}_data3.json"
    P002.process_fif_and_save_with_windows(fif_path, feat, d3, N=N, overlap_mode=overlap_mode)
    return feat, d3
