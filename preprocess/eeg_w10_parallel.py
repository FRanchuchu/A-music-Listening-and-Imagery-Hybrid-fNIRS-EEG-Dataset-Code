# -*- coding: utf-8 -*-
r"""
eeg_w10_parallel.py — EEG 每试次切 10 窗，逐窗提取 113 维特征（并行）

输入：Process_Data_Features/eeg_b10s/N1_0/Process_data/**/*_data3.json
      （已预处理、10 s，1000 Hz）
输出：Process_Data_Features/eeg_b10s_w10/N1_0/Feature_data/**/*_features.json
      每个文件含 window_1 … window_10（每窗 1 s，30 通道 × 113 特征）

防泄露提示：同一试次的 10 个窗口都在这一个文件里，训练时必须整文件划分，
           不能让同一试次的窗口跨训练/测试。

    python eeg_w10_parallel.py --workers 8
"""

import argparse
import contextlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
PF = BASE / "Process_Data_Features"
PROC_ROOT = PF / "eeg_b10s" / "N1_0" / "Process_data"
OUT_ROOT = PF / "eeg_b10s_w10" / "N1_0" / "Feature_data"
N_WIN = 10


def _work(proc_path):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import importlib.util
    spec = importlib.util.spec_from_file_location("P004_w10", HERE / "P004.py")
    P004 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P004)

    import numpy as np

    proc_path = Path(proc_path)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            d = json.loads(proc_path.read_text(encoding="utf-8"))
            arr = np.asarray(d["data"]["window_1"], dtype=np.float32)   # (channels, T)
            fs = float(d.get("srate", 1000))
            ch_names = d["ch_names"]
            T = arr.shape[1]
            edges = np.linspace(0, T, N_WIN + 1).astype(int)

            out = {}
            for wi in range(N_WIN):
                seg = arr[:, edges[wi]:edges[wi + 1]]
                if seg.shape[1] < 8:
                    continue
                win_dict = {"data": seg, "srate": fs, "ch_names": ch_names, "nchan": len(ch_names)}
                feat_dict = P004.eeg_extract_features_5(win_dict, method="all")
                win_json = P004.convert_features_to_window_channel_json(feat_dict, ch_names, wi + 1)
                for ci, ch in enumerate(ch_names):
                    tf = P004.extract_timefreq_features_channel(seg[ci].astype(np.float32), fs)
                    if tf:
                        win_json[f"window_{wi + 1}"][ch].update(tf)
                out.update(win_json)

        rel = proc_path.relative_to(PROC_ROOT)
        name = rel.name.replace("_data3.json", "_features.json")
        dst = OUT_ROOT / rel.parent / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
        return ("ok", proc_path.name, "")
    except Exception as e:
        return ("fail", proc_path.name, f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    files = sorted(PROC_ROOT.rglob("*_data3.json"))
    print(f"待处理 {len(files)} 个试次 × {N_WIN} 窗")
    if not files:
        return 0
    workers = args.workers or max(1, min(os.cpu_count() - 2, 10))
    print(f"进程数 {workers}")

    t0 = time.time()
    ok = fail = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, str(f)) for f in files]
        with tqdm(total=len(files), desc="EEG-w10", unit="trial") as bar:
            for fut in as_completed(futs):
                st, name, err = fut.result()
                if st == "ok":
                    ok += 1
                else:
                    fail += 1
                    print("失败:", name, err)
                bar.update(1)
    print(f"完成：成功 {ok}，失败 {fail}，用时 {(time.time()-t0)/60:.1f} 分钟")
    print("输出:", OUT_ROOT)


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    raise SystemExit(main())
