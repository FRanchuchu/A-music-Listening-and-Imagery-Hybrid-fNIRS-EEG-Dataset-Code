# -*- coding: utf-8 -*-
r"""
fnirs_win10_parallel.py — fNIRS 每试次切 10 窗，逐窗提取特征（并行）

结构对齐 fnirs_win5_parallel.py，只把窗数 5 改为 10。

输入：Process_Data_Features/fnirs_b10s/N1_0/Process_data/**/*_data3.json
      （已预处理、10 s，11 Hz，40 通道）
输出：Process_Data_Features/fnirs_b10s_w10/N1_0/Feature_data/**/*_features.json
      每个文件含 window_1 … window_10（每窗 1 s，40 通道 × 50 特征）

fNIRS 只有 111 个采样点，10 窗 = 约 11 点/窗，刚好满足 8 点下限。
不要设到 20 窗（5.5 点/窗会被全部跳过，产出空文件）。

    python fnirs_win10_parallel.py --workers 8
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
PROC_ROOT = PF / "fnirs_b10s" / "N1_0" / "Process_data"
OUT_ROOT = PF / "fnirs_b10s_w10" / "N1_0" / "Feature_data"
N_WIN = 10


def _work(proc_path):
    sys.path.insert(0, str(HERE))
    sys.path.insert(0, str(HERE.parent))
    import importlib.util
    spec = importlib.util.spec_from_file_location("P002_w10", HERE / "P002.py")
    P002 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P002)

    import numpy as np

    proc_path = Path(proc_path)
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            d = json.loads(proc_path.read_text(encoding="utf-8"))
            arr = np.asarray(d["data"]["window_1"], dtype=np.float32)   # (channels, T)
            fs = float(d.get("srate", 11))
            ch_names = d["ch_names"]
            T = arr.shape[1]
            edges = np.linspace(0, T, N_WIN + 1).astype(int)

            out = {}
            for wi in range(N_WIN):
                seg = arr[:, edges[wi]:edges[wi + 1]]
                if seg.shape[1] < 8:
                    continue
                win_dict = {"data": seg, "srate": fs, "ch_names": ch_names, "nchan": len(ch_names)}
                feat_dict = P002.fNIRS_extract_features_6(win_dict, method="all")
                win_json = P002.convert_features_to_window_channel_json(feat_dict, ch_names, wi + 1)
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
        with tqdm(total=len(files), desc=f"fNIRS-w{N_WIN}", unit="trial") as bar:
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
