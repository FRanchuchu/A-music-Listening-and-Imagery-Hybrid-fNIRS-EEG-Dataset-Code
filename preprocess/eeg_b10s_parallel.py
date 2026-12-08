# -*- coding: utf-8 -*-
r"""
eeg_b10s_parallel.py — EEG 前 10 秒等长版特征提取（并行）

用法（在 aicode 目录下）：
    python eeg_b10s_parallel.py --workers 8

输出：
    Process_Data_Features/eeg_b10s/N1_0/Feature_data/...
    Process_Data_Features/eeg_b10s/N1_0/Process_data/...
不足 10 s 的试次会被跳过并列出。
"""

import argparse
import contextlib
import io
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
EEG_ROOT = BASE / "Data" / "EEG"


def _work(mat_path):
    sys.path.insert(0, str(HERE))
    import P004_b10s as M
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            M.process_one(mat_path)
        return ("ok", Path(mat_path).name, "")
    except ValueError as e:
        if str(e).startswith("too-short"):
            return ("short", Path(mat_path).name, str(e).split(":", 1)[1])
        return ("fail", Path(mat_path).name, f"ValueError: {e}")
    except Exception as e:
        return ("fail", Path(mat_path).name, f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    files = sorted(EEG_ROOT.rglob("*.mat"))
    print(f"待处理 {len(files)} 个 EEG 文件（前 10 秒等长）")
    if not files:
        return 0

    workers = args.workers or max(1, min(os.cpu_count() - 2, 10))
    print(f"进程数 {workers}")

    t0 = time.time()
    ok = short = fail = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, str(f)) for f in files]
        with tqdm(total=len(files), desc="EEG-b10s", unit="file") as bar:
            for fut in as_completed(futs):
                status, name, info = fut.result()
                if status == "ok":
                    ok += 1
                elif status == "short":
                    short += 1
                    print(f"跳过（不足 10 s）: {name}  {info}")
                else:
                    fail += 1
                    print(f"失败: {name}  {info}")
                bar.update(1)

    print(f"完成：成功 {ok}，跳过 {short}，失败 {fail}，用时 {(time.time()-t0)/60:.1f} 分钟")
    print("输出:", BASE / "Process_Data_Features" / "eeg_b10s")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    raise SystemExit(main())
