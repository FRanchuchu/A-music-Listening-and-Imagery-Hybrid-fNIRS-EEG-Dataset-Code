# -*- coding: utf-8 -*-
r"""
fnirs_b10s_parallel.py — fNIRS 前 10 秒等长版特征提取（并行）

    python fnirs_b10s_parallel.py --workers 8

输出：Process_Data_Features/fnirs_b10s/N1_0/{Feature_data,Process_data}
不足 10 s 的段会被跳过并列出。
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
FIF_ROOT = BASE / "Data" / "fNIRS"


def _work(fif_path):
    sys.path.insert(0, str(HERE))
    import P002_b10s as M
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            M.process_one(fif_path)
        return ("ok", Path(fif_path).name, "")
    except ValueError as e:
        if "too short" in str(e):
            return ("short", Path(fif_path).name, "")
        return ("fail", Path(fif_path).name, f"ValueError: {e}")
    except Exception as e:
        return ("fail", Path(fif_path).name, f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()

    files = sorted(FIF_ROOT.rglob("*.fif"))
    print(f"待处理 {len(files)} 个 fNIRS 文件（前 10 秒等长）")
    if not files:
        return 0

    workers = args.workers or max(1, min(os.cpu_count() - 2, 10))
    print(f"进程数 {workers}")

    t0 = time.time()
    ok = short = fail = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_work, str(f)) for f in files]
        with tqdm(total=len(files), desc="fNIRS-b10s", unit="file") as bar:
            for fut in as_completed(futs):
                status, name, info = fut.result()
                if status == "ok":
                    ok += 1
                elif status == "short":
                    short += 1
                    print(f"跳过（不足 10 s）: {name}")
                else:
                    fail += 1
                    print(f"失败: {name}  {info}")
                bar.update(1)

    print(f"完成：成功 {ok}，跳过 {short}，失败 {fail}，用时 {(time.time()-t0)/60:.1f} 分钟")
    print("输出:", BASE / "Process_Data_Features" / "fnirs_b10s")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    raise SystemExit(main())
