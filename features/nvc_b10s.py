# -*- coding: utf-8 -*-
r"""
nvc_b10s.py — NVC 特征（前 10 秒等长版）

前置：先跑完 eeg_b10s_parallel.py（生成 eeg_b10s/N1_0/Process_data）

流程：
  1. 把 eeg_b10s/N1_0/Process_data（1000 Hz，10 s）降采样到 200 Hz，
     输出 eeg_b10s/N1_0/Process_data_200Hz
  2. 用 features_NVC 的逻辑（100 ms PSD → SPM HRF 卷积 → 与 fNIRS 求互信息）
     计算 NVC 特征，输出 nvc_b10s/N1_0/NVC_HRFMI

    python nvc_b10s.py --workers 8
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

EEG_PROC = PF / "eeg_b10s" / "N1_0" / "Process_data"
EEG_200 = PF / "eeg_b10s" / "N1_0" / "Process_data_200Hz"
FNIRS_PROC = PF / "fnirs_b10s" / "N1_0" / "Process_data"
NVC_OUT = PF / "nvc_b10s" / "N1_0" / "NVC_HRFMI"

FACTOR = 5          # 1000 Hz -> 200 Hz


def downsample_eeg():
    files = sorted(EEG_PROC.rglob("*.json"))
    print(f"[1/2] EEG 降采样 1000→200 Hz：{len(files)} 个文件")
    if not files:
        print(f"  [ERROR] 找不到 {EEG_PROC}，请先运行 eeg_b10s_parallel.py")
        return False
    ok = bad = 0
    for f in tqdm(files, desc="downsample", unit="file"):
        try:
            rel = f.relative_to(EEG_PROC)
            out = EEG_200 / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            d = json.loads(f.read_text(encoding="utf-8"))
            for k in d["data"]:
                d["data"][k] = [row[::FACTOR] for row in d["data"][k]]
            d["srate"] = 200
            if "sfreq" in d:
                d["sfreq"] = 200
            out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
            ok += 1
        except Exception as e:
            bad += 1
            print("失败:", f.name, e)
    print(f"      成功 {ok}，失败 {bad}")
    return ok > 0


def _nvc_worker(eeg_path):
    sys.path.insert(0, str(HERE))
    import nvc_features as N
    N.PATH_EEG = EEG_200
    N.PATH_FNIRS = FNIRS_PROC
    N.PATH_OUTPUT = NVC_OUT
    eeg = Path(eeg_path)
    fnirs = N.find_matching_fnirs_file(eeg, N.PATH_EEG, N.PATH_FNIRS)
    if fnirs is None:
        return ("miss", eeg.name, "")
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ok = N.process_and_output_single_file(eeg, fnirs, N.PATH_OUTPUT)
        return ("ok", eeg.name, "") if ok else ("fail", eeg.name, "False")
    except Exception as e:
        return ("fail", eeg.name, f"{type(e).__name__}: {e}")


def run_nvc(workers):
    files = sorted(EEG_200.rglob("*.json"))
    print(f"[2/2] NVC 特征：{len(files)} 个文件 → {NVC_OUT}")
    ok = fail = miss = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_nvc_worker, str(f)) for f in files]
        with tqdm(total=len(files), desc="NVC-b10s", unit="file") as bar:
            for fut in as_completed(futs):
                status, name, err = fut.result()
                if status == "ok":
                    ok += 1
                elif status == "miss":
                    miss += 1
                    print("无匹配 fNIRS（不足 10 s 被跳过）:", name)
                else:
                    fail += 1
                    print("失败:", name, err)
                bar.update(1)
    print(f"      成功 {ok}，失败 {fail}，无匹配 {miss}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    workers = args.workers or max(1, min(os.cpu_count() - 2, 10))

    t0 = time.time()
    if not downsample_eeg():
        return 1
    run_nvc(workers)
    print(f"\n全部完成，用时 {(time.time()-t0)/60:.1f} 分钟")
    print("输出:", NVC_OUT)
    return 0


if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    raise SystemExit(main())
