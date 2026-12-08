# -*- coding: utf-8 -*-
r"""
nvc_new.py — 新 NVC 特征：多种耦合指标，同一套被试内三折评估

旧版（nvc_features.py）：EEG 100ms 窗 PSD → SPM canonical HRF 卷积 → 与 fNIRS 算
互信息(MI)。问题：每试次 fNIRS 只有 111 个点，kNN 式 MI 估计极不稳定，
输出里出现大量精确 0。

新版：对每个 (频段, 血红蛋白, 通道对) 计算
  r      : EEG 频段包络与 fNIRS 的皮尔逊相关（零延迟）
  rmax   : 在 0–6 s 延迟内 |r| 的最大值（HRF 峰约 5 s）
  rlag   : 取到最大 |r| 的延迟（秒），作为时序特征
  mi     : 互信息（复现旧指标作对照）

    python nvc_new.py --tasks listen --metric rmax
    python nvc_new.py --tasks listen --metric r
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, decimate
from scipy.stats import pearsonr
from sklearn.feature_selection import mutual_info_regression

HERE = Path(__file__).resolve().parent
PF = HERE.parents[2] / "Process_Data_Features"
EEG_ROOT = PF / "eeg_b10s" / "N1_0" / "Process_data"
FNI_ROOT = PF / "fnirs_b10s" / "N1_0" / "Process_data"
NVC_ROOTS = [PF / "nvc_b10s" / "N1_0" / "NVC_HRFMI",
             PF / "NVC_trim1s" / "N1_0" / "NVC_HRFMI"]

BANDS = dict(delta=(1, 4), theta=(4, 8), alpha=(8, 13), beta=(13, 30), gamma=(30, 45))
FS_EEG = 1000.0
FS_FNI = 11.001100540161133
DECIM = 5                 # 1000 -> 200 Hz
MAX_LAG_S = 6.0
LAG_START_S = 0.0
SEED = 42


def get_pairs():
    """从现有 NVC json 的 feature_info 里取 48 个通道对（24 per hemo）"""
    for root in NVC_ROOTS:
        cand = sorted(root.rglob("*_nvc_paper_method_data3.json")) if root.exists() else []
        if cand:
            f = cand[0]
            break
    else:
        raise FileNotFoundError("找不到可用的 NVC json 以读取通道对")
    d = json.loads(f.read_text(encoding="utf-8"))
    return d["feature_info"]["channel_pairs"]


def bandpass(x, low, high, fs, order=4):
    nyq = fs / 2.0
    hi = min(high, nyq * 0.95)
    b, a = butter(order, [low / nyq, hi / nyq], btype="band")
    return filtfilt(b, a, x, axis=-1)


def eeg_env_to_fnirs_grid(eeg30, n_out):
    """EEG (C, 10000) @1000Hz -> 每频段 (C, n_out) 包络，重采样到 fNIRS 时间网格"""
    x = decimate(eeg30, DECIM, axis=-1, ftype="iir")      # (C, 2000) @200Hz
    fs = FS_EEG / DECIM
    out = {}
    for name, (lo, hi) in BANDS.items():
        bp = bandpass(x, lo, hi, fs)
        env = np.abs(hilbert(bp, axis=-1))                 # (C, 2000)
        # 线性插值到 n_out 点
        src = np.linspace(0, 1, env.shape[1])
        dst = np.linspace(0, 1, n_out)
        out[name] = np.stack([np.interp(dst, src, env[c]) for c in range(env.shape[0])])
    return out


def zs(a):
    s = a.std()
    return (a - a.mean()) / (s if s > 0 else 1.0)


def xcorr_curve(a, b, max_lag, lag_start=0):
    """FFT 一次算出 0..max_lag 的归一化互相关（a 领先 b）"""
    a, b = zs(a), zs(b)
    n = len(a)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    A = np.fft.rfft(a, nfft)
    B = np.fft.rfft(b, nfft)
    cc = np.fft.irfft(A * np.conj(B), nfft)[: n] / n
    hi = min(max_lag, n - 1) + 1
    return cc[min(lag_start, hi - 1):hi]


def coupling(a, b, max_lag, metric, lag_start=0):
    """a, b: 等长 1D。返回 r / rmax / rlag / mi"""
    n = len(a)
    if n < 12:
        return 0.0
    if metric == "mi":
        try:
            return float(mutual_info_regression(zs(a).reshape(-1, 1), zs(b),
                                                random_state=SEED)[0])
        except Exception:
            return 0.0
    cc = xcorr_curve(a, b, max_lag, lag_start)
    if metric == "r":
        return float(cc[0])
    k = int(np.argmax(np.abs(cc)))
    if metric == "rmax":
        return float(abs(cc[k]))
    return float(k / FS_FNI)          # rlag


def build_features(metric, tasks):
    pairs = get_pairs()
    eeg_bands = ["delta", "theta", "alpha", "beta", "gamma"]
    hemo_keys = ["hbo", "hbr"]
    X, y, subj, stg = [], [], [], []
    max_lag = int(MAX_LAG_S * FS_FNI)
    lag_start = int(LAG_START_S * FS_FNI)
    t0 = time.time()
    n_done = 0
    for task in tasks:
        for folder in sorted(p for p in EEG_ROOT.iterdir()
                             if p.is_dir() and p.name.endswith(f"_{task}")):
            song = int(folder.name.split("_")[0].replace("song", ""))
            for f in sorted(folder.glob("*_data3.json")):
                ff = FNI_ROOT / folder.name / f.name.replace("_eeg_", "_fnirs_")
                if not ff.exists():
                    continue
                de = json.loads(f.read_text(encoding="utf-8"))
                df = json.loads(ff.read_text(encoding="utf-8"))
                eeg = np.asarray(de["data"]["window_1"], dtype=np.float64)   # (C, T)
                fni = np.asarray(df["data"]["window_1"], dtype=np.float64)   # (C, T)
                eeg_ch = de["ch_names"]
                fni_ch = df["ch_names"]
                eeg_idx = {c: i for i, c in enumerate(eeg_ch)}
                fni_idx = {c: i for i, c in enumerate(fni_ch)}
                n_out = fni.shape[1]
                envs = eeg_env_to_fnirs_grid(eeg, n_out)

                vec = []
                for h in hemo_keys:
                    for band in eeg_bands:
                        for (ec, fc) in pairs:
                            # fc 形如 "S1_D4 hbo"；hbr 用同一 S#_D# 基名
                            base_ch = fc.rsplit(" ", 1)[0]
                            target = f"{base_ch} {h}"
                            if ec not in eeg_idx or target not in fni_idx:
                                vec.append(0.0); continue
                            a = envs[band][eeg_idx[ec]]
                            b = fni[fni_idx[target]]
                            vec.append(coupling(a, b, max_lag, metric, lag_start))
                X.append(np.nan_to_num(np.array(vec, float)))
                y.append(song)
                subj.append(int(f.name.split("_")[0].split("-")[1]))
                stg.append(int(re.search(r"stage(\d+)", f.name).group(1)))
                n_done += 1
                if n_done % 100 == 0:
                    print(f"    {n_done} trials, {time.time()-t0:.0f}s", flush=True)
    return np.array(X), np.array(y), np.array(subj), np.array(stg)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metric", default="rmax",
                    choices=["r", "rmax", "rlag", "mi"])
    ap.add_argument("--tasks", default="listen")
    ap.add_argument("--out", default="")
    ap.add_argument("--lag-start", type=float, default=0.0)
    args = ap.parse_args()

    global LAG_START_S
    LAG_START_S = args.lag_start
    tasks = [t.strip() for t in args.tasks.split(",")]
    X, y, subj, stg = build_features(args.metric, tasks)
    print(f"\nmetric={args.metric} tasks={tasks} X={X.shape} "
          f"subjects={len(np.unique(subj))}")
    np.savez(HERE / (args.out or f"nvc_{args.metric}.npz"),
             X=X, y=y, subj=subj, stg=stg)
    print(f"saved -> nvc_{args.metric}.npz")


if __name__ == "__main__":
    main()

