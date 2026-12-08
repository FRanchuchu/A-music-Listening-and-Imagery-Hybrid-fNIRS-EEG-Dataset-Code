# -*- coding: utf-8 -*-

import os
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")
from mne.io import read_raw_fif 
from P002_fun import fnirs_preprocessing_by_raw_repair

# ==================== 配置 ====================
BASE = Path(__file__).resolve().parents[2]          # -> 「返修」根目录（直接复用，无需改路径）
ROOT_DIR = str(BASE / "Data" / "fNIRS")             # 你的 .fif 文件目录
root_path = Path(ROOT_DIR)
output_root = BASE / "Process_Data_Features" / "fNIRS"
FEATURE_ROOT = output_root / "N1_0" / "Feature_data"
PROCESS_ROOT = output_root / "N1_0" / "Process_data"

FEATURE_ROOT.mkdir(parents=True, exist_ok=True)
PROCESS_ROOT.mkdir(parents=True, exist_ok=True)

# ==================== 工具：转换 MNE Raw -> dict ====================
def convert_array_to_dict(raw):
    data, times = raw.get_data(return_times=True)
    sfreq = raw.info.get("sfreq", None)
    if sfreq is None:
        sfreq = 11.0
    return {
        "ch_names": raw.ch_names,
        "srate": float(sfreq),
        "data": data.tolist(),
        "times": times.tolist()
    }

def convert_feature_dict_flexible(data_dict, ch_names):
    result = {}
    for feat_name, val in data_dict.items():
        arr = np.array(val)
        result[feat_name] = arr.tolist()
    return result

def fNIRS_extract_features_6(data, **kwargs):
    import numpy as np
    from scipy.stats import skew, kurtosis, pearsonr
    from scipy.linalg import lstsq
    import networkx as nx

    raw_data = np.asarray(data["data"])
    ch_names = data.get("ch_names", [f"ch{i+1}" for i in range(raw_data.shape[0])])

    # ==========================================================
    # channel parsing（不抛异常）
    # ==========================================================
    def parse_name(name):
        try:
            s = name.strip()
            low = s.lower()
            if low.endswith("hbo"):
                return s[:-3].rstrip(" _-"), "hbo"
            if low.endswith("hbr"):
                return s[:-3].rstrip(" _-"), "hbr"
            return s, "unknown"
        except Exception:
            return str(name), "unknown"

    parsed = [parse_name(n) for n in ch_names]
    mapping = {}
    for idx, (base, typ) in enumerate(parsed):
        mapping.setdefault(base, {"hbo": None, "hbr": None})
        if typ in ("hbo", "hbr"):
            mapping[base][typ] = idx

    base_names = list(mapping.keys())
    HbO = [raw_data[mapping[b]["hbo"]] if mapping[b]["hbo"] is not None else None for b in base_names]
    HbR = [raw_data[mapping[b]["hbr"]] if mapping[b]["hbr"] is not None else None for b in base_names]

    result = {}

    # ==========================================================
    # 1. 时域 + Temporal dynamics（完全兜底）
    # ==========================================================
    def time_features(ts):
        keys = [
            "mean", "var", "rms", "ptp",
            "skew", "kurt",
            "hjorth_activity", "hjorth_mobility", "hjorth_complexity",
            "time_to_peak", "rise_time", "max_slope"
        ]
        if ts is None or len(ts) < 3:
            return {k: 0.0 for k in keys}

        try:
            ts = np.asarray(ts, dtype=float)
            diff1 = np.diff(ts)
            diff2 = np.diff(diff1)

            var0 = np.var(ts)
            var1 = np.var(diff1) if len(diff1) > 0 else 0
            var2 = np.var(diff2) if len(diff2) > 0 else 0

            mobility = np.sqrt(var1 / var0) if var0 > 0 else 0
            complexity = (np.sqrt(var2 / var1) / mobility) if var1 > 0 and mobility > 0 else 0

            peak_idx = int(np.argmax(ts))
            max_slope = float(np.max(diff1)) if len(diff1) > 0 else 0

            return {
                "mean": float(np.mean(ts)),
                "var": float(var0),
                "rms": float(np.sqrt(np.mean(ts ** 2))),
                "ptp": float(np.ptp(ts)),
                "skew": float(skew(ts)) if np.std(ts) > 0 else 0.0,
                "kurt": float(kurtosis(ts)) if np.std(ts) > 0 else 0.0,
                "hjorth_activity": float(var0),
                "hjorth_mobility": float(mobility),
                "hjorth_complexity": float(complexity),
                "time_to_peak": float(peak_idx),
                "rise_time": float(peak_idx),
                "max_slope": float(max_slope),
            }
        except Exception:
            return {k: 0.0 for k in keys}

    # ==========================================================
    # 2. 脑网络特征（任何异常 → 全 0）
    # ==========================================================
    def network_features(X):
        feats = [{"Degree": 0.0, "Strength": 0.0,
                  "Clustering": 0.0, "Betweenness": 0.0}
                 for _ in range(len(base_names))]

        try:
            Xv = [x for x in X if x is not None and len(x) > 2]
            if len(Xv) < 2:
                return feats

            Xv = np.array(Xv, dtype=float)
            C = np.corrcoef(Xv)
            C = np.nan_to_num(C)
            np.fill_diagonal(C, 0)

            G = nx.from_numpy_array(np.abs(C))

            deg = dict(G.degree())
            strength = dict(G.degree(weight="weight"))
            clust = nx.clustering(G, weight="weight")
            btw = nx.betweenness_centrality(G, weight="weight", normalized=True)

            for i in range(min(len(feats), len(deg))):
                feats[i] = {
                    "Degree": float(deg.get(i, 0)),
                    "Strength": float(strength.get(i, 0)),
                    "Clustering": float(clust.get(i, 0)),
                    "Betweenness": float(btw.get(i, 0)),
                }
        except Exception:
            pass

        return feats

    net_HbO = network_features(HbO)
    net_HbR = network_features(HbR)

    # ==========================================================
    # 3. 空域特征（Laterality / AP）
    # ==========================================================
    def is_left(name):
        return any(k in name.lower() for k in ["l", "left"])

    left_idx = [i for i, b in enumerate(base_names) if is_left(b)]
    right_idx = [i for i in range(len(base_names)) if i not in left_idx]

    def laterality(X):
        try:
            L = np.mean([np.mean(X[i]) for i in left_idx if X[i] is not None])
            R = np.mean([np.mean(X[i]) for i in right_idx if X[i] is not None])
            return float((L - R) / (L + R)) if (L + R) != 0 else 0.0
        except Exception:
            return 0.0

    def ap_diff(X):
        try:
            vals = [np.mean(x) for x in X if x is not None]
            if len(vals) < 2:
                return 0.0
            mid = len(vals) // 2
            return float(np.mean(vals[:mid]) - np.mean(vals[mid:]))
        except Exception:
            return 0.0

    LI_HbO = laterality(HbO)
    LI_HbR = laterality(HbR)
    AP_HbO = ap_diff(HbO)
    AP_HbR = ap_diff(HbR)

    # ==========================================================
    # 4. 空域统计特征（兜底）
    # ==========================================================
    def spatial_features(X):
        try:
            vals = np.array([np.mean(x) for x in X if x is not None], dtype=float)
            if len(vals) == 0:
                raise ValueError
            return {
                "SpatialVariance": float(np.var(vals)),
                "ActivatedChannels": float(np.sum(vals > np.mean(vals))),
                "SpatialCoherence": float(np.nan_to_num(np.mean(np.corrcoef(vals))) if len(vals) > 1 else 0.0)
            }
        except Exception:
            return {"SpatialVariance": 0.0, "ActivatedChannels": 0.0, "SpatialCoherence": 0.0}

    spatial_HbO = spatial_features(HbO)
    spatial_HbR = spatial_features(HbR)

    # ==========================================================
    # 5. GLM（兜底）
    # ==========================================================
    def glm_features(ts):
        if ts is None or len(ts) < 3:
            return {"beta": 0.0, "t": 0.0, "r2": 0.0}
        try:
            y = ts - np.mean(ts)
            X = np.ones((len(y), 1))
            beta, _, _, _ = lstsq(X, y)
            y_hat = X @ beta
            ss_res = np.sum((y - y_hat) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            return {
                "beta": float(beta[0]),
                "t": float(beta[0] / (np.std(y) + 1e-6)),
                "r2": float(r2)
            }
        except Exception:
            return {"beta": 0.0, "t": 0.0, "r2": 0.0}

    # ==========================================================
    # 6. 写入（任何一步失败都不会影响 fif）
    # ==========================================================
    for i, base in enumerate(base_names):
        o = HbO[i]
        r = HbR[i]

        tf_o = time_features(o)
        tf_r = time_features(r)
        glm_o = glm_features(o)
        glm_r = glm_features(r)

        for k, v in tf_o.items():
            result[f"{base}_HbO_{k}"] = [v]
        for k, v in tf_r.items():
            result[f"{base}_HbR_{k}"] = [v]

        for k, v in net_HbO[i].items():
            result[f"{base}_HbO_{k}"] = [v]
        for k, v in net_HbR[i].items():
            result[f"{base}_HbR_{k}"] = [v]

        result[f"{base}_HbO_LI"] = [LI_HbO]
        result[f"{base}_HbR_LI"] = [LI_HbR]
        result[f"{base}_HbO_AP_Diff"] = [AP_HbO]
        result[f"{base}_HbR_AP_Diff"] = [AP_HbR]

        for k, v in spatial_HbO.items():
            result[f"{base}_HbO_{k}"] = [v]
        for k, v in spatial_HbR.items():
            result[f"{base}_HbR_{k}"] = [v]

        for k, v in glm_o.items():
            result[f"{base}_HbO_GLM_{k}"] = [v]
        for k, v in glm_r.items():
            result[f"{base}_HbR_GLM_{k}"] = [v]

        try:
            if o is not None and r is not None:
                m = min(len(o), len(r))
                corr = pearsonr(o[:m], r[:m])[0] if m > 1 else 0.0
                hbdiff = float(np.mean(o - r))
            else:
                corr = hbdiff = 0.0
        except Exception:
            corr = hbdiff = 0.0

        result[f"{base}_HbO_HbR_Correlation"] = [corr]
        result[f"{base}_HbDiff"] = [hbdiff]

    return result

# ==================== 滑窗与转换函数（同前） ====================
def sliding_windows_fixed_N(data, N, overlap_mode="50%"):
    if N == 1:
        raw = np.array(data['data'])
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        return [raw], data['ch_names']

    if N % 2 != 0:
        raise ValueError("N 必须为偶数（N>1 时）")

    raw = np.array(data['data'])
    T_total = raw.shape[1]
    ch_names = data['ch_names']

    seg_len = T_total // N
    if seg_len <= 0:
        raise ValueError(f"数据太短 ({T_total} 点)，无法分为 {N} 段")

    if overlap_mode == "50%":
        win_len = seg_len
        step = win_len // 2
    elif overlap_mode == "0%":
        win_len = seg_len
        step = win_len
    else:
        raise ValueError("overlap_mode 必须为 '50%' 或 '0%'")

    windows = []
    start = 0
    while start + win_len <= T_total:
        win = raw[:, start:start + win_len]
        windows.append(win)
        start += step

    if start < T_total:
        remaining = T_total - start
        pad_len = win_len - remaining
        win = raw[:, start:]
        win_padded = np.pad(win, ((0, 0), (0, pad_len)), 'constant')
        windows.append(win_padded)

    return windows, ch_names

def convert_features_to_window_channel_json(feature_dict, ch_names, window_idx):
    def parse_base(nm):
        s = nm.strip()
        low = s.lower()
        if low.endswith('hbo') or low.endswith('hbr'):
            return s[:-3].rstrip(" _-")
        parts = s.rsplit(None, 1)
        if len(parts) == 2 and parts[1].lower() in ('hbo', 'hbr'):
            return parts[0]
        for sep in ['_', '-']:
            if sep in s:
                left, right = s.rsplit(sep, 1)
                if right.lower() in ('hbo', 'hbr'):
                    return left
        return s

    base_for_channel = [parse_base(n) for n in ch_names]

    base_feature_map = {}
    for full_k, vals in feature_dict.items():
        if "_" not in full_k:
            continue
        parts = full_k.split("_")
        idx_h = None
        for i, p in enumerate(parts):
            if p.upper().startswith('HBO') or p.upper().startswith('HBR') or p in ('THC', 'HbDiff'):
                idx_h = i
                break
        if idx_h is None:
            base = parts[0]
            feat = "_".join(parts[1:])
        else:
            base = "_".join(parts[:idx_h])
            feat = "_".join(parts[idx_h:])
        base_feature_map.setdefault(base, {})[feat] = vals

    result = {}
    for i, ch in enumerate(ch_names):
        base = base_for_channel[i]
        feat_short_map = {}
        if base in base_feature_map:
            for feat_short, vals in base_feature_map[base].items():
                v = vals[0] if isinstance(vals, (list, np.ndarray)) else vals
                feat_short_map[feat_short] = float(v)
        result[ch] = feat_short_map
    return {f"window_{window_idx}": result}


# ==================== 主处理（只改了读取方式！） ====================
def process_fif_and_save_with_windows(fif_path, save_feature_path, save_process_path, N=4, overlap_mode="50%"):
    print(f"Processing: {fif_path}")
    try:
        # 只改了这一行！从 read_raw_snirf → read_raw_fif
        raw1 = read_raw_fif(str(fif_path), preload=True)
        print("  Loaded raw FIF")

        raw3 = fnirs_preprocessing_by_raw_repair(
            raw1,
            bad_channels=[],
            lowcut=0.01,
            highcut=0.2,
            wavelet='db4',
            level=6,
            enable_interpolate=False
        )
        print("  Preprocessing done")

        data3 = convert_array_to_dict(raw3)
        os.makedirs(save_process_path.parent, exist_ok=True)
        data3_windowed_meta = {
            "data": {},
            "srate": data3.get("srate", 11.0),
            "nchan": len(data3.get("ch_names", [])),
            "ch_names": data3.get("ch_names", [])
        }
        data3_windowed_meta["data"]["full_processed"] = np.array(data3["data"]).tolist()
        with open(save_process_path, "w", encoding="utf-8") as f:
            json.dump(data3_windowed_meta, f, indent=2, ensure_ascii=False)
        print(f"  data3 saved: {save_process_path.name}")

        windows, ch_names = sliding_windows_fixed_N(data3, N=N, overlap_mode=overlap_mode)
        print(f"  Sliding: {len(windows)} windows (N={N}, overlap={overlap_mode})")

        data3_windowed = {"data": {}, "srate": data3.get("srate", 11.0), "nchan": len(ch_names), "ch_names": ch_names}
        for idx, win_data in enumerate(windows, 1):
            data3_windowed["data"][f"window_{idx}"] = win_data.tolist()
        with open(save_process_path, "w", encoding="utf-8") as f:
            json.dump(data3_windowed, f, indent=2, ensure_ascii=False)
        print(f"  data3 (windowed) saved: {save_process_path.name}")

        all_window_features = {}
        for idx, win_data in enumerate(windows, 1):
            win_dict = {'data': win_data.tolist(), 'srate': data3.get('srate', 11.0), 'ch_names': ch_names, 'nchan': len(ch_names)}
            feat_dict = fNIRS_extract_features_6(win_dict, method="all")
            window_json = convert_features_to_window_channel_json(feat_dict, ch_names, idx)
            all_window_features.update(window_json)

        os.makedirs(save_feature_path.parent, exist_ok=True)
        with open(save_feature_path, "w", encoding="utf-8") as f:
            json.dump(all_window_features, f, indent=2, ensure_ascii=False)
        print(f"  Features saved: {save_feature_path.name}")

    except Exception as e:
        print(f"  FAILED: {e}")
        raise

# ==================== 批处理（只改了文件后缀） ====================
def batch_process_fif_with_sliding_windows(root_dir, N=4, overlap_mode="50%"):
    root_path = Path(root_dir)
    print(f"Starting batch processing...")
    print(f"Root: {root_path}")
    print(f"Sliding: N={N}, overlap={overlap_mode}")

    # 只改了这一行：*.mat → *.fif
    fif_files = list(root_path.rglob("*.fif"))
    if not fif_files:
        print("No .fif files found!")
        return

    for fif_path in tqdm(fif_files, desc="Processing files"):
        if "feature" in fif_path.parts or "process" in fif_path.parts:
            continue

        relative = fif_path.relative_to(root_path)
        json_name = relative.with_suffix("").name + "_features.json"

        # ===== 修改点：不要把文件名当作中间目录 =====
        relative_parent = relative.with_suffix("").parent
        json_relative = relative_parent / json_name

        save_feature_path = FEATURE_ROOT / json_relative
        save_process_path = PROCESS_ROOT / json_relative.with_name(json_relative.name.replace("_features.json", "_data3.json"))

        try:
            process_fif_and_save_with_windows(
                fif_path=fif_path,
                save_feature_path=save_feature_path,
                save_process_path=save_process_path,
                N=N,
                overlap_mode=overlap_mode
            )
        except Exception as e:
            print(f"Skip {fif_path.name}: {e}")

    print("ALL DONE!")
    print(f"Features: {FEATURE_ROOT}")
    print(f"data3: {PROCESS_ROOT}")

# ==================== 运行入口 ====================
if __name__ == "__main__":
    batch_process_fif_with_sliding_windows(
        root_dir=ROOT_DIR,
        N=1,
        overlap_mode="0%"
    )