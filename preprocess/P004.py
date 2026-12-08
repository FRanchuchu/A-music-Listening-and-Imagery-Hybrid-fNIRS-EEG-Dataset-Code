# -*- coding: utf-8 -*-
"""
P004 — EEG 预处理 + 全量特征提取（时域/频率/脑网络/PLV/时频，合并到同一个文件）

本脚本把原来的「P004 → P005」两步合并成一步执行：

    1) 读取 Data/EEG 下的 .mat 分段数据
    2) 预处理：带通 1-45 Hz、50 Hz 陷波、ICA、重参考
    3) 滑动窗口切分，保存 process data          -> Process_data/*_data3.json
    4) 每个窗口、每个通道一次性算完全部特征，合并成一个 dict
       并保存到                                -> Feature_data/*_features.json

特征合并后的结构（和下游 featureslist_group_eeg 一一对应）：

    {
      "window_1": {
          "Fp1": {
              # 时域 9
              "local_hjorth_activity": ..., "local_time_mean": ..., ...
              # 频率 10
              "local_bandpower_delta": ..., "local_rel_delta": ..., ...
              # 脑网络 6
              "local_network_degree": ..., "global_network_efficiency": ..., ...
              # PLV 脑网络 55
              "delta_plv_node_eff": ..., "gamma_plv_assortativity": ..., ...
              # 时频 33（原 P005 的内容，已并进同一个通道字典）
              "delta_abs": ..., "delta_rel": ..., "wavelet_pc01": ...,
              "inst_freq_mean": ..., "inst_amp_kurt": ...
          },
          "Fp2": { ... }, ...
      },
      "window_2": { ... }
    }

合计 113 个特征/通道/窗口（80 个时域+网络+PLV，33 个时频），全部拼在同一个
通道字典里，不再有单独的时频文件夹。

时频部分的计算细节与原 P005 一致：每个通道的信号先转 float32 再算小波/HHT，
所以 N=1 时数值与原 P005 逐位相同。N>1 时时频特征按窗口各自计算——这样每个
窗口的通道字典都是完整的一套特征，能和时域特征逐窗口对齐；原 P005 是先把所有
窗口拼成一整段、只输出 window_1，多窗口时窗口数对不上。

注意：ICA 未固定随机种子，多次运行之间会有微小波动，不影响整体分类结论。

用法：
    python P004.py               # 全量：预处理 + 全部特征（合并输出）
    python P004.py --tf-only     # 只把时频特征补进已有的 *_features.json（不重跑 ICA）
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")

import pywt
from scipy import stats
from scipy.signal import hilbert

from P004_fun import eeg_extract_features_5, eeg_preprocessing_by_dict, minilab_music_imagery_segment_data


# ==================== Configuration ====================
BASE = Path(__file__).resolve().parents[2]          # -> 「返修」根目录（直接复用，无需改路径）
ROOT_DIR = str(BASE / "Data" / "EEG")
root_path = Path(ROOT_DIR)
output_root = BASE / "Process_Data_Features" / "EEG"

# Output paths
FEATURE_ROOT = output_root / "N1_0" / "Feature_data"    # 全部特征合并在这里
PROCESS_ROOT = output_root / "N1_0" / "Process_data"    # 预处理后的窗口数据

for _d in (FEATURE_ROOT, PROCESS_ROOT):
    _d.mkdir(parents=True, exist_ok=True)


# ==================== Sliding window function (core) ====================
def sliding_windows_fixed_N(data, N, overlap_mode="50%", srate=1000):
    """
    Split data['data'] into N equal parts (with overlap support), auto-pad if needed
    - N=1 → entire segment as window_1
    - N must be even (when N>1)
    - overlap_mode: "50%" or "0%"
    Returns: windows_list, ch_names
    """
    if N == 1:
        raw = np.array(data['data'])
        if raw.ndim == 1:
            raw = raw.reshape(-1, 1)
        return [raw], data['ch_names']

    if N % 2 != 0:
        raise ValueError("N must be even (when N>1)")

    raw = np.array(data['data'])  # (n_chan, T)
    T_total = raw.shape[1]
    ch_names = data['ch_names']

    seg_len = T_total // N
    if seg_len <= 0:
        raise ValueError(f"Data too short ({T_total} points), cannot split into {N} segments")

    if overlap_mode == "50%":
        win_len = seg_len
        step = win_len // 2
    elif overlap_mode == "0%":
        win_len = seg_len
        step = win_len
    else:
        raise ValueError("overlap_mode must be '50%' or '0%'")

    windows = []
    start = 0
    while start + win_len <= T_total:
        win = raw[:, start:start + win_len]
        windows.append(win)
        start += step

    # Last segment (if incomplete) → zero-pad
    if start < T_total:
        remaining = T_total - start
        pad_len = win_len - remaining
        win = raw[:, start:]
        win_padded = np.pad(win, ((0, 0), (0, pad_len)), 'constant')
        windows.append(win_padded)

    return windows, ch_names


# ==================== Conversion: {feat: array} → {ch: {feat: val}} ====================
def convert_features_to_window_channel_json(feature_dict, ch_names, window_idx):
    result = {}
    for i, ch in enumerate(ch_names):
        ch_feat = {}
        for feat_name, values in feature_dict.items():
            # values is list or array
            val = values[i] if isinstance(values, (list, np.ndarray)) and len(values) > i else values[0]
            if isinstance(val, np.ndarray):
                val = val.item()
            ch_feat[feat_name] = float(val)
        result[ch] = ch_feat
    return {f"window_{window_idx}": result}


# ==================== 时频特征（原 P005，合并进通道字典） ====================
WAVELET_BANDS = {
    'delta': (1.5, 4),   # 1.5-4 Hz
    'theta': (4, 8),     # 4-8 Hz
    'alpha': (8, 13),    # 8-13 Hz
    'beta':  (13, 30),   # 13-30 Hz
    'gamma': (30, 44)    # 30-44 Hz
}

WAVELET_NAME = 'morl'    # Morlet 小波，适合时频分析


def extract_wavelet_energy_features(signal: np.ndarray, fs: float,
                                    wavelet_name: str = 'morl') -> dict:
    """
    小波频带能量特征：每个频带输出绝对能量 + 相对能量（5 × 2 = 10 维）
    """
    features = {}
    band_energies = {}
    total_energy = 0.0

    # Morlet 小波中心频率 ≈ 0.8125
    center_freq = pywt.central_frequency(wavelet_name)

    for band_name, (f_low, f_high) in WAVELET_BANDS.items():
        # 每个频带内取多个尺度，覆盖整个频带
        freqs = np.linspace(f_high, f_low, 10)[::-1]  # 从高频到低频（小尺度到大尺度）
        scales = center_freq * fs / freqs

        try:
            coeffs, _ = pywt.cwt(signal, scales, wavelet_name, sampling_period=1 / fs)
            # 能量按 1/sqrt(scale) 归一化，物理意义更明确
            power = (coeffs ** 2)
            scale_norm = np.sqrt(scales)[:, np.newaxis]  # (n_scales, 1)
            normalized_power = power / scale_norm
            band_energy = np.sum(normalized_power)
        except Exception:
            band_energy = 0.0

        band_energies[band_name] = band_energy
        total_energy += band_energy

    for band_name in WAVELET_BANDS:
        abs_e = band_energies[band_name]
        rel_e = abs_e / total_energy if total_energy > 1e-8 else 0.0
        features[f'{band_name}_abs'] = float(abs_e)
        features[f'{band_name}_rel'] = float(rel_e)

    return features


def extract_wavelet_coefficient_pca(signal: np.ndarray, fs: float,
                                    n_components: int = 15,
                                    wavelet_name: str = 'morl') -> dict:
    """
    小波系数 PCA 特征：取小波系数矩阵展开后的前 n_components 个值
    返回: {'wavelet_pc01': value, 'wavelet_pc02': value, ...}
    """
    features = {}

    try:
        scales = np.arange(1, 101)  # 1~100 尺度
        coeffs, _ = pywt.cwt(signal, scales, wavelet_name, sampling_period=1.0 / fs)

        coeffs_flat = coeffs.flatten()

        # 系数太少就零填充
        if len(coeffs_flat) < n_components:
            coeffs_flat = np.pad(coeffs_flat, (0, n_components - len(coeffs_flat)))

        for i in range(min(n_components, len(coeffs_flat))):
            features[f'wavelet_pc{i+1:02d}'] = float(coeffs_flat[i])

        for i in range(len(coeffs_flat), n_components):
            features[f'wavelet_pc{i+1:02d}'] = 0.0

    except Exception as e:
        print(f"Wavelet PCA extraction failed: {e}")
        for i in range(n_components):
            features[f'wavelet_pc{i+1:02d}'] = 0.0

    return features


def extract_hht_features(signal: np.ndarray) -> dict:
    """
    HHT 特征（希尔伯特变换）：瞬时频率 / 瞬时幅度的均值、方差、偏度、峰度
    """
    features = {}

    try:
        analytic_signal = hilbert(signal)

        instantaneous_phase = np.unwrap(np.angle(analytic_signal))
        instantaneous_frequency = np.diff(instantaneous_phase) / (2.0 * np.pi)
        instantaneous_amplitude = np.abs(analytic_signal)

        if len(instantaneous_frequency) > 1:
            features['inst_freq_mean'] = float(np.mean(instantaneous_frequency))
            features['inst_freq_var'] = float(np.var(instantaneous_frequency))
            features['inst_freq_skew'] = float(stats.skew(instantaneous_frequency))
            features['inst_freq_kurt'] = float(stats.kurtosis(instantaneous_frequency))
        else:
            features['inst_freq_mean'] = 0.0
            features['inst_freq_var'] = 0.0
            features['inst_freq_skew'] = 0.0
            features['inst_freq_kurt'] = 0.0

        features['inst_amp_mean'] = float(np.mean(instantaneous_amplitude))
        features['inst_amp_var'] = float(np.var(instantaneous_amplitude))
        features['inst_amp_skew'] = float(stats.skew(instantaneous_amplitude))
        features['inst_amp_kurt'] = float(stats.kurtosis(instantaneous_amplitude))

    except Exception as e:
        print(f"HHT feature extraction failed: {e}")
        for name in ('inst_freq_mean', 'inst_freq_var', 'inst_freq_skew', 'inst_freq_kurt',
                     'inst_amp_mean', 'inst_amp_var', 'inst_amp_skew', 'inst_amp_kurt'):
            features[name] = 0.0

    return features


def extract_timefreq_features_channel(channel_signal: np.ndarray, fs: float) -> dict:
    """
    单个通道的时频特征（33 维）：
        小波能量 10（5 频带 × abs/rel）
      + 小波系数 PCA 15
      + HHT 8
    原 P005 本来就是逐通道算的，这里一模一样搬过来，只是结果直接并进该通道字典。
    """
    if channel_signal is None or len(channel_signal) < 10 or np.std(channel_signal) < 1e-10:
        return {}

    features = {}
    features.update(extract_wavelet_energy_features(channel_signal, fs))
    features.update(extract_wavelet_coefficient_pca(channel_signal, fs, n_components=15))
    features.update(extract_hht_features(channel_signal))
    return {k: float(v) for k, v in features.items()}


# ==================== Main processing function ====================
def process_eeg_and_save_with_windows(file_path, save_feature_path, save_process_path,
                                      N=4, overlap_mode="50%"):
    print(f"Processing: {file_path}")

    try:
        # === 1. Load ===
        data1 = minilab_music_imagery_segment_data((str(file_path)))
        print("Data loaded")

        # === 2. Artifact removal ===

        # === 3. Preprocessing ===
        data3 = eeg_preprocessing_by_dict(
            data1,
            lowcut=1.0,
            highcut=45.0,
            bad_channels=["A1", "A2"],
            montage='standard_1020',
            notch_f=50.0,
            is_ICA=True,
            ICA_component=15,
            is_ref=True
        )
        print("  Preprocessing done")
        fs = data3.get("srate", 1000)

        # === 4. Sliding windows ===
        windows, ch_names = sliding_windows_fixed_N(data3, N=N, overlap_mode=overlap_mode)
        print(f"  Sliding: {len(windows)} windows (N={N}, overlap={overlap_mode})")

        # === 5. Save data3 (windowed format) ===
        data3_windowed = {
            "data": {},
            "srate": fs,
            "nchan": len(ch_names),
            "ch_names": ch_names
        }

        for idx, win_data in enumerate(windows, 1):
            data3_windowed["data"][f"window_{idx}"] = win_data.tolist()

        os.makedirs(save_process_path.parent, exist_ok=True)
        with open(save_process_path, "w", encoding="utf-8") as f:
            json.dump(data3_windowed, f, indent=2, ensure_ascii=False)
        print(f"  data3 (windowed) saved: {save_process_path.name}")

        # === 6. 每个窗口、每个通道一次性算完全部特征，合并成一个字典 ===
        all_window_features = {}

        for idx, win_data in enumerate(windows, 1):
            win_dict = {
                'data': win_data.tolist(),
                'srate': fs,
                'ch_names': ch_names,
                'nchan': len(ch_names)
            }

            # 6a. 时域 + 频率 + 脑网络 + PLV（80 维）
            feat_dict = eeg_extract_features_5(win_dict, method="all")
            window_json = convert_features_to_window_channel_json(feat_dict, ch_names, idx)
            win_key = f"window_{idx}"

            # 6b. 时频特征（33 维）直接并进同一个通道字典
            for ch_idx, ch_name in enumerate(ch_names):
                sig = np.array(win_data[ch_idx], dtype=np.float32)  # 与原 P005 一致
                tf = extract_timefreq_features_channel(sig, fs)
                if tf:
                    window_json[win_key][ch_name].update(tf)

            all_window_features.update(window_json)
            print(f"  {win_key}: {len(ch_names)} channels, "
                  f"{len(window_json[win_key][ch_names[0]])} features/channel")

        # === 7. Save all features (merged) ===
        os.makedirs(save_feature_path.parent, exist_ok=True)
        with open(save_feature_path, "w", encoding="utf-8") as f:
            json.dump(all_window_features, f, indent=2, ensure_ascii=False)
        print(f"  Features saved (merged): {save_feature_path.name}")

    except Exception as e:
        print(f"  FAILED: {e}")
        raise


# ==================== Batch processing main function ====================
def batch_process_bdf_with_sliding_windows(root_dir, N=4, overlap_mode="50%", skip_existing=False):
    root_path = Path(root_dir)
    print(f"Starting batch processing...")
    print(f"Root: {root_path}")
    print(f"Sliding: N={N}, overlap={overlap_mode}")

    # Currently processing .mat files (or any files placed under the root)
    files = list(root_path.rglob("*.mat"))
    if not files:
        print("No .mat files found!")
        return

    done = skipped = failed = 0

    for file_path in tqdm(files, desc="Processing files"):
        # Skip paths that contain "feature" or "process" (avoid re-processing outputs)
        if "feature" in file_path.parts or "process" in file_path.parts:
            continue

        # relative path from root, e.g., song1_listen/sub-2022_stage1_listen_eeg.mat
        relative = file_path.relative_to(root_path)

        # We place features JSON in the same parent directory as the original file
        rel_parent = relative.parent  # e.g. "song1_listen"
        base_stem = relative.stem     # e.g. "sub-2022_stage1_listen_eeg"

        # Construct target filenames
        json_name = f"{base_stem}_features.json"
        data3_name = f"{base_stem}_data3.json"

        save_feature_path = FEATURE_ROOT / rel_parent / json_name
        save_process_path = PROCESS_ROOT / rel_parent / data3_name

        # 断点续跑：两个输出都在就跳过这个文件
        if skip_existing and save_feature_path.exists() and save_process_path.exists():
            skipped += 1
            continue

        try:
            process_eeg_and_save_with_windows(
                file_path=file_path,
                save_feature_path=save_feature_path,
                save_process_path=save_process_path,
                N=N,
                overlap_mode=overlap_mode
            )
            done += 1
        except Exception as e:
            failed += 1
            print(f"Skip {file_path.name}: {e}")

    print("ALL DONE!")
    print(f"  processed: {done}, skipped: {skipped}, failed: {failed}")
    print(f"Features : {FEATURE_ROOT}")
    print(f"data3    : {PROCESS_ROOT}")


# ==================== 补算模式：把时频特征并进已有的 *_features.json ====================
def merge_timefreq_into_features():
    """
    不重跑预处理和 ICA：只读已有的 *_data3.json 里的窗口数据，把 33 维时频特征
    并进同目录下已有 *_features.json 的每个通道字典里。
    适合「之前已经跑完 P004、但还缺时频特征」的情况。
    """
    json_files = list(PROCESS_ROOT.rglob("*_data3.json"))
    if not json_files:
        raise RuntimeError(f"No *_data3.json files found! Check directory: {PROCESS_ROOT}")

    print(f"Found {len(json_files)} preprocessed data files")
    print("Merging time-frequency features into existing *_features.json ...")
    print("=" * 60)

    ok = bad = missing = 0

    for data3_path in tqdm(json_files, desc="Merging time-frequency features"):
        rel = data3_path.relative_to(PROCESS_ROOT)
        feat_path = FEATURE_ROOT / rel.parent / (data3_path.stem.replace("_data3", "_features") + ".json")

        if not feat_path.exists():
            print(f"[SKIP] features not found: {feat_path.name}")
            missing += 1
            continue

        try:
            with open(data3_path, "r", encoding="utf-8") as f:
                d3 = json.load(f)
            with open(feat_path, "r", encoding="utf-8") as f:
                feats = json.load(f)

            ch_names = d3.get("ch_names", [])
            fs = d3.get("srate", 1000.0)
            win_dict = d3.get("data", {})

            for win_key in sorted(win_dict.keys(), key=lambda x: int(x.split("_")[1])):
                if win_key not in feats:
                    continue
                arr = np.array(win_dict[win_key], dtype=np.float32)

                for ch_idx, ch_name in enumerate(ch_names):
                    ch_feat = feats[win_key].get(ch_name)
                    if ch_feat is None:
                        continue
                    # 已经并过就跳过
                    if "wavelet_pc01" in ch_feat and "inst_freq_mean" in ch_feat:
                        continue
                    tf = extract_timefreq_features_channel(arr[ch_idx], fs)
                    if tf:
                        ch_feat.update(tf)

            with open(feat_path, "w", encoding="utf-8") as f:
                json.dump(feats, f, indent=2, ensure_ascii=False)
            ok += 1

        except Exception as e:
            bad += 1
            print(f"✗ Failed: {feat_path.name}: {e}")

    print("=" * 60)
    print(f"Done. ok={ok}, failed={bad}, missing_features={missing}")
    print(f"Output directory: {FEATURE_ROOT}")


# ==================== Entry point ==================
if __name__ == "__main__":
    if "--tf-only" in sys.argv:
        merge_timefreq_into_features()
    else:
        batch_process_bdf_with_sliding_windows(
            root_dir=ROOT_DIR,
            N=1,             # Change here: 4, 6, 8... (even) or 1
            overlap_mode="0%",  # "50%" or "0%"
            skip_existing=False  # 改成 True 可断点续跑
        )
