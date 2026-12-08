# extract_nvc_features_paper_method.py
# -*- coding: utf-8 -*-
"""
NVC feature extractor based on paper method:
- 100ms sliding window PSD from EEG
- Convolve with SPM canonical HRF
- Calculate mutual information with spatially proximate fNIRS channels
"""

import os
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]          # -> 返修
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, resample, convolve
from sklearn.feature_selection import mutual_info_regression

# ==================== Configuration ====================
PATH_EEG = BASE / "Process_Data_Features" / "EEG" / "N1_0" / "Process_data_200Hz"
PATH_FNIRS = BASE / "Process_Data_Features" / "fNIRS" / "N1_0" / "Process_data"
PATH_OUTPUT = BASE / "Process_Data_Features" / "NVC" / "N1_0" / "NVC_HRFMI"

FS_EEG = 200.0
FS_FNIRS = 11.0

BANDS = {
    'delta': (0.5, 4),
    'theta': (4, 8),
    'alpha': (8, 13),
    'beta': (13, 30),
    'gamma': (30, 45)
}

# 论文中指定的通道配对 (HbO版本，HbR使用相同的通道名)
CHANNEL_PAIRS = [
    # 左半球配对
    ("CP5", "S1_D4 hbo"),
    ("CP5", "S4_D4 hbo"),
    ("C3", "S4_D4 hbo"),
    ("C3", "S4_D3 hbo"),
    ("FC5", "S4_D3 hbo"),
    ("FC5", "S2_D3 hbo"),
    ("F7", "S2_D3 hbo"),
    ("T7", "S1_D4 hbo"),
    ("T7", "S1_D1 hbo"),
    ("T7", "S4_D4 hbo"),
    ("T7", "S4_D1 hbo"),
    
    # 右半球配对
    ("CP6", "S7_D8 hbo"),
    ("CP6", "S8_D8 hbo"),
    ("C4", "S7_D8 hbo"),
    ("C4", "S7_D6 hbo"),
    ("FC6", "S7_D6 hbo"),
    ("FC6", "S6_D6 hbo"),
    ("F8", "S6_D6 hbo"),
    ("T8", "S8_D8 hbo"),
    ("T8", "S8_D7 hbo"),
    ("T8", "S7_D7 hbo"),
    ("T8", "S7_D8 hbo"),
    
    # 前额叶配对
    ("Fp1", "S3_D2 hbo"),
    ("Fp2", "S5_D5 hbo")
]

# PSD参数
WINDOW_SIZE_MS = 100  # 100ms滑动窗口
WINDOW_SIZE_SAMPLES = int(WINDOW_SIZE_MS * FS_EEG / 1000)  # 20个样本点(200Hz)
OVERLAP = 0  # 不重叠

VERBOSE = False

# ==================== SPM Canonical HRF ====================
import math

def spm_hrf(tr=1.0, oversampling=16, time_length=32.0):
    """
    生成 SPM 经典 canonical HRF（双 gamma 函数）
    """
    dt = tr / oversampling
    time_stamps = np.linspace(0, time_length, int(time_length / dt))
    
    # Gamma 1: 主峰
    p1 = 6.0
    gamma1 = (time_stamps ** (p1-1) * np.exp(-time_stamps)) / math.gamma(p1)
    
    # Gamma 2: undershoot
    p2 = 16.0
    ratio = 0.167
    gamma2 = ratio * (time_stamps ** (p2-1) * np.exp(-time_stamps)) / math.gamma(p2)
    
    hrf = gamma1 - gamma2
    hrf /= np.max(np.abs(hrf))  # 归一化
    
    return hrf

# 为fNIRS采样率生成HRF
HRF = spm_hrf(tr=1/FS_FNIRS, oversampling=16)

# =======================================================

def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def extract_subject_info(filename: str) -> Tuple[Optional[int], Optional[str], Optional[str]]:
    pattern1 = r'sub-(\d+)_stage\d+_([a-zA-Z]+)_eeg'
    pattern2 = r'sub-(\d+)_trial-\d+_([a-zA-Z]+)_eeg'
    
    match = re.search(pattern1, filename) or re.search(pattern2, filename)
    if match:
        sub_id = int(match.group(1))
        task = match.group(2)
        
        song_match = re.search(r'song(\d+)_', filename)
        song = f"song{song_match.group(1)}" if song_match else "unknown"
        
        return sub_id, task, song
    
    return None, None, None

def find_matching_fnirs_file(eeg_path: Path, eeg_root: Path, fnirs_root: Path) -> Optional[Path]:
    rel_path = eeg_path.relative_to(eeg_root)
    fnirs_filename = re.sub(r'_eeg(_|\.)', '_fnirs\\1', eeg_path.name)
    fnirs_path = fnirs_root / rel_path.parent / fnirs_filename
    
    if fnirs_path.exists():
        return fnirs_path
    
    parent_dir = fnirs_root / rel_path.parent
    if parent_dir.exists():
        for file in parent_dir.glob("*_fnirs_*.json"):
            eeg_sub, eeg_task, _ = extract_subject_info(eeg_path.name)
            fnirs_sub, fnirs_task, _ = extract_subject_info(file.name)
            if eeg_sub == fnirs_sub and eeg_task == fnirs_task:
                return file
    
    for file in fnirs_root.rglob("*_fnirs_*.json"):
        eeg_sub, eeg_task, _ = extract_subject_info(eeg_path.name)
        fnirs_sub, fnirs_task, _ = extract_subject_info(file.name)
        if eeg_sub == fnirs_sub and eeg_task == fnirs_task:
            return file
    
    return None

def load_json_data_with_channels(file_path: Path) -> Tuple[Optional[np.ndarray], Optional[List[str]]]:
    """加载数据及通道名"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 提取通道名
        ch_names = data.get('ch_names', [])
        
        # 提取数据数组
        if 'data' in data:
            data_block = data['data']
            if isinstance(data_block, dict):
                window_keys = [k for k in data_block.keys() if k.startswith('window_')]
                if window_keys:
                    first_key = sorted(window_keys, key=lambda x: int(x.split('_')[1]))[0]
                    raw_data = np.array(data_block[first_key], dtype=np.float32)
                else:
                    raw_data = np.array(data_block, dtype=np.float32)
            else:
                raw_data = np.array(data_block, dtype=np.float32)
        else:
            for key, value in data.items():
                if isinstance(value, list) and len(value) > 0 and isinstance(value[0], list):
                    raw_data = np.array(value, dtype=np.float32)
                    break
            else:
                print(f"[ERROR] No valid data found in {file_path.name}")
                return None, None
        
        # 确保形状是 (时间, 通道)
        if raw_data.shape[0] < raw_data.shape[1]:
            raw_data = raw_data.T
        
        return raw_data, ch_names
        
    except Exception as e:
        print(f"[ERROR] Failed to load {file_path}: {e}")
        return None, None

def bandpass_filter(data: np.ndarray, low: float, high: float, fs: float, order: int = 4) -> np.ndarray:
    """
    带通滤波 - 移除异常处理，失败直接报错
    """
    nyq = 0.5 * fs
    
    # 验证频率范围
    if low >= high:
        raise ValueError(f"Invalid frequency range: low={low}Hz >= high={high}Hz")
    
    if high >= nyq:
        raise ValueError(f"High frequency {high}Hz exceeds Nyquist frequency {nyq}Hz")
    
    if low <= 0:
        raise ValueError(f"Low frequency must be positive: low={low}Hz")
    
    # 设计滤波器
    b, a = butter(order, [low / nyq, high / nyq], btype='band')
    
    # 应用滤波器
    filtered = filtfilt(b, a, data, axis=0)
    
    return filtered


def compute_psd_sliding_window(data: np.ndarray, band_name: str, bands: Dict, 
                               fs: float = FS_EEG, window_size: int = WINDOW_SIZE_SAMPLES) -> np.ndarray:
    """
    先在整个信号上滤波，然后分割窗口计算PSD
    """
    if data.shape[0] < window_size:
        print(f"    ✗ {band_name}: 数据长度{data.shape[0]} < 窗口大小{window_size}")
        return np.array([[]])
    
    low, high = bands[band_name]
    nyq = 0.5 * fs
    
    print(f"    {band_name}: 滤波 {low}-{high}Hz")
    
    try:
        # 1. 设计带通滤波器
        b, a = butter(4, [low / nyq, high / nyq], btype='band')
        
        # 2. 在整个EEG信号上滤波（所有通道同时）
        filtered_data = filtfilt(b, a, data, axis=0)
        
        # 检查滤波效果
        channel_means = np.mean(filtered_data, axis=0)
        channel_stds = np.std(filtered_data, axis=0)
        
        # 3. 分割窗口并计算PSD
        n_windows = int(np.floor(filtered_data.shape[0] / window_size))
        
        if n_windows == 0:
            print(f"    ✗ {band_name}: 滤波后数据长度{filtered_data.shape[0]}不足一个窗口")
            return np.array([[]])
        
        print(f"    {band_name}: 滤波完成，分割为 {n_windows} 个窗口")
        
        # 预分配PSD数组
        psd_series = []
        
        for i in range(n_windows):
            start_idx = i * window_size
            end_idx = start_idx + window_size
            
            # 提取窗口数据
            window_data = filtered_data[start_idx:end_idx, :]
            
            # 计算窗口内PSD（使用Hilbert变换）
            analytic = hilbert(window_data, axis=0)
            power = np.abs(analytic) ** 2
            window_psd = np.mean(power, axis=0, keepdims=True)  # 窗口内平均
            
            psd_series.append(window_psd)
        
        # 拼接所有窗口的PSD
        psd_ts = np.vstack(psd_series)
        
        # 统计信息
        if psd_ts.size > 0:
            overall_mean = np.mean(psd_ts)
            overall_std = np.std(psd_ts)
            
            # 检查各频段是否有明显差异
            print(f"    {band_name}: PSD均值={overall_mean:.6f}, 标准差={overall_std:.6f}, 形状={psd_ts.shape}")
            
            # 验证：检查第一个通道在不同频段是否有差异
            if band_name == 'delta':
                print(f"      Delta第一个通道范围: [{psd_ts[0, 0]:.6f}, {psd_ts[-1, 0]:.6f}]")
            elif band_name == 'gamma':
                print(f"      Gamma第一个通道范围: [{psd_ts[0, 0]:.6f}, {psd_ts[-1, 0]:.6f}]")
        
        return psd_ts
        
    except Exception as e:
        print(f"    ✗ {band_name}: 滤波失败 - {str(e)[:80]}")
        return np.array([[]])

def apply_hrf_convolution(psd_ts: np.ndarray, hrf: np.ndarray, fs: float = FS_FNIRS) -> np.ndarray:
    """
    对PSD时间序列应用HRF卷积
    """
    if psd_ts.shape[0] == 0:
        return np.array([])
    
    # 每个通道单独卷积HRF
    convolved_channels = []
    for ch in range(psd_ts.shape[1]):
        channel_data = psd_ts[:, ch]
        # 卷积
        convolved = convolve(channel_data, hrf, mode='same')
        convolved_channels.append(convolved)
    
    # 转置回 (时间, 通道)
    convolved_ts = np.column_stack(convolved_channels)
    
    return convolved_ts

def find_channel_indices(eeg_ch_names: List[str], fnirs_ch_names: List[str], 
                         pairs: List[Tuple[str, str]]) -> List[Tuple[int, int, str]]:
    """
    找到配对通道的索引
    返回: [(eeg_idx, fnirs_idx, fnirs_type), ...]
    """
    indices = []
    
    for eeg_ch, fnirs_ch_name in pairs:
        # 找到EEG通道索引
        if eeg_ch in eeg_ch_names:
            eeg_idx = eeg_ch_names.index(eeg_ch)
        else:
            print(f"[WARN] EEG channel {eeg_ch} not found")
            continue
        
        # 找到fNIRS通道索引（包含HbO和HbR）
        # 首先尝试找到精确匹配的HbO
        if fnirs_ch_name in fnirs_ch_names:
            fnirs_idx = fnirs_ch_names.index(fnirs_ch_name)
            indices.append((eeg_idx, fnirs_idx, 'hbo'))
        else:
            print(f"[WARN] fNIRS channel {fnirs_ch_name} not found")
            continue
        
        # 为HbR创建对应的通道名
        fnirs_ch_hbr = fnirs_ch_name.replace('hbo', 'hbr')
        if fnirs_ch_hbr in fnirs_ch_names:
            fnirs_idx_hbr = fnirs_ch_names.index(fnirs_ch_hbr)
            indices.append((eeg_idx, fnirs_idx_hbr, 'hbr'))
        else:
            print(f"[WARN] fNIRS channel {fnirs_ch_hbr} not found")
    
    return indices

def process_and_output_single_file(eeg_path: Path, fnirs_path: Path, output_root: Path) -> bool:
    print(f"\nProcessing: {eeg_path.name}")
    
    # 1. 加载数据及通道名
    eeg_data, eeg_ch_names = load_json_data_with_channels(eeg_path)
    fnirs_data, fnirs_ch_names = load_json_data_with_channels(fnirs_path)
    
    if eeg_data is None or fnirs_data is None or not eeg_ch_names or not fnirs_ch_names:
        print("  ✗ Failed to load data or channel names")
        return False
    
    # 2. 提取基本信息
    sub_id, task, song = extract_subject_info(eeg_path.name)
    if sub_id is None:
        print("  ✗ Could not extract subject info")
        return False
    
    print(f"  EEG channels: {len(eeg_ch_names)}")
    print(f"  fNIRS channels: {len(fnirs_ch_names)}")
    
    # 3. 找到配对通道的索引
    pair_indices = find_channel_indices(eeg_ch_names, fnirs_ch_names, CHANNEL_PAIRS)
    
    if not pair_indices:
        print("  ✗ No valid channel pairs found")
        return False
    
    print(f"  Found {len(pair_indices)} valid channel pairs")
    
    # 4. 为每个频段计算PSD和HRF卷积 - 添加详细日志
    psd_cache = {}
    psd_stats = {}  # 记录每个频段的统计信息
    
    print(f"\n  Calculating PSD for each band:")
    for band_name in BANDS:
        try:
            # 计算所有EEG通道的PSD时间序列
            print(f"    {band_name}: computing PSD...")
            psd_ts = compute_psd_sliding_window(eeg_data, band_name, BANDS, FS_EEG, WINDOW_SIZE_SAMPLES)
            
            if psd_ts.shape[0] == 0:
                print(f"    ✗ {band_name}: PSD为空")
                continue
            
            # 记录PSD统计
            mean_val = np.mean(psd_ts)
            std_val = np.std(psd_ts)
            psd_stats[band_name] = (mean_val, std_val)
            
            # 应用HRF卷积
            print(f"    {band_name}: convolving with HRF...")
            psd_convolved = apply_hrf_convolution(psd_ts, HRF, FS_FNIRS)
            
            if psd_convolved.shape[0] == 0:
                print(f"    ✗ {band_name}: HRF卷积后为空")
                continue
            
            psd_cache[band_name] = psd_convolved
            
            print(f"    {band_name}: PSD形状 {psd_ts.shape} -> 卷积后 {psd_convolved.shape}")
            
        except Exception as e:
            print(f"    ✗ {band_name}: 处理失败 - {e}")
            # 如果某个频段失败，用0填充
            expected_shape = (int(eeg_data.shape[0] / WINDOW_SIZE_SAMPLES), eeg_data.shape[1])
            psd_cache[band_name] = np.zeros(expected_shape)
    
    # 5. 检查各频段PSD是否有差异
    print(f"\n  PSD统计对比:")
    for band_name in BANDS:
        if band_name in psd_stats:
            mean_val, std_val = psd_stats[band_name]
            print(f"    {band_name}: 均值={mean_val:.6f}, 标准差={std_val:.6f}")
        else:
            print(f"    {band_name}: 无统计信息")
    
    # 6. 计算互信息特征
    features_by_key = {}
    
    print(f"\n  Calculating mutual information:")
    for band_name in BANDS:
        if band_name not in psd_cache:
            print(f"    ✗ {band_name}: 无PSD数据，填充0")
            hbo_features = [0.0] * (len(pair_indices) // 2)  # 假设一半是HbO
            hbr_features = [0.0] * (len(pair_indices) // 2)  # 一半是HbR
        else:
            # 获取该频段的卷积后PSD
            convolved_psd = psd_cache[band_name]
            
            # 分别计算HbO和HbR的互信息
            hbo_features = []
            hbr_features = []
            
            for eeg_idx, fnirs_idx, fnirs_type in pair_indices:
                try:
                    # 提取对应的PSD和fNIRS信号
                    eeg_signal = convolved_psd[:, eeg_idx]
                    fnirs_signal = fnirs_data[:, fnirs_idx]
                    
                    # 确保信号长度一致
                    min_len = min(len(eeg_signal), len(fnirs_signal))
                    if min_len < 10:
                        mi = 0.0
                    else:
                        eeg_signal_aligned = eeg_signal[:min_len]
                        fnirs_signal_aligned = fnirs_signal[:min_len]
                        
                        # 计算互信息
                        X = eeg_signal_aligned.reshape(-1, 1)
                        y = fnirs_signal_aligned
                        mi = mutual_info_regression(X, y, random_state=42)[0]
                        
                        if np.isnan(mi):
                            mi = 0.0
                    
                    # 根据通道类型存储
                    if fnirs_type == 'hbo':
                        hbo_features.append(float(mi))
                    else:
                        hbr_features.append(float(mi))
                        
                except Exception as e:
                    if VERBOSE:
                        print(f"      Error computing MI for {band_name} pair ({eeg_idx}, {fnirs_idx}): {e}")
                    mi = 0.0
                    if fnirs_type == 'hbo':
                        hbo_features.append(mi)
                    else:
                        hbr_features.append(mi)
        
        # 存储特征
        features_by_key[f"{band_name}_hbo"] = hbo_features
        features_by_key[f"{band_name}_hbr"] = hbr_features
        
        # 打印该频段特征统计
        hbo_arr = np.array(hbo_features)
        hbr_arr = np.array(hbr_features)
        print(f"    {band_name}_hbo: {len(hbo_features)}个值, 均值={hbo_arr.mean():.4f}")
        print(f"    {band_name}_hbr: {len(hbr_features)}个值, 均值={hbr_arr.mean():.4f}")
    
    # 7. 检查各频段特征是否有差异
    print(f"\n  Checking feature differences between bands:")
    reference_band = list(BANDS.keys())[0]
    ref_hbo = np.array(features_by_key[f"{reference_band}_hbo"])
    ref_hbr = np.array(features_by_key[f"{reference_band}_hbr"])
    
    for band_name in BANDS:
        if band_name == reference_band:
            continue
            
        band_hbo = np.array(features_by_key[f"{band_name}_hbo"])
        band_hbr = np.array(features_by_key[f"{band_name}_hbr"])
        
        # 计算差异
        hbo_diff = np.mean(np.abs(band_hbo - ref_hbo))
        hbr_diff = np.mean(np.abs(band_hbr - ref_hbr))
        
        print(f"    {band_name} vs {reference_band}: HbO差异={hbo_diff:.6f}, HbR差异={hbr_diff:.6f}")
        
        if hbo_diff < 1e-6 and hbr_diff < 1e-6:
            print(f"    ⚠️ {band_name}和{reference_band}的特征几乎相同！")
    
    # 8. 准备输出数据（保持不变）
    output_data = {
        'source_files': {
            'eeg': str(eeg_path.relative_to(PATH_EEG)),
            'fnirs': str(fnirs_path.relative_to(PATH_FNIRS))
        },
        'subject_info': {
            'subject_id': sub_id,
            'task': task,
            'song': song
        },
        'data_info': {
            'eeg_shape': list(eeg_data.shape),
            'fnirs_shape': list(fnirs_data.shape),
            'eeg_channels': len(eeg_ch_names),
            'fnirs_channels': len(fnirs_ch_names),
            'channel_pairs_count': len(pair_indices)
        },
        'feature_info': {
            'bands': list(BANDS.keys()),
            'types': ['hbo', 'hbr'],
            'method': 'paper_method',
            'psd_window_ms': WINDOW_SIZE_MS,
            'psd_overlap': OVERLAP,
            'hrf_type': 'SPM Canonical',
            'metric': 'mutual_information',
            'channel_pairs': CHANNEL_PAIRS,
            'actual_pairs_found': len(pair_indices),
            'features_per_band_hbo': len(features_by_key['delta_hbo']),
            'features_per_band_hbr': len(features_by_key['delta_hbr']),
            'total_features': len(BANDS) * 2 * len(pair_indices) // 2
        }
    }
    
    # 9. 添加特征
    output_data.update(features_by_key)
    
    # 10. 保存
    rel_path = eeg_path.relative_to(PATH_EEG)
    output_dir = PATH_OUTPUT / rel_path.parent
    ensure_dir(output_dir)
    
    output_filename = re.sub(r'_eeg(_|\.)', '_nvc_paper_method\\1', eeg_path.name)
    output_file = output_dir / output_filename
    
    try:
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        print(f"\n  ✓ Saved: {output_filename}")
        print(f"  Total features: {output_data['feature_info']['total_features']}")
        print(f"  Method: 100ms PSD + SPM HRF + Mutual Information")
        
        # 打印特征统计
        for key in features_by_key:
            arr = np.array(features_by_key[key])
            print(f"  {key}: {len(arr)} features, mean={arr.mean():.4f}, range=[{arr.min():.4f}, {arr.max():.4f}]")
        
        return True
    
    except Exception as e:
        print(f"  ✗ Failed to save: {e}")
        return False

def main():
    print("=" * 70)
    print("NVC FEATURE EXTRACTION - PAPER METHOD")
    print("=" * 70)
    print(f"Method: 100ms sliding window PSD + SPM HRF + Mutual Information")
    print(f"Channel pairs: {len(CHANNEL_PAIRS)} specified pairs")
    print(f"EEG data: {PATH_EEG}")
    print(f"fNIRS data: {PATH_FNIRS}")
    print(f"Output: {PATH_OUTPUT}")
    print(f"Frequency bands: {list(BANDS.keys())}")
    print(f"PSD window: {WINDOW_SIZE_MS}ms ({WINDOW_SIZE_SAMPLES} samples at {FS_EEG}Hz)")
    print(f"HRF: SPM Canonical (peak ~5s)")
    print("=" * 70)
    
    ensure_dir(PATH_OUTPUT)
    
    # 查找所有EEG JSON文件
    print(f"\n[1] Scanning for EEG JSON files...")
    eeg_files = list(PATH_EEG.rglob("*.json"))
    print(f"Found {len(eeg_files)} EEG JSON files")
    
    if len(eeg_files) == 0:
        print("[ERROR] No EEG files found!")
        return
    
    # 开始逐个处理
    print(f"\n[2] Processing files one by one...")
    print("-" * 50)
    
    processed_count = 0
    successful_count = 0
    failed_count = 0
    
    # 记录处理过的文件，避免重复
    processed_pairs = set()
    
    for eeg_path in eeg_files:
        # 查找匹配的fNIRS文件
        fnirs_path = find_matching_fnirs_file(eeg_path, PATH_EEG, PATH_FNIRS)
        
        if fnirs_path is None:
            print(f"\n{eeg_path.name} - ✗ No matching fNIRS file found")
            failed_count += 1
            continue
        
        # 检查是否已处理过
        pair_key = (str(eeg_path), str(fnirs_path))
        if pair_key in processed_pairs:
            continue
        
        processed_pairs.add(pair_key)
        processed_count += 1
        
        # 处理单个文件对并立即输出
        success = process_and_output_single_file(eeg_path, fnirs_path, PATH_OUTPUT)
        
        if success:
            successful_count += 1
        else:
            failed_count += 1
        
        # 每处理5个文件打印一次进度
        if processed_count % 5 == 0:
            print(f"\n[Progress] Processed: {processed_count}, "
                  f"Successful: {successful_count}, "
                  f"Failed: {failed_count}")
    
    # 最终总结
    print(f"\n{'='*70}")
    print("PROCESSING COMPLETE")
    print(f"{'='*70}")
    print(f"Total files processed: {processed_count}")
    print(f"Successful: {successful_count}")
    print(f"Failed: {failed_count}")
    
    if processed_count > 0:
        success_rate = successful_count / processed_count * 100
        print(f"Success rate: {success_rate:.1f}%")
    
    print(f"\nOutput location: {PATH_OUTPUT}")
    print(f"Output structure: Same as input, with '_nvc_paper_method_' instead of '_eeg_'")
    print(f"\nEach output JSON contains:")
    print(f"  - 100ms sliding window PSD from EEG")
    print(f"  - SPM canonical HRF convolution")
    print(f"  - Mutual information with fNIRS")
    print(f"  - {len(CHANNEL_PAIRS)} specified channel pairs × 2 (HbO/HbR)")
    print(f"  - Format: {{'delta_hbo': [], 'delta_hbr': [], ...}}")
    print(f"{'='*70}")

if __name__ == "__main__":
    main()