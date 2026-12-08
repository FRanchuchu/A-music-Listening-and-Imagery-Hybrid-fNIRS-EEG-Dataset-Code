# -*- coding: utf-8 -*-
"""
fNIRS Preprocessing Pipeline (Example Implementation)

This function provides a complete preprocessing pipeline for fNIRS raw data 
using MNE-Python, following the exact steps used in the original study/analysis.

It is provided as an **example / reproduction code** only — not as an optimized 
or recommended scientific preprocessing method. Researchers should always 
validate, adapt, and justify preprocessing choices based on their specific 
data characteristics, experimental design, and research questions.

Key steps (in order, unchanged from the provided implementation):
1. Drop bad channels
2. Convert intensity → optical density
3. Apply Beer-Lambert law → HbO/HbR concentration
4. Band-pass filtering (FIR)
5. Wavelet denoising (per channel)
6. Outlier detection & spline interpolation (optional)
7. Neighbor-based / global NaN repair for high-NaN channels
8. Detrending
9. Per-channel Z-score normalization
10. Final NaN repair pass (to ensure clean data for feature extraction)

Note: The NaN repair logic appears twice in the original code (steps 7 & 10).
This is preserved exactly as-is for faithful reproduction.

Usage:
    processed_raw = fnirs_preprocessing_by_raw_repair(raw, bad_channels=['S1_D1 HbO'], ...)

Dependencies:
    mne, numpy, scipy, pywt
"""

import mne
import numpy as np
from scipy import signal
from scipy.interpolate import UnivariateSpline
import pywt


def detect_and_interpolate_outliers(data, threshold=3.0):
    """
    Identify and correct statistical outliers in signal using spline interpolation.

    Parameters
    ----------
    data : np.ndarray
        Input signal array (1D)
    threshold : float, optional
        Standard deviation multiplier for outlier detection, by default 3.0

    Returns
    -------
    np.ndarray
        Corrected signal array
    """
    mean = np.mean(data)
    std = np.std(data)
    outliers = np.abs(data - mean) > threshold * std

    if np.any(outliers):
        valid_indices = np.where(~outliers)[0]
        valid_data = data[~outliers]
        spline = UnivariateSpline(valid_indices, valid_data, k=3, s=0)
        data[outliers] = spline(np.where(outliers)[0])

    return data


def wavelet_denoising(signal_data, wavelet='db4', level=1):
    """
    Apply wavelet-based denoising using soft thresholding.

    Parameters
    ----------
    signal_data : np.ndarray
        Input 1D signal
    wavelet : str, optional
        Wavelet family, by default 'db4'
    level : int, optional
        Decomposition level, by default 1

    Returns
    -------
    np.ndarray
        Denoised signal
    """
    coeffs = pywt.wavedec(signal_data, wavelet, level=level)
    sigma = np.median(np.abs(coeffs[-level])) / 0.6745
    threshold = sigma * np.sqrt(2 * np.log(len(signal_data)))
    new_coeffs = [pywt.threshold(c, threshold, mode='soft') for c in coeffs]
    return pywt.waverec(new_coeffs, wavelet)


def repair_high_nan_channels(raw_haemo):
    """
    Repair channels with >20% NaN values using neighboring channels (shared source/detector)
    or global mean as fallback. This logic is extracted from the original code
    and called twice (before and after detrending/Z-score) to match the exact behavior.
    """
    picks = mne.pick_types(raw_haemo.info, fnirs=True)
    for idx in picks:
        data = raw_haemo._data[idx]
        nan_ratio = np.isnan(data).sum() / len(data)

        if nan_ratio > 0.2:
            this_ch = raw_haemo.info['chs'][idx]
            this_loc = this_ch['loc'][:6]  # source & detector coordinates

            neighbors = []
            for j in picks:
                if j == idx:
                    continue
                other_ch = raw_haemo.info['chs'][j]
                other_loc = other_ch['loc'][:6]
                # Neighbor if sharing source OR detector
                if np.allclose(this_loc[:3], other_loc[:3]) or np.allclose(this_loc[3:6], other_loc[3:6]):
                    neighbors.append(j)

            if neighbors:
                neighbor_data = [raw_haemo._data[n] for n in neighbors]
                mean_neighbor = np.nanmean(neighbor_data, axis=0)
                filled_data = np.where(np.isnan(data), mean_neighbor, data)
                print(f"⚠️ Channel {raw_haemo.ch_names[idx]} >20% NaN → replaced with neighbor mean")
            else:
                global_mean = np.nanmean(raw_haemo._data, axis=0)
                filled_data = np.where(np.isnan(data), global_mean, data)
                print(f"⚠️ Channel {raw_haemo.ch_names[idx]} >20% NaN (no neighbors) → replaced with global mean")

            raw_haemo._data[idx] = filled_data

def wavelet_denoising_improved(signal, wavelet='db4', level=1):
    """
    改进的小波去噪函数，增加稳健性检查。
    """
    # 输入检查
    if np.any(np.isnan(signal)) or np.any(np.isinf(signal)):
        raise ValueError("输入信号包含 NaN 或 Inf，无法进行小波去噪。")
    
    # 计算小波系数
    coeffs = pywt.wavedec(signal, wavelet, level=level)
    
    # 更稳健的阈值计算
    # 使用最细尺度的系数，但避免使用可能为空的层
    detail_coeffs = coeffs[-level]
    if len(detail_coeffs) == 0 or np.median(np.abs(detail_coeffs)) == 0:
        # 如果高频细节系数全为零，则无需去噪，直接返回原信号的重构
        return pywt.waverec(coeffs, wavelet)
    
    threshold = np.sqrt(2 * np.log(len(signal))) * np.median(np.abs(detail_coeffs)) / 0.6745
    
    # 应用软阈值
    new_coeffs = []
    for c in coeffs:
        new_coeffs.append(pywt.threshold(c, threshold, mode='soft'))
    
    # 重构信号
    denoised = pywt.waverec(new_coeffs, wavelet)
    
    return denoised

def fnirs_preprocessing_by_raw_repair(raw, bad_channels, lowcut=0.01, highcut=0.2,
                                       wavelet='db4', level=4,
                                       enable_interpolate=False,
                                       protect_epsilon=1e-10):
    """
    Improved fNIRS preprocessing pipeline.

    Core improvements:
    1. Added data protection steps to prevent NaN generation.
    2. Strictly mark bad channels and use MNE's scientific interpolation at the end,
       instead of aggressive replacement.
    3. Optimized processing order.

    Parameters
    ----------
    raw : mne.io.Raw
        Raw fNIRS intensity data.
    bad_channels : list
        List of channel names that are known to be bad (user-provided).
    lowcut, highcut : float
        Bandpass filter frequency range (Hz).
    wavelet : str
        Wavelet type used for denoising. Set to None to skip this step.
    level : int
        Decomposition level for wavelet denoising.
    enable_interpolate : bool
        Whether to enable MNE spatial interpolation to repair marked bad channels at the end.
    protect_epsilon : float
        Tiny value used for protective replacement. Intensity values below this will be replaced.

    Returns
    -------
    raw_haemo : mne.io.Raw
        Preprocessed hemoglobin concentration data (HbO/HbR).
    """
    import numpy as np
    import mne
    import pywt
    from scipy import signal

    # ==================== 1. Initial preparation & protection ====================
    raw_intensity = raw.copy()

    # ===== b10s 变体：只保留前 10 秒（等时长窗口）=====
    CROP_SEC = 10.0
    t0 = float(raw_intensity.times[0])
    t_end = float(raw_intensity.times[-1])
    if (t_end - t0) < CROP_SEC:
        raise ValueError(f"segment too short for b10s: {t_end - t0:.1f}s")
    raw_intensity.crop(tmin=t0, tmax=t0 + CROP_SEC)
    print(f"  [b10s] cropped to first {CROP_SEC:.0f}s")
    
    # Remove user-specified bad channels
    if bad_channels:
        raw_intensity.drop_channels(bad_channels)
    
    # Protection step 1: Safeguard raw intensity to prevent NaN in log calculation
    data = raw_intensity.get_data()
    # Use dataset-adaptive threshold: 0.05% of the median (only positive values)
    intensity_median = np.median(data[data > 0])  # only consider positive values
    protection_threshold = max(intensity_median * 0.0005, protect_epsilon)
    
    # Replace values below threshold with the threshold
    data_protected = np.where(data < protection_threshold, protection_threshold, data)
    raw_intensity._data = data_protected
    print(f"Data protection: Replaced intensity values < {protection_threshold:.2e} with threshold.")
    
    # ==================== 2. Core conversion chain ====================
    # Intensity → Optical Density
    raw_od = mne.preprocessing.nirs.optical_density(raw_intensity)
    # Optical Density → Hemoglobin concentration (HbO/HbR)
    raw_haemo = mne.preprocessing.nirs.beer_lambert_law(raw_od, ppf=1.0)   # ppf=1.0（MNE 默认）：浓度单位 M，量级 1e-7~1e-6，与常规 MBLL 报告一致
    
    # ==================== 3. Band-pass filtering ====================
    filtered_data = mne.filter.filter_data(
        raw_haemo.get_data(),
        raw_haemo.info['sfreq'],
        l_freq=lowcut,
        h_freq=highcut,
        method='fir',
        verbose=False
    )
    raw_haemo._data = filtered_data
    
    # ==================== 4. Wavelet denoising (optional) ====================
    if wavelet:
        n_times = raw_haemo._data.shape[1]
        for ch in range(len(raw_haemo.info['ch_names'])):
            ch_signal = raw_haemo._data[ch]
            
            # Protection step 2: Check for NaN/Inf before wavelet denoising
            if np.any(np.isnan(ch_signal)) or np.any(np.isinf(ch_signal)):
                # If still invalid → mark channel as bad and skip denoising
                raw_haemo.info['bads'].append(raw_haemo.ch_names[ch])
                print(f"Warning: Channel {raw_haemo.ch_names[ch]} still contains invalid values after filtering. Marked as bad.")
                continue  # skip denoising for this channel
            
            # Perform wavelet denoising
            try:
                denoised = wavelet_denoising_improved(ch_signal, wavelet=wavelet, level=level)
            except Exception as e:
                print(f"Channel {raw_haemo.ch_names[ch]} wavelet denoising failed: {e}. Marked as bad channel.")
                raw_haemo.info['bads'].append(raw_haemo.ch_names[ch])
                continue
            
            # Align length
            if len(denoised) > n_times:
                denoised = denoised[:n_times]
            elif len(denoised) < n_times:
                pad_len = n_times - len(denoised)
                denoised = np.pad(denoised, (0, pad_len), mode="edge")
            
            raw_haemo._data[ch] = denoised
    
    # ==================== 5. Detrending & Standardization ====================
    # Detrend
    # 2026-返修：关闭 detrend（原流程会把每个 epoch 的常数项减掉，使 HbO_mean/HbR_mean ≈ 0）
    # raw_haemo._data = signal.detrend(raw_haemo.get_data(), axis=1)
    # Z-score standardization (per channel)
    #data_std = np.std(raw_haemo._data, axis=1, keepdims=True)
    # Prevent division by zero
    #data_std[data_std == 0] = 1.0
    #raw_haemo._data = (raw_haemo.get_data() - np.mean(raw_haemo.get_data(), axis=1, keepdims=True)) / data_std
    
    # ==================== 6. Final bad channel handling ====================
    # Last check for any NaN produced during processing
    post_data = raw_haemo.get_data()
    for ch in range(len(raw_haemo.ch_names)):
        if np.any(np.isnan(post_data[ch])):
            if raw_haemo.ch_names[ch] not in raw_haemo.info['bads']:
                raw_haemo.info['bads'].append(raw_haemo.ch_names[ch])
                print(f"Warning: Channel {raw_haemo.ch_names[ch]} contains NaN in final data. Marked as bad.")
    
    # If enabled, perform MNE spatial interpolation on all marked bad channels
    if enable_interpolate and raw_haemo.info['bads']:
        print(f"Performing spatial interpolation on bad channels: {raw_haemo.info['bads']}")
        # Only interpolate if there are still some good channels
        if len(raw_haemo.info['bads']) < len(raw_haemo.ch_names):
            raw_haemo.interpolate_bads(reset_bads=True, method='accurate')
            print("Bad channel interpolation completed.")
        else:
            print("Error: All channels are bad. Interpolation not possible.")
    
    return raw_haemo



