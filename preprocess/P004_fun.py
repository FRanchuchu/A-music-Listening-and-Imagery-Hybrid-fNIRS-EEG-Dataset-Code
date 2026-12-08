# This is P004 — the feature extraction dependency script for advanced EEG/fNIRS analysis.
# Please run P004 first to use these functions in your main pipeline.
# 这是 P004 的函数依赖，请先运行 P004

import numpy as np
import antropy as ant
import matplotlib.pyplot as plt
import mne
import networkx as nx
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from sklearn.decomposition import PCA
from scipy.signal import butter, filtfilt, hilbert
from scipy.stats import skew, kurtosis
import numpy as np
import networkx as nx
from networkx.algorithms.community import louvain_communities
from networkx.algorithms import rich_club_coefficient
import antropy as ant
from typing import Union
from mne import BaseEpochs
from mne.io import BaseRaw
from mne.preprocessing import ICA
import numpy as np
from scipy.io import loadmat
from mne_icalabel import label_components

# ==================== Frequency band definitions ====================
BANDS = {
    'delta': (1.5, 4), 'theta': (4, 8), 'alpha': (8, 13),
    'beta': (13, 30), 'gamma': (30, 44)
}

def compute_local_maxcorr(raw_data):
    """
    Input:
        raw_data: np.ndarray, shape = (n_channels, n_times)
    Returns:
        max_corrs: np.ndarray, shape = (n_channels,)
        Maximum correlation coefficient of each channel with any other channel (excluding self)
    """
    n_channels = raw_data.shape[0]
    corr_matrix = np.corrcoef(raw_data)  # n_channels x n_channels correlation matrix
    # Diagonal is 1, exclude self by setting to -inf
    np.fill_diagonal(corr_matrix, -np.inf)  # make self-correlation minimal so it won't affect max
    max_corrs = np.max(corr_matrix, axis=1)  # max correlation per row
    return max_corrs

def extract_riemann_features(json_data, n_components=10):
    # Only keep trial data (np.array)
    trials = np.array(json_data)
    
    if trials.ndim != 3:
        raise ValueError("❌ trials must be a 3D array of shape (n_trials, n_channels, n_times)")

    if trials.shape[0] < 2:
        raise ValueError("❌ At least two trials are required for Tangent Space mapping + PCA")

    # Estimate covariance matrices
    cov_estimator = Covariances(estimator='oas')
    covmats = cov_estimator.fit_transform(trials)

    # Map to Riemannian tangent space
    ts = TangentSpace(metric='riemann')
    riemann_feats = ts.fit_transform(covmats)

    # PCA dimensionality reduction (optional)
    if n_components is not None and n_components < riemann_feats.shape[1]:
        pca = PCA(n_components=n_components)
        riemann_feats = pca.fit_transform(riemann_feats)

    return riemann_feats

def compute_csp_features(data, m=2, num_classes=6, filters_path="csp_filters.npy"):
    """
    Extract features for a single sample using pre-trained CSP filters
    data: {"data": ndarray(C, T), ...}
    """
    raw_data = np.array(data["data"], dtype=np.float32)
    filters_array = np.load(filters_path)  # (num_classes, 2m, n_channels)

    features = []
    for c in range(num_classes):
        W_c = filters_array[c]  # (2m, n_channels)
        projected = np.dot(W_c, raw_data)  # (2m, T)
        var = np.var(projected, axis=1)
        logvar = np.log(var)
        features.extend(logvar)

    return np.array(features).reshape(1, -1)  # (1, num_classes*2m)

def network_adjacency_matrix(data, edge_retention_rate=1, is_relative_thresholds=True, threshold=0.5, method='cov'):
    """
    Compute network adjacency matrix

    :param data: Signal data dictionary with key 'data'
    :type data: dict
    :param edge_retention_rate: Proportion of edges to retain
    :type edge_retention_rate: float
    :param is_relative_thresholds: Use relative thresholding
    :type is_relative_thresholds: bool
    :param threshold: Connection threshold
    :type threshold: float
    :param method: Connectivity method ('cov' for covariance)
    :type method: str
    :return: Adjacency matrix
    :rtype: np.ndarray
    """
    adjacency_matrix = None
    signal_data = np.array(data['data'])

    # Compute adjacency matrix using covariance
    if method == 'cov':
        adjacency_matrix = np.corrcoef(signal_data)

    # Binarize adjacency matrix
    if adjacency_matrix is not None:
        if not is_relative_thresholds:
            flattened_adjacency = np.abs(adjacency_matrix.flatten())
            num_edges = len(flattened_adjacency)
            num_edges_to_keep = int(edge_retention_rate * num_edges)
            # Determine threshold for edge retention
            threshold_value = np.sort(flattened_adjacency)[-num_edges_to_keep]
            # Binarize based on threshold
            adjacency_matrix = np.where(np.abs(adjacency_matrix) >= threshold_value, 1, 0.01)
        else:
            adjacency_matrix = np.where(np.abs(adjacency_matrix) > threshold, 1, 0.01)

    return adjacency_matrix

def global_network_features(data, edge_retention_rate=1.0, is_relative_thresholds=True, threshold=0.5, method='cov',
                            is_save=False, save_path=None, save_filestyle='mat'):
    """
    Calculate global network properties

    :param data: Signal data dictionary with keys
    :type data: dict
    :param edge_retention_rate: Proportion of edges to retain
    :type edge_retention_rate: float
    :param is_relative_thresholds: Use relative thresholding
    :type is_relative_thresholds: bool
    :param threshold: Connection threshold
    :type threshold: float
    :param method: Connectivity method ('cov' for covariance)
    :type method: str
    :param is_save: Save results flag
    :type is_save: bool
    :param save_path: Output file path
    :type save_path: str, optional
    :param save_filestyle: Output file format
    :type save_filestyle: str
    :return: Global network properties
    :rtype: pd.DataFrame
    """
    # Compute adjacency matrix
    adjacency_matrix = network_adjacency_matrix(data, edge_retention_rate, is_relative_thresholds, threshold, method)
    # Create graph from adjacency matrix
    G = nx.from_numpy_array(adjacency_matrix)

    # Calculate global graph properties
    average_shortest_path_length = nx.average_shortest_path_length(G)
    network_diameter = nx.diameter(G)
    average_clustering_coefficient = nx.average_clustering(G)
    network_density = nx.density(G)
    assortativity = nx.degree_assortativity_coefficient(G)
    connected_components = nx.number_connected_components(G)

    # Format results as DataFrame
    df = pd.DataFrame({
        'Average Shortest Path Length': [average_shortest_path_length],
        'Diameter': [network_diameter],
        'Average Clustering Coefficient': [average_clustering_coefficient],
        'Density': [network_density],
        'Assortativity': [assortativity],
        'Connected Components': [connected_components]
    })
    return df

def local_network_features(data, edge_retention_rate=1.0, is_relative_thresholds=True, threshold=0.5, method='cov'):
    """
    Compute brain network features for each channel (node): degree, clustering, betweenness, eigenvector

    Parameters:
    - data: dict, containing 'data': np.ndarray, shape=(n_channels, n_times)
    - edge_retention_rate: float, proportion of edges to retain
    - is_relative_thresholds: bool, whether to use relative threshold
    - threshold: float, threshold value
    - method: str, 'cov' or other connectivity method

    Returns:
    - np.ndarray, shape=(n_channels, n_features_per_node)
    """

    # 1. Build adjacency matrix
    if method == 'cov':
        adjacency_matrix = network_adjacency_matrix(data, edge_retention_rate, is_relative_thresholds, threshold, method)
    else:
        raise ValueError(f"Unsupported connectivity method: {method}")

    # 2. Threshold processing: retain stronger connections
    if not is_relative_thresholds:
        flattened = np.abs(adjacency_matrix.flatten())
        n_edges = len(flattened)
        k = int(edge_retention_rate * n_edges)
        threshold_value = np.sort(flattened)[-k]
        adjacency_matrix = np.where(np.abs(adjacency_matrix) >= threshold_value, 1, 0)
    else:
        adjacency_matrix = np.where(np.abs(adjacency_matrix) > threshold, 1, 0)

    # 3. Build undirected graph
    G = nx.from_numpy_array(adjacency_matrix)
    nodes = list(G.nodes)

    # 4. Compute graph properties for each node/channel
    degree_dict = nx.degree(G)
    clustering_dict = nx.clustering(G)
    betweenness_dict = nx.betweenness_centrality(G, normalized=True)
    #eigenvector_dict = nx.eigenvector_centrality_numpy(G)

    # 5. Organize into matrix (sorted by node index)
    n_nodes = len(nodes)
    features = np.zeros((n_nodes, 3))  # 3 features

    for i in nodes:
        features[i, 0] = degree_dict[i]
        features[i, 1] = clustering_dict[i]
        features[i, 2] = betweenness_dict[i]
        #features[i, 3] = eigenvector_dict[i]

    return features

def bandpass_filter(data, low, high, fs):
    nyq = fs / 2
    low_n = max(low / nyq, 1e-6)
    high_n = min(high / nyq, 0.99)
    b, a = butter(4, [low_n, high_n], btype='band')
    return filtfilt(b, a, data, axis=1)

def compute_plv_matrix(signals):
    n = signals.shape[0]
    plv = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            s1, s2 = signals[i], signals[j]
            if np.std(s1) < 1e-10 or np.std(s2) < 1e-10:
                val = 0.0
            else:
                h1, h2 = hilbert(s1), hilbert(s2)
                phase_diff = np.angle(h1) - np.angle(h2)
                val = np.abs(np.mean(np.exp(1j * phase_diff)))
            plv[i, j] = plv[j, i] = val
    np.fill_diagonal(plv, 1.0)
    return plv

def compute_bandpower(signal, sfreq, bands=None):
    import numpy as np
    from scipy.signal import welch  # recommended import

    signal = np.asarray(signal, dtype=np.float64)
    
    if bands is None:
        bands = {
            'delta': (1.5, 4),
            'theta': (4, 8),
            'alpha': (8, 13),
            'beta':  (13, 30),
            'gamma': (30, 45)
        }

    # Ensure nperseg is reasonable to avoid errors on short signals
    nperseg = min(2048, len(signal))
    if nperseg < 128:  # lower requirement for very short signals
        nperseg = len(signal)

    freqs, psd = welch(signal, fs=sfreq, nperseg=nperseg)

    # Compute absolute power for each band
    absolute_powers = []
    for low, high in bands.values():
        idx = np.logical_and(freqs >= low, freqs <= high)
        if np.any(idx):
            power = np.trapz(psd[idx], freqs[idx])
        else:
            power = 0.0
        absolute_powers.append(power)

    absolute_powers = np.array(absolute_powers)
    
    # Compute total power (only within defined bands)
    total_power = np.sum(absolute_powers)
    
    # Compute relative power
    if total_power > 0:
        relative_powers = absolute_powers / total_power
    else:
        relative_powers = np.zeros_like(absolute_powers)

    # Combine: first 5 absolute, next 5 relative (fractions, not percentages)
    result = np.concatenate([absolute_powers, relative_powers])

    return result

def compute_hjorth(signal):
    first_deriv = np.diff(signal)
    second_deriv = np.diff(first_deriv)
    var_zero = np.var(signal)
    var_d1 = np.var(first_deriv)
    var_d2 = np.var(second_deriv)

    activity = var_zero
    mobility = np.sqrt(var_d1 / var_zero)
    complexity = np.sqrt(var_d2 / var_d1) / mobility
    return np.array([activity, mobility, complexity])

# ==================== Core function: PLV + 11 graph-theoretic metrics (NetworkX 3.x compatible) ====================
def compute_plv_network_features(raw_data, sfreq, ch_names):
    """
    Input: raw_data (n_channels, n_times), sfreq
    Output: {band: {metric: [list of n_channels]}}
    """
    n = raw_data.shape[0]
    results = {}
    METRICS = [
        'node_eff', 'local_eff', 'strength', 'clustering', 'degree',
        'betweenness', 'eigenvector', 'closeness', 'participation',
        'rich_club', 'assortativity'
    ]

    for band_name, (low, high) in BANDS.items():
        try:
            filtered = bandpass_filter(raw_data, low, high, sfreq)
            plv_mat = compute_plv_matrix(filtered)
            G = nx.from_numpy_array(plv_mat)

            # 1. Node Efficiency
            node_eff = []
            for node in range(n):
                try:
                    sp = nx.shortest_path_length(G, source=node, weight='weight')
                    eff = sum(1/d for d in sp.values() if d > 0) / (n - 1)
                    node_eff.append(eff)
                except:
                    node_eff.append(0.0)

            # 2. Local Efficiency (per node) —— fixed point
            local_eff = []
            for node in range(n):
                try:
                    # Correct usage: nodes=[node]
                    eff = nx.local_efficiency(G, nodes=[node], weight='weight')
                    local_eff.append(eff)
                except:
                    local_eff.append(0.0)

            # 3. Strength
            strength = [d for _, d in G.degree(weight='weight')]

            # 4. Clustering
            clustering = list(nx.clustering(G, weight='weight').values())

            # 5. Degree
            degree = [d for _, d in G.degree()]

            # 6. Betweenness
            betweenness = list(nx.betweenness_centrality(G, weight='weight', normalized=True).values())

            # 7. Eigenvector
            try:
                eigenvector = list(nx.eigenvector_centrality(G, max_iter=1000, weight='weight').values())
            except:
                eigenvector = [0.0] * n

            # 8. Closeness
            closeness = list(nx.closeness_centrality(G, distance='weight').values())

            # 9. Participation Coefficient
            try:
                communities = louvain_communities(G, weight='weight', resolution=1.0)
                participation_dict = nx.community.participation_coefficient(G, communities)
                participation = [participation_dict.get(node, 0.0) for node in range(n)]
            except:
                participation = [0.0] * n

            # 10. Rich-club (broadcast)
            try:
                rc_dict = rich_club_coefficient(G, normalized=False)
                rich_club = [rc_dict.get(k, 0.0) for k in sorted(rc_dict.keys())]
                if len(rich_club) < n:
                    rich_club += [rich_club[-1]] * (n - len(rich_club))
                rich_club = rich_club[:n]
            except:
                rich_club = [0.0] * n

            # 11. Assortativity (broadcast)
            try:
                assort = nx.degree_assortativity_coefficient(G, weight='weight')
                assortativity = [assort] * n
            except:
                assortativity = [0.0] * n

            # Package results
            results[band_name] = {
                'node_eff': [float(x) if np.isfinite(x) else 0.0 for x in node_eff],
                'local_eff': [float(x) if np.isfinite(x) else 0.0 for x in local_eff],
                'strength': [float(x) for x in strength],
                'clustering': [float(x) if np.isfinite(x) else 0.0 for x in clustering],
                'degree': [float(x) for x in degree],
                'betweenness': [float(x) if np.isfinite(x) else 0.0 for x in betweenness],
                'eigenvector': [float(x) if np.isfinite(x) else 0.0 for x in eigenvector],
                'closeness': [float(x) if np.isfinite(x) else 0.0 for x in closeness],
                'participation': [float(x) if np.isfinite(x) else 0.0 for x in participation],
                'rich_club': [float(x) if np.isfinite(x) else 0.0 for x in rich_club],
                'assortativity': [float(x) if np.isfinite(x) else 0.0 for x in assortativity]
            }

        except Exception as e:
            print(f"[WARN] PLV {band_name} failed: {e}")
            empty = [0.0] * n
            results[band_name] = {k: empty for k in METRICS}

    return results

def eeg_extract_features_5(data, method, **kwargs):
    raw_data = np.array(data['data'])
    sfreq = data.get("srate", 1000)
    n_channels = raw_data.shape[0]
    ch_names = data.get("ch_names", [f"ch{i+1}" for i in range(n_channels)])

    m = kwargs.get("csp_m", 2)
    num_classes = kwargs.get("num_classes", 6)

    METRICS = [
        'node_eff', 'local_eff', 'strength', 'clustering', 'degree',
        'betweenness', 'eigenvector', 'closeness', 'participation',
        'rich_club', 'assortativity'
    ]
    feature_name_map = {
        'hjorth': ['local_hjorth_activity', 'local_hjorth_mobility', 'local_hjorth_complexity'],
        'bandpower': ['local_bandpower_delta', 'local_bandpower_theta', 'local_bandpower_alpha', 'local_bandpower_beta', 'local_bandpower_gamma','local_rel_delta', 'local_rel_theta', 'local_rel_alpha', 'local_rel_beta', 'local_rel_gamma'],
        'time_domain': ['local_time_mean', 'local_time_var', 'local_time_skew', 'local_time_kurt', 'local_time_rms', 'local_time_ptp'],
        'sampen': ['local_sample_entropy'],
        'local_network': ['local_network_degree', 'local_network_clustering', 'local_network_betweenness'],
        'brain_network': ['global_network_efficiency', 'global_network_clustering', 'global_network_path_length'],
        'csp': [f'global_csp_class{cls+1}_f{comp+1}' for cls in range(num_classes) for comp in range(2*m)],
        'plv_network': [f"{band}_plv_{metric}" for band in BANDS.keys() for metric in METRICS]
    }

    def compute_time_domain_features(channel_data):
        return np.array([
            np.mean(channel_data), np.var(channel_data),
            skew(channel_data), kurtosis(channel_data),
            np.sqrt(np.mean(channel_data**2)), np.ptp(channel_data)
        ])

    def compute_single_method(mtd):
        if mtd == 'hjorth':
            return np.array([compute_hjorth(raw_data[i]) for i in range(n_channels)])
        elif mtd == 'bandpower':
            return np.array([compute_bandpower(raw_data[i], sfreq) for i in range(n_channels)])
        elif mtd == 'time_domain':
            return np.array([compute_time_domain_features(raw_data[i]) for i in range(n_channels)])
        elif mtd == 'sampen':
            return np.array([[ant.sample_entropy(raw_data[i])] for i in range(n_channels)])
        elif mtd == 'local_network':
            return local_network_features(data=data, **kwargs)
        elif mtd == 'brain_network':
            df = global_network_features(data=data, is_save=False, **kwargs)
            return df.values
        elif mtd == 'csp':
            return compute_csp_features(data, m=m, num_classes=num_classes)
        elif mtd == 'plv_network':
            return compute_plv_network_features(raw_data, sfreq, ch_names)
        else:
            raise ValueError(f"Unsupported method: {mtd}")

    result_dict = {}
    methods_list = ['hjorth', 'bandpower', 'time_domain',
                    'local_network', 'brain_network', 'plv_network']

    if method == 'all':
        for mtd in methods_list:
            feat_values = compute_single_method(mtd)
            print(f"[COMPLETED] {mtd} feature extraction")

            if mtd in ['brain_network', 'csp']:
                feat_names = feature_name_map[mtd]
                flat = np.array(feat_values).flatten()
                for idx, name in enumerate(feat_names):
                    result_dict[name] = [float(flat[idx])]
            elif mtd == 'plv_network':
                idx = 0
                for band in BANDS.keys():
                    band_data = feat_values[band]
                    for metric in METRICS:
                        name = feature_name_map[mtd][idx]
                        result_dict[name] = band_data[metric]
                        idx += 1
            else:
                feat_names = feature_name_map[mtd]
                for idx, name in enumerate(feat_names):
                    col = feat_values[:, idx] if feat_values.ndim > 1 else feat_values
                    result_dict[name] = col.tolist()
        return result_dict

    else:
        feat_values = compute_single_method(method)
        if method == 'plv_network':
            idx = 0
            for band in BANDS.keys():
                for metric in METRICS:
                    name = feature_name_map[method][idx]
                    result_dict[name] = feat_values[band][metric]
                    idx += 1
        return result_dict
    
def eeg_preprocessing_by_dict(data_dict, lowcut, highcut, bad_channels, montage='standard_1020', notch_f=50,
                              is_ICA=False, ICA_component=0, ICA_method='infomax',
                              is_ref=True, ref_chan=None, is_save=False, save_path=None,
                              save_filestyle='mat'):

    # Extract parameters from input dictionary
    data = data_dict['data']
    fs = data_dict['srate']
    chan_list = list(data_dict['ch_names'])

    # Create MNE Raw object
    info = mne.create_info(ch_names=chan_list, sfreq=fs, ch_types='eeg')
    raw = mne.io.RawArray(data=data, info=info)

    # Set electrode positions
    try:
        raw.set_montage(montage)
    except Exception:
        print("Non-standard or missing montage")

    # Apply bandpass filtering
    raw.filter(
        l_freq=lowcut,
        h_freq=highcut,
        fir_design='firwin',
        phase='zero',
        verbose=True
    )

    # Apply harmonic notch filtering
    notch_freqs = np.arange(notch_f, fs / 2, notch_f)
    raw.notch_filter(freqs=notch_freqs, notch_widths=2, verbose=True)

    # Remove bad channels
    if bad_channels:
        raw.drop_channels(bad_channels)

    # Apply rereferencing
    if is_ref:
        if ref_chan:
            raw.set_eeg_reference(ref_chan, projection=False)
        else:
            raw.set_eeg_reference('average', projection=False)

    # Apply ICA artifact removal
    if is_ICA:
        ica = mne.preprocessing.ICA(
            n_components=ICA_component,
            method=ICA_method
        )
        ica.fit(raw)
        ic_labels = label_components(raw, ica, method='iclabel')

        # Determine components to exclude
        exclude_idx = [idx for idx, label in enumerate(ic_labels['labels'])
                       if label not in ['brain', 'other']]
        print(f"Excluded ICA components: {exclude_idx}")
        ica.apply(raw, exclude=exclude_idx)

    # Prepare output structure
    result = data_dict.copy()
    result.update({
        'data': raw.get_data(),
        'nchan': len(raw.ch_names),
        'ch_names': raw.ch_names,
        'type': 'eeg_preprocess',
        'montage': montage
    })

    return result

def read_mat(path):
    def remove_keys(d, char):
        return {k: v for k, v in d.items() if char not in k}

    def reduce_dimensions(arr):
        num_dims = arr.ndim
        num_elements = np.prod(arr.shape)
        if num_elements <= num_dims:
            arr = np.squeeze(arr)
        if arr.ndim == 0:
            arr = arr.item()
        return arr

    def convert_to_list(data):
        if isinstance(data, list) or isinstance(data, np.ndarray):
            if isinstance(data, np.ndarray):
                data = data.tolist()
            return [convert_to_list(item) for item in data]
        else:
            return data

    data = None
    if path is not None:
        data = loadmat(path)
        data = remove_keys(data, '__')
        for key in data.keys():
            data[key] = reduce_dimensions(data[key])
            data[key] = convert_to_list(data[key])
            if data[key] == '' or data[key] == []:
                data[key] = None
            if key == 'ch_names':
                data[key] = [name.replace(' ', '') for name in data[key]]
            try:
                if key == 'events' and data[key] is not None:
                    for i, event, duration, label in enumerate(data[key]):
                        if isinstance(event, str):
                            event = float(event.replace(' ', ''))
                        if isinstance(duration, str):
                            duration = float(duration.replace(' ', ''))
                        if isinstance(label, str):
                            label = label.replace(' ', '')
                        data[key][i] = [event, duration, label]
            except:
                pass
    return data

def minilab_music_imagery_segment_data(dir_path): 
    data = read_mat(dir_path)
    #还需要在data字典里加一个情绪标签,键为
    return data
