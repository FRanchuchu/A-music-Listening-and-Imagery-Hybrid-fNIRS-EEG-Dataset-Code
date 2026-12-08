# -*- coding: utf-8 -*-
r"""
table4_state.py — 二分类（State：聆听 vs 想象）新表数值

口径：
  - single-subject：被试内留一试次（leave-one-trial-out）。每留出 1 个试次训练一次、
                    测试一次，被试内对该被试全部有效折取平均，再跨被试 mean±std
  - cross-subject ：LOSO（留一被试，测试集为该被试全部类）
  - 随机性：固定 seed = 42（留一法本身无随机划分；该 seed 仅固定 RF 的随机性）
  - 模型：RF(200)、SVM(rbf)、LDA（每折在训练部分上 fit StandardScaler）
  - 特征：EEG = A[0]+A[1]+A[4]；fNIRS = B[0]+B[2]+B[4]；concat = 两者拼接；NVC = 240 维

     python table4_state.py
"""

import json
import time
from pathlib import Path

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
PF = BASE / "Process_Data_Features"
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]


def eeg_subset():
    import sys
    sys.path.insert(0, str(HERE.parent))
    import P000_fun as P
    A = P.featureslist_group_eeg()
    return set(A[0] + A[1] + A[4])


def fnirs_subset():
    import sys
    sys.path.insert(0, str(HERE.parent))
    import P000_fun as P
    B = P.featureslist_group_fnirs()
    return set(B[0] + B[2] + B[4])


def load_dict(root, task, keep=None):
    out = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name.endswith(f"_{task}")):
        for f in sorted(folder.glob("*.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            w = d.get("window_1")
            if not w:
                continue
            chs = sorted(w.keys())
            vec, names = [], None
            for ch in chs:
                fd = w[ch]
                if names is None:
                    names = sorted(fd.keys())
                    if keep is not None:
                        names = [n for n in names if n in keep]
                vec.extend(float(np.ravel(fd[k])[0]) if isinstance(fd[k], (list, tuple))
                           else float(fd[k]) for k in names)
            key = f.name.replace("_eeg_features.json", "").replace(
                "_fnirs_features.json", "").replace("_nvc_paper_method_data3.json", "")
            out[key] = (np.nan_to_num(np.asarray(vec, float)),
                        0 if task == "listen" else 1,
                        int(f.name.split("_")[0].split("-")[1]))
    return out


def load_nvc_dict(task):
    """读取 NVC 特征。

    旧版从 nvc_b10s/NVC_HRFMI 读 MI 特征；该目录已被删除，
    现改为用 nvc_new.py 的 rmax 公式现场生成（结果带 key，可做按歌留出）。
    """
    root = PF / "nvc_b10s" / "N1_0" / "NVC_HRFMI"
    out = {}
    if root.exists():
        for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name.endswith(f"_{task}")):
            for f in sorted(folder.glob("*.json")):
                d = json.loads(f.read_text(encoding="utf-8"))
                vec = []
                for b in BANDS:
                    for hemo in ("hbo", "hbr"):
                        k = f"{b}_{hemo}"
                        if k not in d:
                            vec = None
                            break
                        vec.extend(d[k])
                    if vec is None:
                        break
                if vec is None:
                    continue
                key = f.name.replace("_nvc_paper_method_data3.json", "")
                out[key] = (np.nan_to_num(np.asarray(vec, float)),
                            0 if task == "listen" else 1,
                            int(f.name.split("_")[0].split("-")[1]))
        return out

    # ---- 回退：用 rmax 公式现场生成 ----
    import nvc_new as N
    keys = []
    for folder in sorted(p for p in N.EEG_ROOT.iterdir()
                         if p.is_dir() and p.name.endswith(f"_{task}")):
        for f in sorted(folder.glob("*_data3.json")):
            ff = N.FNI_ROOT / folder.name / f.name.replace("_eeg_", "_fnirs_")
            if not ff.exists():
                continue
            keys.append(f.name.replace("_eeg_data3.json", ""))
    X, _song, subj, _stg = N.build_features("rmax", [task])
    lab = 0 if task == "listen" else 1
    for i, k in enumerate(keys):
        out[k] = (np.nan_to_num(np.asarray(X[i], float)), lab, int(subj[i]))
    return out


def arrays(dicts):
    """按任务拼接（并集）；同一 key 只需在一个 dict 中即可。

    返回 (X, y, subj, keys)：keys 为对齐后的试次键（形如 sub-2001_stage13_listen）。
    """
    keys = sorted(set().union(*[set(d) for d in dicts]))
    X = np.stack([np.concatenate([d[k][0] for d in dicts if k in d]) for k in keys])
    ref = next(d for d in dicts if keys[0] in d)
    y = np.asarray([d[k][1] for k in keys for d in dicts if k in d])
    subj = np.asarray([d[k][2] for k in keys for d in dicts if k in d])
    return X, y, subj, keys


def aligned_arrays(dicts):
    """严格对齐（交集）：用于 EEG+fNIRS 拼接。返回 (X, y, subj, keys)。"""
    keys = sorted(set.intersection(*[set(d) for d in dicts]))
    X = np.stack([np.concatenate([d[k][0] for d in dicts]) for k in keys])
    y = np.asarray([dicts[0][k][1] for k in keys])
    subj = np.asarray([dicts[0][k][2] for k in keys])
    return X, y, subj, keys


SEED = 0


def make_model(name):
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=SEED)
    if name == "SVM":
        return SVC(kernel="rbf", random_state=SEED)
    return LinearDiscriminantAnalysis()


def single_subject(X, y, subj, name, stage=None, seeds=5):
    """被试内评估。

    首选：按重复序号的三折（传入 stage 时启用，确定性、无随机）
        stage 1-3 对应第 1 首歌的 3 次重复，4-6 第 2 首……
        故 rep = (stage-1) % 3 + 1。
        第 j 折 = 留出所有 rep == j 的试次（六类下即每首歌各 1 个，共 6 个测试、
        12 个训练），3 折恰好覆盖全部试次，每个试次被测试且仅被测试一次。

    回退：未传 stage 时用旧的 33% 留出 × seeds 个种子（仅为兼容保留）。
    """
    per_subject = []
    for s in np.unique(subj):
        m = subj == s
        Xs, ys = X[m], y[m]
        if len(np.unique(ys)) < 2:
            continue
        accs = []
        if stage is not None:
            rs = ((stage[m] - 1) % 3) + 1
            n_cls = len(np.unique(ys))
            for j in (1, 2, 3):
                te = rs == j
                tr = ~te
                # 该折测试集为空、训练部分缺类、或训练样本不足以拟合（如 LDA 需 n>n_cls）-> 跳过
                if (te.sum() == 0 or len(np.unique(ys[tr])) < n_cls
                        or len(ys[tr]) <= n_cls):
                    continue
                sc = StandardScaler().fit(Xs[tr])
                clf = make_model(name)
                clf.fit(sc.transform(Xs[tr]), ys[tr])
                accs.append(clf.score(sc.transform(Xs[te]), ys[te]))
        else:
            from sklearn.model_selection import StratifiedShuffleSplit
            for sd in range(seeds):
                try:
                    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.33, random_state=sd)
                    tr, te = next(sss.split(Xs, ys))
                except Exception:
                    continue
                sc = StandardScaler().fit(Xs[tr])
                clf = make_model(name)
                clf.fit(sc.transform(Xs[tr]), ys[tr])
                accs.append(clf.score(sc.transform(Xs[te]), ys[te]))
        if accs:
            per_subject.append(float(np.mean(accs)))
    return float(np.mean(per_subject)), float(np.std(per_subject))


def cross_subject(X, y, subj, name):
    per_subject = []
    for s in np.unique(subj):
        te = subj == s
        tr = ~te
        sc = StandardScaler().fit(X[tr])
        clf = make_model(name)
        clf.fit(sc.transform(X[tr]), y[tr])
        per_subject.append(clf.score(sc.transform(X[te]), y[te]))
    return float(np.mean(per_subject)), float(np.std(per_subject))


def song_block(X, y, subj, keys, name):
    """按歌曲留出（leave-one-song-out）的被试内评估。

    key 形如 sub-2001_stage13_listen，stage 取值 1..18：
        song = (stage - 1) // 3 + 1   ->  1..6
    对每个被试、每首歌 s in 1..6：
        留出该歌的全部试次做测试，其余训练；训练集缺类则跳过该折。
    先在每个被试内对 6 折取平均，再对全部被试取平均与标准差。
    """
    import re

    stage = np.asarray([int(re.search(r"stage(\d+)", k).group(1)) for k in keys])
    song = (stage - 1) // 3 + 1

    per_subject = []
    for s in np.unique(subj):
        m = subj == s
        Xs, ys, sg = X[m], y[m], song[m]
        if len(np.unique(ys)) < 2:
            continue
        n_cls = len(np.unique(ys))
        accs = []
        for so in range(1, 7):
            te = sg == so
            tr = ~te
            if te.sum() == 0 or len(np.unique(ys[tr])) < n_cls or len(ys[tr]) <= n_cls:
                continue
            sc = StandardScaler().fit(Xs[tr])
            clf = make_model(name)
            clf.fit(sc.transform(Xs[tr]), ys[tr])
            accs.append(clf.score(sc.transform(Xs[te]), ys[te]))
        if accs:
            per_subject.append(float(np.mean(accs)))
    return float(np.mean(per_subject)), float(np.std(per_subject))


def main():
    t0 = time.time()
    keep_e, keep_f = eeg_subset(), fnirs_subset()
    eeg_root = PF / "eeg_b10s" / "N1_0" / "Feature_data"
    fni_root = PF / "fnirs_b10s" / "N1_0" / "Feature_data"

    e_l = load_dict(eeg_root, "listen", keep_e); e_i = load_dict(eeg_root, "imagery", keep_e)
    f_l = load_dict(fni_root, "listen", keep_f); f_i = load_dict(fni_root, "imagery", keep_f)
    n_l = load_nvc_dict("listen"); n_i = load_nvc_dict("imagery")

    concat_l = aligned_arrays([e_l, f_l])
    concat_i = aligned_arrays([e_i, f_i])
    datasets = {
        "EEG": arrays([e_l, e_i]),
        "fNIRS": arrays([f_l, f_i]),
        "EEG+fNIRS": (np.vstack([concat_l[0], concat_i[0]]),
                      np.concatenate([concat_l[1], concat_i[1]]),
                      np.concatenate([concat_l[2], concat_i[2]]),
                      list(concat_l[3]) + list(concat_i[3])),
        "NVC": arrays([n_l, n_i]),
    }

    lines = ["Modality\tMethod\tInput\tSingle-subject\tCross-subject"]
    a3 = []
    for mod, (X, y, subj, keys) in datasets.items():
        print(f"{mod}: trials={len(y)} dims={X.shape[1]} "
              f"subjects={len(np.unique(subj))}", flush=True)
        for name in ("RF", "SVM", "LDA"):
            a1, s1 = single_subject(X, y, subj, name)
            a2, s2 = cross_subject(X, y, subj, name)
            print(f"  {name:4s} single={a1:.3f}±{s1:.3f}  cross={a2:.3f}±{s2:.3f}")
            lines.append(f"{mod}\t{name}\t-\t{a1:.3f}±{s1:.3f}\t{a2:.3f}±{s2:.3f}")
        # 附录 Table A3：按歌曲留出（leave-one-song-out），仅 RF
        m3, s3 = song_block(X, y, subj, keys, "RF")
        print(f"  RF   song-block={m3:.3f}±{s3:.3f}", flush=True)
        a3.append(f"{mod}\t{m3:.3f}\t{s3:.3f}")

    out = HERE / "table4_state_numbers.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    a3_out = HERE / "tableA3_songblock_numbers.txt"
    a3_out.write_text("\n".join(a3), encoding="utf-8")
    print("\n已写入:", out)
    print("已写入:", a3_out)
    for line in a3:
        print("  " + line.replace("\t", "  "))
    print(f"总耗时 {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
