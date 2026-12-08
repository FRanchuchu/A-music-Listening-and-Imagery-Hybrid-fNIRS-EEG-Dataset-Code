# -*- coding: utf-8 -*-
r"""
fusion_decision.py — 窗口级决策融合（EEG 与 fNIRS 各自建模后概率平均）

供 pipeline_listen6 调用：
    from fusion_decision import decision_ensemble_windows
    m, s, n = decision_ensemble_windows(eeg, fni, keys)     # 被试内三折
    m, s, n = decision_ensemble_windows(eeg, fni, keys, cv="loso")
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

SEED = 0


def decision_ensemble_windows(eeg, fni, keys, cv="within", trees=200):
    """eeg/fni: dict key -> (M, song, subj, stage)，M 为 (n_win, dim) 窗口特征。
    返回 (mean, sd, n)。"""
    y = np.array([eeg[k][1] for k in keys])
    subj = np.array([eeg[k][2] for k in keys])
    stg = np.array([eeg[k][3] for k in keys])
    per = []

    groups = []
    for s in np.unique(subj):
        if cv == "within":
            idx = np.where(subj == s)[0]
            groups.append((s, idx, None))
        else:
            groups.append((s, np.where(subj != s)[0], np.where(subj == s)[0]))

    for s, tr_pool, te_pool in groups:
        if cv == "within":
            if len(tr_pool) < 6 or len(np.unique(y[tr_pool])) < 2:
                continue
            rs = ((stg[tr_pool] - 1) % 3) + 1
            folds = [(tr_pool[rs != j], tr_pool[rs == j]) for j in (1, 2, 3)]
        else:
            folds = [(tr_pool, te_pool)]
        accs = []
        for tr_i, te_i in folds:
            if len(te_i) == 0:
                continue
            if len(np.unique(y[tr_i])) < 2 or len(tr_i) <= len(np.unique(y[tr_i])):
                continue
            probs, cls = [], None
            ok = True
            for src in (eeg, fni):
                Xtr = np.vstack([src[keys[i]][0] for i in tr_i])
                ytr = np.repeat([y[i] for i in tr_i],
                                [src[keys[i]][0].shape[0] for i in tr_i])
                Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
                if len(ytr) <= len(set(ytr)):
                    ok = False
                    break
                sc = StandardScaler().fit(Xtr)
                clf = RandomForestClassifier(trees, n_jobs=-1, random_state=SEED)
                clf.fit(sc.transform(Xtr), ytr)
                P = []
                for i in te_i:
                    M = np.nan_to_num(src[keys[i]][0], nan=0.0, posinf=0.0, neginf=0.0)
                    P.append(clf.predict_proba(sc.transform(M)).mean(0))
                probs.append(np.stack(P))
                cls = clf.classes_
            if not ok:
                continue
            V = np.mean(probs, 0)
            pred = cls[np.argmax(V, axis=1)]
            accs.append(float((pred == y[te_i]).mean()))
        if accs:
            per.append(float(np.mean(accs)))
    return float(np.mean(per)), float(np.std(per)), len(per)
