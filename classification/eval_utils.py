# -*- coding: utf-8 -*-
r"""
eval_utils.py — 全项目统一的评估口径

  within_3fold : 被试内、按重复序号三折（stage 1-3 = 第1首歌的3次重复）
                 rep=(stage-1)%3+1，第 j 折留出所有 rep==j；每折训练 12 / 测试 6。
                 统计量只用训练折拟合（StandardScaler）。
  group5       : 按被试分组 5 折（GroupKFold），训练/测试被试不重叠。

  两者都返回 (mean, sd, n)，n = 参与统计的被试数或折数。

    from eval_utils import within_3fold, group5, make_model
"""

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

SEED = 0


def make_model(name, **kw):
    if name == "RF":
        return RandomForestClassifier(n_estimators=kw.get("trees", 200),
                                      n_jobs=-1, random_state=SEED,
                                      max_features=kw.get("max_features", "sqrt"))
    if name == "SVM":
        return SVC(kernel="rbf", random_state=SEED, C=kw.get("C", 1.0))
    if name == "LDA":
        return LinearDiscriminantAnalysis()
    if name == "KNN":
        return __import__("sklearn.neighbors", fromlist=["KNeighborsClassifier"]) \
            .KNeighborsClassifier(n_neighbors=kw.get("k", 5))
    if name == "Ridge":
        from sklearn.linear_model import RidgeClassifier
        return RidgeClassifier(alpha=kw.get("alpha", 1.0))
    raise ValueError(name)


def rep_folds(stage):
    """stage -> 重复序号 1/2/3"""
    return ((np.asarray(stage) - 1) % 3) + 1


def within_3fold(X, y, subj, stage, model="RF", **kw):
    """被试内按重复序号三折；返回 (mean, sd, n_被试)"""
    X = np.asarray(X); y = np.asarray(y); subj = np.asarray(subj)
    per = []
    for s in np.unique(subj):
        m = subj == s
        Xs, ys = X[m], y[m]
        if len(np.unique(ys)) < 2:
            continue
        rs = rep_folds(stage)[m]
        n_cls = len(np.unique(ys))
        accs = []
        for j in (1, 2, 3):
            te, tr = rs == j, rs != j
            if te.sum() == 0 or len(np.unique(ys[tr])) < n_cls or tr.sum() <= n_cls:
                continue
            sc = StandardScaler().fit(Xs[tr])
            clf = make_model(model, **kw)
            clf.fit(sc.transform(Xs[tr]), ys[tr])
            accs.append(clf.score(sc.transform(Xs[te]), ys[te]))
        if accs:
            per.append(float(np.mean(accs)))
    return float(np.mean(per)), float(np.std(per)), len(per)


def group5(X, y, subj, model="RF", folds=5, **kw):
    """按被试分组 K 折；返回 (mean, sd, n_折)"""
    X = np.asarray(X); y = np.asarray(y); subj = np.asarray(subj)
    accs = []
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups=subj):
        if len(np.unique(y[tr])) < 2:
            continue
        sc = StandardScaler().fit(X[tr])
        clf = make_model(model, **kw)
        clf.fit(sc.transform(X[tr]), y[tr])
        accs.append(clf.score(sc.transform(X[te]), y[te]))
    return float(np.mean(accs)), float(np.std(accs)), len(accs)
