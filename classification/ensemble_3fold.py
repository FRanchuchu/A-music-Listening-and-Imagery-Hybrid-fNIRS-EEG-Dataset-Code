# -*- coding: utf-8 -*-
r"""
ensemble_3fold.py — 逐窗集成，统一成"按重复序号三折 + 跨被试 SD"

与 eeg_w10_ensemble.py 的区别（统一协议）：
  - 折的构造：按重复序号（rep = (stage-1)%3+1），第 j 折留出每首歌的第 j 次重复，
              测试 6 个试次（每歌 1 个）、训练 12 个，确定性、无随机、无种子重复。
  - SD 口径  ：先按被试对被试内 3 折取平均，再跨被试求 mean±SD（n=30 被试），
              与整段特征表口径一致。
  - 模型     ：RF(n_estimators=200, random_state=0)，与论文表一致。
  - 防泄漏   ：同一试次的全部窗口整体留出；测试试次的窗口不进训练；
              准确率在试次粒度上计算（窗口概率平均后 argmax）。

支持三个配置：
  --eeg-dir   dir    只用 EEG 逐窗特征            -> 集成-EEG
  --fnirs-dir dir    只用 fNIRS 逐窗特征          -> 集成-fNIRS
  两个都给           按 (被试,stage,歌) 对齐后逐窗拼接 -> 集成-EEG-fNIRS

    python ensemble_3fold.py --task listen --eeg-dir   ../.../eeg_b10s_w10/N1_0/Feature_data
    python ensemble_3fold.py --task listen --fnirs-dir ../.../fnirs_b10s_w10/N1_0/Feature_data
    python ensemble_3fold.py --task listen --eeg-dir A --fnirs-dir B
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

HERE = Path(__file__).resolve().parent
PF = HERE.parents[2] / "Process_Data_Features"
DEFAULT_EEG = PF / "eeg_b10s_w10" / "N1_0" / "Feature_data"
DEFAULT_FNIRS = PF / "fnirs_b10s_w10" / "N1_0" / "Feature_data"

SEED = 0
TREES = 200

# 置换检验结果表（每完成一个组合追加一行）
PERM_CSV = HERE / "ensemble_perm_results.csv"
PERM_FIELDS = ["ensemble", "task", "obs", "p", "null_mean", "null_p95", "n_perm"]
# 内部标签 -> 论文/CSV 用的名字
NAME_MAP = {
    "集成-EEG": "Ensemble-EEG",
    "集成-fNIRS": "Ensemble-fNIRS",
    "集成-EEG-fNIRS": "Ensemble-Concat",
}


def load_dir(root, task, suffix):
    """返回 {key: (W×D 矩阵, song, subject, stage)}"""
    root = Path(root)
    out = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name.endswith(f"_{task}")):
        song = int(folder.name.split("_")[0].replace("song", ""))
        for f in sorted(folder.glob("*_features.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            wins = sorted([k for k in d if k.startswith("window_")],
                          key=lambda x: int(x.split("_")[1]))
            if not wins:
                continue
            chs = sorted(d[wins[0]].keys())
            names = sorted(d[wins[0]][chs[0]].keys())
            rows = []
            for w in wins:
                vec = []
                for ch in chs:
                    fd = d[w][ch]
                    vec.extend(float(np.ravel(fd[k])[0]) if isinstance(fd[k], (list, tuple))
                               else float(fd[k]) for k in names)
                rows.append(vec)
            M = np.nan_to_num(np.asarray(rows, dtype=np.float64), nan=0.0,
                              posinf=0.0, neginf=0.0)
            key = f.name.replace(suffix, "")
            sub = int(key.split("_")[0].split("-")[1])
            stage = int(re.search(r"stage(\d+)", key).group(1))
            out[key] = (M, song, sub, stage)
    return out


def fuse(a, b):
    """按 key 交集对齐，逐窗拼接特征"""
    keys = sorted(set(a) & set(b))
    merged = {}
    for k in keys:
        Ma, sa, ua, ta = a[k]
        Mb, sb, ub, tb = b[k]
        if Ma.shape[0] != Mb.shape[0]:
            continue
        merged[k] = (np.hstack([Ma, Mb]), sa, ua, ta)
    return merged, keys


def eval_ensemble(trials, n_trees=TREES):
    """trials: [(W×D, song, subject, stage)] -> 跨被试 mean±SD（被试内 3 折平均）"""
    per_subject = []
    for s in sorted({t[2] for t in trials}):
        sub = [t for t in trials if t[2] == s]
        if len(sub) < 6 or len({t[1] for t in sub}) < 2:
            continue
        npairs = len(sub)
        folds = []
        for j in (1, 2, 3):
            tr = [t for t in sub if ((t[3] - 1) % 3) + 1 != j]
            te = [t for t in sub if ((t[3] - 1) % 3) + 1 == j]
            if not te or len({t[1] for t in tr}) < len({t[1] for t in sub}):
                continue
            Xtr = np.vstack([t[0] for t in tr])
            ytr = np.repeat([t[1] for t in tr], [t[0].shape[0] for t in tr])
            if len(ytr) <= len(set(ytr)):
                continue
            clf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1,
                                         random_state=SEED, )
            clf.fit(Xtr, ytr)
            correct = 0
            for t in te:
                proba = clf.predict_proba(t[0])
                pred = clf.classes_[int(np.argmax(proba.mean(axis=0)))]
                correct += int(pred == t[1])
            folds.append(correct / len(te))
        if folds:
            per_subject.append(float(np.mean(folds)))
    return (float(np.mean(per_subject)), float(np.std(per_subject)), len(per_subject))


def eval_loso(trials, n_trees=TREES):
    """LOSO：留一被试做测试，其余被试全部试次（含全部窗口）训练。
    预测时对窗口概率平均后 argmax；被试内准确率 = 正确试次 / 测试试次数。"""
    per_subject = []
    for s in sorted({t[2] for t in trials}):
        tr = [t for t in trials if t[2] != s]
        te = [t for t in trials if t[2] == s]
        if not te or not tr:
            continue
        Xtr = np.vstack([t[0] for t in tr])
        ytr = np.repeat([t[1] for t in tr], [t[0].shape[0] for t in tr])
        clf = RandomForestClassifier(n_estimators=n_trees, n_jobs=-1, random_state=SEED)
        clf.fit(Xtr, ytr)
        correct = 0
        for t in te:
            proba = clf.predict_proba(t[0])
            pred = clf.classes_[int(np.argmax(proba.mean(axis=0)))]
            correct += int(pred == t[1])
        per_subject.append(correct / len(te))
    return (float(np.mean(per_subject)), float(np.std(per_subject)), len(per_subject))


def permute_labels(trials, rng):
    """在每位被试内部打乱标签（保持每类试次数不变），窗口与标签的绑定不变。

    trials 元素为 (W×D 矩阵, song, subject, stage)；返回同结构的新列表。
    """
    by_sub = {}
    for t in trials:
        by_sub.setdefault(t[2], []).append(t)

    out = []
    for s, sub in by_sub.items():
        labels = [t[1] for t in sub]
        idx = rng.permutation(len(sub))
        for i, t in enumerate(sub):
            out.append((t[0], labels[idx[i]], t[2], t[3]))
    return out


def append_perm_row(row):
    """把一行结果追加到 ensemble_perm_results.csv（不存在则先写表头）"""
    new = not PERM_CSV.exists()
    with PERM_CSV.open("a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=PERM_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)
        fh.flush()


def permute_dicts(eeg, fni, rng):
    """决策级融合用的置换：在每位被试内部打乱标签，EEG/fNIRS 用同一套置换。"""
    keys = sorted(set(eeg) & set(fni))
    by_sub = {}
    for k in keys:
        by_sub.setdefault(eeg[k][2], []).append(k)

    new_e, new_f = {}, {}
    for s, ks in by_sub.items():
        labels = [eeg[k][1] for k in ks]
        idx = rng.permutation(len(ks))
        for i, k in enumerate(ks):
            lab = labels[idx[i]]
            Me, _, ue, te = eeg[k]
            Mf, _, uf, tf = fni[k]
            new_e[k] = (Me, lab, ue, te)
            new_f[k] = (Mf, lab, uf, tf)
    return new_e, new_f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="listen", choices=["listen", "imagery"])
    ap.add_argument("--eeg-dir", default=None)
    ap.add_argument("--fnirs-dir", default=None)
    ap.add_argument("--trees", type=int, default=TREES)
    ap.add_argument("--mode", default="within", choices=["within", "loso"])
    ap.add_argument("--fusion", default="window", choices=["window", "decision"],
                    help="两个目录都传时：window=窗口级特征拼接；decision=两模态各建模后概率平均")
    ap.add_argument("--perm", type=int, default=0,
                    help="标签置换次数；0 表示只算观测值")
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    t0 = time.time()
    eeg = fni = None
    if args.eeg_dir:
        eeg = load_dir(args.eeg_dir, args.task, "_eeg_features.json")
        print(f"EEG  {args.eeg_dir}: trials={len(eeg)} "
              f"windows={next(iter(eeg.values()))[0].shape[0]} "
              f"dims={next(iter(eeg.values()))[0].shape[1]}")
    if args.fnirs_dir:
        fni = load_dir(args.fnirs_dir, args.task, "_fnirs_features.json")
        print(f"fNIRS {args.fnirs_dir}: trials={len(fni)} "
              f"windows={next(iter(fni.values()))[0].shape[0]} "
              f"dims={next(iter(fni.values()))[0].shape[1]}")

    use_decision = (eeg is not None and fni is not None and args.fusion == "decision")
    if use_decision:
        from fusion_decision import decision_ensemble_windows as _dec
        keys = sorted(set(eeg) & set(fni))
        trials = None
        label = "集成-EEG-fNIRS"
        print(f"决策级融合（两模态各建模、概率平均）：对齐后 trials={len(keys)}")
    elif eeg is not None and fni is not None:
        merged, keys = fuse(eeg, fni)
        trials = list(merged.values())
        label = "集成-EEG-fNIRS"
        print(f"对齐后 trials={len(trials)} windows={trials[0][0].shape[0]} "
              f"dims={trials[0][0].shape[1]}")
    elif eeg is not None:
        trials, label = list(eeg.values()), "集成-EEG"
    else:
        trials, label = list(fni.values()), "集成-fNIRS"

    if use_decision:
        m, s, n = _dec(eeg, fni, keys, cv=args.mode, trees=args.trees)
        tag = "决策级融合/" + ("LOSO" if args.mode == "loso" else "三折(按重复序号)")
    elif args.mode == "loso":
        m, s, n = eval_loso(trials, args.trees)
        tag = "LOSO"
    else:
        m, s, n = eval_ensemble(trials, args.trees)
        tag = "三折(按重复序号)"
    print(f"\n{label} | {args.task} | {tag} | n={n} 被试 | "
          f"acc={m:.4f} ± {s:.4f} | chance=0.167 | {(time.time()-t0)/60:.1f} min")

    # ---------------- 标签置换检验 ----------------
    if args.perm and args.perm > 0:
        rng = np.random.default_rng(args.seed)
        null = []
        tp = time.time()
        print(f"开始置换 {args.perm} 次（被试内打乱标签，同一套 {tag}）", flush=True)
        for i in range(args.perm):
            if use_decision:
                pe, pf = permute_dicts(eeg, fni, rng)
                mm = _dec(pe, pf, keys, cv=args.mode, trees=args.trees)[0]
            else:
                pt = permute_labels(trials, rng)
                mm = (eval_loso(pt, args.trees) if args.mode == "loso"
                      else eval_ensemble(pt, args.trees))[0]
            null.append(mm)
            if (i + 1) % 5 == 0:
                print(f"  perm {i+1}/{args.perm}  null_mean={np.mean(null):.4f}  "
                      f"({(time.time()-tp)/60:.1f} min)", flush=True)
        null = np.asarray(null)
        p = (1 + int((null >= m).sum())) / (1 + len(null))
        row = dict(ensemble=NAME_MAP.get(label, label), task=args.task,
                   obs=round(float(m), 4), p=round(float(p), 4),
                   null_mean=round(float(null.mean()), 4),
                   null_p95=round(float(np.percentile(null, 95)), 4),
                   n_perm=int(len(null)))
        append_perm_row(row)
        print(f"\n[置换] {row['ensemble']} | {row['task']} | obs={row['obs']:.4f} | "
              f"null_mean={row['null_mean']:.4f} | null_p95={row['null_p95']:.4f} | "
              f"p={row['p']:.4f} | n={row['n_perm']} | "
              f"高于零分布95分位={'是' if row['obs'] > row['null_p95'] else '否'}",
              flush=True)
        print(f"[置换] 已追加一行到 {PERM_CSV}", flush=True)


if __name__ == "__main__":
    main()
