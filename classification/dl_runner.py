# -*- coding: utf-8 -*-
r"""
dl_runner.py — 三个深度模型的统一运行器（供 pipeline_listen6 调用）

统一口径：按被试分组五折 GroupKFold(5)；标签 0..n-1；每通道 z-score（训练折拟合）。

  run_eegnet(task, ...)   EEGNet 的 EEG 分支，输入 Process_data_200Hz (30, 2000)
  run_fnirsnet(task, ...) 仓库原版 fNIRSNet，输入 fnirs Process_data (32 或 40, 111)
  run_efnet(task, ...)    EFNet 双分支融合，EEG 200Hz + fNIRS Process

每个函数返回 {'acc','sd','n','fold_acc','train_acc'}
"""

import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from scipy.signal import decimate

HERE = Path(__file__).resolve().parent
PF = HERE.parents[2] / "Process_Data_Features"
EEG_PROC = PF / "eeg_b10s" / "N1_0" / "Process_data_200Hz"
FNI_PROC = PF / "fnirs_b10s" / "N1_0" / "Process_data"


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, HERE / fname)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EEGM = _load("EEGNetMod", "EEGNet.py")
FNM = _load("fNIRSNetMod", "fNIRSNet.py")
EFM = _load("EFNetMod", "EFNet.py")


# ---------------- 数据 ----------------
def _read(root, task, suffix):
    out = {}
    for folder in sorted(p for p in Path(root).iterdir()
                         if p.is_dir() and p.name.endswith(f"_{task}")):
        song = int(folder.name.split("_")[0].replace("song", ""))
        for f in sorted(folder.glob("*_data3.json")):
            d = json.loads(f.read_text(encoding="utf-8"))
            arr = np.asarray(d["data"]["window_1"], dtype=np.float32)   # (C, T)
            key = f.name.replace(suffix, "")
            out[key] = (np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), song,
                        int(key.split("_")[0].split("-")[1]),
                        int(re.search(r"stage(\d+)", key).group(1)))
    return out


def _label_map(d):
    cls = sorted({v[1] for v in d.values()})
    return {c: i for i, c in enumerate(cls)}, len(cls)


# ---------------- 通用训练循环 ----------------
def _train(m, step_fn, epochs, batch, lr, wd, device, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    crit = nn.CrossEntropyLoss()
    n = step_fn["n"]
    bs = min(batch, n)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss = crit(step_fn["fwd"](m, idx), step_fn["y"][idx])
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 0.5)
            opt.step()
    m.eval()
    with torch.no_grad():
        pred = step_fn["pred"](m)
    return pred


def _group_cv(keys, y, subj, fold_fn):
    """fold_fn(tr_keys, te_keys) -> (acc, train_acc)"""
    accs, trs = [], []
    yy = np.array([y[k] for k in keys])
    for tr_i, te_i in GroupKFold(n_splits=5).split(np.arange(len(keys)), yy, groups=subj):
        a, t = fold_fn([keys[i] for i in tr_i], [keys[i] for i in te_i])
        accs.append(a); trs.append(t)
    return {"acc": float(np.mean(accs)), "sd": float(np.std(accs)),
            "n": len(accs), "fold_acc": accs, "train_acc": float(np.mean(trs))}


# ---------------- EEGNet（EEG 分支） ----------------
class EEGOnly(nn.Module):
    def __init__(self, n_ch, T, n_cls, F1=8, F2=16, D=2, kernel_length=64, dropout=0.5):
        super().__init__()
        b = EEGM.EEGNet(n_classes=n_cls, n_channels_eeg=n_ch, n_channels_fnirs=40,
                        n_timepoints_eeg=T, n_timepoints_fnirs=110,
                        F1=F1, F2=F2, D=D, kernel_length=kernel_length, dropout_rate=dropout)
        self.eeg_conv1, self.eeg_batchnorm1 = b.eeg_conv1, b.eeg_batchnorm1
        self.eeg_conv2, self.eeg_batchnorm2 = b.eeg_conv2, b.eeg_batchnorm2
        self.eeg_pooling1 = b.eeg_pooling1
        self.eeg_conv3, self.eeg_batchnorm3 = b.eeg_conv3, b.eeg_batchnorm3
        self.eeg_pooling2 = b.eeg_pooling2
        self.dropout = b.dropout
        self.fc = nn.Linear(F2 * (T // 40), n_cls)

    def forward(self, x):
        x = x.unsqueeze(1)
        x = F.elu(self.eeg_batchnorm1(self.eeg_conv1(x)))
        x = F.elu(self.eeg_batchnorm2(self.eeg_conv2(x)))
        x = self.dropout(self.eeg_pooling1(x))
        x = F.elu(self.eeg_batchnorm3(self.eeg_conv3(x)))
        x = self.dropout(self.eeg_pooling2(x))
        return self.fc(x.flatten(1))


def run_eegnet(task="listen", kernel=64, f1=8, f2=16, dropout=0.5,
               lr=5e-4, wd=1e-4, epochs=300, batch=64, seed=0, n_seeds=1):
    d = _read(EEG_PROC, task, "_eeg_data3.json")
    keys = sorted(d); ymap, n_cls = _label_map(d)
    y = {k: ymap[d[k][1]] for k in keys}
    subj = np.array([d[k][2] for k in keys])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def fold(trk, tek):
        Xtr = np.stack([d[k][0] for k in trk]).astype(np.float32)   # (B, C, T)
        Xte = np.stack([d[k][0] for k in tek]).astype(np.float32)
        mu = Xtr.mean((0, 2), keepdims=True); sd = Xtr.std((0, 2), keepdims=True)
        sd = np.where(sd == 0, 1, sd)
        a = torch.tensor((Xtr - mu) / sd).to(device)
        b = torch.tensor((Xte - mu) / sd).to(device)
        ya = torch.tensor([y[k] for k in trk], dtype=torch.long).to(device)
        yb = np.array([y[k] for k in tek])
        Ps = []
        for s in range(n_seeds):
            torch.manual_seed(seed + s)
            m = EEGOnly(Xtr.shape[1], Xtr.shape[2], n_cls, F1=f1, F2=f2,
                        kernel_length=kernel, dropout=dropout).to(device)
            sf = {"n": len(ya), "y": ya,
                  "fwd": lambda mm, i: mm(a[i]),
                  "pred": lambda mm: mm(b).argmax(1).cpu().numpy()}
            _train(m, sf, epochs, batch, lr, wd, device, seed + s)
            with torch.no_grad():
                Ps.append(torch.softmax(m(b), 1).cpu().numpy())
        V = np.mean(Ps, 0)
        with torch.no_grad():
            tr_acc = float((m(a).argmax(1).cpu().numpy() == ya.cpu().numpy()).mean())
        return float((V.argmax(1) == yb).mean()), tr_acc

    return _group_cv(keys, y, subj, fold)


# ---------------- fNIRSNet ----------------
class _Pooled(nn.Module):
    def __init__(self, base, k):
        super().__init__(); self.m = base
        self.pool = nn.AdaptiveAvgPool2d((1, k))
        self.m.fc = nn.Linear(base.fc.in_features * k, base.fc.out_features)

    def forward(self, x):
        m = self.m
        x = m.act(m.bn1(m.conv1(x))); x = m.act(m.bn2(m.conv2(x)))
        return m.fc(self.pool(x).view(x.size(0), -1))


def run_fnirsnet(task="listen", kernel=40, width=(8, 32), pool_k=1,
                 lr=5e-4, wd=1e-4, epochs=400, batch=64, seed=0):
    d = _read(FNI_PROC, task, "_fnirs_data3.json")
    keys = sorted(d); ymap, n_cls = _label_map(d)
    y = {k: ymap[d[k][1]] for k in keys}
    subj = np.array([d[k][2] for k in keys])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dhr, dw = width

    def fold(trk, tek):
        torch.manual_seed(seed)
        Xtr = np.stack([d[k][0].T for k in trk]).astype(np.float32)   # (B, T, C)
        Xte = np.stack([d[k][0].T for k in tek]).astype(np.float32)
        mu = Xtr.mean((0, 1), keepdims=True); sd = Xtr.std((0, 1), keepdims=True)
        sd = np.where(sd == 0, 1, sd)
        Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
        a = torch.tensor(Xtr.transpose(0, 2, 1)[:, None]).to(device)  # (B,1,C,T)
        b = torch.tensor(Xte.transpose(0, 2, 1)[:, None]).to(device)
        ya = torch.tensor([y[k] for k in trk], dtype=torch.long).to(device)
        yb = np.array([y[k] for k in tek])
        n_ch = Xtr.shape[2]   # Xtr 为 (B, T, C)
        base = FNM.fNIRSNet(num_class=n_cls, DHRConv_width=kernel, DWConv_height=n_ch,
                            num_DHRConv=dhr, num_DWConv=dw)
        m = _Pooled(base, pool_k).to(device)
        sf = {"n": len(ya), "y": ya, "fwd": lambda mm, i: mm(a[i]), "pred": lambda mm: mm(b).argmax(1).cpu().numpy()}
        pred = _train(m, sf, epochs, batch, lr, wd, device, seed)
        with torch.no_grad():
            tr_acc = float((m(a).argmax(1).cpu().numpy() == ya.cpu().numpy()).mean())
        return float((pred == yb).mean()), tr_acc

    return _group_cv(keys, y, subj, fold)


# ---------------- EFNet ----------------
def run_efnet(task="listen", dense_scale=1.0, dropout=0.5, lr=5e-4, wd=1e-4,
              epochs=30, batch=64, seg="truncate", seed=0):
    eeg = _read(EEG_PROC, task, "_eeg_data3.json")
    fni = _read(FNI_PROC, task, "_fnirs_data3.json")
    keys = sorted(set(eeg) & set(fni))
    ymap, n_cls = _label_map(eeg)
    y = {k: ymap[eeg[k][1]] for k in keys}
    subj = np.array([eeg[k][2] for k in keys])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def prep(Em, Fm):
        if seg == "resample":
            if Em.shape[2] >= 500:
                q = max(1, int(round(Em.shape[2] / 500)))
                Em = decimate(Em, q, axis=2, ftype="iir").astype(np.float32)[:, :, :500]
            else:
                pad = np.zeros((Em.shape[0], Em.shape[1], 500 - Em.shape[2]), np.float32)
                Em = np.concatenate([Em, pad], axis=2)
            if Fm.shape[2] != 25:
                B, C, T = Fm.shape
                src = np.linspace(0, 1, T); dst = np.linspace(0, 1, 25)
                out = np.empty((B, C, 25), np.float32)
                for bi in range(B):
                    for ci in range(C):
                        out[bi, ci] = np.interp(dst, src, Fm[bi, ci])
                Fm = out
        return Em, Fm

    def fold(trk, tek):
        torch.manual_seed(seed)
        Etr = np.stack([eeg[k][0] for k in trk]).astype(np.float32)
        Ftr = np.stack([fni[k][0] for k in trk]).astype(np.float32)
        Ete = np.stack([eeg[k][0] for k in tek]).astype(np.float32)
        Fte = np.stack([fni[k][0] for k in tek]).astype(np.float32)
        me = Etr.mean((0, 2), keepdims=True); se = Etr.std((0, 2), keepdims=True)
        mf = Ftr.mean((0, 2), keepdims=True); sf_ = Ftr.std((0, 2), keepdims=True)
        se = np.where(se == 0, 1, se); sf_ = np.where(sf_ == 0, 1, sf_)
        Etr, Ete = (Etr - me) / se, (Ete - me) / se
        Ftr, Fte = (Ftr - mf) / sf_, (Fte - mf) / sf_
        Etr, Ftr = prep(Etr, Ftr); Ete, Fte = prep(Ete, Fte)
        aE = torch.tensor(Etr).to(device); aF = torch.tensor(Ftr).to(device)
        bE = torch.tensor(Ete).to(device); bF = torch.tensor(Fte).to(device)
        ya = torch.tensor([y[k] for k in trk], dtype=torch.long).to(device)
        yb = np.array([y[k] for k in tek])
        m = EFM.EFNet(n_classes=n_cls)
        if dense_scale != 1.0:
            d1 = max(16, int(256 * dense_scale)); d2 = max(8, int(128 * dense_scale))
            d3 = max(16, int(256 * dense_scale)); d4 = max(8, int(64 * dense_scale))
            m.eeg_dense1 = nn.Linear(m.eeg_dense1.in_features, d1)
            m.eeg_dense2 = nn.Linear(d1, d2)
            m.fnirs_dense1 = nn.Linear(m.fnirs_dense1.in_features, d2)
            m.fusion_dense1 = nn.Linear(d2 + d2, d3)
            m.fusion_dense2 = nn.Linear(d3, d4)
            m.fusion_output = nn.Linear(d4, n_cls)
        if dropout != 0.5:
            for mod in m.modules():
                if isinstance(mod, nn.Dropout):
                    mod.p = dropout
        m = m.to(device)
        sf = {"n": len(ya), "y": ya,
              "fwd": lambda mm, i: mm(aE[i], aF[i]),
              "pred": lambda mm: mm(bE, bF).argmax(1).cpu().numpy()}
        pred = _train(m, sf, epochs, batch, lr, wd, device, seed)
        with torch.no_grad():
            tr_acc = float((m(aE, aF).argmax(1).cpu().numpy() == ya.cpu().numpy()).mean())
        return float((pred == yb).mean()), tr_acc

    return _group_cv(keys, y, subj, fold)
