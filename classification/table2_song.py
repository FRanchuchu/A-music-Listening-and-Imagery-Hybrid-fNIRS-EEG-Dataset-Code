# -*- coding: utf-8 -*-
r"""
table2_song.py — 六类歌曲（表 2）新数值，b10s 整段特征

行结构：EEG / fNIRS / EEG-fNIRS，各含 Listen、Imagery 两块；
        每块 RF / SVM / LDA（concat 与 NVC），深度学习行留空。

口径（与 table4_state.py 一致）：
  - within-subject：被试内留一试次（leave-one-trial-out）
  - cross-subject ：LOSO
  - 固定 seed = 42

    python table2_song.py
"""

import sys
import re
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import table4_state as T

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
PF = BASE / "Process_Data_Features"


def song_dict(root, task, keep, nv=False):
    """返回 {key: (vec, song, subject)}"""
    out = {}
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and p.name.endswith(f"_{task}")):
        song = int(folder.name.split("_")[0].replace("song", ""))
        for f in sorted(folder.glob("*.json")):
            if nv:
                import json
                d = json.loads(f.read_text(encoding="utf-8"))
                vec = []
                for b in ["delta", "theta", "alpha", "beta", "gamma"]:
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
            else:
                import json
                d = json.loads(f.read_text(encoding="utf-8"))
                w = d.get("window_1")
                if not w:
                    continue
                vec, names = [], None
                for ch in sorted(w.keys()):
                    fd = w[ch]
                    if names is None:
                        names = sorted(fd.keys())
                        if keep is not None:
                            names = [n for n in names if n in keep]
                    vec.extend(float(np.ravel(fd[k])[0]) if isinstance(fd[k], (list, tuple))
                               else float(fd[k]) for k in names)
            key = f.name.replace("_eeg_features.json", "").replace(
                "_fnirs_features.json", "").replace("_nvc_paper_method_data3.json", "")
            out[key] = (np.nan_to_num(np.asarray(vec, float)), song,
                        int(f.name.split("_")[0].split("-")[1]))
    return out


def build(dicts):
    keys = sorted(set.intersection(*[set(d) for d in dicts])) if len(dicts) > 1 else sorted(dicts[0])
    if len(dicts) > 1:
        X = np.stack([np.concatenate([d[k][0] for d in dicts]) for k in keys])
    else:
        X = np.stack([dicts[0][k][0] for k in keys])
    y = np.asarray([dicts[0][k][1] for k in keys])
    subj = np.asarray([dicts[0][k][2] for k in keys])
    # stage 序号（1–18）：三折按重复序号需要它。rep = (stage-1)%3+1
    stages = []
    for k in keys:
        mm = re.search(r"stage(\d+)", k)
        if mm is None:
            raise ValueError(f"key 里取不到 stage 序号: {k}")
        stages.append(int(mm.group(1)))
    return X, y, subj, np.asarray(stages)


def main():
    t0 = time.time()
    keep_e, keep_f = T.eeg_subset(), T.fnirs_subset()
    eeg_root = PF / "eeg_b10s" / "N1_0" / "Feature_data"
    fni_root = PF / "fnirs_b10s" / "N1_0" / "Feature_data"
    nvc_root = PF / "nvc_b10s" / "N1_0" / "NVC_HRFMI"

    cache = {}
    for task in ("listen", "imagery"):
        cache[("eeg", task)] = song_dict(eeg_root, task, keep_e)
        cache[("fnirs", task)] = song_dict(fni_root, task, keep_f)
        cache[("nvc", task)] = song_dict(nvc_root, task, None, nv=True)

    lines = ["Modality,Condition,Method,Input,within-subject,cross-subject"]
    for mod_label, cfg in (("EEG", "eeg"), ("fNIRS", "fnirs"), ("EEG-fNIRS", "concat_nvc")):
        for task in ("listen", "imagery"):
            print(f"--- {mod_label} / {task}")
            if cfg in ("eeg", "fnirs"):
                X, y, subj, stg = build([cache[(cfg, task)]])
                for name in ("RF", "SVM", "LDA"):
                    a1, s1 = T.single_subject(X, y, subj, name, stg)
                    a2, s2 = T.cross_subject(X, y, subj, name)
                    print(f"  {name}: {a1:.3f}±{s1:.3f} | {a2:.3f}±{s2:.3f}")
                    inp = "TDF+PSD+TFF" if cfg == "eeg" else "TDF+SDF+GLM"
                    lines.append(f"{mod_label},{task},{name},{inp},{a1:.3f}±{s1:.3f},{a2:.3f}±{s2:.3f}")
                lines.append(f"{mod_label},{task},{'EEGBaseNet' if cfg=='eeg' else 'fNIRSBaseNet'},Processed data,,")
            else:
                # concat
                Xc, yc, sc, stc = build([cache[("eeg", task)], cache[("fnirs", task)]])
                for name in ("RF", "SVM", "LDA"):
                    a1, s1 = T.single_subject(Xc, yc, sc, name, stc)
                    a2, s2 = T.cross_subject(Xc, yc, sc, name)
                    print(f"  {name} concat: {a1:.3f}±{s1:.3f} | {a2:.3f}±{s2:.3f}")
                    lines.append(f"{mod_label},{task},{name},concat,{a1:.3f}±{s1:.3f},{a2:.3f}±{s2:.3f}")
                Xn, yn, sn, stn = build([cache[("nvc", task)]])
                for name in ("RF", "SVM", "LDA"):
                    a1, s1 = T.single_subject(Xn, yn, sn, name, stn)
                    a2, s2 = T.cross_subject(Xn, yn, sn, name)
                    print(f"  {name} NVC: {a1:.3f}±{s1:.3f} | {a2:.3f}±{s2:.3f}")
                    lines.append(f"{mod_label},{task},{name},NVC,{a1:.3f}±{s1:.3f},{a2:.3f}±{s2:.3f}")
                lines.append(f"{mod_label},{task},Hybrid,Processed data,,")

    out = HERE / "table2_song_numbers.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n已写入:", out)
    print(f"总耗时 {(time.time()-t0)/60:.1f} 分钟")


if __name__ == "__main__":
    main()
