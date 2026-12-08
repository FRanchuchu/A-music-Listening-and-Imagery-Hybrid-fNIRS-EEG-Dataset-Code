# -*- coding: utf-8 -*-
"""
EEG / fNIRS File Reorganization Script (for FEEL dataset)

In this study, we reorganize data from subject-level to music-group level 
(song-level + condition-level). This makes it easier to manage grouping 
(e.g., across songs or across states: listen/imagery/rest), and simplifies 
downstream reading functions — users only need to specify subject ID to 
access corresponding files.

Main advantages:
- Clear separation by song and condition outside the code
- Easier for beginners to understand and reproduce
- Facilitates quick grouping / label assignment in analysis scripts

Note: This is just one possible way of organizing files for convenience and 
reproducibility. Researchers are strongly encouraged to use whatever directory 
structure and naming convention best suits their own analysis workflow.

This script is intended for reproduction / data preparation only.

Usage:
    Simply run the script once — it will automatically execute the reorganization 
    logic TWICE (once for EEG, once for fNIRS) using the paths defined below.

Last update: Jan 2026
"""

import re
from pathlib import Path
import shutil
import sys


# ── Configuration ───────────────────────────────────────────────────────────────

# 本文件位于「返修\code and resources」，其上一级就是「返修」根目录
BASE = Path(__file__).resolve().parents[2]

# === EEG paths ===
EEG_SRC = BASE / 'data' / 'EEG'
EEG_DST = BASE / 'Data' / 'EEG'

# === fNIRS paths ===
FNIRS_SRC = BASE / 'data' / 'fNIRS'
FNIRS_DST = BASE / 'Data' / 'fNIRS'

# Common settings
ALLOWED_EXTS = {'.fif', '.mat', '.bdf', '.snirf', '.nirs'}
VALID_LABELS = {'imagery', 'listen', 'rest'}

# Regular expressions (case-insensitive)
RE_STAGE = re.compile(r'stage0*(\d{1,2})', re.IGNORECASE)
RE_LABEL  = re.compile(r'(imagery|listen|rest)', re.IGNORECASE)


def stage_to_song(stage_num: int) -> int | None:
    """Map stage number (1~18) to song number (1~6)"""
    if 1 <= stage_num <= 18:
        return (stage_num - 1) // 3 + 1
    return None


def reorganize(src_root: Path, dst_root: Path, modality: str = "unknown"):
    """
    Reorganize files from src_root to songN_label folders under dst_root
    """
    print(f"\n=== Starting reorganization for {modality} ===")
    print(f"Source: {src_root}")
    print(f"Target: {dst_root}\n")

    # Create all target folders: song1_listen, song1_imagery, ..., song6_rest
    for song in range(1, 7):
        for label in VALID_LABELS:
            target_dir = dst_root / f"song{song}_{label}"
            target_dir.mkdir(parents=True, exist_ok=True)

    copied = 0
    skipped = 0

    for file_path in src_root.rglob('*'):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in ALLOWED_EXTS:
            continue

        name = file_path.name

        m_stage = RE_STAGE.search(name)
        m_label  = RE_LABEL.search(name)

        if not m_stage or not m_label:
            print(f"  Skip (cannot parse stage/label): {name}")
            skipped += 1
            continue

        stage = int(m_stage.group(1))
        song_num = stage_to_song(stage)

        if song_num is None:
            print(f"  Skip (invalid stage {stage}): {name}")
            skipped += 1
            continue

        label = m_label.group(1).lower()
        dst_folder = dst_root / f"song{song_num}_{label}"

        dst_path = dst_folder / name

        # Avoid overwriting — add __dupN suffix if needed
        counter = 1
        while dst_path.exists():
            dst_path = dst_folder / f"{file_path.stem}__dup{counter}{file_path.suffix}"
            counter += 1

        try:
            shutil.copy2(file_path, dst_path)
            print(f"  Copied → {dst_path.relative_to(dst_root)}")
            copied += 1
        except Exception as e:
            print(f"  Error copying {name}: {e}")
            skipped += 1

    print(f"\n{modality} reorganization finished.")
    print(f"  Copied files : {copied}")
    print(f"  Skipped files: {skipped}\n")


def main():
    # Run twice automatically (EEG + fNIRS)
    reorganize(EEG_SRC,   EEG_DST,   "EEG")
    reorganize(FNIRS_SRC, FNIRS_DST, "fNIRS")

    print("All tasks completed.\n")


if __name__ == "__main__":
    main()