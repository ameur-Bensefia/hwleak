"""Within-dataset exact duplicates.

A sample is an exact duplicate of another when its decoded CONTENT is identical: the numeric array of a pen or
tablet recording (rounded to 6 decimals, so that formatting differences do not matter) or the grey-level pixel
array of an image. File names, dates and metadata are ignored.

Policy: within a dataset, the first occurrence (participant codes in natural order, then sample_id) is kept and
every later copy is removed before any split is made. A participant whose samples are all copies of another
participant's samples therefore disappears from that dataset. The report lists every removed copy and the sample it
duplicates, so the decision can be checked file by file.
"""
from __future__ import annotations

import hashlib
import re

import numpy as np
import pandas as pd
from PIL import Image

from .signals import load_signal


def content_hash(path: str, modality: str) -> str:
    if modality.startswith("signal"):
        arr = np.round(load_signal(path).astype(float), 6)
        payload = str(arr.shape).encode() + arr.tobytes()
    elif modality == "image":
        arr = np.asarray(Image.open(path).convert("L"))
        payload = str(arr.shape).encode() + arr.tobytes()
    else:
        return ""
    return hashlib.md5(payload).hexdigest()


def _natural(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


def drop_exact_duplicates(man: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (manifest without later copies, report of removed copies)."""
    if man.empty or man["modality"].iloc[0] == "table":
        return man, pd.DataFrame()
    man = man.copy()
    man["_h"] = [content_hash(p, m) for p, m in zip(man["path"], man["modality"])]
    order = sorted(range(len(man)), key=lambda i: (_natural(man["code"].iloc[i]), _natural(man["sample_id"].iloc[i])))
    man = man.iloc[order].reset_index(drop=True)
    first = {}
    drop, rep = np.zeros(len(man), bool), []
    for i, h in enumerate(man["_h"]):
        if h in first:
            j = first[h]
            drop[i] = True
            rep.append(dict(dataset=man["dataset"].iloc[i], task=man["task"].iloc[i],
                            removed_sample=man["sample_id"].iloc[i], removed_code=man["code"].iloc[i],
                            removed_subject=man["subject_id"].iloc[i], kept_sample=man["sample_id"].iloc[j],
                            kept_code=man["code"].iloc[j], kept_subject=man["subject_id"].iloc[j],
                            same_subject=man["subject_id"].iloc[i] == man["subject_id"].iloc[j],
                            same_label=int(man["label"].iloc[i]) == int(man["label"].iloc[j])))
        else:
            first[h] = i
    kept = man[~drop].drop(columns="_h").sort_values("sample_id").reset_index(drop=True)
    return kept, pd.DataFrame(rep)


def summarize_report(rep: pd.DataFrame) -> str:
    if rep.empty:
        return "  no exact duplicate within the dataset"
    g = rep.groupby(["removed_code", "kept_code"]).size().reset_index(name="files")
    lines = [f"  {len(rep)} exact copies removed:"]
    for r in g.itertuples():
        lines.append(f"    {r.removed_code} duplicates {r.kept_code}: {r.files} identical files")
    return "\n".join(lines)
