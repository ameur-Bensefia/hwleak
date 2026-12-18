"""Manifest builders for the three dataset releases.

One row per sample with: sample_id, dataset, subject_id, label (1 = patient), task, modality, path,
plus optional subject metadata (age, sex, clinic_id, code).

File conventions
  HandPD      <root>/Spiral_HandPD/{SpiralPatients,SpiralControl}/0044-4.jpg   (ID-exam; exams 1-4 spiral, 5-8 meander)
              <root>/Meander_HandPD/{MeanderPatients,MeanderControl}/0044-6.jpg
  NewHandPD   <root>/{HealthySpiral,PatientSpiral,HealthyMeander,PatientMeander}/sp1-H12.jpg, mea3-P7.jpg
              <root>/Signal_{Healthy,Patient}/sigSp1-P12.txt, sigMea4-H3.txt, circA-P1.txt, sigDiaB-H8.txt
              <root>/NewSpiral.csv, NewMeander.csv: IMAGE_NAME, ID_PATIENT, CLASS_TYPE (1 = healthy, 2 = PD), GENDER, AGE
              Circle/ images are all named "P" regardless of group -> excluded (labels unreliable).
  PaHaW       <root>/PaHaW_public/<ID>/<ID>__<task>_1.svc ; <root>/PaHaW_files/corpus_PaHaW.xlsx (ID, Disease, Sex, Age, ...)

Duplicate persons: NewHandPD codes that share an ID_PATIENT AND the same class, sex and age are the same person
(found: P2 and P26, ID_PATIENT 31). They are merged into one subject so that subject-wise splits cannot leak.
"""
from __future__ import annotations

import glob
import os
import re

import pandas as pd

COLS = ["sample_id", "dataset", "subject_id", "label", "task", "modality", "path", "code", "clinic_id", "age", "sex"]


def _df(rows):
    return pd.DataFrame(rows, columns=COLS)


# ----------------------------------------------------------------------------- HandPD
RE_HANDPD = re.compile(r"^(?P<id>\d{4})-(?P<exam>\d)\.jpe?g$", re.I)


def build_handpd(root: str) -> pd.DataFrame:
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.jp*g"), recursive=True)):
        m = RE_HANDPD.match(os.path.basename(path))
        if not m:
            continue
        folder = os.path.basename(os.path.dirname(path)).lower()
        if "control" in folder:
            label = 0
        elif "patient" in folder:
            label = 1
        else:
            continue
        exam = int(m["exam"])
        rows.append(dict(sample_id=f"handpd/{m['id']}-{exam}", dataset="handpd", subject_id=f"handpd_{int(m['id'])}",
                         label=label, task="spiral" if exam <= 4 else "meander", modality="image", path=path,
                         code=m["id"], clinic_id=int(m["id"]), age=None, sex=None))
    return _df(rows)


# ----------------------------------------------------------------------------- NewHandPD
RE_NEW_IMG = re.compile(r"^(?P<task>sp|mea)(?P<rep>\d)-(?P<grp>[HP])(?P<num>\d+)\.jpe?g$", re.I)
RE_NEW_SIG = re.compile(r"^(?P<task>sigSp|sigMea|circ|sigDia)(?P<rep>[A-B1-4])-(?P<grp>[HP]?)(?P<num>\d+)\.txt$", re.I)
SIG_TASK = {"sigsp": "spiral", "sigmea": "meander", "circ": "circle", "sigdia": "diadochokinesis"}


def _newhandpd_meta(root: str) -> pd.DataFrame:
    frames = [pd.read_csv(f) for f in glob.glob(os.path.join(root, "New*.csv"))]
    if not frames:
        return pd.DataFrame(columns=["code", "clinic_id", "age", "sex", "cls"])
    m = pd.concat(frames, ignore_index=True)
    m["code"] = m["IMAGE_NAME"].str.extract(r"-([HPhp]\d+)")[0].str.upper()
    return (m.groupby("code").agg(clinic_id=("ID_PATIENT", "first"), age=("AGE", "first"),
                                  sex=("GENDER", "first"), cls=("CLASS_TYPE", "first")).reset_index())


def _person_map(meta: pd.DataFrame) -> dict:
    """code -> merged subject key. Codes are merged only when clinic ID, class, sex and age all agree."""
    out = {c: c for c in meta["code"]}
    for _, g in meta.groupby(["clinic_id", "cls", "sex", "age"]):
        if len(g) > 1:
            key = "+".join(sorted(g["code"]))
            for c in g["code"]:
                out[c] = key
    return out


def build_newhandpd(root: str, include_signals: bool = True) -> pd.DataFrame:
    meta = _newhandpd_meta(root)
    person = _person_map(meta)
    info = meta.set_index("code").to_dict("index")
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
        name, folder = os.path.basename(path), os.path.basename(os.path.dirname(path)).lower()
        if folder == "circle":
            continue
        m = RE_NEW_IMG.match(name)
        modality = "image"
        if m is None and include_signals:
            m = RE_NEW_SIG.match(name)
            modality = "signal_bisp"
        if m is None:
            continue
        grp = m["grp"].upper() or ("H" if "healthy" in folder else "P")
        if ("healthy" in folder and grp != "H") or ("patient" in folder and grp != "P"):
            continue  # file name and folder disagree -> skip rather than guess
        code = f"{grp}{int(m['num'])}"
        task = {"sp": "spiral", "mea": "meander"}.get(m["task"].lower(), SIG_TASK.get(m["task"].lower(), "other"))
        meta_c = info.get(code, {})
        rows.append(dict(sample_id=f"newhandpd/{modality}/{name}", dataset="newhandpd",
                         subject_id=f"newhandpd_{person.get(code, code)}", label=1 if grp == "P" else 0, task=task,
                         modality=modality, path=path, code=code, clinic_id=meta_c.get("clinic_id"),
                         age=meta_c.get("age"), sex=meta_c.get("sex")))
    return _df(rows)


# ----------------------------------------------------------------------------- PaHaW
PAHAW_TASKS = {1: "spiral", 2: "l", 3: "le", 4: "les", 5: "lektorka", 6: "porovnat", 7: "nepopadnout", 8: "sentence"}


def build_pahaw(root: str) -> pd.DataFrame:
    xlsx = glob.glob(os.path.join(root, "**", "corpus_PaHaW.xlsx"), recursive=True)
    meta = pd.read_excel(xlsx[0]).set_index("ID")
    rows = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.svc"), recursive=True)):
        m = re.match(r"^(?P<id>\d+)__(?P<task>\d+)_\d+\.svc$", os.path.basename(path))
        if not m or int(m["id"]) not in meta.index:
            continue
        r = meta.loc[int(m["id"])]
        rows.append(dict(sample_id=f"pahaw/{os.path.basename(path)}", dataset="pahaw", subject_id=f"pahaw_{int(m['id'])}",
                         label=1 if str(r["Disease"]).strip().upper() == "PD" else 0,
                         task=PAHAW_TASKS.get(int(m["task"]), f"task{m['task']}"), modality="signal_xy", path=path,
                         code=m["id"], clinic_id=int(m["id"]), age=r.get("Age"), sex=r.get("Sex")))
    return _df(rows)


def summarize(df: pd.DataFrame) -> str:
    out = []
    for (ds, mod), g in df.groupby(["dataset", "modality"]):
        subj = g.groupby("subject_id")["label"].first()
        per = g.groupby("subject_id").size()
        out.append(f"{ds:10s} {mod:12s} samples={len(g):5d} subjects={subj.size:4d} "
                   f"(patients={int((subj == 1).sum())}, controls={int((subj == 0).sum())}) "
                   f"samples/subject {per.min()}-{per.max()} tasks={sorted(g['task'].unique())}")
        if (g.groupby("subject_id")["label"].nunique() > 1).any():
            out.append(f"  WARNING {ds}: subjects with mixed labels")
        merged = sorted(s for s in subj.index if "+" in s)
        if merged:
            out.append(f"  merged duplicate persons: {merged}")
    return "\n".join(out)
