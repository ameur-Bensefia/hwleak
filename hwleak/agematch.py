"""Deterministic global age matching (1:1, caliper in years).

Patients and controls are sorted by participant ID; the assignment that maximizes the number of pairs and,
among those, minimizes the total absolute age difference is found with the Hungarian algorithm
(scipy.optimize.linear_sum_assignment). Pairs farther apart than the caliper are not allowed.
The result does not depend on input order or on the pandas version.
"""
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

FORBIDDEN = 1e6


def match(subj: pd.DataFrame, caliper: float = 3.0) -> pd.DataFrame:
    """subj: index = subject_id, columns label (1 = patient) and age. Returns one row per pair."""
    s = subj.dropna(subset=["age"]).sort_index()
    p, c = s[s.label == 1], s[s.label == 0]
    d = np.abs(p["age"].to_numpy()[:, None] - c["age"].to_numpy()[None, :])
    cost = np.where(d <= caliper, d, FORBIDDEN)
    r, k = linear_sum_assignment(cost)
    keep = cost[r, k] < FORBIDDEN
    pairs = pd.DataFrame({"pair": np.arange(keep.sum()), "patient": p.index[r[keep]], "control": c.index[k[keep]],
                          "age_patient": p["age"].to_numpy()[r[keep]], "age_control": c["age"].to_numpy()[k[keep]]})
    pairs["age_diff"] = pairs["age_patient"] - pairs["age_control"]
    return pairs
