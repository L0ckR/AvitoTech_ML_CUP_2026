"""Align the archived chronological 3,769-feed fit and the later calibration wave."""
import json

import numpy as np

from ... import evaluate as ev
from ...transfer_audit import chronological


def indices(split):
    card = json.loads(chronological.SURROGATE.read_text())
    if ev.sha(chronological.SCORES) != card["array_file_sha256"]:
        raise ValueError("The archived early surrogate has changed")
    with np.load(chronological.SCORES) as saved:
        fit_ids = np.unique(saved["feed_id"][saved["row_fold"] >= 0])
    with np.load(ev.DATA) as all_val:
        cal_ids = all_val["f"][all_val["off"][:-1]][all_val["cal"]]
    fit = np.flatnonzero(np.isin(split.slates.feed, fit_ids))
    held = np.flatnonzero(np.isin(split.slates.feed, cal_ids))
    base_fit, outer = split.temporal_fit()
    if (len(fit) != 3769 or len(held) != 2524 or not np.isin(np.r_[fit,held], base_fit).all()
            or split.slates.timestamp[fit].max() >= split.slates.timestamp[held].min()
            or split.slates.timestamp[held].max() >= split.slates.timestamp[outer].min()):
        raise ValueError("Unexpected nested chronological split")
    known = split.user_ids[fit]
    if np.intersect1d(known[known > 0], split.user_ids[np.r_[held,outer]]).size:
        raise ValueError("Training buyers overlap later calibration or external buyers")
    return split.time_order(fit), split.time_order(held)
