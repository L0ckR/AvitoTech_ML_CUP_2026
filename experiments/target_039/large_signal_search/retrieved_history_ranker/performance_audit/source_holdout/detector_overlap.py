"""Replay the two position-detector fit rosters without fitting a model or reading clicks."""
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from . import roster
from ... import domain


MANIFEST = roster.HERE.parents[3] / "position_permutation/scoring.json"
REPORT = roster.HERE / "detector-overlap.json"
USERS = roster.ARRAYS.with_name("detector-em-users.npy")


def fork(users):
    # domain_fit.fork, using the source unsigned 64-bit multiply and wrap.
    return ((users.astype("u8") * np.uint64(11400714819323198485)) >> np.uint64(32)) % 5


def original_cohorts(manifest, config):
    parts = [int(meta["input"].split("-")[1]) for meta in manifest["files"]]
    proxy_parts = parts[:12]
    em_parts = parts[12:36]
    meta = manifest["metadata"]
    cut = config["fit_source"]["cut"]
    teacher_cut = meta["strict_time_cutoff_exclusive_fit"]
    table = {}
    for part in parts:
        folder = roster.DATA / "train" / f"{part:03d}"
        table[part] = tuple(roster.arr(folder, k) for k in ("feed", "uid", "timestamp"))
    feed, user, stamp = (np.concatenate(x) for x in zip(*table.values(), strict=True))
    val = np.unique(roster.aggregate(roster.dirs("val"), "uid"))
    val = val[val > 0]
    if roster.digest(val) != roster.EXCLUDED_SHA or len(feed) != meta["prepared"]["feeds"]:
        raise ValueError("Different official source shards or buyers")
    later = stamp >= teacher_cut
    reserved = np.union1d(val, user[later])
    reserved = reserved[reserved > 0]
    fit = ~later & (feed % 2 == 0) & ~np.isin(user, reserved)
    groups = {"source_position_teacher":(feed[fit], user[fit])}
    proxy = []
    em = []
    audit = []
    for part in proxy_parts:
        f, u, t = table[part]
        # Original score.partition generated only these later, val-buyer-excluded, unambiguous menus.
        original = (t >= teacher_cut) & ~np.isin(u, val) & ~np.isin(f, meta["ambiguous_pos_excluded"])
        chosen = original & (u > 0) & (t < cut) & (fork(u) < 2)
        proxy.append((f[chosen], u[chosen]))
    for part in em_parts:
        folder = roster.DATA / "train" / f"{part:03d}"
        f, u, t = table[part]
        size = roster.arr(folder, "size")
        split = fork(u)
        ids = np.flatnonzero((size >= config["min_length"]) & (u > 0) & (t >= cut) & (split >= 2))
        n = size[ids]
        flat = roster.flat_positions(roster.arr(folder, "offset")[ids], n)
        subset = roster.DetectorRows(size=n, offset=np.r_[0, n.cumsum()], part=part)
        for k in ("pos", "cat", "x", "rank2", "idx"):
            setattr(subset, k, roster.arr(folder, k)[flat])
        _, _, valid, _ = domain.statistics(subset, config["proxy"])
        fitted = ids[valid & (split[ids] < 4)]
        checked = ids[valid & (split[ids] == 4)]
        em.append((f[fitted], u[fitted]))
        audit.append((f[checked], u[checked]))
    for name, rows in (("proxy_distillation", proxy), ("EM_calibration", em), ("detector_audit_fold4", audit)):
        groups[name] = tuple(np.concatenate(col) for col in zip(*rows, strict=True))
    source_check = meta["early_after_user_exclusions"]
    expected_counts = (source_check["feeds"], config["proxy"]["teacher_menus"], config["fit_source"]["calibration_menus"],
                       json.loads((domain.HERE / "domain-mixture-audit.json").read_text())["held"])
    if tuple(len(v[0]) for v in groups.values()) != expected_counts:
        raise ValueError("Reconstructed fit or audit population differs from the original")
    return groups, proxy_parts, em_parts


def overlaps(groups, held):
    checks = {}
    masks = {
        "all_prior":np.ones(len(held["feed_id"]), bool),
        "primary":held["primary"],
        "p_ge_0_8":held["reliable"] & (held["p_random"] >= .8),
    }
    for name, (feeds, users) in groups.items():
        info = dict(fit_feeds=len(feeds), known_fit_buyers=int(np.unique(users[users > 0]).size))
        for section, mask in masks.items():
            ids = held["user_id"][mask]
            same = np.isin(ids, users)
            info[section] = dict(cohort_feeds=len(ids), exact_feed_overlap=int(np.isin(held["feed_id"][mask], feeds).sum()),
                                 shared_known_buyers=int(np.unique(ids[same]).size), cohort_feeds_of_shared_buyers=int(same.sum()))
        checks[name] = info
    return checks


def main():
    config, param_sha = domain.calibration()
    manifest = json.loads(MANIFEST.read_text())
    if config["teacher_sha256"] != manifest["model_sha256"]:
        raise ValueError("The chronological teacher manifest changed")
    if not roster.ARRAYS.is_file():
        raise FileNotFoundError("First rebuild the frozen source_holdout.roster with --rebuild")
    card = json.loads((roster.HERE / "roster.json").read_text())
    if roster.file_sha(roster.ARRAYS) != card["roster_npz_sha256"]:
        raise ValueError("The frozen source holdout changed")
    with np.load(roster.ARRAYS, allow_pickle=False) as archive:
        held = {k:archive[k] for k in ("feed_id", "user_id", "primary", "reliable", "p_random")}
    groups, proxy, em = original_cohorts(manifest, config)
    checks = overlaps(groups, held)
    ids = np.intersect1d(held["user_id"], groups["EM_calibration"][1]).astype("<i4")
    clean = held["primary"] & ~np.isin(held["user_id"], ids)
    if len(ids) != checks["EM_calibration"]["all_prior"]["shared_known_buyers"]:
        raise ValueError("Buyer exclusion list disagrees with the calibration cohort")
    with NamedTemporaryFile(dir=USERS.parent, delete=False) as tmp:
        np.save(tmp, ids, allow_pickle=False)
        temp_path = Path(tmp.name)
    os.replace(temp_path, USERS)
    report = dict(roster_sha256=card["roster_npz_sha256"], detector_calibration_sha256=param_sha,
                  selection_cut_timestamp=config["fit_source"]["cut"], proxy_first_12=proxy, em_next_24=em,
                  position_only_fit_receipt=checks, neural_ranker_fit_overlapping_feeds=0,
                  neural_ranker_fit_overlapping_buyers=card["global_keys"]["held_fit_buyer_overlap"],
                  labels_used_for_detector=False, fold4_in_detector_fit=False,
                  notes="Expert LightGBM and proxy use historical positions; the EM stage uses feature/order correlation "
                        "and null permutations. Shared buyers with another feed and exact feed overlap are separate "
                        "counts. No click labels used in this audit.",
                  EM_known_buyer_exclusion=dict(path=str(USERS), sha256=roster.file_sha(USERS), dtype="int32",
                                                count=len(ids), primary_remaining_feeds=int(clean.sum()),
                                                primary_remaining_buyers=int(np.unique(held["user_id"][clean]).size)))
    with NamedTemporaryFile(dir=REPORT.parent, mode="w", delete=False) as tmp:
        json.dump(report, tmp, indent=2, allow_nan=False)
        tmp.write("\n")
        temp_path = Path(tmp.name)
    os.replace(temp_path, REPORT)
    print(json.dumps(report["EM_known_buyer_exclusion"]))


if __name__ == "__main__":
    main()
