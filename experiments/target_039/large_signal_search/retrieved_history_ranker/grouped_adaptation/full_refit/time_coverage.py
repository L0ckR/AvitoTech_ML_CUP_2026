"""Count the past, same-timestamp and future training exposure of the official buyer OOF."""
import json

import numpy as np

from . import external
from .. import roster
from ... import evaluate as ev


def distribution(values):
    return dict(min=int(values.min()), median=float(np.median(values)), max=int(values.max()))


def temporal_context():
    reg = roster.load_roster()
    native, _ = roster.native_metadata(roster.NATIVE)
    native = native[np.argsort(native[:, 0])]
    feed, user, timestamps, _ = native.T
    np.testing.assert_array_equal(feed, reg.feed)
    with np.load(ev.DATA) as d:
        np.testing.assert_array_equal(feed, d["f"][d["off"][:-1]])
        waves = {w:d[w] for w in ("early","late")}
    day = (timestamps + 3*3600)//86400
    counts = {k:np.full(len(feed), -1, np.int64) for k in ("future","same_timestamp","same_day","total_fit")}
    for k in range(5):
        held = reg.fold == k
        train_times, train_days = np.sort(timestamps[~held]),np.sort(day[~held])
        lower = np.searchsorted(train_times, timestamps[held], side="left")
        upper = np.searchsorted(train_times, timestamps[held], side="right")
        counts["future"][held] = len(train_times)-upper
        counts["same_timestamp"][held] = upper-lower
        counts["same_day"][held] = np.searchsorted(train_days,day[held],side="right")-np.searchsorted(train_days,day[held],side="left")
        counts["total_fit"][held] = len(train_times)
    if any(a.min()<0 for a in counts.values()):
        raise ValueError("Missing held-out assignment")
    test_root = roster.NATIVE.parent / "test"
    test_times = np.concatenate([np.load(test_root/f"{i:03d}"/"timestamp.npy") for i in range(64)])
    test_users = np.concatenate([np.load(test_root/f"{i:03d}"/"uid.npy") for i in range(64)])
    overlap = np.intersect1d(user[user>0],test_users[test_users>0])
    if len(test_times) != 28595 or timestamps.max() >= test_times.min():
        raise ValueError("Expected strict chronological separation between published val and test")
    report = dict(roster_sha=ev.sha(roster.FILE), waves={}, chronological_test=dict(
        latest_val=int(timestamps.max()), earliest_test=int(test_times.min()), gap_seconds=int(test_times.min()-timestamps.max()),
        logged_in_buyers_common=len(overlap), test_feeds_of_common_buyers=int(np.isin(test_users,overlap).sum())))
    for w, mask in waves.items():
        after = counts["future"][mask]
        report["waves"][w] = dict(feeds=int(mask.sum()), feeds_with_strictly_future_training_examples=int((after>0).sum()),
               **{k:distribution(values[mask]) for k,values in counts.items()},
               mean_fraction_strictly_future=float(np.mean(after/counts["total_fit"][mask])))
    ev.write_report(external.HERE / "time-coverage.json", report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    temporal_context()
