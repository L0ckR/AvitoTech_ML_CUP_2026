"""Decompose the measured SWA512 gain over the scored Public model on paired local feeds."""
import json

import numpy as np
import polars as pl

from . import check
from .. import after_fullft, collect, evaluate as averages
from ... import evaluate as ev, seed_pool
from ...grouped_adaptation.swa_source import profiles
from ....sequential_transducer.stage import inventory
from .....late_interaction.objective import fixed_category_slots


def category_contributions(keys, data, scores):
    raw = pl.read_parquet(list(inventory("val").values()), columns=["feed_id","item_id","category_id"])
    raw = raw.explode(["item_id","category_id"]).sort(ev.KEY)
    if not raw.select(ev.KEY).cast(keys.schema).equals(keys) or raw["category_id"].null_count():
        raise ValueError("Category data differs from the validation menu")
    categories = np.unique(raw["category_id"].to_numpy(), return_inverse=True)[1] + 1
    feed, item, labels = (data[k] for k in ("f","i","y"))
    offsets = data["off"]
    sizes = np.diff(offsets)
    descending = np.repeat(offsets[1:], sizes) - np.arange(len(feed))
    ordinal = {}
    ties = {}
    for name, values in scores.items():
        order = np.lexsort((item, -values, feed))
        ordinal[name] = np.empty(len(order), np.int32)
        ordinal[name][order] = descending
        ties[name] = int(((feed[order][1:] == feed[order][:-1]) & (values[order][1:] == values[order][:-1])).sum())
    old, new = ordinal["parent"], ordinal["candidate"]
    within = fixed_category_slots(feed, item, categories, old, new)
    across = fixed_category_slots(feed, item, categories, new, old)
    metric = {name:ev.assess(value, feed, item, labels, ev.official_scorer())["ndcg"]
              for name, value in dict(old=old, within=within, across=across, both=new).items()}
    sections = {}
    for wave in ("early","late"):
        values = {name:float(nd[data[wave]].mean()) for name,nd in metric.items()}
        within_effect = ((values["within"]-values["old"]) + (values["both"]-values["across"]))*.5
        across_effect = ((values["across"]-values["old"]) + (values["both"]-values["within"]))*.5
        np.testing.assert_allclose(within_effect+across_effect, values["both"]-values["old"], atol=1e-14)
        sections[wave] = dict(**values, within_effect=within_effect, category_slot_effect=across_effect)
    return dict(waves=sections, adjacent_score_ties_across_official_val=ties,
                tie_rule="Deterministic item ID for counterfactual slots; compare actual endpoints separately.")


def main():
    with np.load(ev.DATA) as saved:
        data = dict(saved)
    keys, offsets, raw, _, receipt = profiles("val")
    np.testing.assert_array_equal(data["f"], keys["feed_id"].to_numpy())
    np.testing.assert_array_equal(data["i"], keys["item_id"].to_numpy())
    parent_card = json.loads((ev.kernel.HERE / "submission.json").read_text())
    parent = ev.parent_validation(data, parent_card)
    candidate = after_fullft.half(parent, averages.raw_model(raw, "mean", "pool", offsets), offsets)
    scores = check.compute_by_feed(data, candidate, parent)
    _, test_offsets = seed_pool.canonical("test")
    counts = np.bincount(check.length_group(np.diff(test_offsets)), minlength=len(check.SEGMENTS))
    groups = check.length_group(np.diff(offsets))
    sections = {w:check.analyze(scores, data[w], groups, counts / counts.sum()) for w in ("early", "late")}
    sections["pooled"] = check.analyze(scores, data["early"] | data["late"], groups, counts / counts.sum())
    reference = json.loads((collect.HERE / "mean512-vs-public-kernel.json").read_text())
    for wave, expected in reference["chronological_waves"].items():
        measured = sections[wave]["observed"]
        for key in ("delta", "top1_helped", "top1_hurt", "feeds"):
            np.testing.assert_allclose(measured[key], expected[key], atol=1e-12, rtol=0)
    assert reference["reference_test_sha"] == ev.PARENT_SHA
    result = dict(waves=sections, official_test_feeds_by_length=dict(zip(check.SEGMENTS, map(int, counts))),
                  scored_parent_public=ev.PUBLIC, parent_sha=ev.PARENT_SHA,
                  issued_sha=receipt["files_sha256"]["submission"], template_sha=ev.sha(ev.TEMPLATE),
                  category_order=category_contributions(keys,data,dict(parent=parent,candidate=candidate)),
                  method="Position bands partition NDCG by where positives land. Test lengths only reweight observed "
                         "within-bin local differences. The Public subset and its labels are unknown.")
    ev.write_report(check.HERE / "issued512.json", result)
    for name, values in sections.items():
        print(name, values["at_test_length_mix"]["delta"], values["observed"]["ndcg_position_contributions"])


if __name__ == "__main__":
    main()
