"""Adapt only the traffic-domain vector of a frozen FDX using a single supervised update."""
import json
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch
from avito_ranker.data.loader import load_split
from avito_ranker.metrics import ndcg_per_feed
from avito_ranker.model import Ranker
from avito_ranker.model.config import RankerConfig
from avito_ranker.training.finetune import user_folds
from avito_ranker.training.predict import predict

from .. import validation
from ..dec04_ensemble.mixer import C, HOST, layout
from ..dec04_readout.ridge import zscore
from ..fdx_pilot import blend, verify
from ..fdx_pilot.adapt import temporal_split

OUT = HOST / "dec05_domain_vector"
BASE = HOST / "dec05_gradient/e125"
RADII = (0., .25, 1., 2.)
ARMS = ("actual", "rotated")


class DomainRanker(Ranker):
    """A distinct differentiable domain vector for every feed in a training batch."""
    perturbation = None

    def _domain_vector(self, batch):
        source = super()._domain_vector(batch)
        return source if self.perturbation is None else source + self.perturbation[:, None, :]


def gradients(model, data, path):
    if path.exists():
        return np.load(path)
    rng = np.random.default_rng(591031)
    # Rotate labels only over real slots. Positives and slate-level click counts are preserved.
    shifts = (rng.random(data.n_feeds) * np.maximum(data.feed_sizes - 1, 0)).astype("i8") + 1
    result = np.empty((2, data.n_feeds, model.config.d_model), "f4")
    for i, ids in enumerate(data.plan_batches(np.arange(data.n_feeds), 4096, 48)):
        b = data.gather(ids)
        model.perturbation = torch.zeros((len(ids), model.config.d_model), requires_grad=True)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            scores = model(b)
        logp = scores.masked_fill(~b.candidate_mask, -1e4).log_softmax(1)
        slots = torch.arange(scores.shape[1])[None, :]
        ix = (slots + torch.from_numpy(shifts[ids])[:, None]) % b.candidate_mask.sum(1, keepdim=True)
        rotated = b.target.gather(1, ix) * b.candidate_mask
        torch.testing.assert_close(rotated.sum(1), b.target.sum(1))
        for arm, labels in enumerate((b.target, rotated)):
            loss = -(logp * labels).sum(1) / labels.sum(1).clamp_min(1)
            result[arm, ids] = torch.autograd.grad(loss.sum(), model.perturbation, retain_graph=arm == 0)[0].numpy()
        model.perturbation = None
        if i % 100 == 0:
            print("gradients", i, flush=True)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite domain derivatives")
    np.save(path, result)
    return result


def direction(g, fit, scale):
    # Empirical diagonal Fisher preconditioning limits amplification of poorly observed coordinates.
    a = g[fit].astype("f8")
    rms = np.sqrt(np.mean(a*a, axis=0))
    step = -a.mean(axis=0) / np.maximum(rms, .1 * rms.mean())
    return torch.from_numpy((scale * step / max(np.linalg.norm(step), 1e-8)).astype("f4"))[None, :]


def finish_unchanged(result):
    table, _, _, group = layout("val")
    keys = np.column_stack((table["feed_id"].to_numpy()[group], np.load(blend.FLAT/"val/cand_item_id.npy")))
    frame = verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), table, group, keys)
    scorer, signature = validation.organizer_scorer(C/"baseline.zip")
    if result["organizer"] != signature:
        raise ValueError("Different organizer scorer")
    scores = np.load(BASE/"historical-oof.npy")
    result["oof"] = float(scorer(frame.select("feed_id","target").with_columns(pl.Series("score", scores)))["ndcg"])
    result["selected_submission"] = str(BASE/"historical-submission.parquet")
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    if (OUT/"temporal.json").exists():
        existing = json.loads((OUT/"temporal.json").read_text())
        if not existing["radius"]["actual"]:
            finish_unchanged(existing)
            return
    cp = torch.load(C / "fdx-pilot-all/fdx.pt", weights_only=True, map_location="cpu")
    cfg = RankerConfig.from_dict(cp["config"])
    model = DomainRanker(cfg).eval().requires_grad_(False)
    model.load_state_dict(cp["model"])
    scale = float(torch.linalg.vector_norm(model.domain.weight[1]-model.domain.weight[0]))
    val = load_split("val", cfg.view, "cpu", cp["max_history"])
    g = gradients(model, val, OUT / "val-domain-gradients.npy")
    table, off, n, rows = layout("val")
    np.testing.assert_array_equal(n, val.feed_sizes)
    users, f = (table[c].to_numpy() for c in ("user_id", "feed_id"))
    _, fit, waves = temporal_split()
    test_users = layout("test")[0]["user_id"].to_numpy()
    banned = np.union1d(users[waves["late"] & (users > 0)], test_users[test_users > 0])
    early = waves["early"] & ~np.isin(users, banned)
    keys = np.column_stack((f[rows], np.load(blend.FLAT / "val/cand_item_id.npy")))
    valid = verify.validation_frame(SimpleNamespace(raw=blend.TEMPLATE.parent, flat=blend.FLAT), table, rows, keys)
    scorer, signature = validation.organizer_scorer(C / "baseline.zip")
    def infer(data, ids, delta=None):
        model.perturbation = delta
        try:
            return predict(model, data, ids, max_candidates=4096, max_feeds=48)
        finally:
            model.perturbation = None
    base = infer(val, None)
    anchor = zscore(np.load(BASE / "historical-temporal.npy"), n)
    def corrected(raw, ids, origin, control, sizes):
        mask = np.repeat(ids, sizes)
        return control[mask] + zscore(raw[mask], sizes[ids]) - zscore(origin[mask], sizes[ids])
    def metric(scores, mask):
        sizes = n[mask]
        per = ndcg_per_feed(scores, val.targets[mask[rows]], sizes.cumsum()-sizes, sizes)
        return per
    dirs = [direction(gi, fit, scale) for gi in g]
    weights, early_curve = {}, {}
    for i, arm in enumerate(ARMS):
        candidates = {}
        for rad in RADII:
            v = infer(val, np.flatnonzero(early), rad*dirs[i]) if rad else base
            scores = corrected(v, early, base, anchor, n) if rad else anchor[early[rows]]
            candidates[rad] = float(metric(scores, early).mean())
        weights[arm] = max(candidates, key=candidates.get)
        early_curve[arm] = candidates
    result = dict(domain_distance=scale, gradient_feeds=len(n), fit_feeds=len(fit), early_feeds=int(early.sum()),
                  radius=weights, early=early_curve, organizer=signature, scores={})
    (OUT / "early-selection.json").write_text(json.dumps(result, indent=2)+"\n")
    late = waves["late"]
    control = metric(anchor[late[rows]], late)
    active = np.flatnonzero(late)
    for i, arm in enumerate(ARMS):
        # Also evaluate radius 1 for both arms even if early selects the unchanged anchor.
        result["scores"][arm] = {}
        for rad in sorted({1., weights[arm]}):
            v = infer(val, active, rad*dirs[i]) if rad else base
            scores = corrected(v, late, base, anchor, n) if rad else anchor[late[rows]]
            per = metric(scores, late)
            frame = valid.select("feed_id","target").filter(late[rows]).with_columns(pl.Series("score", scores))
            official = float(scorer(frame)["ndcg"])
            np.testing.assert_allclose(official, per.mean(), atol=1e-10, rtol=0)
            result["scores"][arm][rad] = dict(late=official, paired=blend.pair(per, control, users[late], f[late]))
    (OUT / "temporal.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(result["radius"], result["scores"], flush=True)
    if not weights["actual"]:
        finish_unchanged(result)
        return
    # Freeze the earlier-selected real-label radius for all five OOF folds and for test.
    rad = weights["actual"]
    oof = np.full(len(base), np.nan, "f4")
    oof_anchor = zscore(np.load(BASE / "historical-oof.npy"), n)
    test = load_split("test", cfg.view, "cpu", cp["max_history"])
    test_base = infer(test, None)
    test_sum = np.zeros_like(test_base)
    for i, (tr, he) in enumerate(user_folds(users, 5)):
        tr = tr[~np.isin(users[tr], test_users[test_users>0])]
        step = rad*direction(g[0], tr, scale)
        v = infer(val, he, step)
        mask = np.zeros(len(n), bool)
        mask[he] = True
        oof[mask[rows]] = corrected(v, mask, base, oof_anchor, n)
        test_sum += zscore(infer(test, None, step), test.feed_sizes)/5
        print("fold", i+1, flush=True)
    result["oof"] = float(scorer(valid.select("feed_id","target").with_columns(pl.Series("score",oof)))["ndcg"])
    scores = zscore(np.load(BASE / "historical-test.npy"),test.feed_sizes) + test_sum - zscore(test_base,test.feed_sizes)
    tt, _, _, tg = layout("test")
    test_keys = np.column_stack((tt["feed_id"].to_numpy()[tg], np.load(blend.FLAT / "test/cand_item_id.npy")))
    result["submission"] = blend.serialize_submission(OUT/"submission.parquet", scores, test_keys, blend.TEMPLATE)
    (OUT/"results.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
