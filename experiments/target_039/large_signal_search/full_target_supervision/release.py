"""Apply the measured expanded-minus-small delta only to long slates of the scored incumbent."""

import json
import tempfile
from pathlib import Path
import numpy as np
import polars as pl

from evaluate import write_submission
from .run import HERE, KEYS
from .test_fit import RELEASE
from ..order_selected_r02.data import digest, write
from ..order_selected_r02.evaluate import mapped, order, comb
from ..choice_expert.evaluate import centered
from ..exact_covisits.release.submit import reconstruct_choice, verified_frame, choice
from ..exact_covisits.recent.release import OUT as BASE_FILE, HERE as COV, apply
from ..exact_covisits.recent.evaluate import arrays

OUT = HERE / "submission-full-randomized-dose-120plus.parquet"


def local_rank(x):
    ordered = np.argsort(-x.astype("f8"), kind="stable")
    result = np.empty(len(x), "i4")
    result[ordered] = np.arange(len(x), 0, -1)
    return result


def main():
    k, base_choice, st, n, choice_card = reconstruct_choice()
    frame = verified_frame
    cov_card = json.loads((COV / "submission.json").read_text())
    real = frame(BASE_FILE, cov_card["sha256"], k, ["score"])["score"].to_numpy()
    f, i = [k[v].to_numpy() for v in KEYS]
    covk, old, recent = arrays("test")
    assert covk.cast(k.schema).equals(k)
    w = choice_card["weights"]
    cw = cov_card["calibration"]
    np.testing.assert_array_equal(apply(base_choice, old, recent, f, cw), real)
    source = json.loads((choice.GATE / "public-result.json").read_text())
    prior = frame(
        choice.ROOT / source["local_artifact"],
        choice_card["incumbent_sha256"],
        k,
        ["score"],
    )["score"].to_numpy()
    native = np.mean(
        [
            frame(
                choice.R02 / f"seed-{s}/submission.parquet",
                choice_card["original_r02_test_sha256"][str(s)],
                k,
                ["score"],
            )["score"]
            .to_numpy()
            .astype("f8")
            for s in (42, 666, 2026)
        ],
        axis=0,
    )
    base_anchor = mapped(f, i, prior, native)
    expert = [
        frame(
            choice.TESTS[s], choice_card["inputs"][str(s)], k, ["direct", "intrinsic"]
        )
        for s in (42, 666)
    ]
    personal = np.mean(
        [x["direct"].to_numpy().astype("f8") for x in expert], axis=0
    ) - np.mean([x["intrinsic"].to_numpy().astype("f8") for x in expert], axis=0)
    cpersonal = centered(personal, st, n)
    np.testing.assert_array_equal(
        comb(base_anchor, cpersonal, w, f, old, recent, cw), real
    )
    long = n >= 120
    mask = np.repeat(long, n)
    compact = k.filter(pl.Series(mask))
    training = json.loads((HERE / "test-training.json").read_text())
    testkeys = RELEASE / "keys.parquet"
    assert digest(testkeys) == training["keys"]
    assert pl.read_parquet(testkeys).cast(k.schema).equals(compact)
    cf, ci = [compact[a].to_numpy() for a in KEYS]
    common_path = RELEASE / "common-2026.npy"
    assert digest(common_path) == training["common2026"]["ranks"]
    common = np.load(common_path)
    smap = {}
    arr = {}
    for arm in ["small", "large"]:
        branches = []
        for s in (42, 666):
            tag = f"{arm}-{s}"
            path = RELEASE / (tag + ".npy")
            assert digest(path) == training["models"][tag]["prediction"]
            v = np.load(path)
            assert v.shape == (len(compact),) and np.isfinite(v).all()
            branches.append(v)
        arr[arm] = branches
        rk = order(cf, ci, [*branches, common])
        smap[arm] = mapped(cf, ci, rk, native[mask])
    delta = np.zeros(len(k), "f8")
    delta[mask] = smap["large"] - smap["small"]
    prediction = comb(base_anchor + delta, cpersonal, w, f, old, recent, cw)
    assert np.isfinite(prediction).all()
    np.testing.assert_array_equal(prediction[~mask], real[~mask])
    # Second calculation uses the raw per-seed scores, local stable sorts in item_id order,
    # original expert logits, and the two binary witness arrays. It does not call mapped/order/comb.
    j = 0
    replay = real.copy()
    max_delta_error = 0.0
    for start, size in zip(st[long], n[long]):
        sl = slice(start, start + size)
        local = slice(j, j + size)
        dist = np.sort(native[sl]) + 1e-10 * np.arange(size)
        rr = {}
        for arm in ["small", "large"]:
            a, b = arr[arm]
            rr[arm] = local_rank(
                local_rank(a[local]) + local_rank(b[local]) + common[local].astype("i4")
            )
        check = dist[rr["large"] - 1] - dist[rr["small"] - 1]
        max_delta_error = max(max_delta_error, float(np.max(np.abs(delta[sl] - check))))
        a = dist[prior[sl].astype("i4") - 1]
        q = personal[sl]
        pred = (
            w["base"] * (a - a.mean() + check)
            + w["expert"] * ((q - q.mean()) / w["scale"])
        ).astype("f4")
        mu = cw["coef"]
        scale = cw["scale"]
        o = old[sl].astype("f8")
        r = recent[sl].astype("f8")
        replay[sl] = (
            mu[0] * pred.astype("f8")
            + mu[1] * (o - o.mean()) / scale[0]
            + mu[2] * (r - r.mean()) / scale[1]
        ).astype("f4")
        j += size
    assert j == len(compact) and max_delta_error < 1e-13
    np.testing.assert_allclose(replay, prediction, rtol=0, atol=5e-7)
    from experiments.neural_fulltrain_20261117.compare import ordinal

    got = ordinal(f, i, prediction)
    prev = ordinal(f, i, real)
    np.testing.assert_array_equal(ordinal(f, i, replay), got)
    times = (
        pl.scan_parquet(str((choice.TEMPLATE.parent / "impressions") / "*.parquet"))
        .select("feed_id", "timestamp")
        .sort("feed_id")
        .collect()
    )
    np.testing.assert_array_equal(times["feed_id"].to_numpy(), f[st])
    pub = times["timestamp"].to_numpy() <= 1790497920
    assert pub.sum() == 8580 and (pub & long).sum() == 2954
    perm = got != prev

    def moved(batch):
        changed = np.logical_or.reduceat(perm, st)
        score_diff = np.logical_or.reduceat(prediction != real, st)
        top1a = np.lexsort((i, -prediction, f))[st]
        top1b = np.lexsort((i, -real, f))[st]
        top10a = got > np.repeat(n - 10, n)
        top10b = prev > np.repeat(n - 10, n)
        d10 = np.logical_or.reduceat(top10a != top10b, st)
        return dict(
            feeds=int(batch.sum()),
            changed_scores_feeds=int((batch & score_diff).sum()),
            changed_order_feeds=int((batch & changed).sum()),
            changed_candidate_ranks=int(perm[np.repeat(batch, n)].sum()),
            changed_top1=int((batch & (top1a != top1b)).sum()),
            changed_top10_membership=int((batch & d10).sum()),
        )

    with tempfile.NamedTemporaryFile(dir=HERE, suffix=".tmp", delete=False) as temp:
        tempname = Path(temp.name)
    try:
        write_submission(
            k.with_columns(pl.Series("score", prediction)), choice.TEMPLATE, tempname
        )
        back = pl.read_parquet(tempname)
        template = pl.read_parquet(choice.TEMPLATE)
        assert back.schema == template.schema == choice.SCHEMA and back.select(
            KEYS
        ).equals(template.select(KEYS))
        np.testing.assert_array_equal(back.sort(KEYS)["score"].to_numpy(), prediction)
        tempname.replace(OUT)
    finally:
        if tempname.exists():
            tempname.unlink()
    receipt = dict(
        file=OUT.name,
        sha256=digest(OUT),
        bytes=OUT.stat().st_size,
        base_file=str(BASE_FILE),
        base_sha256=digest(BASE_FILE),
        base_public_ndcg=0.3727161009,
        template_sha256=digest(choice.TEMPLATE),
        rows=len(k),
        feeds=len(st),
        preserved_short_feeds=int((~long).sum()),
        preserved_short_rows=int((~mask).sum()),
        short_scores_bit_identical=True,
        max_abs_independent_delta_error=max_delta_error,
        max_abs_independent_score_error=float(np.max(np.abs(prediction - replay))),
        independently_replayed_ranks=len(k),
        test_train_card_sha256=digest(HERE / "test-training.json"),
        local_metrics_card_sha256=digest(HERE / "results.json"),
        all_long=moved(long),
        public_chronological_long=moved(pub & long),
        all=moved(np.ones(len(st), dtype=bool)),
        nonzero_adjustment_rows=int((delta != 0).sum()),
        independent_score_bit_mismatches=int((prediction != replay).sum()),
        submitted=False,
    )
    write(HERE / "submission.json", receipt)
    print(json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
