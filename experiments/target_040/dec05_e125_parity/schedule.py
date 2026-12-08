"""Measure true feed weights and train recipe differences on the same bounded roster."""

import numpy as np
from avito_ranker.data.flatten import read_feeds, read_flat, rows_of_feeds
from avito_ranker.data.loader import plan_batches
from ..fdx_pilot.train import training_indices
from .archive import archive, save, OUT

SEED = 1204


def assigned(groups, n):
    inv = np.zeros(n, "f8")
    for batch in groups:
        inv[batch] = 1 / len(batch)
    if not (inv > 0).all():
        raise ValueError("Missing batch owner")
    return inv


def main():
    data, nn, cfg, _ = archive()
    t = read_feeds("train")
    ix = training_indices(len(t), 630242, 20261202)[:630241]
    n = t["M"].to_numpy()[ix].astype("i8")
    banned = np.unique(
        np.r_[
            read_feeds("val")["user_id"].to_numpy(),
            read_feeds("test")["user_id"].to_numpy(),
        ]
    )
    mask = ~np.isin(t["user_id"].to_numpy()[ix], banned[banned > 0])
    archive_kept = data.stable_hash(t["feed_id"].to_numpy()) < cfg["train_frac"]
    seed = 55143
    source_rows = np.sort(
        np.random.default_rng(seed).choice(np.flatnonzero(mask), 4096, replace=False)
    )
    five = np.digitize(n, [33, 65, 129, 193])
    positive = np.empty(len(ix), "i4")
    mass = np.empty(len(ix), "f4")
    oy = t["cand_off"].to_numpy()[ix]
    y = read_flat("train", "cand_target")
    pos = read_flat("train", "cand_pos")
    for j in range(0, len(ix), 2048):
        m = n[j : j + 2048]
        rr = rows_of_feeds(oy[j : j + 2048], m)
        positive[j : j + len(m)] = np.add.reduceat(y[rr], m.cumsum() - m)
        mass[j : j + len(m)] = np.add.reduceat(
            1 / (1 + pos[rr].astype("f4").clip(0)), m.cumsum() - m
        )
    rng = np.random.default_rng(SEED)
    common = plan_batches(n, np.arange(len(n)), 8192, 128, True, rng)
    native = nn.TokenBatches(
        np.minimum(n, cfg["cand_cap"]), cfg["tokens"], seed=cfg["seed"]
    )._batches()
    ours, orig = assigned(common, len(ix)), assigned(native, len(ix))
    share = {}
    for i, name in enumerate(("1-32", "33-64", "65-128", "129-192", "193+")):
        m = five == i
        share[name] = dict(
            feeds=int(m.sum()),
            archive_mass=float(orig[m].sum() / orig.sum()),
            adapter_mass=float(ours[m].sum() / ours.sum()),
            normalized_per_feed_ratio=float(
                (orig[m].sum() / orig.sum()) / (ours[m].sum() / ours.sum())
            ),
        )
    np.savez(
        OUT / "sample.npz",
        fidx=ix[source_rows],
        current=(ours / ours.mean())[source_rows],
        original=(orig / orig.mean())[source_rows],
    )

    def desc(b):
        x = [len(j) for j in b]
        return dict(
            steps_per_epoch=len(b),
            five_epoch_steps=len(b) * 5,
            feeds_per_update=np.quantile(x, [0, 0.1, 0.5, 0.9, 1]).tolist(),
        )

    ratios = orig / orig.mean() / (ours / ours.mean())
    rec = dict(
        common_roster_feeds=len(ix),
        known_eval_buyer_overlap_in_base_roster=int((~mask).sum()),
        archive_50pct_feeds_before_click_filter=int(archive_kept.sum()),
        archive_50pct_overlap_with_common_roster=int(archive_kept[ix].sum()),
        no_click_feeds=int((positive == 0).sum()),
        without_replacement_sample=len(source_rows),
        source_only_sample_seed=seed,
        clicks_per_slate_quantiles=np.quantile(
            positive, [0, 0.25, 0.5, 0.75, 1]
        ).tolist(),
        uncapped_slates_with_inverse_pos_mass_below_one=int((mass < 1).sum()),
        candidate_capped_distribution_note="Only uncapped inverse-position mass measured here; original softmax normalizes fractional targets exactly. Adapter mean_listwise_loss clamps sums below one.",
        official=desc(native),
        adapter=desc(common),
        size_bands=share,
        normalized_per_feed_ratio_quantiles=np.quantile(
            ratios, [0.01, 0.1, 0.5, 0.9, 0.99]
        ).tolist(),
        exact_agreements=dict(
            architecture=True,
            click_loss="Mean click normalized per slate",
            aux_weight=0.3,
            aux_target="Original 1/(1+pos) with exact normalization within the feed",
            positive_only_impact_on_common=0,
            epochs=5,
            history=256,
            cap=128,
            adamw_lr=0.001,
            weight_decay=0.0001,
            clip=1.0,
            warmup_steps=200,
        ),
        differences=dict(
            source_roster="Original hashes raw feed_id with cutoff 0.5. Current common roster uses fixed sampled time blocks, cutoff 0.2.",
            scheduler="Archive uses min((step+1)/200,0.5*(1+cos(pi*step/total))) to zero; common uses warmup product and cosine with floor 0.12.",
            precision="Original trains FP16 + GradScaler, evaluates FP32. Adapter trains BF16 and evaluates BF16 with only last relevance layer always FP32.",
            original_checkpoint="Checks every half-epoch on all val and restores max val score. Our clean alternative chooses among saved full epochs on earlier waves.",
            eval_tokens="50000 original, 8192/128 current, all candidates ranked in both.",
        ),
    )
    save("schedule.json", rec)
    print(rec, flush=True)


if __name__ == "__main__":
    main()
