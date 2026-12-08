"""Independently check keys, source tickets, analytic pair baseline and exact set exclusion."""

import json
import numpy as np
import polars as pl
from .model import torch, F, SetRanker
from .data import HERE, WORK, FILES, RAW_VAL, CUT, NX, NH, NM, NQ
from .source import source, batch, rival, SEED


def verify_roster(ro, D):
    from ..exact_covisits.release.features import TEST

    valid_users = (
        pl.concat(
            [
                pl.scan_parquet(str(p / "*.parquet")).select("user_id")
                for p in (RAW_VAL / "impressions", TEST)
            ]
        )
        .unique()
        .collect()["user_id"]
        .to_numpy()
    )
    assert not np.intersect1d(ro["user_id"].to_numpy(), valid_users).size
    fit = ro["timestamp"].to_numpy() <= CUT
    idx = D["idx"]
    aux = D["aux"]
    cat = D["cat"]
    rng = np.random.default_rng(7124)
    loc = np.sort(rng.choice(len(ro), 384, replace=False))
    ticket = ro["feed_id"].to_numpy()[loc]
    read = (
        pl.scan_parquet(FILES)
        .filter(pl.col("feed_id").is_in(pl.Series(ticket).implode()))
        .select("feed_id", "item_id__embedding_idx", "target", "pos", "category_id")
        .sort("feed_id")
        .collect()
    )
    np.testing.assert_array_equal(ticket, read["feed_id"].to_numpy())
    supervised = 0
    hidden = 0
    for j, k in enumerate(loc):
        ix, y, pos, cc = [
            np.asarray(read[col][j])
            for col in ["item_id__embedding_idx", "target", "pos", "category_id"]
        ]
        a = idx[k, :NX]
        z = idx[k, NX + NH : NX + NH + NM]
        q = idx[k, -NQ:]
        valid = cat[k, -NQ:] >= -1
        assert (
            not np.intersect1d(a[a >= 0], z[z >= 0]).size
            and not np.intersect1d(a[a >= 0], q[q >= 0]).size
        )
        assert np.isin(z[z >= 0], ix).all()
        hidden += (z >= 0).sum()
        for t in np.flatnonzero(valid):
            match = (aux[k, t] == pos) & (q[t] == ix) & (cat[k, -NQ + t] == cc)
            assert match.sum() == 1 and y[match][0] == int(t == 0)
            supervised += 1
    return dict(
        source_checked=len(read),
        chosen_alternatives=int(supervised),
        hidden_vectors=int(hidden),
        source_train=int(fit.sum()),
        source_action_eligible=int(
            (fit & (cat[:, -NQ] >= -1) & (cat[:, -NQ + 1] >= -1)).sum()
        ),
        source_hold_pool=int((~fit).sum()),
        official_user_overlap=0,
    )


def cosine_scores(q, qmask, x, xmask):
    sim = torch.einsum("bnd,bkd->bnk", q, x)
    w = xmask.float()
    val = 0.18 * torch.log(
        (
            (torch.exp(sim / 0.18) * w[:, None, :]).sum(-1)
            / w.sum(1, keepdim=True).clamp_min(1)
        ).clamp_min(1e-5)
    )
    return torch.where(w.sum(1, keepdim=True) > 0, val, 0.0) * qmask


@torch.inference_mode()
def probe(ro, D):
    z = np.flatnonzero(ro["timestamp"].to_numpy() > CUT)
    held = np.random.default_rng(SEED).permutation(z)[:18432]
    seed = SEED + 8
    order = np.random.default_rng(seed).permutation(held)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    meter = np.zeros(4, "i8")
    for k in range(0, len(order), 384):
        a = batch(D, order[k : k + 384])
        v, c, idx = [a[n] for n in ["v", "cat", "idx"]]
        B = len(c)
        h = slice(NX, NX + NH)
        m = slice(NX + NH, NX + NH + NM)
        x = F.normalize(v[:, :NX].float(), dim=-1)
        y = F.normalize(v[:, m].float(), dim=-1)
        hist = F.normalize(v[:, h].float(), dim=-1)
        cat = c[:, m]
        owners = torch.arange(B, device=c.device)[:, None].expand(-1, NM).flatten()
        p, ok = rival(cat, owners, gen)
        valid = ok.reshape_as(cat) & (
            idx[:, m] != idx[:, m].reshape(-1)[p].reshape_as(cat)
        )
        alt = y.reshape(-1, 128)[p].reshape_as(y)

        def measures(q):
            return cosine_scores(
                q, cat >= -1, x, c[:, :NX] >= -1
            ) + 0.5 * cosine_scores(q, cat >= -1, hist, c[:, h] >= -1)

        genuine = measures(y)
        other = measures(alt)
        counts = torch.zeros((B, 80), device=c.device)
        counts.scatter_add_(
            1, (c[:, :NX].long() + 2).clamp(0, 79), (c[:, :NX] >= -1).float()
        )
        ph, accept = rival(counts.argmax(1), torch.arange(B, device=c.device), gen)
        nonempty = (c[:, h] >= -1).any(1)
        use = accept & nonempty & nonempty[ph] & (cat >= -1).any(1)
        ours = cosine_scores(y, cat >= -1, hist, c[:, h] >= -1).sum(1)
        theirs = cosine_scores(y, cat >= -1, hist[ph], c[:, h][ph] >= -1).sum(1)
        torch.rand(genuine.shape, device=c.device, generator=gen)
        torch.rand(ours.shape, device=c.device, generator=gen)
        meter += np.array(
            [
                ((genuine > other) & valid).sum().item(),
                valid.sum().item(),
                ((ours > theirs) & use).sum().item(),
                use.sum().item(),
            ]
        )
    return dict(
        pairs=int(meter[1]),
        pair_accuracy=float(meter[0] / meter[1]),
        histories=int(meter[3]),
        history_accuracy=float(meter[2] / meter[3]),
    )


@torch.inference_mode()
def invariance():
    m = SetRanker().cpu().eval()
    m.load_state_dict(
        torch.load(WORK / "real-action.pt", weights_only=True, map_location="cpu")
    )
    torch.manual_seed(17)
    v = torch.randint(-100, 100, (3, 21, 128))
    c = torch.randint(0, 55, (3, 21))
    h = torch.randint(-100, 100, (3, 24, 128))
    hc = torch.randint(0, 55, (3, 24))
    ha = torch.randint(0, 10, (3, 24))
    u = torch.randint(-100, 100, (3, 128))
    c[:, -2:] = -2

    def calculate(v, c):
        x, s, hs, b = m.structures(v, c, h, hc, ha, u)
        return m.score(x, s, hs, b, True, True)

    actual = calculate(v, c)
    perm = torch.randperm(21)
    new = calculate(v[:, perm], c[:, perm])
    err = float((new - actual[:, perm]).abs().max())
    assert err < 3e-5
    corrected = []
    for i in range(19):
        new_c = c.clone()
        new_c[:, i] = -2
        x, s, hs, b = m.structures(v, new_c, h, hc, ha, u)
        q = m.tokens(v[:, i : i + 1], c[:, i : i + 1])
        one = m.score(q, s, hs, b, True)
        corrected.append(one)
    diff = float((torch.cat(corrected, 1) - actual[:, :19]).abs().max())
    assert diff < 3e-5
    return dict(
        candidate_permutation_error=err, leave_one_out_vs_explicit_deletion=diff
    )


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    ro, D = source()
    z = dict(source=verify_roster(ro, D), raw=probe(ro, D), invariance=invariance())
    (HERE / "audit.json").write_text(json.dumps(z, indent=2) + "\n")
    print(z)
