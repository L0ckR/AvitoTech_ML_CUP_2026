"""Verify public artifact identity and compare observed directions across fixed feed sets."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path

import numpy as np
import polars as pl

from verify_remote import HERE, RECEIPTS, ROOT

E = "experiments/target_039"
L = E + "/large_signal_search"
G = E + "/position_permutation/refit/gate120"
C = L + "/choice_expert/release"
V = L + "/exact_covisits/recent"
S = "solution/sid-prefix-pilot-20261118"
N = "solution/sid-next-item-20261118"
D = "solution/target-039-depth/long-feeds/manifest.json"
WAVES = ("early", "late")
IDS = ("r02", "sid_prefix", "sid_next", "sid_51_119", "depth_120", "refit", "selected", "choice", "covisits")


def load(path):
    return json.loads((ROOT / path).read_text())


def digest(path):
    with (ROOT / path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def close(a, b):
    np.testing.assert_allclose(a, b, rtol=0, atol=3e-13)


def table(path):
    t = pl.read_parquet(ROOT / path).sort("feed_id")
    assert t["feed_id"].n_unique() == t.height == 6880 and t["tuning"].sum() == 2069
    return t


def means(t, col):
    score = t[col].to_numpy() if isinstance(col, str) else col
    early = t["tuning"].to_numpy()
    return [float(score[mask].mean()) for mask in (early, ~early)]


def recompute_r02():
    raw = pl.read_parquet(ROOT / "solution/history-neural-fulltrain-r02/ensemble-validation.parquet")
    ordered = raw.sort(["feed_id", "score", "target"], descending=[False, True, False])
    f, y = ordered["feed_id"].to_numpy(), ordered["target"].to_numpy()
    starts = np.r_[0, np.flatnonzero(f[1:] != f[:-1]) + 1]
    length = np.diff(np.r_[starts, len(y)])
    pos = np.arange(len(y)) - np.repeat(starts, length)
    discount = 1 / np.log2(np.arange(length.max()) + 2)
    dcg = np.add.reduceat(y * discount[pos], starts)
    idcg = np.r_[0, discount.cumsum()][np.add.reduceat(y.astype(int), starts)]
    score = np.divide(dcg, idcg, out=np.ones_like(dcg), where=idcg > 0)
    return f[starts], score


def transition(a, b):
    d = [y - x for x, y in zip(a["offline"], b["offline"])]
    p = Decimal(b["public"]) - Decimal(a["public"])
    return dict(previous=a["id"], current=b["id"], public_delta=str(p), offline_delta=d,
                both_agree=bool(all(np.sign(x) == (1 if p > 0 else -1 if p < 0 else 0) for x in d)),
                both_offline_positive=all(x > 0 for x in d),
                both_checkpoints_exact=a["exact"] and b["exact"])


def counts(edges):
    def stats(group):
        return {"comparisons": len(group), "agree": sum(e["both_agree"] for e in group),
                "both_offline_positive": sum(e["both_offline_positive"] for e in group)}
    return {"all": stats(edges), "same_checkpoints": stats([e for e in edges if e["both_checkpoints_exact"]])}


def main():
    sid = table(S + "/per_feed.parquet")
    nxt = table(N + "/per_feed.parquet")
    gate = table(G + "/per_feed.parquet")
    for t in (nxt, gate):
        assert sid.select("feed_id","tuning").equals(t.select("feed_id","tuning"))
    raw_feed, raw_r02 = recompute_r02()
    np.testing.assert_array_equal(raw_feed, sid["feed_id"].to_numpy())
    close(raw_r02, sid["r02_ndcg"])
    close(raw_r02, nxt["r02"])
    close(nxt["deployment_behavioral"], gate["sid_branch"])
    selected_sid = np.where(gate["size"].is_between(51,119), nxt["deployment_behavioral"], raw_r02)
    close(selected_sid, gate["predecessor"])

    depth = load(D)
    estimates = depth["validation"]["estimates_vs_incumbent"]["depth2"]
    close(means(gate, selected_sid), [estimates[w]["baseline_ndcg"] for w in ("tuning","late")])
    expert = load(C + "/equal-42-666.json")
    choice_manifest = load(C + "/submission.json")
    assert choice_manifest["validation_ensemble_sha256"] == expert["input_sha256"]
    assert choice_manifest["weights"] == expert["weights"]["personal_vs_intrinsic"]
    cov = load(V + "/submission.json")
    choice = [expert["waves"][w]["metrics"]["add_personal_vs_intrinsic"]["ndcg"] for w in WAVES]
    close(choice, [cov["waves"][w]["choice_release"]["all"]["baseline"] for w in WAVES])
    close(means(gate,"temporal_gate"), [cov["waves"][w]["public_predecessor"]["all"]["baseline"] for w in WAVES])
    refit_overlap = load(G + "/results.json")["published_full_refit_validation_overlap"]
    assert all(x["held_feeds_used_in_fit"] == 6880 for x in refit_overlap.values())

    offline = [means(sid, raw_r02), means(sid,"deployment_semantic_ndcg"), means(nxt,"deployment_behavioral"),
               means(gate,selected_sid), [estimates[w]["candidate_ndcg"] for w in ("tuning","late")],
               means(gate,"temporal_incumbent"),means(gate,"temporal_gate"), choice,
               [cov["waves"][w]["choice_release"]["all"]["ndcg"] for w in WAVES]]
    proof = [S+"/report.json", S+"/experimental/manifest.json", N+"/verification.json",
             N+"/segments/51-119/manifest.json", D, G+"/temporal_training.json", G+"/results.json",
             C+"/equal-42-666.json",V+"/submission.json"]
    remote_path = HERE / "remote-sha256.json"
    remote = json.loads(remote_path.read_text()) if remote_path.exists() else {}
    rows = []
    for i, (name, path) in enumerate(zip(IDS, RECEIPTS)):
        r = load(path)
        assert r["status"] == "Success"
        f = Path(r.get("local_artifact", N + "/" + r["filename"] if name == "sid_next"
                       else str(Path(path).parent / r["filename"])))
        sha = digest(f)
        expected = (load(N + "/verification.json")["test"]["candidate_sha256"] if name == "sid_next" else r["local_sha256"])
        assert sha == expected
        if remote:
            assert remote[r["filename"]] == sha
        rows.append(dict(id=name, public=str(r["public_ndcg"]), offline=offline[i], exact=i < 5,
                         receipt=path, url=r["ods_file"], local_file=str(f), sha256=sha,
                         remote_verified=(remote.get(r["filename"]) == sha or r.get("ods_file_sha256") == sha),
                         offline_evidence=proof[i]))
    hashes = dict(zip(IDS, [x["sha256"] for x in rows]))
    assert load(S + "/report.json")["r02_hashes"] == {
        "ensemble-validation.parquet": digest("solution/history-neural-fulltrain-r02/ensemble-validation.parquet"),
        "submission-ensemble.parquet": hashes["r02"]}
    assert load(S + "/verification.json")["per_feed_sha256"] == digest(S + "/per_feed.parquet")
    assert load(S + "/experimental/manifest.json")["file_sha256"] == hashes["sid_prefix"]
    seg = load(N + "/segments/51-119/manifest.json")
    assert seg["source_sha256"] == {"r02":hashes["r02"],"sid_blend":hashes["sid_next"]} and seg["sha256"] == hashes["sid_51_119"]
    assert depth["source_sha256"]["incumbent"] == hashes["sid_51_119"] and depth["sha256"] == hashes["depth_120"]
    assert load(G + "/submission.json")["incumbent_sha256"] == hashes["refit"]
    assert choice_manifest["incumbent_sha256"] == hashes["selected"] and choice_manifest["sha256"] == hashes["choice"]
    assert cov["sha256"] == hashes["covisits"]
    adjacent = [transition(a,b) for a,b in zip(rows, rows[1:])]
    best = rows[0]
    versus_best = []
    for b in rows[1:]:
        versus_best.append(transition(best, b))
        if Decimal(b["public"]) > Decimal(best["public"]):
            best = b
    records = [e for e in versus_best if Decimal(e["public_delta"]) > 0]
    reserve = json.loads((HERE.parent / "validation.json").read_text())
    assert reserve["parent_sha"] == hashes["covisits"]
    report = dict(wave_sizes=[2069,4811], same_checkpoint_prefix=5,
                  scope="All nine named Success receipts in the supplied chronology; unnamed previous 0.353376969573916 is outside the comparisons.",
                  full_refit_fit_overlap=refit_overlap, artifacts=rows, adjacent=adjacent, vs_prior_best=versus_best,
                  counts={"adjacent":counts(adjacent), "vs_prior_best":counts(versus_best),
                          "among_actual_new_records":counts(records)}, reserve_public=None,
                  reserve_delta=[reserve["waves"][w]["compared_with"]["base"]["delta"] for w in WAVES])
    (HERE / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["counts"], indent=2))


if __name__ == "__main__":
    main()
