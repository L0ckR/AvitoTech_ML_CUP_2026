"""Freeze the published buyer-grouped split, then address it by feed or native shard."""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np


HERE = Path(__file__).resolve().parent
FILE = HERE / "roster.json"
NATIVE = Path("/tmp/avito-sequential-transducer/val")
RAW = Path("/tmp/avito-model-plan/real_val/impressions")
CANONICAL = Path("/tmp/avito-metric-policy/data.npz")
CANONICAL_SHA = "a570840d44d9100d7aed8c1d5080d269abdf5d186fba2de69662c71f87951f82"
REVISION = "aeb69b77d3c23fc5ce05d126a0899a65fe4e7027"
UPSTREAM = f"https://github.com/hivaze/avito-personal-ranking-2026/blob/{REVISION}"
FT_BLOB = "7885cafda3f6b3eb0c959c3a05aa0fb521859c9a"
COUNTS = (14423, 64, 5)


def digest(*columns):
    """SHA-256 of an ordered row-major matrix of little-endian int64 values."""
    data = np.ascontiguousarray(np.column_stack(columns), dtype="<i8")
    return hashlib.sha256(data.tobytes()).hexdigest()


def native_metadata(root):
    blocks = []
    file_names = ("feed", "uid", "timestamp", "size")
    for part in range(COUNTS[1]):
        folder = root / f"{part:03d}"
        fields = [np.load(folder / f"{k}.npy", allow_pickle=False) for k in file_names]
        blocks.append(np.column_stack(fields).astype(np.int64, copy=False))
    native = np.concatenate(blocks)
    if native.shape != (COUNTS[0], 4) or len(np.unique(native[:, 0])) != len(native):
        raise ValueError("Native val feeds have missing rows or duplicate IDs")
    return native, np.cumsum([0, *[len(b) for b in blocks]], dtype=np.int64)


def official_functions(source):
    """Load the two public NumPy/sklearn functions, without importing GPU training."""
    from sklearn.model_selection import GroupKFold

    raw = source.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
    if blob != FT_BLOB:
        raise ValueError("Fine-tune source revision differs from the reviewed Git blob")
    functions = [node for node in ast.parse(raw).body if isinstance(node, ast.FunctionDef)
                 and node.name in ("user_folds", "check_folds")]
    if len(functions) != 2:
        raise ValueError("Missing upstream split functions")
    namespace = {"np": np, "GroupKFold": GroupKFold, "Sequence": Sequence}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    return namespace["user_folds"], namespace["check_folds"]


@dataclass(frozen=True)
class Roster:
    feed: np.ndarray       # Feed ID ascending
    fold: np.ndarray       # Fold ID, aligned to feed
    sha256: str            # SHA-256 of rows (feed ID, fold ID)
    native_fold: np.ndarray
    part_offsets: np.ndarray

    def split(self, k):
        """Return fit/held dictionaries indexed by native part, containing local row IDs."""
        if k not in range(COUNTS[2]):
            raise ValueError("Fold ID must be between 0 and 4")
        fit, held = {}, {}
        for part, (start, end) in enumerate(zip(self.part_offsets, self.part_offsets[1:])):
            mask = self.native_fold[start:end] == k
            fit[part], held[part] = np.flatnonzero(~mask), np.flatnonzero(mask)
        return fit, held


def load_roster(path=FILE, native_root=NATIVE):
    """Read the fixed artifact in the training environment, with only NumPy required."""
    frozen = json.loads(Path(path).read_text())
    native, offsets = native_metadata(native_root)
    if not np.array_equal(np.diff(offsets), frozen["native_shard_feed_counts"]):
        raise ValueError("Native shard sizes changed")
    if digest(*native.T) != frozen["native_metadata_sha256"]:
        raise ValueError("Native shard order or metadata changed")
    feed, user = native[:, 0], native[:, 1]
    order = np.argsort(feed)
    canonical = feed[order]
    fold = np.frombuffer(frozen["fold_id_for_sorted_feed_id"].encode("ascii"), dtype=np.uint8) - ord("0")
    if len(fold) != len(feed) or np.any(fold >= COUNTS[2]):
        raise ValueError("Invalid canonical fold IDs")
    if digest(canonical, fold) != frozen["canonical_feed_fold_sha256"]:
        raise ValueError("Frozen assignments differ from their fingerprint")
    native_fold = np.empty_like(fold)
    native_fold[order] = fold
    for k, row in enumerate(frozen["folds"]):
        keep = native_fold == k
        if (keep.sum() != row["held_feeds"] or digest(np.sort(feed[keep])) != row["held_feed_sha256"]
                or np.intersect1d(user[keep & (user > 0)], user[~keep & (user > 0)]).size):
            raise ValueError(f"Fold {k} changed or shares buyers")
    return Roster(canonical, fold, frozen["canonical_feed_fold_sha256"], native_fold, offsets)


def generate(source, destination):
    import polars as pl
    import sklearn

    versions = {"numpy": np.__version__, "sklearn": sklearn.__version__, "polars": pl.__version__}
    if versions != {"numpy": "2.5.4", "sklearn": "1.9.1", "polars": "2.1.0"}:
        raise ValueError(f"Rebuilding needs the upstream lockfile versions; found {versions}")
    with CANONICAL.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != CANONICAL_SHA:
            raise ValueError("Canonical validation archive differs from its frozen digest")
    native, offsets = native_metadata(NATIVE)
    raw = (pl.scan_parquet(sorted(RAW.glob("*.parquet")))
           .select("feed_id", "user_id", "timestamp", pl.col("item_id").list.len().alias("size"))
           .sort("timestamp", "feed_id").collect().to_numpy().astype(np.int64))
    # The released flattener orders (timestamp, feed_id), and its trainer assigns
    # anonymous IDs by this exact row position, before GroupKFold.
    np.testing.assert_array_equal(raw, native[np.lexsort((native[:, 0], native[:, 2]))])
    fid, uid, timestamp, widths = raw.T
    if np.any(uid < 0) or np.any(widths == 0):
        raise ValueError("Unexpected negative user IDs or empty slates")
    canonical = np.argsort(fid)
    with np.load(CANONICAL) as d:
        start = d["off"][:-1]
        np.testing.assert_array_equal(d["f"][start], fid[canonical])
        np.testing.assert_array_equal(d["t"][start], timestamp[canonical])
        np.testing.assert_array_equal(np.diff(d["off"]), widths[canonical])
    user_folds, check_folds = official_functions(source)
    folds = user_folds(uid, COUNTS[2])
    check_folds(uid, folds)
    assigned = np.full(len(uid), -1, dtype=np.int8)
    summary = []
    for k, (fit, held) in enumerate(folds):
        assigned[held] = k
        fit_known, held_known = uid[fit][uid[fit] > 0], uid[held][uid[held] > 0]
        overlap = np.intersect1d(fit_known, held_known)
        if len(overlap):
            raise ValueError("Buyer overlap")
        summary.append({"fold": k, "fit_feeds": len(fit), "held_feeds": len(held),
                        "fit_candidates": int(widths[fit].sum()), "held_candidates": int(widths[held].sum()),
                        "fit_known_buyers": len(np.unique(fit_known)), "held_known_buyers": len(np.unique(held_known)),
                        "fit_anonymous_feeds": int((uid[fit] == 0).sum()),
                        "held_anonymous_feeds": int((uid[held] == 0).sum()), "known_buyer_overlap": len(overlap),
                        "held_feed_sha256": digest(np.sort(fid[held]))})
    if np.any(assigned < 0):
        raise ValueError("Missing held-out assignment")
    report = {
        "algorithm": "Published production user_folds and check_folds, executed from the reviewed Git blob",
        "source": UPSTREAM + "/avito_ranker/training/finetune.py#L157-L185",
        "source_git_blob": FT_BLOB, "environment_lock": UPSTREAM + "/uv.lock", "versions": versions,
        "feed_order_for_author_fidx": "(timestamp, feed_id) ascending",
        "feed_order_source": UPSTREAM + "/avito_ranker/data/flatten.py",
        "anonymous": "In production user=0 always maps to -1-fidx. Each anonymous feed has its own group.",
        "lab_trainer_distinction": "The archived lab/nn/finetune.py pools user 0 by default; --u0_singleton enables the production behavior.",
        "lab_source": UPSTREAM + "/lab/nn/finetune.py#L194-L202",
        "all_feeds": len(uid), "all_candidates": int(widths.sum()), "known_buyers": len(np.unique(uid[uid > 0])),
        "anonymous_feeds": int((uid == 0).sum()), "held_exactly_once": True,
        "input_archive_sha256": CANONICAL_SHA, "canonical_feed_fold_sha256": digest(fid[canonical], assigned[canonical]),
        "native_metadata_sha256": digest(*native.T), "native_shard_feed_counts": np.diff(offsets).tolist(),
        "folds": summary, "fold_id_for_sorted_feed_id": "".join(map(str, assigned[canonical])),
    }
    destination.write_text(json.dumps(report, indent=2) + "\n")
    fixed = load_roster(destination)
    for k, (_, held) in enumerate(folds):
        fit_by_part, hold_by_part = fixed.split(k)
        idx = np.concatenate([offsets[p] + local for p, local in hold_by_part.items()])
        tr = np.concatenate([offsets[p] + local for p, local in fit_by_part.items()])
        np.testing.assert_array_equal(np.sort(native[idx, 0]), np.sort(fid[held]))
        np.testing.assert_array_equal(np.sort(np.r_[idx, tr]), np.arange(len(native)))
    return fixed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream-file", type=Path, help="Generate with the pinned full upstream finetune.py")
    parser.add_argument("--output", type=Path, default=FILE)
    args = parser.parse_args()
    stable = generate(args.upstream_file, args.output) if args.upstream_file else load_roster(args.output)
    print("canonical feed-fold SHA256", stable.sha256)
