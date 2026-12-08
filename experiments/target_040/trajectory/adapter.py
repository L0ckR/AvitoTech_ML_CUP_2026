"""Read frozen trajectory predictions, verify their origin, and normalize within the candidate slate."""
import json
import hashlib
from pathlib import Path

import numpy as np
import polars as pl
import torch

from ..full_graph import pool

PRIOR = ["enc_start"]
PERSONAL = ["enc_fe", "enc_new", "enc_fe_noid", "enc_fe_z", "enc_new_z",
            "enc_hmax32", "enc_hmax8", "enc_idmax32", "enc_history_available", "enc_id_available"]


def read(folder, split):
    path = folder / (split + ".parquet")
    receipt = json.loads(path.with_suffix(".json").read_text())
    checkpoint = folder.parent / f"model-{receipt['step']}.pt"
    if pool.digest(checkpoint) != receipt["model_sha256"] or pool.digest(path) != receipt["prediction_sha256"]:
        raise ValueError("Trajectory checkpoint or predictions differ from the frozen source")
    if split == "test":
        val = folder / "val.parquet"
        pool.verify_model_pair(val, path, pool.digest(val))
    frame = pl.read_parquet(path)
    if frame.height != {"val":1389971, "test":2904806}[split] or frame.height != receipt["rows"]:
        raise ValueError("Frozen trajectory rows do not cover the split")
    def normalized(name):
        col = pl.col(name)
        return ((col - col.mean().over("feed_id")) /
                col.std(ddof=0).over("feed_id").clip(lower_bound=1e-5)).clip(-6, 6)
    result = frame.select(*pool.KEYS, (pl.col("start_query") / 8).alias("enc_start"),
                          *[(pl.col(k) / 8).alias("enc_" + k) for k in ("fe", "new", "fe_noid")],
                          *[normalized(k).alias("enc_" + k + "_z") for k in ("fe", "new")],
                          *[pl.col(k).alias("enc_" + k) for k in ("hmax32", "hmax8", "idmax32")],
                          (pl.col("hmax32") > -1.5).cast(pl.Float32).alias("enc_history_available"),
                          (pl.col("idmax32") > -1.5).cast(pl.Float32).alias("enc_id_available"))
    if result.columns != [*pool.KEYS, *PRIOR, *PERSONAL] or not result.select(
            pl.all_horizontal(pl.col([*PRIOR, *PERSONAL]).is_finite()).all()).item():
        raise ValueError("Invalid trajectory adapter columns")
    return result, receipt["model_sha256"]


def suffix(folder):
    return "" if folder is None else "-enc" + str(int(Path(folder).name.removeprefix("step-")))


class WindowScores:
    """Pair the scores of a real history and a start token for each source candidate."""
    def __init__(self, folder):
        self.folder = folder
        corpus = folder.parent.parent/"complete.json"
        record = json.loads(corpus.read_text())
        self.before_day = record["before_moscow_day"]
        self.last_snapshot = record["last_timestamp"]
        self.corpus_sha = pool.digest(corpus)
        self.step = int(folder.name.removeprefix("step-"))
        self.model_sha = pool.digest(folder.parent/f"model-{self.step}.pt")
        reference = json.loads((folder/"val.json").read_text())
        self.precision = (reference["inference_device"], reference["inference_dtype"])
        self.held = {}

    def load(self, path):
        proof = json.loads(path.with_suffix(".json").read_text())
        if (proof["step"]!=self.step or proof["model_sha256"]!=self.model_sha or proof["corpus_sha"]!=self.corpus_sha or
                (proof["inference_device"],proof["inference_dtype"])!=self.precision or
                pool.digest(path)!=proof["prediction_sha256"]):
            raise ValueError("The encoder or scores changed after the time-censored fit")
        return pl.read_parquet(path,columns=[*pool.KEYS,"start_query","fe"]),proof

    def block(self, src, part, slates, device):
        _,cr,_ = src.ranges(part)
        if src.split=="train":
            frame,proof = self.load(self.folder/"train"/f"{part:04d}.parquet")
            if (proof["corpus_sha"]!=self.corpus_sha or proof["block"]!=part or
                    proof["earliest_timestamp"]!=int(slates.timestamp.min()) or
                    self.last_snapshot>=proof["earliest_timestamp"] or
                    proof["feed_sha"]!=hashlib.sha256(slates.feed.tobytes()).hexdigest()):
                raise ValueError("The source forecasts must follow every encoder snapshot")
        else:
            if src.split not in self.held:
                all_rows,proof = self.load(self.folder/(src.split+".parquet"))
                if len(all_rows)!=src.n.sum() or proof["feeds"]!=len(src.n) or self.last_snapshot>=src.feeds["timestamp"].min():
                    raise ValueError("Incomplete or temporally invalid held forecasts")
                self.held[src.split] = all_rows
            frame = self.held[src.split].slice(cr.start,cr.stop-cr.start)
        if (not np.array_equal(frame["feed_id"].to_numpy(),np.repeat(slates.feed,slates.size)) or
                not np.array_equal(frame["item_id"].to_numpy(),slates.iid)):
            raise ValueError("Encoder predictions do not match the native ordered candidates")
        from ..warm_adaptation.run import within_feed
        # Both arms get a raw logit on a common fixed scale and its within-slate z-score.
        result=[]
        for column in ("start_query","fe"):
            raw=frame[column].to_numpy()
            if not np.isfinite(raw).all():
                raise ValueError("Nonfinite history encoder score")
            value=np.column_stack([raw/8,within_feed(raw,slates.offset)]).clip(-6,6).astype("f4")
            result.append(torch.as_tensor(value,device=device))
        return result
