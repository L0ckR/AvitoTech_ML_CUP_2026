"""Fit one matched next-item arm and apply its selected checkpoint to both splits."""
import argparse
import hashlib
import json
import random
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import polars as pl
import torch

from neural_data import FeedData
from neural_train import FIT_END, TUNE_END, measure, train_epoch
from pretrain import NextSIDRanker, pretrain_sid
from run_arm import Arm, CountScaler, digest, rng_hash
from sid_data import load_assets, wrap_sid_data

ARMS = ("behavioral", "shuffled", "rank_only")
SEEDS = (666, 42)
EPOCHS = 8
WARM_SHA256 = "5439829aa42220aa7db65dbf2249ad28e96b72a851b9aecfec3a097ec3261da4"


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def state_digest(model):
    result = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


class NextItemArm(Arm):
    def __init__(self, cfg):
        self.cfg = cfg
        start_hash = digest(cfg.warm)
        if start_hash != WARM_SHA256:
            raise ValueError("Expected archived semantic SID checkpoint before randomized adaptation")
        self.ck = torch.load(cfg.warm, map_location="cpu", weights_only=True)
        asset_hash = digest(cfg.assets)
        if (self.ck["epoch"], self.ck["arm"], self.ck["asset_sha256"]) != (0, "semantic", asset_hash):
            raise ValueError("Warm SID checkpoint or codebook mismatch")
        self.assets = load_assets(cfg.assets)
        self.priors = pl.read_parquet(cfg.prepared / "priors/item_priors.parquet")
        self.training_args = SimpleNamespace(device="cuda", loss="listnet")
        cfg.output.mkdir(parents=True, exist_ok=False)
        self.report = {
            "state": "running",
            "config": {"arm": cfg.arm, "seed": cfg.seed, "warm_seed": 666, "epochs": EPOCHS, "batch_size": 64},
            "asset_sha256": asset_hash,
            "starting_sha256": start_hash,
            "history": [],
        }

    def data(self, root, features, files):
        data = FeedData(root, history_limit=self.ck["model_params"]["history_limit"],
                        files=files, features=features, feature_names=self.ck["feature_names"],
                        prior_table=self.priors)
        data.set_normalization(self.ck["normalization"])
        return wrap_sid_data(data, "semantic", self.assets, files)

    def model(self, path=None):
        model = NextSIDRanker(**self.ck["model_params"])
        if path is None:
            model.load_sid_state_dict(self.ck["state_dict"])
        else:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if (saved["arm"], saved["training_seed"], saved["asset_sha256"]) != (
                self.cfg.arm, self.cfg.seed, self.report["asset_sha256"]
            ):
                raise ValueError("Wrong next-item checkpoint for this run")
            model.load_state_dict(saved["state_dict"])
        return model.cuda()

    def save_model(self, model, name, epoch):
        checkpoint = dict(self.ck, state_dict=model.state_dict(), epoch=epoch,
                          arm=self.cfg.arm, training_seed=self.cfg.seed)
        torch.save(checkpoint, self.cfg.output / name)

    def initialize(self):
        seed_all(self.cfg.seed)
        model = self.model()
        self.report["initial_parameters_sha256"] = state_digest(model)
        self.report["parameters"] = sum(p.numel() for p in model.parameters())
        self.report["phase"] = "conditional_sid_pretrain"
        self.save_report()
        if self.cfg.arm != "rank_only":
            label = {"behavioral": "true", "shuffled": "shuffle"}[self.cfg.arm]
            self.report["auxiliary"] = pretrain_sid(
                model, self.cfg.corpus, label, seed=self.cfg.seed, device="cuda"
            )
        self.report["after_aux_parameters_sha256"] = state_digest(model)
        self.save_model(model, "warm.pt", 0)
        self.save_report()
        return model

    def fit_randomized(self, model):
        self.report["phase"] = "randomized_finetune"
        self.save_report()
        data = self.split("val")
        timestamp = data.feeds["timestamp"].to_numpy()
        fit = np.flatnonzero(timestamp <= FIT_END)
        tune = np.flatnonzero((timestamp > FIT_END) & (timestamp <= TUNE_END))
        late = np.flatnonzero(timestamp > TUNE_END)
        if (len(fit), len(tune), len(late)) != (7543, 2069, 4811):
            raise ValueError("Randomized validation split mismatch")

        # The auxiliary arms update only the SID parameters in their first phase.
        # At this stage every arm exposes identical parameters to ranking supervision.
        model.requires_grad_(True)
        seed_all(self.cfg.seed)
        self.report["fit_initial_cuda_rng"] = rng_hash()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0001, weight_decay=.01)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20, eta_min=.00001)
        scaler = CountScaler()
        training = self.loader(data, fit, shuffle=True)
        best = -np.inf
        for epoch in range(EPOCHS + 1):
            row = {"epoch": epoch}
            if epoch:
                row["loss"] = train_epoch(model, training, optimizer, self.training_args, scaler=scaler)
            row["tuning"] = measure(self.scores(model, data, tune))
            tune_ndcg = row["tuning"]["ndcg"]
            if not np.isfinite(tune_ndcg):
                raise FloatingPointError("Nonfinite validation NDCG")
            if tune_ndcg > best:
                self.save_model(model, "model.pt", epoch)
                self.report["selected_epoch"] = epoch
                best = tune_ndcg
            self.report["history"].append(row)
            self.save_report()
            print(json.dumps({"arm": self.cfg.arm, "seed": self.cfg.seed, **row}), flush=True)
            if epoch:
                schedule.step()

        self.report["randomized_final_cuda_rng"] = rng_hash()
        self.report["randomized_final_cpu_rng"] = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        self.report["randomized_scaler_skips"] = scaler.skips
        self.report["phase"] = "scoring"
        selected = self.model(self.cfg.output / "model.pt")
        self.report["sid_gain"] = float(selected.sid_gain.detach())
        frames = []
        for name, indices in (("tuning", tune), ("holdout", late)):
            pred = self.scores(selected, data, indices)
            self.report[name] = measure(pred)
            frames.append(pred.with_columns(pl.lit(name == "tuning").alias("tuning")))
        pl.concat(frames).write_parquet(self.cfg.output / "validation_predictions.parquet", compression="zstd")
        self.save_report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("warm", "assets", "prepared", "corpus", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, choices=SEEDS, required=True)
    cfg = parser.parse_args()
    torch.set_num_threads(2)
    worker = NextItemArm(cfg)
    try:
        model = worker.initialize()
        worker.fit_randomized(model)
        del model
        worker.predict()
        worker.report["phase"] = "completed"
        worker.save_report()
    except BaseException as exc:
        worker.report.update(state="failed", error=repr(exc))
        worker.save_report()
        raise


if __name__ == "__main__":
    main()
