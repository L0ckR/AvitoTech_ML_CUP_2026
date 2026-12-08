"""Paired masked-action pretraining with the Alibaba TorchEasyRec v1.5.0 DIN encoder."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .vendor.torch_easyrec_din import DINEncoder


EPOCHS = 4
BATCH_SIZE = 256
RATE = 0.001
WEIGHT_DECAY = 0.01
WINDOW = 32
DIM = 16
FIELDS = ("qvec", "qcat", "hvec", "hcat", "htype", "hsource", "hlen", "hidx")


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def state_digest(model):
    sha = hashlib.sha256()
    for name, value in model.state_dict().items():
        sha.update(name.encode())
        sha.update(value.detach().cpu().contiguous().numpy().tobytes())
    return sha.hexdigest()


def donors_by_stratum(users, strata, seed):
    """Build a one-to-one, cross-user permutation within each exact stratum.

    A block that contains a majority user cannot be fully deranged. Retain
    as many examples as possible by removing only its unmatched surplus.
    The retained population is independent of the experimental seed.
    """
    if len(strata) != len(users) or strata.ndim != 2 or not (users > 0).all():
        raise ValueError("Each positive user ID must have a stratum")
    rng = np.random.default_rng(seed)
    roster_rng = np.random.default_rng(20261119)
    order = np.lexsort(strata.T)
    starts = np.flatnonzero(np.any(strata[order[1:]] != strata[order[:-1]], axis=1)) + 1
    donor = np.full(len(users), -1, dtype=np.int64)
    cells = np.split(order, starts)
    for cell in cells:
        user_ids, counts = np.unique(users[cell], return_counts=True)
        if len(user_ids) < 2:
            continue
        big = counts.argmax()
        if counts[big] * 2 > len(cell):
            is_majority = users[cell] == user_ids[big]
            minority = cell[~is_majority]
            cell = np.r_[minority, roster_rng.choice(cell[is_majority], size=len(minority), replace=False)]
        group_ids, inverse, group_sizes = np.unique(users[cell], return_inverse=True, return_counts=True)
        order_in_cell = np.lexsort((rng.random(len(cell)), rng.permutation(len(group_ids))[inverse]))
        sorted_cell = cell[order_in_cell]
        # Each user is contiguous. Either circular distance exceeds its block length.
        max_rows = group_sizes.max()
        shift = rng.integers(max_rows, len(cell) - max_rows + 1)
        donor[sorted_cell] = np.roll(sorted_cell, shift)
    keep = np.flatnonzero(donor >= 0)
    source = donor[keep]
    if len(keep) == 0:
        raise ValueError("No within-stratum cross-user permutation exists")
    np.testing.assert_array_equal(keep, np.sort(source))
    np.testing.assert_array_equal(strata[keep], strata[source])
    if np.any(users[keep] == users[source]):
        raise AssertionError("Same-user donor")
    return keep, source


class MaskedAction(nn.Module):
    def __init__(self):
        super().__init__()
        self.item = nn.Linear(128, DIM, bias=False)
        self.category = nn.Embedding(128, DIM, padding_idx=0)
        self.event_type = nn.Embedding(128, DIM, padding_idx=0)
        self.event_source = nn.Embedding(128, DIM, padding_idx=0)
        self.position = nn.Embedding(WINDOW, DIM)
        self.query_norm = nn.LayerNorm(DIM)
        self.history_norm = nn.LayerNorm(DIM)
        self.pool = DINEncoder(sequence_dim=DIM, query_dim=DIM, input="past",
                               attn_mlp={"hidden_units": [32, 16]}, max_seq_length=WINDOW)
        self.hidden = nn.Sequential(nn.Linear(4 * DIM, 32), nn.ReLU(), nn.Linear(32, DIM), nn.Tanh())
        self.readout = nn.Linear(DIM, 1)

    def forward(self, qvec, qcat, hvec, hcat, htype, hsource, hlen):
        # L2-normalized released int8 vectors have component RMS near 1/sqrt(128).
        scale = 128 ** 0.5
        query = self.query_norm(self.item(scale * F.normalize(qvec.float(), dim=-1)) + self.category(qcat))
        positions = torch.arange(WINDOW, device=hlen.device)
        history = self.history_norm(
            self.item(scale * F.normalize(hvec.float(), dim=-1)) + self.category(hcat)
            + self.event_type(htype) + self.event_source(hsource) + self.position(positions)
        )
        # Upstream softmax on an all-padding history sees equal scores. Zero keys
        # here so the returned context has a defined zero value even for that case.
        history = history.masked_fill((positions >= hlen[:, None]).unsqueeze(-1), 0)
        context = self.pool({"past.query": query, "past.sequence": history, "past.sequence_length": hlen})
        vector = self.hidden(torch.cat((query, context, query * context, query - context), dim=-1))
        return vector, self.readout(vector).squeeze(-1)


def load_npz(path):
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}


class CandidateData:
    def __init__(self, arrays, device):
        n = len(arrays["qcat"])
        m = len(arrays["hlen"])
        shapes = {"qvec": (n, 128), "qcat": (n,), "hvec": (m, WINDOW, 128),
                  "hcat": (m, WINDOW), "htype": (m, WINDOW), "hsource": (m, WINDOW),
                  "hlen": (m,), "hidx": (n,)}
        tensors = {}
        for name in FIELDS:
            array = arrays[name]
            if array.shape != shapes[name]:
                raise ValueError(f"{name}: expected {shapes[name]}, got {array.shape}")
            if name in ("qcat", "hcat", "htype", "hsource") and (array.min() < 0 or array.max() >= 128):
                raise ValueError(f"{name} falls outside the archive's 128-code vocabulary")
            dtype = None if name in ("qvec", "hvec") else torch.long
            tensors[name] = torch.as_tensor(array, device=device, dtype=dtype)
        if arrays["hlen"].min() < 0 or arrays["hlen"].max() > WINDOW:
            raise ValueError("History length outside the fixed window")
        if arrays["hidx"].min() < 0 or arrays["hidx"].max() >= m:
            raise ValueError("Invalid history reference")
        self.tensors = tensors
        self.size = n

    def batch(self, index):
        x = self.tensors
        h = x["hidx"][index]
        return x["qvec"][index], x["qcat"][index], x["hvec"][h], x["hcat"][h], x["htype"][h], x["hsource"][h], x["hlen"][h]


@torch.inference_mode()
def predict(model, data, indices, device):
    vectors, logits = [], []
    model.eval()
    for start in range(0, len(indices), BATCH_SIZE * 2):
        batch = torch.as_tensor(indices[start:start + BATCH_SIZE * 2], device=device)
        vector, score = model(*data.batch(batch))
        vectors.append(vector.cpu().numpy())
        logits.append(score.cpu().numpy())
    return np.concatenate(vectors), np.concatenate(logits)


def train_arm(arm, seed, p, labels, train, held, held_label, r, supported, output, device):
    torch.manual_seed(seed)
    model = MaskedAction().to(device)
    init_sha = state_digest(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=WEIGHT_DECAY)
    targets = torch.as_tensor(labels, dtype=torch.float32, device=device)
    order_rng = np.random.default_rng(seed)
    order_sha = hashlib.sha256()
    losses = []
    for epoch in range(EPOCHS):
        model.train()
        order = order_rng.permutation(train)
        order_sha.update(order.tobytes())
        summed_loss = torch.zeros((), device=device)
        for start in range(0, len(order), BATCH_SIZE):
            indices = torch.as_tensor(order[start:start + BATCH_SIZE], device=device)
            _, score = model(*p.batch(indices))
            loss = F.binary_cross_entropy_with_logits(score, targets[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            summed_loss += loss.detach() * len(indices)
        losses.append(float(summed_loss.cpu()) / len(train))
        print(f"seed={seed} arm={arm} epoch={epoch + 1} train_loss={losses[-1]:.6f}", flush=True)
    _, held_score = predict(model, p, held, device)
    held_score = held_score.astype(np.float64)
    hold_loss = np.logaddexp(0, np.where(held_label, -held_score, held_score)).mean()
    vectors, scalar = predict(model, r, np.arange(r.size), device)
    vectors[~supported] = 0
    scalar[~supported] = 0
    if not np.isfinite(hold_loss) or not np.isfinite(vectors).all() or not np.isfinite(scalar).all():
        raise ValueError(f"Nonfinite prediction for {arm}")
    checkpoint = output / f"seed-{seed}-{arm}.pt"
    torch.save(model.state_dict(), checkpoint)
    receipt = {"initial_parameters_sha256": init_sha, "final_parameters_sha256": state_digest(model),
               "example_order_sha256": order_sha.hexdigest(), "train_log_loss_by_epoch": losses,
               "updates": EPOCHS * ((len(train) + BATCH_SIZE - 1) // BATCH_SIZE),
               "held_true_log_loss": float(hold_loss), "vector_sha256": digest(vectors),
               "checkpoint": checkpoint.name}
    return vectors, scalar, receipt


def train_pair(data_path, output_dir, seed, device_name="cuda"):
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The Kaggle pilot requires an enabled CUDA GPU")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(device_name)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    p_arrays = load_npz(Path(data_path) / "production.npz")
    r_arrays = load_npz(Path(data_path) / "randomized.npz")
    p, r = CandidateData(p_arrays, device), CandidateData(r_arrays, device)
    supported = r_arrays["supported"].astype(bool)
    if supported.shape != (r.size,):
        raise ValueError("R support must have one flag per candidate")
    split, users, labels = (p_arrays[k] for k in ("split", "user", "label"))
    if not np.isin(labels, [0, 1]).all() or not np.isin(split, [0, 1]).all():
        raise ValueError("The masked historic target and split must be binary")
    fit = np.flatnonzero(split == 0)
    held = np.flatnonzero(split == 1)
    if np.intersect1d(users[fit], users[held]).size:
        raise ValueError("Fit and held P users overlap")
    if "item_id" in p_arrays and np.intersect1d(p_arrays["item_id"][fit], p_arrays["item_id"][held]).size:
        raise ValueError("Fit and held P target items overlap")
    keep, donor = donors_by_stratum(users[fit], p_arrays["strata"][fit], seed)
    train, source = fit[keep], fit[donor]
    permuted = labels.copy()
    permuted[train] = labels[source]
    n_changed = int(np.count_nonzero(labels[train] != permuted[train]))
    if n_changed == 0:
        raise ValueError("Shuffling left every training target unchanged")
    report = {"seed": seed, "torch": torch.__version__, "cuda": torch.version.cuda, "device": device_name,
              "device_model": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "architecture": "Alibaba TorchEasyRec v1.5.0 DINEncoder, 16d joint hidden layer",
              "epochs": EPOCHS, "batch_size": BATCH_SIZE, "optimizer": "AdamW",
              "learning_rate": RATE, "weight_decay": WEIGHT_DECAY,
              "p_fit_before_matching": len(fit), "p_fit": len(train), "p_held": len(held),
              "p_fit_positives": int(labels[train].sum()), "p_held_positives": int(labels[held].sum()),
              "excluded_unmatchable": len(fit) - len(train), "shuffle_changed": n_changed,
              "shuffle_changed_fraction": n_changed / len(train), "same_user_donors": 0,
              "same_stratum_fraction": 1.0, "train_rows_sha256": digest(train), "donor_rows_sha256": digest(source),
              "r_candidates": r.size, "r_supported": int(supported.sum()), "arms": {}}
    result = {k: r_arrays[k] for k in ("feed_id", "item_id", "supported")}
    for arm, target in (("real", labels), ("shuffled", permuted)):
        vectors, scalar, receipt = train_arm(arm, seed, p, target, train, held, labels[held], r,
                                             supported, output, device)
        result[arm + "_vector"] = vectors
        if arm == "real":
            result["real_scalar"] = scalar
        report["arms"][arm] = receipt
    for key in ("initial_parameters_sha256", "example_order_sha256", "updates"):
        if report["arms"]["real"][key] != report["arms"]["shuffled"][key]:
            raise AssertionError(f"Seed {seed} mismatch between matched arms: {key}")
    np.savez_compressed(output / f"seed-{seed}.npz", **result)
    (output / f"seed-{seed}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--data", required=True, type=Path)
    args.add_argument("--output", required=True, type=Path)
    args.add_argument("--seed", required=True, type=int, choices=(42, 666))
    parsed = args.parse_args()
    train_pair(parsed.data, parsed.output, parsed.seed)
