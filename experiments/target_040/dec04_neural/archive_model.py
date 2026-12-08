"""Use the published E125 architecture with the common raw-array loader."""

from hashlib import sha256
from os import environ
from pathlib import Path
from types import ModuleType
from zipfile import ZipFile

import torch
from torch import nn
from .content import ScoreLinear

ARCHIVE = Path(
    environ.get(
        "AVITO_E125_ARCHIVE",
        "/home/lockr/.codex/attachments/be5f4397-73d8-4eb6-ad9f-d7b2f6bd779f/E125.zip",
    )
)
MODEL_FILE = "model-training/common/avito/model.py"
MODEL_SHA = "86295b3e074aefad6858c8c6ac4b77bd634cf604be87950e74c0361b601f315e"


def cap_candidates(b, limit=128):
    if b.candidate_mask.shape[1] <= limit:
        return
    priority = torch.rand(b.candidate_mask.shape, device=b.device) + 2 * b.target
    slots = priority.masked_fill(~b.candidate_mask, -1).topk(limit, dim=1).indices
    feeds = torch.arange(len(slots), device=b.device)[:, None]
    for field in (
        "candidate_mask",
        "candidate_row",
        "candidate_embedding",
        "candidate_unit",
        "candidate_no_embedding",
        "candidate_category",
        "candidate_numeric",
        "target",
        "position",
    ):
        setattr(b, field, getattr(b, field)[feeds, slots])
    if b.finetune_extras is not None:
        b.finetune_extras = b.finetune_extras[feeds, slots]


class ArchiveRanker(nn.Module):
    def __init__(self):
        super().__init__()
        with ZipFile(ARCHIVE) as archive:
            code = archive.read(MODEL_FILE)
        if sha256(code).hexdigest() != MODEL_SHA:
            raise ValueError(f"Different E125 model source in {ARCHIVE}")
        module = ModuleType("e125_user_archive")
        exec(compile(code, str(ARCHIVE) + "/" + MODEL_FILE, "exec"), module.__dict__)
        self.ranker = module.Ranker(
            width=128,
            heads=4,
            layers=1,
            hist_layers=1,
            dropout=0.1,
            use_history=False,
            cand_self=True,
            sim_channels=16,
            sim_proj=15,
            cand_density=4,
            aux_pos=True,
        )
        last = self.ranker.head[-1]
        with torch.random.fork_rng(devices=[]):
            output = ScoreLinear(last.in_features, last.out_features)
        output.load_state_dict(last.state_dict())
        self.ranker.head[-1] = output
        self.adapter = None

    def forward(self, b, with_aux=False):
        mask = b.candidate_mask
        x = dict(
            c_vec=b.candidate_unit,
            h_vec=b.history_unit,
            user=b.user_unit,
            c_cat=b.candidate_category,
            h_cat=b.history_category,
            h_type=b.history_event_type,
            h_src=b.history_event_source,
            c_pad=~mask,
            h_pad=~b.history_mask,
            c_missing=b.candidate_no_embedding.float(),
            c_num=b.candidate_numeric,
            h_rank=torch.arange(b.history_unit.shape[1], device=b.device)[None, :],
        )
        out = self.ranker(x).float()
        if self.adapter is not None:
            mean = (out * mask).sum(1, keepdim=True) / mask.sum(
                1, keepdim=True
            ).clamp_min(1)
            std = (
                (
                    ((out - mean).square() * mask).sum(1, keepdim=True)
                    / mask.sum(1, keepdim=True).clamp_min(1)
                )
                .clamp_min(1e-4)
                .sqrt()
            )
            inp = torch.cat([b.finetune_extras, ((out - mean) / std).unsqueeze(-1)], -1)
            out = out + self.adapter(inp).squeeze(-1).float()
        if with_aux:
            return out, self.ranker.aux.float()
        return out
