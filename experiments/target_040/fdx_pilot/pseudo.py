"""Use the published FDX pseudo-feed constructor with the packaged ranker."""

from functools import lru_cache
import importlib.util
import sys

import torch
from avito_ranker.data.loader import SplitTensors
from avito_ranker.model.batch import Batch, unit_length

from ..fdx16p20.configure import UPSTREAM


@lru_cache(maxsize=1)
def constructor():
    legacy = UPSTREAM / "lab/nn_x"
    source = legacy / "w12/pseudokd/cd_pseudokd.py"
    if not source.is_file():
        raise FileNotFoundError(f"Restore the pinned FDX upstream checkout to load {source}")
    spec = importlib.util.spec_from_file_location("fdx_published_pseudo", source)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(legacy / "w5"))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.pop(0)
    return module


class PseudoSlates:
    """Draw pseudo-feeds from a batch of labeled official training slates."""

    def __init__(self, split: SplitTensors, seed: int):
        if split.name != "train" or split.candidate_target is None or split.n_history == 0:
            raise ValueError("Pseudo-feeds require labeled train slates and their original history rows")
        self.split = split
        self.device = split.history_offset.device
        self.native = constructor()
        self.generator = torch.Generator(device=self.device).manual_seed(seed + 1_100_011)

    @classmethod
    def from_ranker(cls, split: SplitTensors, seed: int):
        return cls(split, seed)

    def make_head(self):
        """Create the published zero-initialized pseudo-only head without changing global RNG."""
        with torch.random.fork_rng(devices=[]):
            return self.native.PseudoHead().to(self.device)

    @torch.no_grad()
    def build(self, batch: Batch, source_allowed=None):
        """Return a native Batch and count diagnostics, or None when no draw is eligible.

        A caller that reserves train holdout users must pass their exclusion
        mask for the given batch. Fine-tune and inference batches cannot be sources.
        """
        if batch.target is None or batch.device != self.device:
            raise ValueError("Expected a labeled training batch on the split's device")
        if not torch.equal(batch.candidate_row[:, 0], self.split.candidate_offset[batch.feed_index]):
            raise ValueError("Pseudo-feed source rows must come from the same training split")
        if source_allowed is None:
            source_allowed = torch.ones_like(batch.is_anonymous)
        else:
            source_allowed = torch.as_tensor(source_allowed, dtype=torch.bool, device=batch.device)
            if source_allowed.shape != batch.feed_index.shape:
                raise ValueError("Expected one pseudo-source permission per feed")

        starts = self.split.history_offset[batch.feed_index, None]
        slots = torch.arange(batch.history_mask.shape[1], device=batch.device)
        event_rows = torch.where(batch.history_mask, starts + slots, starts)
        event_rows = event_rows.clamp_max(self.split.n_history - 1)
        history_items = self.split.history_embedding_row[event_rows]
        candidate_items = self.split.candidate_embedding_row[batch.candidate_row].long()
        real = dict(
            user0=batch.is_anonymous, fidx=batch.feed_index, M=batch.feed_size,
            H=batch.history_length, cmask=batch.candidate_mask, hmask=batch.history_mask,
            ce_raw=batch.candidate_embedding, cmiss=batch.candidate_no_embedding,
            ccat=batch.candidate_category, cf=batch.candidate_numeric,
            he_raw=batch.history_unit, hemb_ok=batch.history_has_embedding,
            hcat=batch.history_category, het=batch.history_event_type, hes=batch.history_event_source,
            hidx=history_items, ue_raw=batch.user_embedding, y=batch.target,
            dom=batch.user_embedding.new_zeros((len(batch.feed_index), 3)), xt=batch.inputs,
        )
        pseudo, counts = self.native.build_pseudo_batch(
            real, candidate_items, source_allowed, 1.0, 16, 64, 63, self.split.max_history,
            self.generator,
        )
        if pseudo is None:
            return None, counts

        # The constructor only moves history vectors. Reuse the gathered
        # unit vectors and recover raw int8 vectors just for the targets.
        positive_ids = history_items[pseudo["pseudo_src"], pseudo["pseudo_t"]].long()
        candidate_embedding = pseudo["ce_raw"]
        candidate_embedding[:, 0] = self.split.item_table[positive_ids].float()
        user = pseudo["ue_raw"]
        extras = batch.finetune_extras
        candidate_shape = pseudo["cmask"].shape
        return Batch(
            feed_index=pseudo["fidx"], feed_size=pseudo["M"], history_length=pseudo["H"],
            is_anonymous=pseudo["user0"], candidate_mask=pseudo["cmask"],
            candidate_row=torch.full(candidate_shape, -1, dtype=torch.long, device=batch.device),
            candidate_embedding=candidate_embedding, candidate_unit=unit_length(candidate_embedding),
            candidate_no_embedding=pseudo["cmiss"], candidate_category=pseudo["ccat"],
            candidate_numeric=pseudo["cf"], history_mask=pseudo["hmask"],
            history_unit=pseudo["he_raw"], history_has_embedding=pseudo["hemb_ok"],
            history_category=pseudo["hcat"], history_event_type=pseudo["het"],
            history_event_source=pseudo["hes"], user_embedding=user, user_unit=user,
            inputs=pseudo["xt"], target=pseudo["y"], domain_mix=pseudo["dom"],
            finetune_extras=None if extras is None else extras.new_zeros((*candidate_shape, extras.shape[-1])),
        ), counts
