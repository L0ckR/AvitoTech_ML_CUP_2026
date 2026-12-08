"""Condition the last candidate representation on a frozen buyer state and its paired item target."""

from .states import torch

from neural_model import HistoryRanker

nn = torch.nn


class ContextRanker(HistoryRanker):
    def __init__(self, state):
        super().__init__(**state["model_params"])
        self.load_state_dict(state["state_dict"], strict=True)
        width = self.item.out_features
        self.item_interaction = nn.Linear(64, width, bias=False)
        self.buyer_scale = nn.Linear(64, width, bias=False)
        nn.init.zeros_(self.item_interaction.weight)
        nn.init.zeros_(self.buyer_scale.weight)

    def _candidate_context(self, contextual, padding):
        q, v, valid = self.active
        # Frozen vectors are unit length; normalizing each coordinate to unit RMS
        # gives the two identity-initialized projections comparably scaled inputs.
        q = q[:, None, :] * 8.0
        pair = q * (v * 8.0)
        shift = self.item_interaction(pair)
        scale = self.buyer_scale(q)
        delta = 0.25 * (shift + contextual * scale)
        return contextual + delta.masked_fill((~valid | padding)[:, :, None], 0).to(
            contextual.dtype
        )

    def forward(self, batch):
        self.active = (
            batch["buyer_context"],
            batch["item_target"],
            batch["target_available"],
        )
        try:
            return super().forward(batch)
        finally:
            del self.active
