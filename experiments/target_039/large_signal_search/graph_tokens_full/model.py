"""Inject only into the joint encoder; the original raw-token skip to the head is undisturbed."""
import torch
from torch import nn

from neural_model import HistoryRanker


class GraphRanker(HistoryRanker):
    def __init__(self,state):
        super().__init__(**state["model_params"])
        self.load_state_dict(state['state_dict'],strict=True)
        self.group_embedding=nn.Embedding(4,self.item.out_features,padding_idx=0)
        nn.init.zeros_(self.group_embedding.weight)
        self.encoder.register_forward_pre_hook(self._graph_inputs)

    def _graph_inputs(self,module,args):
        tokens,=args
        width=self.active_group.shape[1]
        flags=self.group_embedding(self.active_group).to(tokens.dtype)
        return (torch.cat((tokens[:,:-width],tokens[:,-width:]+flags),dim=1),)

    def forward(self,batch):
        self.active_group=batch['graph_group']
        try:
            return super().forward(batch)
        finally:
            del self.active_group
