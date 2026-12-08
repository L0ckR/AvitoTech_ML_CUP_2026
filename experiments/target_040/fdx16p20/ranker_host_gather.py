"""Build the native padded indices on the host and transfer a batch's raw fields together."""
from dataclasses import dataclass

import numpy as np
import torch
from avito_ranker.data import loader
from avito_ranker.model.batch import Batch, unit_length


def transfer_fields(fields, device):
    """Align the views so every dtype can reinterpret its own section of the one DMA buffer."""
    sections = []
    offset = 0
    for name, value in fields.items():
        value = np.ascontiguousarray(value)
        offset += (-offset) % value.dtype.itemsize
        end = offset + value.nbytes
        sections.append((name, value, offset, end))
        offset = end
    raw = torch.empty(offset, dtype=torch.uint8)
    host = raw.numpy()
    for name, value, start, end in sections:
        host[start:end] = value.reshape(-1).view(np.uint8)
    dest = raw.to(device, non_blocking=True)
    return {name: dest[start:end].view(torch.from_numpy(value).dtype).view(value.shape)
            for name, value, start, end in sections}


def padded_rows(lengths, starts, alignment, limit=None):
    width = ((int(lengths.max()) + alignment - 1) // alignment) * alignment
    if limit is not None:
        width = min(max(width, alignment), limit)
    slots = np.arange(width, dtype=np.int64)
    mask = slots[None, :] < lengths[:, None]
    rows = np.where(mask, starts[:, None] + slots, starts[:, None])
    return mask, rows


@dataclass
class HostGatherSplit(loader.SplitTensors):
    """Optional train split with CPU selectors and the native GPU feature arithmetic."""
    cpu_history_offsets: np.ndarray | None = None

    @torch.no_grad()
    def gather(self, feed_ids, with_positions=False):
        if self.finetune_extras is not None:
            return super().gather(feed_ids, with_positions)
        ids = np.asarray(feed_ids, dtype=np.int64)
        sizes = self.feed_sizes[ids]
        cmask, row = padded_rows(sizes, self.candidate_offsets[ids], loader.SIZE_STEP)
        lengths = np.minimum(self.history_lengths[ids], self.max_history)
        hmask, event = padded_rows(lengths, self.cpu_history_offsets[ids], loader.HISTORY_STEP, self.max_history)
        np.minimum(event, self.n_history - 1, out=event)
        cidx = self.candidate_embedding_row.values[row]
        hidx = self.history_embedding_row.values[event]
        cmiss = cidx < 0
        hmissing = (hidx < 0) | ~hmask
        cemb = self.item_table.values[np.maximum(0, cidx)]
        hemb = self.item_table.values[np.maximum(0, hidx)]
        cemb[cmiss] = 0
        hemb[hmissing] = 0
        fields = dict(feed_index=ids, feed_size=sizes, history_length=lengths, is_anonymous=self.user_ids[ids] == 0,
                      candidate_mask=cmask, candidate_row=row, candidate_embedding=cemb, candidate_no_embedding=cmiss,
                      candidate_category=self.candidate_category.values[row],
                      candidate_numeric=np.stack([a[row] for a in self.candidate_numeric.arrays], axis=-1),
                      history_mask=hmask, history_embedding=hemb, history_has_embedding=~hmissing,
                      history_category=self.history_category.values[event],
                      history_event_type=self.history_event_type.values[event],
                      history_event_source=self.history_event_source.values[event],
                      user_embedding=self.user_embedding.values[ids], inputs=self.inputs.values[row])
        if self.candidate_target is not None:
            fields['target'] = self.candidate_target.values[row]
        if with_positions and self.candidate_position is not None:
            fields['position'] = self.candidate_position.values[row]
        result = transfer_fields(fields, self.device)
        for k in ('candidate_embedding', 'user_embedding', 'inputs'):
            result[k] = result[k].float()
        for k in ('candidate_category', 'history_category', 'history_event_type', 'history_event_source', 'position'):
            if k in result:
                result[k] = result[k].long()
        result['candidate_unit'] = unit_length(result['candidate_embedding'])
        result['user_unit'] = unit_length(result['user_embedding'])
        result['history_unit'] = unit_length(result.pop('history_embedding').float())
        if 'target' in result:
            result['target'] = result['target'].float() * result['candidate_mask']
        if self.domain_mix is not None:
            result['domain_mix'] = self.domain_mix[result['feed_index']]
        return Batch(**result)
