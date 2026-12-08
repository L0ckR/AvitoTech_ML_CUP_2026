"""Keep a large block-sampled split compact without a full-sort or GPU staging copy."""
import numpy as np
import torch
from avito_ranker.data.flatten import read_flat, read_item_embeddings, rows_of_feeds
from avito_ranker.data.loader import SplitTensors
from avito_ranker.features.store import load_input

from ..fdx16p20.encoder_memory import HostArray


MIN_FEEDS = 131072
FEED_CHUNK = 8192
ITEM_CHUNK = 1 << 20
RESERVE = int(3.5 * (1 << 30))


def feed_chunks(feeds):
    """Keep the original ordering and each contiguous sampled interval intact."""
    starts = np.r_[0, np.flatnonzero(np.diff(feeds) != 1) + 1, len(feeds)]
    for lo, hi in zip(starts[:-1], starts[1:], strict=True):
        for start in range(lo, hi, FEED_CHUNK):
            yield start, min(start + FEED_CHUNK, hi)


def compact_item_table(bank, used, ids, device):
    """Read the selected item bytes in source order and relabel indexes in place."""
    count = int(used.sum())
    items = torch.empty((max(count, 1), bank.shape[1]), dtype=torch.int8, device=device)
    if not count:
        items.zero_()
        return items
    written = 0
    for start in range(0, len(bank), ITEM_CHUNK):
        stop = min(start + ITEM_CHUNK, len(bank))
        block = bank[start:stop][used[start:stop]]
        items[written:written + len(block)].copy_(torch.from_numpy(block))
        written += len(block)
    mapping = torch.from_numpy(np.cumsum(used, dtype=np.int32) - 1).to(device)
    for array in ids:
        for rows in array.split(ITEM_CHUNK):
            keep = rows >= 0
            rows[keep] = mapping[rows[keep].long()]
    return items


def compact_subset(table, feeds, view, device, max_history, *, scattered=False):
    device = torch.device(device)
    selected = table[feeds]
    sizes = selected["M"].to_numpy().astype("i8")
    lengths = np.minimum(selected["H"].to_numpy(), max_history).astype("i8")
    stored = np.maximum(1, lengths)
    original_candidate = selected["cand_off"].to_numpy()
    original_history = selected["hist_off"].to_numpy()
    candidate = np.r_[0, np.cumsum(sizes)]
    history = np.r_[0, np.cumsum(stored)]
    users = selected["user_id"].to_numpy()
    n_candidate, n_history = int(candidate[-1]), int(history[-1])

    casts = {
        "cand_emb_idx": torch.int32, "cand_category_id": torch.int8,
        "cand_target": torch.int8, "cand_pos": torch.int16,
        "hist_emb_idx": torch.int32, "hist_category_id": torch.int8,
        "hist_event_type": torch.int8, "hist_event_source": torch.int8,
        "user_emb": torch.int8,
    }
    fixed_bytes = n_candidate * (28 + 2 * view.n_inputs) + n_history * 7 + len(feeds) * 128
    free = torch.cuda.mem_get_info(device)[0] if device.type == "cuda" else None
    storage = torch.device("cpu") if free is not None and free < fixed_bytes + RESERVE else device
    dense = torch.empty((n_candidate, view.n_inputs), dtype=torch.float16, device=storage)
    numeric = torch.empty((n_candidate, 5), dtype=torch.float32, device=storage)
    fields = {name: torch.empty((len(feeds), 128) if name == "user_emb" else
                                (n_history if name.startswith("hist_") else n_candidate,),
                                dtype=dtype, device=storage) for name, dtype in casts.items()}
    original = {name: read_flat("train", name) for name in casts}
    extra = [load_input("train", col.file) for col in view.columns]
    fvalues = [read_flat("train", f"cand_f{k}") for k in range(1, 6)]
    bank = read_item_embeddings("train")
    used = np.zeros(len(bank), dtype=bool) if storage == device else None
    targets = np.empty(n_candidate, dtype=np.float32)

    def copy(dst, values):
        dst.copy_(torch.from_numpy(np.array(values, copy=True, order="C")))

    chunks = ((i,min(i+1024,len(feeds))) for i in range(0,len(feeds),1024)) if scattered else feed_chunks(feeds)
    for lo, hi in chunks:
        cr = slice(candidate[lo], candidate[hi])
        hr = slice(history[lo], history[hi])
        source_c = slice(original_candidate[lo], original_candidate[hi - 1] + sizes[hi - 1])
        source_h = rows_of_feeds(original_history[lo:hi], stored[lo:hi])
        source_h = np.minimum(source_h, len(original["hist_emb_idx"]) - 1)
        source_users = slice(feeds[lo], feeds[hi - 1] + 1)
        if source_c.stop - source_c.start != cr.stop - cr.start:
            if not scattered:
                raise ValueError("A compact candidate block spans missing rows")
            source_c = rows_of_feeds(original_candidate[lo:hi], sizes[lo:hi])
            source_users = feeds[lo:hi]
        for name, array in original.items():
            if name == "user_emb":
                take, source = slice(lo, hi), source_users
            elif name.startswith("hist_"):
                take, source = hr, source_h
            else:
                take, source = cr, source_c
            values = array[source]
            copy(fields[name][take], values)
            if used is not None and name in ("cand_emb_idx", "hist_emb_idx"):
                used[values[values >= 0]] = True
            if name == "cand_target":
                targets[cr] = values
        copy(numeric[cr], np.column_stack([array[source_c] for array in fvalues]))
        block = np.empty((cr.stop - cr.start, view.n_inputs), dtype=np.float16)
        for k, (col, array) in enumerate(zip(view.columns, extra, strict=True)):
            block[:, k] = col.scale(array[source_c])
        copy(dense[cr], block)

    item_bytes = int(used.sum()) * bank.shape[1] if used is not None else None
    if free is None or (
        used is not None and torch.cuda.mem_get_info(device)[0] >= item_bytes + RESERVE
    ):
        item_table = compact_item_table(bank, used, (fields["cand_emb_idx"], fields["hist_emb_idx"]), device)
    else:
        item_table = HostArray(bank, device)

    def backing(tensor):
        return tensor if storage == device else HostArray(tensor.numpy(), device)

    def small(values):
        return torch.from_numpy(np.array(values, copy=True, order="C")).to(device)

    data = SplitTensors(
        name="train", view=view, device=device, max_history=max_history,
        feed_sizes=sizes, history_lengths=lengths, candidate_offsets=candidate[:-1],
        user_ids=users, targets=targets,
        feed_size=small(sizes), history_length=small(lengths),
        candidate_offset=small(candidate[:-1]), history_offset=small(history[:-1]),
        user_embedding=backing(fields["user_emb"]), is_anonymous=small(users == 0),
        candidate_embedding_row=backing(fields["cand_emb_idx"]),
        candidate_category=backing(fields["cand_category_id"]),
        candidate_numeric=backing(numeric), candidate_target=backing(fields["cand_target"]),
        candidate_position=backing(fields["cand_pos"]), history_embedding_row=backing(fields["hist_emb_idx"]),
        history_category=backing(fields["hist_category_id"]), history_event_type=backing(fields["hist_event_type"]),
        history_event_source=backing(fields["hist_event_source"]), item_table=item_table, inputs=backing(dense),
    )
    location = "CPU-mapped" if isinstance(item_table, HostArray) else str(device)
    print(f"Large subset resident fields: {storage}; item table: {location}; "
          f"scalar/dense bytes {fixed_bytes:,}; selected item bytes {item_bytes}", flush=True)
    return data
