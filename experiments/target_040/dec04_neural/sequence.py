"""Dense next-action supervision on short causal windows of source histories."""

import torch
from torch import nn
from torch.nn import functional as F


WINDOW = 72
WIDTH = 96
LOW_NAMES = (
    "next_feed_new",
    "next_new",
    "next_feed_new_noid",
    "hmax32",
    "hmax8",
    "idmax32",
    "last_item",
    "last_state",
    "raw_user",
    "hmax32_noid",
    "hmax8_noid",
    "idmax8",
)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, WIDTH * 3)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 2 * WIDTH),
            nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(2 * WIDTH, WIDTH),
        )

    def forward(self, x):
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=-1)
        shape = (x.shape[0], x.shape[1], 3, WIDTH // 3)
        tensors = [z.reshape(shape).transpose(1, 2) for z in (q, k, v)]
        causal = F.scaled_dot_product_attention(
            *tensors, is_causal=True, dropout_p=0.05 if self.training else 0
        )
        x = x + self.out(causal.transpose(1, 2).flatten(2))
        return x + self.ff(x)


class Sequence(nn.Module):
    def __init__(self, frequency=None):
        super().__init__()
        self.item = nn.Sequential(nn.Linear(128, 192), nn.GELU(), nn.Linear(192, WIDTH))
        self.cat = nn.Embedding(64, WIDTH)
        self.kind = nn.Embedding(16, WIDTH)
        self.source = nn.Embedding(32, WIDTH)
        self.slot = nn.Embedding(WINDOW, WIDTH)
        self.item_norm = nn.LayerNorm(WIDTH)
        self.blocks = nn.Sequential(Block(), Block(), nn.LayerNorm(WIDTH))
        self.query = nn.Linear(WIDTH, WIDTH)
        self.graph = nn.Linear(WIDTH, 64)
        self.next_category = nn.Linear(WIDTH, 64)
        self.next_kind = nn.Linear(WIDTH, 16)
        self.novel_query = nn.ModuleList(
            [nn.Linear(WIDTH, WIDTH, bias=False) for _ in range(2)]
        )
        for layer in self.novel_query:
            nn.init.eye_(layer.weight)
        if frequency is not None:
            self.id_residual = nn.Embedding(
                len(frequency), 32, padding_idx=0, sparse=True
            )
            nn.init.normal_(self.id_residual.weight, std=0.15)
            with torch.no_grad():
                self.id_residual.weight[0].zero_()
            self.id_projection = nn.Linear(32, WIDTH, bias=False)
            self.register_buffer(
                "log_frequency", torch.as_tensor(frequency).float().log()
            )

    def representation(self, content, category, ids=None):
        y = self.item(12 * content) + self.cat(category)
        if ids is not None:
            if self.training:
                # Set dropped identities to the same zero vector used by a novel item.
                ids = ids.masked_fill(torch.rand(ids.shape, device=ids.device) < 0.4, 0)
            y = y + self.id_projection(self.id_residual(ids))
        return self.item_norm(y)

    def targets(self, content, category, ids=None):
        return F.normalize(self.representation(content, category, ids).float(), dim=-1)

    def states(self, content, category, event, source, ids=None):
        # Inputs are oldest first and right padded. A real query can attend only to
        # real, earlier tokens, so right padding needs no attention mask.
        slots = torch.arange(content.shape[1], device=content.device)[None]
        item = self.representation(content, category, ids)
        h = self.blocks(
            item + self.kind(event) + self.source(source) + self.slot(slots)
        )
        return F.normalize(self.query(h).float(), dim=-1)

    @staticmethod
    def novel_positions(item_ids, valid, kind, source, slots):
        length = item_ids.shape[1]
        index = torch.arange(length, device=item_ids.device)
        observed = valid & (item_ids >= 0)
        equal = item_ids[:, :, None] == item_ids[:, None, :]
        first = torch.where(
            equal & observed[:, None, :], index[None, None], length
        ).amin(-1)
        # A future target may appear twice after the query. Its first occurrence
        # in the whole window must still be later than the query prefix.
        eligible = observed[:, None] & (first[:, None] > slots[None, :, None])
        feed_open = ((kind == 1) & (source == 1))[:, None]
        return [
            torch.where(mask, index[None, None], length).amin(-1)
            for mask in (eligible & feed_open, eligible)
        ]

    def novelty_loss(
        self, state, content, category, kind, source, item_ids, valid, hot, shift
    ):
        n, length = item_ids.shape
        slots = torch.arange(shift, length - 1, 16, device=state.device)
        indices = self.novel_positions(item_ids, valid, kind, source, slots)
        loss = state.sum() * 0
        for head, targets in zip(self.novel_query, indices, strict=True):
            use = valid[:, slots] & (targets < length)
            feeds = torch.arange(n, device=state.device)[:, None].expand_as(use)[use]
            if len(feeds) < 2:
                continue
            query_slots = slots[None].expand_as(use)[use]
            target_slots = targets[use]
            target_ids = item_ids[feeds, target_slots]
            warm = hot[feeds, target_slots] if hot is not None else None
            rep = self.targets(
                content[feeds, target_slots], category[feeds, target_slots], warm
            )
            q = F.normalize(head(state[feeds, query_slots]).float(), dim=-1)
            logits = 18 * (q @ rep.T).float()
            if warm is not None:
                logits = logits - 0.5 * self.log_frequency[warm][None]
            matched = (feeds[:, None] == feeds[None]) | (
                target_ids[:, None] == target_ids[None]
            )
            labels = torch.arange(len(feeds), device=state.device)
            matched[labels, labels] = False
            loss = loss + F.cross_entropy(logits.masked_fill(matched, -1000), labels)
        return loss

    def contrastive(
        self,
        content,
        category,
        kind,
        source,
        item_ids,
        valid,
        stride,
        shift,
        sparse_ids=None,
    ):
        n = len(content)
        state = self.states(content, category, kind, source, sparse_ids)
        # A query at t can score event t+1 only. Use many offsets in every feed,
        # rotate the phase, and exclude all events beyond the real sequence.
        slots = torch.arange(shift + 1, content.shape[1], stride, device=content.device)
        eligible = valid[:, slots] & (item_ids[:, slots] >= 0)
        feeds = torch.arange(n, device=content.device)[:, None].expand_as(eligible)[
            eligible
        ]
        target_slots = slots[None].expand_as(eligible)[eligible]
        if len(feeds) < 3:
            return state.sum() * 0, len(feeds)
        category_y = category[feeds, target_slots]
        item_y = item_ids[feeds, target_slots]
        query = state[feeds, target_slots - 1]
        hot = sparse_ids[feeds, target_slots] if sparse_ids is not None else None
        target = self.targets(content[feeds, target_slots], category_y, hot)
        logits = (query @ target.T).float() * 18
        if hot is not None:
            # Approximate the sampling frequency of in-batch targets with source counts.
            logits = logits - 0.5 * self.log_frequency[hot][None]
        pos = logits.diagonal()[:, None]
        exclude = (item_y[:, None] == item_y[None]) | (feeds[:, None] == feeds[None])
        negatives = logits.masked_fill(exclude, -1000)
        uniform = torch.logsumexp(torch.cat([pos, negatives], 1), 1) - pos[:, 0]
        same_cat = negatives.masked_fill(category_y[:, None] != category_y[None], -1000)
        hardest = same_cat.topk(min(24, len(feeds)), 1).values
        within_cat = torch.logsumexp(torch.cat([pos, hardest], 1), 1) - pos[:, 0]
        # Feed card views are the closest source action to the competition click.
        weight = 1.0 + 0.5 * (
            (kind[feeds, target_slots] == 1) & (source[feeds, target_slots] == 1)
        )
        next_cat = F.cross_entropy(self.next_category(8 * query).float(), category_y)
        next_kind = F.cross_entropy(
            self.next_kind(8 * query).float(), kind[feeds, target_slots]
        )
        retrieval = ((0.65 * uniform + 0.35 * within_cat) * weight).sum() / weight.sum()
        novel = self.novelty_loss(
            state, content, category, kind, source, item_ids, valid, sparse_ids, shift
        )
        return retrieval + 0.12 * next_cat + 0.04 * next_kind + 0.20 * novel, len(feeds)

    def affinities(self, b, export=False):
        n = b.history_unit.shape[0]
        length = b.history_mask.sum(1).clamp_max(WINDOW)
        size = min(WINDOW, b.history_unit.shape[1])
        slots = torch.arange(size, device=b.device)[None]
        reverse = (length[:, None] - 1 - slots).clamp(min=0)
        feeds = torch.arange(n, device=b.device)[:, None]
        hist_ids = getattr(b, "history_sid", None)
        state = self.states(
            b.history_unit[feeds, reverse],
            b.history_category[feeds, reverse],
            b.history_event_type[feeds, reverse],
            b.history_event_source[feeds, reverse],
            hist_ids[feeds, reverse] if hist_ids is not None else None,
        )
        candidate = self.targets(
            b.candidate_unit, b.candidate_category, getattr(b, "candidate_sid", None)
        )
        sim = (candidate @ state.transpose(1, 2)).float() * 10
        age = length[:, None] - 1 - slots
        cols = []
        for lag in (0, 1, 3, 7):
            at = (length - 1 - lag).clamp(min=0)
            cols.append(torch.where(length[:, None] > lag, sim[feeds[:, 0], :, at], 0))
        for window in (4, 16, 72):
            use = ((age >= 0) & (age < window))[:, None, :]
            cols.extend(
                (
                    (sim * use).sum(-1) / use.sum(-1).clamp_min(1),
                    torch.where(
                        length[:, None] > 0, sim.masked_fill(~use, -20).amax(-1), 0
                    ),
                )
            )
        primary = torch.stack(cols, -1)
        if not export:
            return primary
        idx = torch.arange(n, device=b.device)
        last = state[idx, (length - 1).clamp_min(0)] * (length[:, None] > 0)
        queries = [F.normalize(h(last).float(), dim=-1) for h in self.novel_query]
        cand_noid = self.targets(b.candidate_unit, b.candidate_category)
        hist_noid = self.targets(b.history_unit[:, :32], b.history_category[:, :32])
        recent_id = hist_ids[:, :32] if hist_ids is not None else None
        hist = (
            self.targets(b.history_unit[:, :32], b.history_category[:, :32], recent_id)
            if recent_id is not None
            else hist_noid
        )

        def qscore(q, candidates):
            return 18 * torch.einsum("nd,ncd->nc", q, candidates).float()

        def hscore(candidates, history, valid):
            cos = (candidates @ history.transpose(1, 2)).float().masked_fill(~valid, -2)
            return cos.amax(-1), cos[:, :, :8].amax(-1), cos[:, :, 0]

        ok = b.history_mask[:, None, :32]
        mx32, mx8, most_recent = hscore(candidate, hist, ok)
        mx32_noid, mx8_noid, _ = hscore(cand_noid, hist_noid, ok)
        im32, im8 = torch.full_like(mx32, -2), torch.full_like(mx8, -2)
        if recent_id is not None:
            cid = b.candidate_sid
            id_vec = F.normalize(self.id_residual(cid).float(), dim=-1)
            history_vec = F.normalize(self.id_residual(recent_id).float(), dim=-1)
            im32, im8, _ = hscore(
                id_vec,
                history_vec,
                (cid[:, :, None] > 0) & (recent_id[:, None] > 0) & ok,
            )
        low = torch.stack(
            (
                qscore(queries[0], candidate),
                qscore(queries[1], candidate),
                qscore(queries[0], cand_noid),
                mx32,
                mx8,
                im32,
                most_recent,
                qscore(last, candidate),
                torch.einsum("bd,bnd->bn", b.user_unit, b.candidate_unit).float(),
                mx32_noid,
                mx8_noid,
                im8,
            ),
            -1,
        )
        return primary, low, last
