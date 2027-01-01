"""Optional DFlash2 optimizations for Thor. All decisions still use the full target."""
import torch
import torch.nn.functional as F

from screened import int8_scores


class RecentTable:
    """A fixed rank prefix plus private copies of recently observed INT8 rows."""
    def __init__(self, table, base=131072, slots=4096):
        w, s = table
        if base < 16 or slots < 16 or base % 16 or slots % 16 or base + slots > len(w):
            raise ValueError("invalid vocabulary tile count")
        self.table = table
        self.base = base
        self.slots = slots
        self.prefix = w[:base], s[:base]
        self.extra = torch.empty_like(w[:slots]), torch.empty_like(s[:slots])
        self.ids = torch.arange(base + slots, device=w.device)
        self.reset()

    def reset(self):
        # Seed the tail with the end of the vocabulary, including special tokens.
        # All three buffers keep their addresses for already-captured graphs.
        end = len(self.table[0])
        self.rows = list(range(end - self.slots, end))
        self.seen = set(self.rows)
        self.cursor = 0
        torch.arange(end - self.slots, end, out=self.ids[self.base:])
        for dst, src in zip(self.extra, self.table):
            dst.copy_(src[-self.slots:])

    def observe(self, tokens):
        changed = {}
        for token in tokens:
            if token < self.base or token in self.seen:
                continue
            i = self.cursor
            self.seen.remove(self.rows[i])
            self.rows[i] = changed[i] = token
            self.seen.add(token)
            self.cursor = (i + 1) % self.slots
        if not changed:
            return
        slots, ids = self.ids.new_tensor(list(changed.items())).T
        self.ids[self.base:].index_copy_(0, slots, ids)
        for dst, src in zip(self.extra, self.table):
            dst.index_copy_(0, slots, src.index_select(0, ids))

    def shortlist(self, api, q, scale):
        scores = torch.cat((int8_scores(api, q, scale, self.prefix),
                            int8_scores(api, q, scale, self.extra)), 1)
        local = scores.topk(64).indices
        return self.ids.index_select(0, local.flatten()).view_as(local)


def folded_attention(q, k, v, mask):
    """Eight query heads share each KV head. Fold them into the row dimension."""
    n, h, width = q.shape
    groups = k.size(1)
    q = q.view(n, groups, h // groups, width).transpose(0, 1)
    q = q.reshape(groups, n * (h // groups), width)
    mask = mask.repeat_interleave(h // groups, dim=0)
    y = F.scaled_dot_product_attention(q[None], k.transpose(0, 1)[None],
                                       v.transpose(0, 1)[None], attn_mask=mask)
    return y[0].view(groups, n, h // groups, width).transpose(0, 1).reshape(n, -1)
