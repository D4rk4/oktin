"""Gather active FP8 PLE rows directly from checkpoint-backed CPU tensors."""
import torch


class MappedRows:
    """Keep the original safetensors mappings alive without copying the table."""

    def __init__(self, shards):
        if not shards or any(x.ndim != 2 or x.size(1) != shards[0].size(1) or
                             x.device.type != "cpu" or x.dtype != torch.uint8 or not len(x)
                             for x in shards):
            raise ValueError("expected non-empty byte rows of equal width")
        self.shards = tuple(shards)
        self.ends = torch.tensor([len(x) for x in shards], dtype=torch.long).cumsum(0)
        self.starts = [0, *self.ends.tolist()[:-1]]

    @classmethod
    def from_checkpoint(cls, shards):
        """Suppress sequential readahead for the sparse, file-backed lookup."""
        import ctypes
        import mmap

        table = cls(shards)
        mode = getattr(mmap, "MADV_RANDOM", None)
        if mode is None:
            return table
        advise = getattr(ctypes.CDLL(None), "madvise", None)
        if advise is not None:
            advise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
            advise.restype = ctypes.c_int
            for slab in table.shards:
                if slab.is_contiguous():
                    # Each element is one byte. SafeTensors data can start
                    # after a non-aligned header. Only the start must align.
                    ptr = slab.data_ptr()
                    start = ptr - ptr % mmap.PAGESIZE
                    # A rejected hint affects I/O only. Keep the same mapping.
                    advise(start, ptr - start + slab.numel(), mode)
        return table

    def index_select(self, dim, ids):
        if dim != 0 or ids.ndim != 1 or ids.dtype != torch.long:
            raise ValueError("expected flat PLE row IDs")
        rows = ids.cpu().contiguous()
        if len(rows) and (rows.min() < 0 or rows.max() >= self.ends[-1]):
            raise IndexError("PLE row outside checkpoint")
        # A partial final shard and repeated IDs are both normal. Group once
        # by backing mapping and scatter back to the original token order.
        groups = torch.bucketize(rows, self.ends, right=True)
        sorted_groups, order = groups.sort()
        indices = rows.index_select(0, order)
        parts, lengths = torch.unique_consecutive(sorted_groups, return_counts=True)
        out = self.shards[0].new_empty(len(rows), self.shards[0].size(1))
        start = 0
        for i, count in zip(parts.tolist(), lengths.tolist()):
            section = slice(start, start + count)
            local = indices[section] - self.starts[i]
            out.index_copy_(0, order[section], self.shards[i].index_select(0, local))
            start += count
        return out.to(ids.device)
