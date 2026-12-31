"""Suffix proposals from the same bounded history as the native daemon."""
import ctypes as C
from array import array

import torch


class Ngram:
    width = 8
    layers = ()

    def __init__(self, api):
        self._draft = api.oktin_q4_ngram
        ptr = C.POINTER(C.c_uint32)
        self._draft.argtypes = [ptr, C.c_size_t, ptr, C.c_size_t]
        self._draft.restype = C.c_int
        self._history = array("I")
        self._seen = 0

    def propose(self, hidden, ids, start):
        if start == 0:
            del self._history[:]
            self._seen = 0
        if (start != self._seen or ids.ndim != 1 or not len(ids)
                or ids.dtype != torch.long or not ids.is_cuda):
            raise ValueError("invalid accepted n-gram prefix")
        # propose_ngram_draft searches only the final 4096 tokens.
        accepted = ids[-4096:].cpu().tolist()
        if min(accepted) < 0 or max(accepted) > 0xffffffff:
            raise ValueError("token ID outside uint32")
        self._history.extend(accepted)
        del self._history[:-4096]
        self._seen += len(ids)
        history = (C.c_uint32 * len(self._history)).from_buffer(self._history)
        out = (C.c_uint32 * self.width)()
        n = self._draft(history, len(history), out, self.width)
        if not 0 <= n <= self.width:
            raise RuntimeError("invalid native n-gram proposal")
        return ids.new_tensor(out[:n])
