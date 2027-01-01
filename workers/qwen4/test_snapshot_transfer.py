"""Regression checks for first access to unaligned snapshot storage."""
import ctypes
import mmap
import unittest

import torch

import qwen_snapshot


def resident(buf):
    vec = (ctypes.c_ubyte * (len(buf) // mmap.PAGESIZE))()
    ptr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
    check = ctypes.CDLL(None, use_errno=True).mincore
    if check(ctypes.c_void_p(ptr), ctypes.c_size_t(len(buf)), vec):
        raise OSError(ctypes.get_errno(), "mincore")
    return [i for i, flag in enumerate(vec) if flag & 1]


class TransferTests(unittest.TestCase):
    def test_prefault_unaligned_span_including_tail_and_no_neighbor(self):
        # The file page cache may already be warm while this mapping is new.
        # An untouched private anonymous mapping makes the reads observable.
        size = mmap.PAGESIZE
        with mmap.mmap(-1, 36 * size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON) as buf:
            tensor = torch.frombuffer(buf, dtype=torch.bfloat16, count=16 * size, offset=size + 88)
            try:
                self.assertEqual(resident(buf), [])
                qwen_snapshot.prefault(tensor)
                self.assertEqual(resident(buf), list(range(1, 34)))
            finally:
                del tensor

    def test_one_unaligned_page_covers_two_physical_pages(self):
        size = mmap.PAGESIZE
        with mmap.mmap(-1, 4 * size, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON) as buf:
            tensor = torch.frombuffer(buf, dtype=torch.uint8, count=size, offset=size + 1)
            try:
                qwen_snapshot.prefault(tensor)
                self.assertEqual(resident(buf), [1, 2])
            finally:
                del tensor

    def test_cpu_snapshots_borrow_contiguous_storage(self):
        host = torch.arange(mmap.PAGESIZE * 2, dtype=torch.float32)
        saved = qwen_snapshot.host_snapshot(host)
        self.assertEqual(saved.data_ptr(), host.data_ptr())
        self.assertFalse(saved.requires_grad)
        self.assertTrue(torch.equal(saved, host))

    def test_prefault_is_read_only_for_every_storage_format(self):
        for dtype in (torch.float32, torch.bfloat16, torch.float8_e4m3fn, torch.int64):
            buf = torch.arange(64 * mmap.PAGESIZE, dtype=torch.int64).to(torch.uint8)
            original = buf.clone()
            tensor = buf.view(dtype)
            qwen_snapshot.prefault(tensor)
            qwen_snapshot.prefault(tensor[:0])
            self.assertTrue(torch.equal(buf, original))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA transfer test")
    def test_cuda_snapshot_round_trip_nondefault_stream(self):
        with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
            for dtype in (torch.float32, torch.bfloat16, torch.float8_e4m3fn, torch.int64):
                raw = torch.arange(64 * mmap.PAGESIZE, dtype=torch.int64).to(torch.uint8)
                tensor = raw.view(dtype).cuda()
                saved = qwen_snapshot.host_snapshot(tensor)
                self.assertEqual(saved.device.type, "cpu")
                self.assertTrue(torch.equal(raw, saved.view(torch.uint8)))
                tensor.zero_()
                qwen_snapshot.copy_from_host(tensor, saved)
                self.assertTrue(torch.equal(tensor.view(torch.uint8).cpu(), raw))
