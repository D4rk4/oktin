"""Dispatch for full-precision indexed vocabulary projection."""
import os
import unittest
from unittest.mock import Mock, patch

import torch

from weights import native, project


class IndexedHeadTest(unittest.TestCase):
    def load(self, device, enabled):
        lib = Mock()
        del lib.oktin_q4_logits
        with (patch.dict(os.environ, {"OKTIN_Q4_INDEXED_FP32_HEAD": enabled}, clear=True),
              patch("weights.C.CDLL", return_value=lib),
              patch("torch.cuda.get_device_capability", return_value=device)):
            return native("stub")

    def test_generic_indexed_head_without_native_vocabulary_kernel(self):
        for device in ((8, 9), (12, 0), (12, 1)):
            with self.subTest(device=device):
                self.assertTrue(self.load(device, "1").indexed_fp32_head)
                self.assertFalse(self.load(device, "0").indexed_fp32_head)

    def test_selected_native_head_needs_its_symbol(self):
        with self.assertRaisesRegex(RuntimeError, "vocabulary kernel"):
            self.load((11, 0), "1")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_close_logits_keep_their_order(self):
        # Both dot products round to 1.0 in BF16. The second is strictly larger.
        api = self.load((12, 0), "1")
        x = torch.ones(1, 16, device="cuda", dtype=torch.bfloat16)
        weight = torch.zeros(2, 16, device="cuda", dtype=x.dtype)
        weight[:, 0] = 1
        weight[1, 1] = 2 ** -10
        narrow = project(api, x, weight)
        wide = project(api, x, weight, fp32=True)
        self.assertEqual(wide.dtype, torch.float32)
        self.assertEqual(narrow.argmax().item(), 0)
        self.assertEqual(wide.argmax().item(), 1)
        torch.testing.assert_close(wide, x.float() @ weight.float().T, rtol=0, atol=0)
