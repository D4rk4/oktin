"""Startup contract for the optional dense worker."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from run import batch_capacity


class BatchConfigTests(unittest.TestCase):
    def setUp(self):
        self.config = SimpleNamespace(model_type="qwen4_moe_text", context=2048, indexer_budget=2048)

    def test_serial_remains_default(self):
        self.config.context = 131072
        with patch.dict(
            os.environ, {"OKTIN_MAX_CONCURRENT": "16", "OKTIN_SPECULATIVE": "dflash2"}, clear=True
        ):
            self.assertEqual(batch_capacity(self.config), 0)

    @patch.dict(os.environ, {"OKTIN_Q4_BATCH": "1"}, clear=True)
    def test_limits(self):
        self.assertEqual(batch_capacity(self.config), 4)
        with patch.dict(os.environ, OKTIN_Q4_BATCH="grouped"):
            self.assertEqual(batch_capacity(self.config), 4)
        for slots in (1, 4, 16):
            os.environ["OKTIN_MAX_CONCURRENT"] = str(slots)
            self.assertEqual(batch_capacity(self.config), slots)
        for key, value in (
            ("OKTIN_MAX_CONCURRENT", "17"),
            ("OKTIN_MAX_CONCURRENT", "0"),
            ("OKTIN_SPECULATIVE", "dflash2"),
            ("OKTIN_ALLOW_PREFIX_CACHE", "1"),
            ("OKTIN_Q4_MAPPED_PLE", "1"),
            ("OKTIN_Q4_BATCH", "yes"),
        ):
            with self.subTest(key=key, value=value), patch.dict(os.environ, {key: value}):
                with self.assertRaises(ValueError):
                    batch_capacity(self.config)

    @patch.dict(os.environ, {"OKTIN_Q4_BATCH": "1"}, clear=True)
    def test_reject_unsupported_geometry(self):
        for key, value in (("model_type", "qwen4_exp"), ("context", 2049), ("indexer_budget", 1024)):
            with self.subTest(key=key), patch.object(self.config, key, value):
                with self.assertRaises(ValueError):
                    batch_capacity(self.config)
