"""Startup contract for the optional grouped worker."""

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

    @patch.dict(os.environ, {"OKTIN_Q4_BATCH": "grouped"}, clear=True)
    def test_grouped_can_cross_the_index_budget(self):
        for size in (2048, 2049, 32768, 131072, 262144):
            with self.subTest(context=size):
                self.config.context = size
                self.assertEqual(batch_capacity(self.config), 4)
        self.config.context = 262145
        with self.assertRaises(ValueError):
            batch_capacity(self.config)

    @patch.dict(os.environ, {"OKTIN_Q4_BATCH": "1"}, clear=True)
    def test_reject_unsupported_geometry(self):
        for key, value in (("model_type", "qwen4_exp"), ("context", 2049), ("indexer_budget", 1024)):
            with self.subTest(key=key), patch.object(self.config, key, value):
                with self.assertRaises(ValueError):
                    batch_capacity(self.config)

    def test_serial_reference_feeds_back_its_previous_token(self):
        import torch
        from unittest.mock import Mock
        from run import Engine

        engine = SimpleNamespace(
            c=SimpleNamespace(context=2048, indexer_budget=2048, indexer_compress_ratio=4),
            chunk=128,
            greedy=None,
            cache=None,
            tenant=None,
            model=object(),
        )
        engine.decode = Mock(side_effect=[torch.tensor([5.0, 1.0]), torch.tensor([2.0, 6.0])])
        with patch("run.prefill", return_value=(torch.tensor([0.0, 1.0]), None)):
            result = list(Engine.generate(engine, [5, 6], 3, 0, 1.0, 1, None))
        self.assertEqual(result, [1, 0, 1])
        self.assertEqual([c.args for c in engine.decode.call_args_list], [(1, 2), (0, 3)])
