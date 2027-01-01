"""Use independent workers, including the recurrent and sparse state."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from prefill import PrefixCache, prefill
from ssd_prefix import DiskPrefixes
from test_qwen_snapshot import Target


class Restart(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.prompt = list(range(1, 17))

    def turn(self, prompt, scope="red", profile="model", save=False, chunk=4):
        model = Target()
        cache = PrefixCache(disk=DiskPrefixes(self.root, profile, 1 << 20))
        result, _ = prefill(model, prompt, chunk, True, cache=cache, tenant=scope)
        if save:
            cache.flush(model)
        return cache.hit, result.clone(), tuple(t.clone() for t in model.prefix_states())

    def test_exact_extension_and_isolation(self):
        cold = self.turn(self.prompt, save=True)
        self.assertEqual(cold[0], 0)
        exact = self.turn(self.prompt)
        self.assertEqual(exact[0], 16)
        torch.testing.assert_close(exact[1:], cold[1:], rtol=0, atol=0)
        more = self.prompt + [2, 4]
        warm = self.turn(more)
        self.assertEqual(warm[0], 16)
        torch.testing.assert_close(warm[1:], self.turn(more, "blue")[1:], rtol=0, atol=0)
        self.assertEqual(self.turn(self.prompt, "blue")[0], 0)
        self.assertEqual(self.turn(self.prompt, None)[0], 0)
        self.assertEqual(self.turn(self.prompt, profile="other")[0], 0)
        self.assertEqual(self.turn(self.prompt, chunk=8)[0], 0)
        self.assertEqual(self.turn(self.prompt[:-1]+[3])[0], 0)

    def test_retry_after_interrupted_response_and_write_error(self):
        cache = PrefixCache(disk=DiskPrefixes(self.root,"model",1<<20))
        model = Target()
        def evaluate():
            prefill(model,self.prompt,4,True,cache=cache,tenant="red")
        evaluate()
        evaluate()  # first response was interrupted before flush()
        with patch("ssd_prefix.save_file", side_effect=OSError("disk full")) as save:
            cache.flush(model)
            self.assertTrue(save.called)
        evaluate()
        cache.flush(model)
        self.assertEqual(self.turn(self.prompt)[0],16)
        with patch.object(cache.disk, "save") as save:
            evaluate()
            cache.flush(model)
            save.assert_not_called()

    def test_unaligned_and_corrupt(self):
        p = self.prompt[:-1]
        cold = self.turn(p, save=True)
        self.assertEqual(self.turn(p)[0], 15)
        self.assertEqual(self.turn(p+[3])[0], 0)
        file, = self.root.glob("*.safetensors")
        with file.open("r+b") as f:
            f.seek(-1, 2)
            last = f.read(1)[0]
            f.seek(-1, 2)
            f.write(bytes([last ^ 1]))
        self.assertEqual(self.turn(p)[0], 0)
        torch.testing.assert_close(self.turn(p)[1:], cold[1:], rtol=0, atol=0)

    def test_reopen_drops_abandoned_write_and_applies_quota(self):
        self.turn(self.prompt, save=True)
        ignored = self.root / "unrelated.tmp"
        ignored.touch()
        orphan = self.root / ".q4-orphan.tmp"
        orphan.touch()
        DiskPrefixes(self.root, "model", 1)
        self.assertEqual(list(self.root.iterdir()), [ignored])

    def test_no_persistence_by_default(self):
        for mode, spill, reuse in [("strict","1","1"), ("ephemeral","1","1"),
                                    ("standard","0","1"), ("standard","1","0")]:
            with patch.dict(os.environ, {"OKTIN_ZDR_MODE":mode,"OKTIN_ALLOW_KV_SPILL":spill,
                                         "OKTIN_ALLOW_PREFIX_CACHE":reuse,
                                         "OKTIN_KV_CACHE_SSD":str(self.root / "private")}, clear=True):
                cache = PrefixCache.from_environment()
                self.assertIsNone(cache and cache.disk)
                self.assertFalse((self.root / "private").exists())
