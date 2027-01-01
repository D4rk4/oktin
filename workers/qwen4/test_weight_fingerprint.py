"""Check reusable shard digests through the opt-in SSD cache interface."""

import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import ssd_prefix
from prefill import PrefixCache


class WeightFingerprint(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.model = self.root / "model"
        self.model.mkdir()
        self.draft = self.root / "draft"
        draft_a = self.root / "draft-a"
        draft_b = self.root / "draft-b"
        draft_a.mkdir()
        draft_b.mkdir()
        self.draft.symlink_to(draft_a, target_is_directory=True)
        self.draft_b = draft_b

        names = [f"model-{i:05d}-of-00002.safetensors" for i in (1, 2)]
        self.target_shards = [self.model / name for name in names]
        self.draft_shards = [self.draft / name for name in names]
        for i, path in enumerate(self.target_shards):
            path.write_bytes(f"target-shard-{i}".encode())
        for i, name in enumerate(names):
            (draft_a / name).write_bytes(f"draft-a-shard-{i}".encode())
            (draft_b / name).write_bytes(f"draft-b-shard-{i}".encode())
        self.other_files = [self.model / name for name in
                            ("config.json", "tokenizer.model", "template.jinja", "model.py")]
        for path in self.other_files:
            path.write_bytes(b"first content")
        self.native = self.root / "native.so"
        self.native.write_bytes(b"native code")

        env = {"OKTIN_KV_CACHE_SSD": str(self.root / "cache"),
               "OKTIN_KV_CACHE_SCOPE": "red", "OKTIN_MODEL_DIR": str(self.model),
               "OKTIN_DFLASH2_DIR": str(self.draft), "OKTIN_NATIVE": str(self.native),
               "OKTIN_ALLOW_KV_SPILL": "1", "OKTIN_ALLOW_PREFIX_CACHE": "1",
               "OKTIN_ZDR_MODE": "standard"}
        stack.enter_context(patch.dict(os.environ, env, clear=True))
        stack.enter_context(patch("torch.cuda.get_device_capability", return_value=(11, 0)))
        stack.enter_context(patch("torch.cuda.get_device_name", return_value="test"))
        self.weight_reads = []
        self.other_reads = []
        original_digest = ssd_prefix._digest

        def digest(file):
            path = Path(file.name)
            (self.weight_reads if path.suffix == ".safetensors" else self.other_reads).append(path)
            return original_digest(file)

        stack.enter_context(patch("ssd_prefix._digest", side_effect=digest))

    def profile(self):
        self.weight_reads.clear()
        self.other_reads.clear()
        cache = PrefixCache.from_environment()
        self.assertIsNotNone(cache)
        self.assertIsNotNone(cache.disk)
        return cache.disk.profile

    def assert_weight_reads(self, paths):
        self.assertCountEqual([path.resolve() for path in self.weight_reads],
                              [path.resolve() for path in paths])

    def test_warm_build_skips_weights_but_rehashes_other_inputs(self):
        cold = self.profile()
        self.assert_weight_reads(self.target_shards + self.draft_shards)
        self.assertEqual(self.profile(), cold)
        self.assert_weight_reads([])
        self.assertTrue(set(self.other_files + [self.native]).issubset(self.other_reads))

        config = self.other_files[0]
        before = config.stat()
        config.write_bytes(b"other content")
        os.utime(config, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertNotEqual(self.profile(), cold)
        self.assert_weight_reads([])

    def test_changed_shard_with_original_size_and_mtime_is_rehashed(self):
        cold = self.profile()
        self.assertEqual(self.profile(), cold)
        shard = self.target_shards[0]
        before = shard.stat()
        shard.write_bytes(b"changed-shard-")
        os.utime(shard, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = shard.stat()
        self.assertEqual((after.st_ino, after.st_size, after.st_mtime_ns),
                         (before.st_ino, before.st_size, before.st_mtime_ns))
        self.assertNotEqual(after.st_ctime_ns, before.st_ctime_ns)
        changed = self.profile()
        self.assertNotEqual(changed, cold)
        self.assert_weight_reads([self.target_shards[0]])
        self.assertEqual(self.profile(), changed)
        self.assert_weight_reads([])

    def test_replaced_shard_with_original_size_and_mtime_is_rehashed(self):
        cold = self.profile()
        shard = self.target_shards[0]
        before = shard.stat()
        replacement = self.model / "replacement"
        replacement.write_bytes(b"changed-shard-")
        os.utime(replacement, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(replacement, shard)
        after = shard.stat()
        self.assertEqual((after.st_size, after.st_mtime_ns), (before.st_size, before.st_mtime_ns))
        self.assertNotEqual(after.st_ino, before.st_ino)
        self.assertNotEqual(self.profile(), cold)
        self.assert_weight_reads([self.target_shards[0]])

    def test_swapping_draft_directory_symlink_rehashes_draft_only(self):
        cold = self.profile()
        self.draft.unlink()
        self.draft.symlink_to(self.draft_b, target_is_directory=True)
        self.assertNotEqual(self.profile(), cold)
        self.assert_weight_reads(self.draft_shards)

    def test_explicit_verification_reads_all_weights_without_changing_profile(self):
        cold = self.profile()
        self.assertEqual(self.profile(), cold)
        self.assert_weight_reads([])
        os.environ["OKTIN_KV_VERIFY_WEIGHTS"] = "1"
        self.assertEqual(self.profile(), cold)
        self.assert_weight_reads(self.target_shards + self.draft_shards)
        del os.environ["OKTIN_KV_VERIFY_WEIGHTS"]
        self.assertEqual(self.profile(), cold)
        self.assert_weight_reads([])

    def test_scopes_have_separate_weight_manifests(self):
        red = self.profile()
        self.assertEqual(self.profile(), red)
        self.assert_weight_reads([])
        os.environ["OKTIN_KV_CACHE_SCOPE"] = "blue"
        blue = self.profile()
        self.assertNotEqual(blue, red)
        self.assert_weight_reads(self.target_shards + self.draft_shards)
        self.assertEqual(self.profile(), blue)
        self.assert_weight_reads([])
        os.environ["OKTIN_KV_CACHE_SCOPE"] = "red"
        self.assertEqual(self.profile(), red)
        self.assert_weight_reads([])

    def test_malformed_manifest_rehashes_and_recovers(self):
        cold = self.profile()
        manifest, = (self.root / "cache" / "oktin-qwen4-v1").glob("weights-*.json")
        for invalid in (b"{", b'{"unexpected": true}'):
            with self.subTest(invalid=invalid):
                manifest.write_bytes(invalid)
                self.assertEqual(self.profile(), cold)
                self.assert_weight_reads(self.target_shards + self.draft_shards)
                self.assertEqual(self.profile(), cold)
                self.assert_weight_reads([])

    def test_reuse_restores_real_snapshot_across_new_instances(self):
        from prefill import prefill
        from test_qwen_snapshot import Target

        def run():
            model = Target()
            cache = PrefixCache.from_environment()
            prefill(model, list(range(1, 17)), 4, True, cache=cache, tenant="client")
            cache.flush(model)
            return cache.hit

        self.assertEqual(run(), 0)
        self.weight_reads.clear()
        self.assertEqual(run(), 16)
        # Loading the actual KV snapshot is still checksummed on every restore.
        self.assertEqual(len(self.weight_reads), 1)
        self.assertEqual(self.weight_reads[0].parent.name, "oktin-qwen4-v1")
        self.target_shards[0].write_bytes(b"retrained")
        self.assertEqual(run(), 0)

    def test_verification_option_must_be_unambiguous(self):
        os.environ["OKTIN_KV_VERIFY_WEIGHTS"] = "sometimes"
        with self.assertRaises(ValueError):
            self.profile()
        self.assert_weight_reads([])

    def test_boot_change_rechecks_weights_without_changing_content_identity(self):
        with patch("weight_memo._boot", return_value="system-a"):
            original = self.profile()
        with patch("weight_memo._boot", return_value="system-b"):
            self.assertEqual(self.profile(), original)
        self.assert_weight_reads(self.target_shards + self.draft_shards)


if __name__ == "__main__":
    unittest.main()
