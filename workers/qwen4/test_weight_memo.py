"""Integrity and fallback cases for the private weight digest manifest."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from weight_memo import weight_digests


class WeightMemoTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.path = self.root / "example.safetensors"
        self.path.write_bytes(b"fixture")

    @staticmethod
    def digest(f):
        return hashlib.sha256(f.read()).hexdigest()

    def test_change_during_read_is_never_published(self):
        def replace(file):
            result = self.digest(file)
            other = Path(file.name).with_suffix(".tmp")
            other.write_bytes(b"new")
            other.replace(self.path)
            return result
        with self.assertRaisesRegex(RuntimeError, "changed"):
            weight_digests([self.path], self.root, "scope", replace)
        self.assertFalse(list(self.root.glob("weights-*.json")))

    def test_opened_shard_must_match_the_stat_target(self):
        # A symlink could briefly point at another file, then point back.
        other = self.root / "other.safetensors"
        other.write_bytes(b"other")
        original = Path.open

        def swapped(path, *args, **kwargs):
            return original(other if path == self.path else path, *args, **kwargs)

        with patch.object(Path, "open", swapped), self.assertRaisesRegex(RuntimeError, "changed"):
            weight_digests([self.path], self.root, "scope", self.digest)
        self.assertFalse(list(self.root.glob("weights-*.json")))

    def test_failed_manifest_write_keeps_the_verified_digest(self):
        with patch("weight_memo.os.replace", side_effect=OSError("no space")):
            digests, hits = weight_digests([self.path], self.root, "scope", self.digest)
        self.assertEqual(hits, 0)
        self.assertEqual(digests[self.path], hashlib.sha256(b"fixture").hexdigest())
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_valid_json_with_corrupted_digest_is_rebuilt(self):
        actual, _ = weight_digests([self.path], self.root, "scope")
        manifest, = self.root.glob("weights-*.json")
        self.assertEqual(manifest.stat().st_mode & 0o777, 0o600)
        data = json.loads(manifest.read_bytes())
        key, = data["shards"]
        data["shards"][key] = "0" * 64
        manifest.write_text(json.dumps(data))
        self.assertEqual(weight_digests([self.path], self.root, "scope"), (actual, 0))
        self.assertEqual(weight_digests([self.path], self.root, "scope"), (actual, 1))

    def test_manifest_symlink_cannot_change_another_file(self):
        original, _ = weight_digests([self.path], self.root, "scope")
        manifest, = self.root.glob("weights-*.json")
        other = self.root / "other"
        manifest.rename(other)
        contents = other.read_bytes()
        manifest.symlink_to(other)
        self.assertEqual(weight_digests([self.path], self.root, "scope"), (original, 0))
        self.assertFalse(manifest.is_symlink())
        self.assertEqual(other.read_bytes(), contents)

    def test_empty_or_invalid_inputs(self):
        self.assertEqual(weight_digests([], self.root, "scope"), ({}, 0))
        with self.assertRaises(ValueError):
            weight_digests([self.root], self.root, "scope")
        self.assertEqual(list(self.root.iterdir()), [self.path])

    def test_hot_shard_moving_during_another_hash_stops_the_build(self):
        weight_digests([self.path], self.root, "scope")
        second = self.root / "other.safetensors"
        second.write_bytes(b"second")

        def mutate_hot_shard(file):
            self.path.write_bytes(b"changed length")
            return self.digest(file)

        with self.assertRaisesRegex(RuntimeError, "changed"):
            weight_digests([self.path, second], self.root, "scope", mutate_hot_shard)
        _, hits = weight_digests([self.path, second], self.root, "scope")
        self.assertEqual(hits, 0)

    def test_oversized_manifest_is_ignored(self):
        original, _ = weight_digests([self.path], self.root, "scope")
        with patch("weight_memo._MAX_MANIFEST", 32):
            self.assertEqual(weight_digests([self.path], self.root, "scope"), (original, 0))
            self.assertEqual(weight_digests([self.path], self.root, "other"), (original, 0))
        self.assertEqual(len(list(self.root.glob("weights-*.json"))), 1)
