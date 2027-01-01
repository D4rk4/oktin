"""Private, opt-in Qwen4 endpoint snapshots. Files contain sensitive model state."""
import fcntl
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import stat
import struct
import tempfile
import time
from contextlib import contextmanager

from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from weight_memo import sha256_file as _digest, weight_digests
from qwen_snapshot import host_snapshot, restore_tensors, snapshot_tensors


_VERSION = "oktin-qwen4-v1"
_ENTRY = re.compile(r"([0-9a-f]{64})-([1-9][0-9]{0,8})-([0-9a-f]{64})\.safetensors")
_ERRORS = (OSError, ValueError, SafetensorError)


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def _runtime_versions():
    versions = {}
    for package in ("flashinfer-python", "vllm", "triton", "mjolnir", "nvidia-cutlass-dsl",
                    "flash-linear-attention", "safetensors"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def _profile_files():
    source = Path(__file__).parent
    files = sorted(source.glob("*.py")) + [Path(os.getenv("OKTIN_NATIVE", "/opt/oktin/libqwen4_native.so"))]
    for key in ("OKTIN_MODEL_DIR", "OKTIN_DFLASH2_DIR"):
        if key in os.environ:
            root = Path(os.environ[key])
            files.extend(sorted(p for p in root.iterdir()
                                if p.suffix in (".safetensors", ".json", ".model", ".jinja", ".py")))
    return files


def _fingerprint(directory, scope):
    import torch

    h = hashlib.sha256(_VERSION.encode())
    flags = {k: v for k, v in os.environ.items()
             if k.startswith(("OKTIN_Q4_", "OKTIN_CUDA_")) or
             k in ("OKTIN_CONTEXT", "OKTIN_SPECULATIVE", "OKTIN_GRAPHS", "Q4_ENCODER_SHA256")}
    h.update(_json((flags, _runtime_versions(), torch.__version__, torch.version.cuda,
                    torch.cuda.get_device_capability(), torch.cuda.get_device_name())))
    files = _profile_files()
    verify = os.getenv("OKTIN_KV_VERIFY_WEIGHTS", "0")
    if verify not in ("0", "1"):
        raise ValueError("OKTIN_KV_VERIFY_WEIGHTS must be 0 or 1")
    weights = [path for path in files if path.suffix == ".safetensors"]
    hashes, reused = weight_digests(weights, directory, scope, _digest, verify=verify == "1")
    print(f"ssd_prefix weights reused={reused} hashed={len(hashes) - reused}", flush=True)
    for path in files:
        h.update(_json(path.name))
        if path in hashes:
            h.update(hashes[path].encode())
        else:
            with path.open("rb") as f:
                h.update(_digest(f).encode())
    return h.hexdigest()


def _key(profile, key, tokens):
    return hashlib.sha256(_json((profile, key)) + struct.pack(f"<{len(tokens)}I", *tokens)).hexdigest()


def _report(action, start, end, size):
    print(f"ssd_prefix {action} tokens={end} bytes={size} seconds={time.perf_counter()-start:.6f}",
          flush=True)


def _private_directory(path):
    path = Path(path)
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise PermissionError("SSD prefix directory must be private")
    return path


class DiskPrefixes:
    """Atomic safetensors publication with tenant/model binding and a shared LRU quota."""

    def __init__(self, path, profile, quota):
        self.path = _private_directory(path)
        self.profile, self.quota = profile, quota
        with self._lock():
            self._cleanup()
            self._make_room(0, None)

    def _cleanup(self):
        for path in self.path.glob(".q4-*.tmp"):
            if stat.S_ISREG(path.lstat().st_mode):
                path.unlink(missing_ok=True)

    @classmethod
    def from_environment(cls):
        path = os.getenv("OKTIN_KV_CACHE_SSD")
        if (not path or os.getenv("OKTIN_ZDR_MODE") != "standard"
                or os.getenv("OKTIN_ALLOW_PREFIX_CACHE") != "1" or os.getenv("OKTIN_ALLOW_KV_SPILL") != "1"):
            return None
        quota = int(os.getenv("OKTIN_KV_CACHE_SSD_MIB", "8192"))
        scope = os.getenv("OKTIN_KV_CACHE_SCOPE", "").strip()
        if not scope or not 1 <= quota <= 2**31:
            raise ValueError("SSD cache requires a private OKTIN_KV_CACHE_SCOPE and positive MiB quota")
        start = time.perf_counter()
        directory = _private_directory(Path(path) / _VERSION)
        profile = hashlib.sha256(_json((scope, _fingerprint(directory, scope)))).hexdigest()
        _report("fingerprint", start, 0, 0)
        return cls(directory, profile, quota << 20)

    @contextmanager
    def _lock(self):
        fd = os.open(self.path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield fd
        finally:
            os.close(fd)

    def _entries(self):
        for p in self.path.iterdir():
            match = _ENTRY.fullmatch(p.name)
            if match:
                info = p.lstat()
                if stat.S_ISREG(info.st_mode) and not info.st_mode & 0o077:
                    yield int(match[2]), p, info, match[1], match[3]

    @staticmethod
    def _restore(model, key, end, path, digest, checksum):
        with path.open("rb") as f:
            if _digest(f) != checksum:
                return None
        with safe_open(str(path), framework="pt", device="cpu") as f:
            if f.metadata() != {"prefix": digest, "format": _VERSION}:
                return None
            tensors = {k: f.get_tensor(k) for k in f.keys()}
            return restore_tensors(model, end, tensors, draft=key[2], window=key[3], indexed=key[1])

    def _load(self, model, key, tokens, chunk):
        start = time.perf_counter()
        for end, path, info, digest, checksum in sorted(self._entries(), reverse=True):
            if end > len(tokens) or (end < len(tokens) and end % chunk):
                continue
            if info.st_size > self.quota or _key(self.profile, key, tokens[:end]) != digest:
                continue
            point = self._restore(model, key, end, path, digest, checksum)
            if point is None:
                continue
            try:
                path.touch(exist_ok=True)
            except OSError:
                pass
            _report("restore", start, end, info.st_size)
            return point
        return None

    def load(self, model, key, tokens, chunk):
        try:
            with self._lock():
                return self._load(model, key, tokens, chunk)
        except _ERRORS as e:
            print(f"ssd_prefix miss reason={type(e).__name__}", flush=True)
            return None

    def _make_room(self, size, digest):
        entries = sorted(self._entries(), key=lambda entry: entry[2].st_mtime_ns)
        used = sum(e[2].st_size for e in entries)
        for _, path, info, key, _ in entries:
            if key == digest or used + size > self.quota:
                path.unlink()
                used -= info.st_size

    def _save(self, tensors, digest, end, directory):
        fd, tmp = tempfile.mkstemp(dir=self.path, prefix=".q4-", suffix=".tmp")
        os.close(fd)
        try:
            save_file(tensors, tmp, metadata={"prefix": digest, "format": _VERSION})
            with open(tmp, "rb") as f:
                os.fsync(f.fileno())
                size = os.fstat(f.fileno()).st_size
                if size > self.quota:
                    return 0
                checksum = _digest(f)
            self._make_room(size, digest)
            os.replace(tmp, self.path / f"{digest}-{end}-{checksum}.safetensors")
            os.fsync(directory)
            return size
        finally:
            Path(tmp).unlink(missing_ok=True)

    def save(self, model, key, tokens, point):
        start = time.perf_counter()
        try:
            views = snapshot_tensors(model, point, indexed=key[1])
            if sum(t.nbytes for t in views.values()) > self.quota:
                return
            tensors = {k: host_snapshot(t) for k, t in views.items()}
            key_hash = _key(self.profile, key, tokens[:point.end])
            with self._lock() as directory:
                self._cleanup()
                size = self._save(tensors, key_hash, point.end, directory)
            _report("save", start, point.end, size)
            return size > 0
        except _ERRORS as e:
            print(f"ssd_prefix skip reason={type(e).__name__}", flush=True)
            return False
