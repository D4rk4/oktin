"""Reuse SHA-256 digests of unchanged weight files in a private local store."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile
from concurrent.futures import ThreadPoolExecutor


_MAX_MANIFEST = 1 << 20
_HEX = re.compile("[0-9a-f]{64}")


def sha256_file(file):
    h = hashlib.sha256()
    while data := file.read(4 << 20):
        h.update(data)
    return h.hexdigest()


def _hash(data):
    return hashlib.sha256(data).hexdigest()


def _boot():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def _identity(path, boot, st=None):
    # Follow the same symlink target as the loader (e.g. HF snapshot links).
    st = path.stat() if st is None else st
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("weights must be regular files")
    stamp = (boot, str(path), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return _hash(json.dumps(stamp).encode())


def _checksum(path, rows):
    # Bind records to their deployment and verify the whole mapping.
    return _hash(json.dumps([path.name, rows], sort_keys=True).encode())


def _read(path):
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_MANIFEST:
                return {}
            record = json.loads(file.read(_MAX_MANIFEST + 1))
        rows = record["shards"]
        if not isinstance(rows, dict) or record["sha256"] != _checksum(path, rows):
            return {}
        if all(isinstance(v, str) and _HEX.fullmatch(v) for v in rows.values()):
            return rows
    except (OSError, ValueError, RecursionError, KeyError, TypeError):
        pass
    return {}


def _publish(path, rows):
    payload = json.dumps({"shards": rows, "sha256": _checksum(path, rows)}).encode()
    if len(payload) > _MAX_MANIFEST:
        return
    # Coordinate staging with the existing orphan cleanup. Never hold the
    # snapshot lock for the duration of a multi-gigabyte hash pass.
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".q4-", suffix=".tmp",
                                         delete=False) as file:
            try:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
                os.replace(file.name, path)
                os.fsync(fd)
            finally:
                Path(file.name).unlink(missing_ok=True)
    finally:
        os.close(fd)


def _compute_missing(missing, identities, boot, digest):
    def compute(path):
        with path.open("rb") as file:
            before = _identity(path, boot, os.fstat(file.fileno()))
            if before != identities[path]:
                raise RuntimeError("weight changed before opening")
            value = digest(file)
            if before != _identity(path, boot, os.fstat(file.fileno())):
                raise RuntimeError("weight changed during read")
            return value

    with ThreadPoolExecutor(max_workers=min(3, len(missing))) as pool:
        return dict(zip((identities[p] for p in missing), pool.map(compute, missing), strict=True))


def weight_digests(paths, directory, scope, digest=sha256_file, *, verify=False):
    """Return file digests and the number reused. Directory must be private."""
    if not paths:
        return {}, 0
    manifest = directory / f"weights-{_hash(scope.encode())}.json"
    boot = _boot()
    identities = {p: _identity(p, boot) for p in paths}
    previous = {} if verify else _read(manifest)
    missing = [p for p, stamp in identities.items() if stamp not in previous]

    if missing:
        previous.update(_compute_missing(missing, identities, boot, digest))
    if any(_identity(p, boot) != stamp for p, stamp in identities.items()):
        raise RuntimeError("weight files changed during fingerprinting")
    if missing:
        try:
            _publish(manifest, {stamp: previous[stamp] for stamp in identities.values()})
        except OSError:
            pass  # The current digests are valid even if they cannot be memoized.
    return {p: previous[stamp] for p, stamp in identities.items()}, len(identities) - len(missing)
