# Qwen4 prefix snapshots on local SSD

The single-sequence Qwen4 worker can resume a previous prompt after a restart. This is separate from the Rust paged daemon. A hybrid Qwen4 checkpoint needs recurrent state in addition to attention KV. The worker stores an endpoint in SafeTensors and does not interchange cache files with other backends.

## Enabling persistence

Use the [normal worker setup](README.md#run) and add a persistent, private mount. Pass these environment variables to the worker or the Edge process that starts it.

```sh
export OKTIN_ZDR_MODE=standard
export OKTIN_ALLOW_PREFIX_CACHE=1
export OKTIN_ALLOW_KV_SPILL=1
export OKTIN_KV_CACHE_SSD=/private/oktin-kv
export OKTIN_KV_CACHE_SCOPE=local-editor
export OKTIN_KV_CACHE_SSD_MIB=8192
```

The example uses the default quota of 8192 MiB. Mount an SSD directory at the same path on every launch. The worker creates a private `oktin-qwen4-v1` directory and checks its owner and permissions. The Linux filesystem must support file locking, atomic rename and fsync. Keep room for a temporary snapshot in addition to the quota. Only one writer stages a snapshot in a directory at a time. A successful read refreshes eviction priority. A subsequent open removes incomplete temporary files.

The scope is a deployment label, not authentication. Use a distinct label for each trust domain. Edge passes a trusted tenant outside the client JSON. Anonymous requests bypass caching unless `OKTIN_PREFIX_CACHE_SINGLE_TENANT=1` is set. Use that option only on a private single-tenant endpoint. Strict and ephemeral modes do not open the disk store or reuse prefixes. Changing modes does not delete earlier snapshots. To purge them, stop the worker and remove its dedicated snapshot directory.

Treat the files as sensitive. They are **not encrypted**. Use owner-only storage and an encrypted volume where needed. Checksums guard against corruption. The directory must never be writable by untrusted users.

## What is reused

- After successful generation the worker publishes the final prompt endpoint. It saves the evaluated K/V rows of every full-attention layer, Gated DeltaNet state and convolution history, PLE histories, final logits or prediction, and any retained draft features. Indexed attention also needs the completed QSA groups and the raw partial group. Restoring regenerates the transposed index without replacing the buffers referenced by CUDA graphs.
- Matching covers the exact token prefix, tenant, deployment, execution flags, chunk size, index and draft settings. At startup the worker hashes the model and applicable draft files, local Python sources and native library, and includes the GPU and runtime versions in its fingerprint. Reading the weights adds measurable startup cost. Change the scope after any external numerical change the worker cannot detect.
- An exact repeat can reuse the final prediction. A longer request can reuse a saved endpoint only when it ends at an original prefill chunk boundary. Editing the end of a saved prompt is a miss unless another compatible endpoint exists. The last in-memory checkpoints remain available while the worker lives.
- Reads verify the SHA-256 digest and tensor layout before publishing restored state. A missing or corrupt entry is a miss. A write failure does not invalidate generation. There is no pickle deserialization. Writes are synchronous after token generation. Streaming clients receive the first content before the save. The first request's final usage and non-streaming response include that cost.
- This is a whole endpoint snapshot. A growing conversation can write another full copy. The feature saves repeated prefill work and does not increase the active context window.

## Measuring a restart

Use one client with a context of at least 131200 tokens. The fixed `orbit` fixture requests 128 output tokens after 131072 input tokens. Run each command against the same model, flags, scope and mount. Wait for the worker to answer `GET /v1/models` before starting each request.

```sh
python3 bench_ssd.py --url http://127.0.0.1:8080 --label cold --expect-cached 0
python3 bench_ssd.py --url http://127.0.0.1:8080 --label ram --expect-cached 131072
# Stop and recreate the worker. Keep the SSD directory mounted.
python3 bench_ssd.py --url http://127.0.0.1:8080 --label restart --expect-cached 131072
```

TTFT starts before the HTTP POST and ends at the first nonempty SSE content. The role frame is excluded. Confirm `ssd_prefix restore` in the **new** worker log and compare the response hashes. A cached-token count alone cannot identify the storage tier. A process restart alone does not clear the OS page cache. See [measurements](LONG_CONTEXT.md#ssd-restart-at-128k) for separate startup and cold-file timings.

### Reproducing the cold-file check on Linux

Only apply this to the benchmark snapshot, with the old process stopped. The
test discarded clean pages specific to that file. It did not clear the system
page cache. The address mapping below is private and is not read before the
residency check.

```python
import ctypes
import mmap
import os
from pathlib import Path

path, = Path(os.environ["OKTIN_KV_CACHE_SSD"]).glob("oktin-qwen4-v1/*.safetensors")
with path.open("rb") as file:
    size = path.stat().st_size
    page = os.sysconf("SC_PAGE_SIZE")
    os.fsync(file.fileno())
    os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_COPY) as mapping:
        address = ctypes.addressof(ctypes.c_char.from_buffer(mapping))
        vector = (ctypes.c_ubyte * ((size + page - 1) // page))()
        rc = ctypes.CDLL(None).mincore(ctypes.c_void_p(address), ctypes.c_size_t(size), vector)
        if rc or any(bit & 1 for bit in vector):
            raise RuntimeError("cold file residency not established")
```

Retry the check if the OS has not reclaimed the file yet. This tests OS file residency, not device-internal caches.
