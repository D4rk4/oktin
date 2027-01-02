# Binary Size Budget & Modular Feature Gating

Oktin preserves a single-binary, zero-Python footprint with strict release binary caps enforced in CI (`.github/workflows/ci.yml`).

## Release Binary Caps

| Build Profile | Hard Cap | Warn Threshold | Notes |
| :--- | ---: | ---: | :--- |
| CPU-only (`cargo build --release --locked -p oktin-daemon`) | `<= 1,572,864 B` (`1.5 MiB`) | `1,468,006 B` (`1.4 MiB`) | Default build |
| CUDA+NVRTC (`--features cuda,nvrtc`) | `< 2,097,152 B` (`2.0 MiB`) | `1,940,000 B` | Enforced on CUDA runner (`cuda-gate`) |
| Direct external runtime crates (workspace) | `<= 5` | — | `memmap2`, `rayon`, `libc`, `sha2`, `ash` |
| CUDA kernel stack / spills | `stack <= 64 B`, `spills == 0` | — | Checked by `scripts/check_cuda_stack.sh` |

## Feature Flag Matrix (`crates/oktin-daemon/Cargo.toml`)

| Feature | Default | Forwarding Target | Purpose |
| :--- | :---: | :--- | :--- |
| `cpu-base` | `true` | — | Core `Q4_G64` / `Q8` / `BF16` CPU engine and CLI |
| `quant-e8p` | `false` | `oktin-core/quant-e8p` | Optional E8P lattice codebooks in `oktin-quant` |
| `trellis-mul1` | `false` | `oktin-core/trellis-mul1`, `oktin-quant/trellis-mul1` | Optional `trellis_mul1` kernels |
| `bitnet-158` | `false` | `oktin-core/bitnet-158` | Optional native BitNet b1.58 ternary loader/matvec |
| `cuda` / `nvrtc` | `false` | `oktin-cuda/{cuda,nvrtc}` | NVIDIA GPU backend (`sm_75+`) |
| `cuda-sm75-marlin` | `false` | `cuda`, `oktin-cuda/cuda-sm75-marlin` | Passes `-DOKTIN_ENABLE_SM75_MARLIN` to `nvcc` |
| `cuda-sm120` | `false` | `cuda`, `oktin-cuda/cuda-sm120` | Passes `-DOKTIN_ENABLE_SM120` to `nvcc` |
| `kv-ssd` | `false` | — | SSD KV cache tier flag |
| `ssd-aead` | `false` | `oktin-kv/ssd-aead` | Opt-in AEAD envelope gate for `OKKVSSD1` v2 |
| `spec-experimental` | `false` | `oktin-core/spec-experimental` | Opt-in experimental speculative decoding paths |
| `rocm` / `metal` / `vulkan` | `false` | respective backend crates | Non-CUDA GPU backends |
| `vision` / `audio` | `false` | `oktin-core/{vision,audio}` | Optional multimodal modules |

## Section Breakdown (Post PLAN-002 Feature Gating)

Measured via `readelf -S -W target/release/oktin`:

- **CPU-only (`1,482,168 B`, `90,696 B` headroom under `1,572,864 B`):**
  - `.text`: `1,113,175 B` (`0x10fc57`)
  - `.rodata`: `121,452 B` (`0x01da6c`)
  - `.data`: `2,872 B` (`0x000b38`)
- **CUDA (`2,057,552 B`, `39,600 B` headroom under `2,097,152 B`, down from `2,060,464 B`):**
  - `.text`: `1,421,010 B` (`0x15aed2`)
  - `.nv_fatbin`: `204,864 B` (`0x032040`)
  - `.rodata`: `133,425 B` (`0x020931`)
  - `.data`: `2,896 B` (`0x000b50`)

## Verification Commands

```bash
# Check direct external runtime dependency count (must be <= 5)
python3 - <<'PY'
import json, subprocess, sys
meta = json.loads(subprocess.check_output(["cargo", "metadata", "--no-deps", "--format-version", "1"]))
direct = sorted({d["name"] for p in meta["packages"] for d in p["dependencies"] if d["kind"] is None and d.get("path") is None})
print(f"Direct external runtime crates ({len(direct)}): {direct}")
PY

# Check CUDA kernel stack/spill budget across sm_75/80/86/89
bash scripts/check_cuda_stack.sh

# Release binary size checks
cargo build --release --locked -p oktin-daemon && stat -c%s target/release/oktin
cargo build --release --locked -p oktin-daemon --features cuda && stat -c%s target/release/oktin
```
