# Qwen4-MoE NVFP4 text worker

This experimental worker runs one sequence at a time on one CUDA GPU. Oktin Edge handles HTTP and admission. It starts the worker over a private Unix socket. Python and PyTorch run the graph and the Rust `oktin-cuda` library launches the native kernels on the current PyTorch stream. No external inference server is needed.

## Checkpoint contract

Use an unmodified local ModelOpt snapshot with a sharded SafeTensors index, `config.json`, `tokenizer_config.json`, `tiktoken.model`, and an audited `encoding_qwen4.py`. The chat encoder is executable Python. Pass its SHA-256 digest from a trusted source. The worker verifies the bytes before executing them. Mount the snapshot read-only and use trusted weights.

The loader accepts the `qwen4_moe_text` and `qwen4_moe` text layouts. It reads layer types, stream counts, widths, expert counts and routing fan-out from the configuration. The routed gate, up and down projections use E2M1 packed low nibble first, E4M3FN scales per 16 weights and one FP32 scale per projection. The shared expert, attention and hyper-connection projections are BF16. The lexical table uses split FP8 shards.

| Parameter | Supported range |
| --- | --- |
| Hidden and expert widths | Multiples of 16 through 32768 |
| Experts and top-k | 1–4096 experts, 1–32 routes per token |
| Hyper-connection streams | 1–16 |
| DeltaNet heads | Key width 64, 128 or 256, value width a multiple of 16 |
| Output gate | Sigmoid or SiLU |
| Indexed attention | One index KV head, aligned compressed blocks, partial NeoX RoPE |

Tested end to end on Jetson AGX Thor with RadixArk/Qwen4-35B-A3B-NVFP4. Other compatible shapes have kernel coverage only. Unsupported quantization layouts and missing tensors fail at startup. SM_110 uses BF16 GEMV for one token and BF16 Tensor Core projections for aligned verification and draft blocks of 2–8 tokens at input widths 2048 and 4096. The 8192-wide hyper-connection down projection uses one fixed reduction order for 1–8 tokens and 256 or 260 outputs. Other shapes fall back to PyTorch. The routed kernel reads packed weights and accumulates in FP32. It implements weight-only inference, with different rounding from W4A4 engines.

## Run

Build from the repository root. Supply a CUDA development image for the host architecture with nvcc, a C++17 compiler, Python, CUDA PyTorch with GQA support, safetensors, tiktoken and its local file loading dependencies. The hardware checks used CUDA 13.2 and PyTorch 2.14.

```sh
docker build -f workers/qwen4/Containerfile \
  --build-arg CUDA_TORCH_IMAGE="$CUDA_TORCH_IMAGE" \
  --build-arg OKTIN_CUDA_ARCH=sm_110 -t oktin-q4 .
docker run --rm --name oktin-q4 --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$CHECKPOINT:/model:ro" -e OKTIN_MODEL_DIR=/model \
  -e Q4_ENCODER_SHA256 -e OKTIN_MODEL_ID=Qwen/Qwen4-35B-A3B \
  -e 'OKTIN_MODEL_ALIASES=example/chat example/legacy' \
  -e OKTIN_CONTEXT=32768 -e OKTIN_SPECULATIVE=off \
  --tmpfs /tmp/oktin-qwen4:mode=0700 -d oktin-q4
docker exec oktin-q4 python3 smoke.py --url http://127.0.0.1:8080 \
  --alias example/chat --tools --bench --long 4096
```

The example binds to container loopback. For network access configure Edge authentication and binding explicitly. Keep the socket in a private, ephemeral directory. Each worker advertises its own public names, including slash-qualified IDs. The daemon alias flag does not apply to a dedicated worker.

`OKTIN_CONTEXT` controls allocated KV capacity. Start small and measure memory on your hardware. `OKTIN_PREFILL_CHUNK` defaults to 128, must align to the compression ratio and cannot exceed 1024. Set `OKTIN_GRAPHS=0` for eager execution.

## Generation

The worker consumes the global `OKTIN_SPECULATIVE` selection. Omission or `off` runs only the target. No draft weights or recurrent snapshots are allocated in this mode.

- `ngram` reuses the bounded suffix proposer from Oktin's protocol crate.
- `mtp` needs the checkpoint's single BF16 prediction layer with shared target embeddings and head.
- `dflash2` needs a separately mounted `OKTIN_DFLASH2_DIR` containing a compatible causal, eight-position DFlash2 SafeTensors snapshot. It uses a greedy path through the candidate scores.

Only greedy requests whose full prompt and output budget fit within the dense attention budget use drafts. Other requests use the ordinary target path. The target verifies every proposed block. A mismatch restores the accepted recurrent and convolution state. Future KV slots stay masked until overwritten. Batch-dependent numerical rounding may change greedy ties.

The worker provides health checks, model list and detail, tokenization, detokenization and text chat completions with JSON or SSE responses. It supports template reasoning options and automatic function calls. It does not execute tools. There is no continuous batching, cross-request prefix reuse, image input, grammar-constrained decoding or raw completions route. A configured context limit is an allocation limit, not a long-context quality result.

## Jetson AGX Thor measurements

These are single-client HTTP measurements on one SM_110 GPU with RadixArk/Qwen4-35B-A3B-NVFP4, greedy decoding and thinking disabled. Three 51-token prompts each requested 384 tokens of Python code. Decode rate is 383 divided by elapsed seconds from first content to the final stream event. TTFT and decode are separate medians. These short requests do not measure throughput under load or long-context performance.

| Engine | Tokens/s | TTFT (ms) | Code checks |
| --- | ---: | ---: | ---: |
| vLLM, DFlash2 K=7 | 93.92 | 123 | 245/400 |
| Oktin + Edge, off, initial | 33.72 | 238 | 361/400 |
| Oktin + Edge, DFlash2 K=7, initial | 45.75 | 237 | 225/400 |
| Oktin + Edge, DFlash2 K=7, BF16 MMA and proposal graphs | 53.33 | 236 | 261/400 |

The last row measured 47.50, 55.02 and 53.33 tokens/s. Short graphs cover accepted prefix lengths 1 through 8. The verifier obtains its decisions in one host transfer and restores only rejected state. The vocabulary projection at eight rows measured 4.17 ms with BF16 MMA and 6.94 ms with PyTorch in the cold-weight CUDA microbenchmark. Expert routing still uses W4A32 math. The vLLM baseline uses W4A4 experts, several FP8 projections and adaptive verification.

The four code prompts each exercise 100 cases against a single generated function. The harness extracts the first Python block. Interval painting, dependency scheduling, escaped log parsing and rate limiting respectively scored 39/49/73/100 with the new kernels, 7/100/78/40 initially and 22/100/23/100 with vLLM. The initial Oktin paint answer contained four blocks. Its last block scored 100 when examined separately. The later dependency scheduler ignored some prerequisites and counted unrelated nodes. These scores are sensitive to formatting, the generated algorithm and small logit changes. They cannot establish a general quality ranking.

In a forced-prefix rate-limiter check the eighth token flipped between two and three newlines when verifying eight rows together. Changing only the 8192-wide hyper-connection down projection to the single-row computation restored the single-token decision. The new fixed-order down kernel removed that difference in this case. The Russian literal and exact 4096-token retrieval checks still failed in the HTTP smoke test.

## Check

```sh
cargo test --locked -p oktin-cuda -p oktin-edge
OKTIN_CUDA_ARCH=sm_110 cargo build --locked --release -p oktin-cuda --features cuda --example qwen4_native
cd crates/oktin-cuda
for name in nvfp4_moe qwen4_gdn qwen4_hc qwen4_gemv
do
  nvcc -O3 -std=c++17 --use_fast_math -arch=sm_110 -Xcompiler -fPIC --shared \
    "kernels/$name.cu" -o "lib$name.so"
done
python3 tests/nvfp4_moe.py --lib ./libnvfp4_moe.so --suite
python3 tests/nvfp4_moe.py --lib ./libnvfp4_moe.so "$CK" --bench --prefill 32
python3 tests/qwen4_gdn.py --lib ./libqwen4_gdn.so
python3 tests/qwen4_hc.py --lib ./libqwen4_hc.so --bench
python3 tests/qwen4_gemv.py --lib ./libqwen4_gemv.so --bench --checkpoint "$CK"
cd ../../workers/qwen4
python3 -m unittest -q test_server test_speculative
python3 test_layers.py
python3 test_drafts.py
```

Export `CK` as the absolute snapshot directory and `Q4_ENCODER_SHA256` as the trusted digest. Run the draft check on a free GPU with the full checkpoint. It explicitly loads each tested drafter, skipping DFlash2 if the secondary snapshot is absent. It compares replayed and uncaptured DFlash2 proposals at all accepted lengths. Its fixed-length microbenchmarks exclude HTTP and report the matched target prefix, accepted candidates and emitted tokens per target step. Compare deployed services separately with identical prompts, sampling parameters, token limits and concurrency.
