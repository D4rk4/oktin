# Native Qwen3-VL image inference in Oktin

This runner uses the Oktin resident Q4 decoder, BF16 KV, native CUDA vision kernels and interleaved rotary positions. The Rust image and tokenizer libraries handle input and output. It handles one image per request, one request at a time. The default model ID is gui-owl-1.5-8b. Set OKTIN_MODEL_ID for other checkpoints.

## Checkpoint contract

The visual tower reads the feed-forward width, depth, DeepStack indices and projection dimensions from config.json and checks tensor shapes and BF16 dtypes before upload. The CUDA path uses a 16-head vision tower, 16×16 patches, two temporal slices, spatial merge factor two and 48×48 learned position embeddings. Both single and sharded SafeTensors are supported.

| Qwen3-VL configuration | Head width | Vision depth | DeepStack indices | Projection |
| --- | ---: | ---: | --- | ---: |
| 2B | 64 | 24 | 5, 11, 17 | 2048 |
| 4B | 64 | 24 | 5, 11, 17 | 2560 |
| 8B / GUI-Owl 1.5 8B | 72 | 27 | 8, 16, 24 | 4096 |
| 32B | 72 | 27 | 8, 16, 24 | 5120 |

The decoder requires a dense Qwen3-VL checkpoint with head dimension 128, interleaved M-RoPE sections [24,20,20], Qwen image and end tokens, and enough VRAM for all layers. Vision shapes also cover 30B-A3B and 235B-A22B. Their MoE decoders are outside this runner. Only GUI-Owl 1.5 8B has been exercised end to end.

## Build and run

The supplied container targets SM86. From the repository root, build and run with a local copy of a compatible checkpoint.

```sh
docker build -f workers/oktin-owl/Containerfile -t oktin-owl .
docker run --rm --gpus all --network host --init --tmpfs /tmp:size=64m \
  -v "$MODEL_DIR:/models:ro" oktin-owl
```

The API exposes GET /health, GET /v1/models and non-streaming POST /v1/chat/completions. The decoder uses greedy sampling. It accepts text or one PNG or JPEG data URI. For the point contract it checks each proposed token against the JSON prefix grammar and consults the logits when a token would break the schema or terminate an incomplete response. It returns a validated point or null. The yes/no contract has output validation. Arbitrary grammars and video are unsupported. The only HTTP listener is oktin-edge on 127.0.0.1:8080. It launches the GPU worker on a private Unix socket under /tmp/oktin. This example uses Linux host networking. Use the gateway key policy for any non-loopback listener.

## Linux cold loading

The CUDA worker enables the loader's `release-weights` feature. When loading Qwen3-VL from SafeTensors it skips explicit next-layer prefetch and releases whole pages of each consumed tensor from the mapping and the file cache. The visual tower and the decoder use the same path. This advice is best effort. It may make subsequent starts read weights from disk again. The largest tensor, staging buffers and filesystem read-ahead still need memory. Ordinary SafeTensors loads and the optional Q4 disk cache keep their existing behavior.

Check Linux cold starts against the service cgroup's `memory.peak`, `memory.events` and `memory.swap.current`, host swap-out counters and readiness. Verify output on a real image after startup.

## Execution

The CPU decodes PNG or JPEG to RGB8. The GPU resamples it with two separable Catmull-Rom passes. A captured CUDA graph then normalizes pixels, builds temporal patches, runs the complete visual tower and produces the four output planes. The decoder and visual tower share these planes on device. Input storage, the workspace and the planes stay allocated across requests. Each model instance keeps up to six graphs keyed by both grid dimensions. The resized frame is replaced before replay, including when a new source image maps to an existing grid.

The vision GEMM uses pipelined 128×128 tiles with FP32 accumulators for large projections. Small matrices keep the WMMA path. During uncached visual prefill the decoder can select batches of up to 1152 rows when the GPU memory budget permits. It avoids leaving a small tail below the large tensor-core dispatch threshold.

## Tuning

- OKTIN_VL_FLASH_FROM selects the first layer using fused attention. The default 0 applies it to every block. Set the value to the tower depth for the dense reference path or to 17 for a partial comparison. The fused path processes all heads in one launch and avoids the quadratic score buffer. Accumulation uses FP32, inputs and outputs use BF16.
- An optional persistent Q4 weight cache needs a writable directory mounted at /cache for UID 10001, XDG_CACHE_HOME=/cache and OKTIN_OWL_REVISION set to the exact 40-character checkpoint commit. Use a new revision for changed weights. The first launch prepares the cache. Set RAYON_NUM_THREADS to bound CPU quantization parallelism.
- OKTIN_VL_FUSED_FFN=0 disables paired Q4 gate/up prefill. The fast path stages the two sets of group scales together, performs both projections and writes the SwiGLU result directly as packed Q8 for the down projection. It uses the original weight layout for decode. It requires compatible dense Q4 weights, Ampere or newer, suitable dimensions and sufficient memory.
- OKTIN_VL_POINT_PREFIX=0 disables seeding the fixed JSON envelope for point requests. The array or null decision remains model-generated. The completion budget counts the seed. See seed_tokens in the response timings.
- OKTIN_VL_FRAME_CACHE=0 disables frame reuse. A request can also opt out with cache_prompt=false. Up to four exact image/prefix pairs are kept in process memory with BF16 snapshots in the tail of the existing KV allocation. The slot budget is 2304 tokens each. Before a long request uses this space the directory is invalidated. Text-only requests, scope changes and inference errors clear the directory. Provide user and session_id consistently for distinct local sessions. Anonymous requests share the default scope. These fields are cache selectors, not authentication. Disable caching if the last four screenshots may not remain in memory. KV snapshots contain no generated answers.
- OKTIN_VL_PREFILL_GRAPH=0 disables the separate decoder prefill graph cache. This cache holds up to eight graphs keyed by chunk position, length, image span, grid and visual plane address. Token transfers and sampling are outside capture. Graphs are released before reallocating scratch or KV buffers.
- Timings report vision_ms, prefill_ms, predicted_ms, cache_n, seed_tokens, prefill_captures and prefill_replays. graph_replay reports the vision graph hit or null when vision was skipped. For benchmarks report first appearances, immediate repeats and nonconsecutive returns separately.

## Tests

From this directory, run the CPU contract tests and the small CUDA numerical tests on a compatible GPU.

```sh
cargo test --locked --lib
for test in attention tower resize linear; do
    nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math "tests/$test.cu" -o "/tmp/oktin-$test" &&
        "/tmp/oktin-$test" || exit 1
done
nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math ../../crates/oktin-cuda/tests/packed_prefill.cu -o /tmp/oktin-packed
/tmp/oktin-packed
OKTIN_CUDA_DISABLE_MMA_K32=1 /tmp/oktin-packed
nvcc -O3 -std=c++17 -arch=sm_86 --use_fast_math ../../crates/oktin-cuda/tests/fused_ffn.cu -o /tmp/oktin-ffn
/tmp/oktin-ffn
```

The attention test compares sampled rows to an independent CPU calculation and checks all outputs for finiteness. The tower test compares fused and reference paths on a small irregular grid with synthetic weights. It also compares graph replay with direct execution after switching grids and changing frame contents. The resize, linear and packed tests check RGB bytes, BF16 results and integer dot products respectively. The FFN test compares quantized bytes, scales and bias to two independent projection calls followed by a scalar CUDA reference. Its timing excludes the scalar reference from the control. Model accuracy requires a separate end-to-end evaluation.
