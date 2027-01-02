# Native Qwen3-VL and Qwen3.5-9B image inference in Oktin

This runner uses the Oktin resident Q4 decoder, BF16 KV, native CUDA vision kernels and interleaved rotary positions. The Rust image and tokenizer libraries handle input and output. It handles one image per request, one request at a time. The worker selects its decoder from `config.json`. Set `OKTIN_MODEL_ID` to override the default API name (`gui-owl-1.5-8b` or `qwen3.5-9b`). Native binaries read the checkpoint from `OKTIN_MODEL_DIR`, defaulting to `/models`.

## Checkpoint contract

The visual tower reads the feed-forward width, depth, DeepStack indices and projection dimensions from config.json and checks tensor shapes and BF16 dtypes before upload. The CUDA path uses a 16-head vision tower, 16×16 patches, two temporal slices, spatial merge factor two and 48×48 learned position embeddings. Both single and sharded SafeTensors are supported.

| Qwen3-VL configuration | Head width | Vision depth | DeepStack indices | Projection |
| --- | ---: | ---: | --- | ---: |
| 2B | 64 | 24 | 5, 11, 17 | 2048 |
| 4B | 64 | 24 | 5, 11, 17 | 2560 |
| 8B / GUI-Owl 1.5 8B | 72 | 27 | 8, 16, 24 | 4096 |
| 32B | 72 | 27 | 8, 16, 24 | 5120 |

The original decoder requires a dense Qwen3-VL checkpoint with head dimension 128, interleaved M-RoPE sections [24,20,20], Qwen image and end tokens, and enough VRAM for all layers. Vision shapes also cover 30B-A3B and 235B-A22B. Their MoE decoders are outside this runner. GUI-Owl 1.5 8B has been exercised end to end on that path.

### Qwen3.5-9B and UI-Venus-2-9B

The hybrid path supports the dense `qwen3_5` 9B layout with 24 Gated DeltaNet layers and 8 gated full-attention layers. Each full-attention head has 256 channels and uses partial interleaved M-RoPE over the first 64 with sections [11,11,10]. The vision tower has a single merger. Other decoder sizes and MoE layouts are unsupported.

Use the original sharded BF16 checkpoint. Oktin quantizes the large decoder projections to Q4 on the GPU at startup. Embeddings, LM head, small decay and beta projections, vision weights and attention KV stay in BF16. The recurrent state uses FP32. The decoder requires Ampere or newer with W4A16 enabled. It processes up to 512 tokens per chunk, with an 8192-token total budget including the answer. Small screenshots are scaled to about 1536 visual tokens to improve grounding. The upper bound is 2304. Persistent Q4 weight caching remains disabled for this path.

The worker uses greedy decoding with thinking disabled. For [owl-point](../owl-point/README.md) it validates a normalized pair in [0,1000] and converts `[-1,-1]` to `{"point_2d":null}`. The worker only proposes a point. It never clicks or types.

### Qwen3.5 prefix reuse and token selection

The worker keeps four recently used prefixes in memory. A hit requires identical image bytes, the same image boundary and an exact match of every saved token ID. For point requests ending within eight rows of a 512-token chunk boundary, the worker can include the first few tokens after the image to complete that chunk. It always leaves at least one live text token. The worker restores the grid, sequence position, attention KV, all 24 recurrent matrices and the three convolution history rows per GDN layer. It processes the remaining text and generates a new answer. Even consecutive hits need a restore because generation advances the live recurrent state.

Each device slot grows on demand, using 50.25 MiB for GDN plus 32 KiB per prefix token for KV. Prefixes over 2560 tokens bypass the cache. Four full slots take 521 MiB in addition to the live context. A low free-memory check can clear the cache before slot growth. The CPU keeps the original image bytes and prefix IDs for exact matching.

Set `OKTIN_VL_FRAME_CACHE=0` or send `cache_prompt=false` to opt out. Text-only requests, opt-outs, inference errors and changes in tenant, user or session clear the snapshots. Anonymous callers within a tenant share a scope. Set `user` and `session_id` consistently or disable reuse if screenshots must not be retained. On a hit, `timings.cache_n` counts all restored tokens including any text after the image, `vision_cached` is true, `vision_ms` is zero and `graph_replay` is null.

Greedy selection runs on the GPU. The fused BF16 output projection retains the best score and ID per block and reduces them over the full vocabulary. Tied logits select the smallest ID. Any non-finite logit fails the request.

### Optional verified speculative decoding for point responses

Set `OKTIN_VL_POINT_SPEC=1` on a hybrid worker to enable a small format-based drafter. It is off by default. A request can opt out with `"speculative": false`. Ordinary chat, the original dense worker and the shared engine keep their existing paths. Selection depends on the worker setting, the point response contract and compatible tokenizer pieces. No checkpoint name or fixed token IDs are used to choose proposals.

The drafter suggests the separator between coordinates based on already emitted tokens. The model still predicts all digits. A single causal pass scores the current token and up to two proposed tokens against the entire vocabulary. Each draft ID must match the target's greedy choice in order. A fully accepted block also returns the next target prediction. The Q4 verification kernel matches the decode GEMV packing and accumulation order, and the BF16 head shares its weight reads across rows.

The verifier checkpoints only recurrent state and convolution history on the first attempt and refreshes that checkpoint before every block. This takes 50.25 MiB on the supported 9B layout. On a mismatch, the old position hides speculative KV rows. The worker restores recurrent state and history, replays the accepted inputs with scalar decode and returns the model's correction. Speculative graphs are separate from prompt graphs.

The `timings.speculative` object reports `blocks`, `proposed`, `accepted` and `rollbacks`. For local benchmarks `OKTIN_VL_SPEC_STATS=1` also prints these counters to stderr. They include no generated text. Incompatible tokenization or a prefix with no applicable proposal uses regular generation.

### Hybrid kernels on SM86

- Each GDN block prepares causal convolution, SiLU and Q/K normalization once per head and token. It reuses the input normalization scratch after the projections. The convolution preserves the SM86 rounding order. Convolution history and decay gates share a launch.
- With CUDA 12.4 or newer and decoder graphs enabled, a conditional WHILE graph can generate up to 32 point tokens per launch. Every step evaluates the full vocabulary. A conservative continuation table returns control to the Rust parser at a possible terminator, unusual piece or the output limit. The regular chat path keeps single-token generation.
- Set `OKTIN_VL_POINT_LOOP=0` to disable the device loop or `OKTIN_VL_FUSED_HEAD=0` to use the original BF16 GEMV and separate argmax. The counters `timings.point_launches` and `timings.fused_head` report device loop launches and the projection setting.
- D256 attention shares KV reads across four query heads for capacities up to 2048 and two up to 4096. Smaller batches (under 16 rows) and larger contexts use the one-head kernel.

### Qwen3.5 decoder graphs and short Q4 projections

The hybrid worker records up to 12 CUDA graphs for single-token decode and non-initial text chunks of up to 64 tokens. Graphs include the LM head and argmax when the chunk emits a token. The graph key includes the row count, projection shape, attention capacity and output mode. Token IDs, cache positions and image grid parameters are uploaded before each launch. Prefix snapshots, CPU transfers, visual prefill and GDN resets stay outside these graphs. Graphs only refer to the worker's fixed device allocations.

For short FP32 projections (2–63 rows), a warp computes four output channels across four or eight input rows. The kernel keeps the existing Q4 group scales, lane assignments, FMA order and warp reduction. Short fragments of a larger Tensor Core projection retain W4A16 arithmetic and use the kernel's existing row mask. Decode still uses GEMV.

- Set `OKTIN_VL_DECODER_GRAPHS=0` for direct launches. The vision graph setting is independent.
- Set `OKTIN_VL_SHORT_Q4=0` for the previous short projection path. Set both flags to zero to compare with the original dispatch.
- Per-request `timings.decoder_captures` and `timings.decoder_replays` count new graphs and reuse. `timings.short_q4` reports whether the optimization is enabled. `timings.graph_replay` continues to refer to the vision tower.

## Build and run

The supplied container targets SM86. From the repository root, build and run with a local copy of a compatible checkpoint.

```sh
docker build -f workers/oktin-owl/Containerfile -t oktin-owl .
docker run --rm --gpus all --network host --init --tmpfs /tmp:size=64m \
  -v "$MODEL_DIR:/models:ro" oktin-owl
```

For [UI-Venus-2-9B](https://huggingface.co/inclusionAI/UI-Venus-2-9B), point `MODEL_DIR` at the local snapshot and add `-e OKTIN_MODEL_ID=inclusionAI/UI-Venus-2-9B` to the Docker command before the image name. Use the same ID in `OWL_MODEL` when running the optional point worker.

The API exposes GET /health, GET /v1/models and non-streaming POST /v1/chat/completions. The decoder uses greedy sampling. It accepts text or one PNG or JPEG data URI. For the Qwen3-VL point contract it checks each proposed token against the JSON prefix grammar and consults the logits when a token would break the schema or terminate an incomplete response. It returns a validated point or null. The yes/no contract has output validation. Arbitrary grammars and video are unsupported. The only HTTP listener is oktin-edge on 127.0.0.1:8080. It launches the GPU worker on a private Unix socket under /tmp/oktin. This example uses Linux host networking. Use the gateway key policy for any non-loopback listener.

## Execution

The CPU decodes PNG or JPEG to RGB8. The GPU resamples it with two separable Catmull-Rom passes. A captured CUDA graph then normalizes pixels, builds temporal patches, runs the complete visual tower and produces the output planes (four for Qwen3-VL, one for Qwen3.5). The decoder and visual tower share these planes on device. Input storage, the workspace and the planes stay allocated across requests. Each model instance keeps up to six graphs keyed by both grid dimensions. The resized frame is replaced before replay, including when a new source image maps to an existing grid.

The vision GEMM uses pipelined 128×128 tiles with FP32 accumulators for large projections. Small matrices keep the WMMA path. During uncached visual prefill the decoder can select batches of up to 1152 rows when the GPU memory budget permits. It avoids leaving a small tail below the large tensor-core dispatch threshold.

## Qwen3-VL tuning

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
for test in attention tower resize linear qwen35; do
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


The Qwen3.5 CUDA test checks greedy selection, compares the recurrent update with a scalar reference, checks chunk boundaries and state reset, and verifies causal GQA and M-RoPE on an irregular image grid. Run `compute-sanitizer --tool memcheck /tmp/oktin-qwen35` for device memory checks.

With the Qwen3.5 worker running and caching enabled, exercise eviction, suffix parity and scope changes with five distinct local screenshots.

```sh
python3 tests/hybrid_cache.py --port 8080 --check-graphs --check-point-loop a.png b.png c.png d.png e.png
```

Add `--check-speculative` to test an opted-in worker against the same request with speculation disabled. The live CUDA test below needs the checkpoint in `OKTIN_MODEL_DIR` and enough free VRAM to load it. It deliberately rejects proposals at both possible positions and checks subsequent IDs and all live state bytes against single-token decoding.

```sh
cargo test --locked --release --features cuda --bin oktin-owl live_verification_parity -- --ignored
```

The CUDA test for short Q4 projections compares against the original kernel in the worker's release archive. Use the archive from the same SM86 build. Run the full projection sizes for timing and the small irregular shapes under Compute Sanitizer.

```sh
cargo build --locked --release --features cuda
lib=$(find target/release -name liboktin_kernels.a | head -1)
nvcc -O3 --use_fast_math -std=c++17 -arch=sm_86 tests/short_q4.cu "$lib" -o /tmp/oktin-short-q4
/tmp/oktin-short-q4
compute-sanitizer --tool memcheck /tmp/oktin-short-q4 quick
nvcc -O3 --use_fast_math -std=c++17 -arch=sm_86 tests/point_decode.cu "$lib" -o /tmp/oktin-point-decode
compute-sanitizer --tool memcheck /tmp/oktin-point-decode
```

For an end-to-end smoke test, run the Venus worker and owl-point, then pass the local [UI-Venus-2 grounding fixtures](https://github.com/inclusionAI/UI-Venus/tree/UI-Venus-2/models/grounding/test_cases) to the following command. Python is only needed for this optional client.

```sh
python3 tests/venus.py /path/to/UI-Venus/models/grounding/test_cases --port 8081
```

The client compares returned pixel coordinates with each annotated bounding box. The three examples are a smoke test and do not estimate benchmark accuracy.

### RTX A4000 verified speculation replay

The same 68 local point requests over 10 synthetic screenshots were replayed with `OKTIN_VL_POINT_SPEC=1`. Request hashes and both raw and refined point coordinates matched a69a4bf on every row. The checkpoint was UI-Venus-2-9B. Both builds had 58 prefix hits.

| Version | Mean | Median | p95 | 10 first frames | 58 revisits | VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| a69a4bf | 726.89 ms | 500.81 ms | 2323.83 ms | 2113.88 ms | 487.76 ms | 9710 MiB |
| Verified point speculation | 694.72 ms | 467.96 ms | 2262.64 ms | 2055.57 ms | 460.09 ms | 9776 MiB |

The target accepted 129 of 131 proposed tokens in 68 verification blocks. The two rejections caused rollbacks on zero-based requests 15 and 63. These counters refer only to proposed separator tokens. Each coordinate digit still came from the target model. Latency improved on 66 requests. This is a single serial loopback replay with startup and cooldown excluded. VRAM is the largest worker sample at about 200 ms intervals.

### RTX A4000 staged SM86 replay

The following cumulative builds used the same 68 local requests, image order and scoring as 9fb3db4. Every retained stage reproduced both the raw model points and the final coordinates exactly. All had 58 prefix hits and zero HTTP errors. The timings are from one serial replay per build, excluding startup and cooldown. VRAM is the largest worker sample during each replay.

| Version | Mean | Median | p95 | 10 new frames | 58 hits | MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 9fb3db4 | 752.37 | 530.76 | 2370.78 | 2147.59 | 511.82 | 9710 |
| A · extended prefix | 725.33 | 495.78 | 2349.93 | 2133.57 | 482.53 | 9710 |
| B · fused GDN | 732.34 | 503.25 | 2365.55 | 2144.08 | 488.93 | 9710 |
| C · head and point loop | 734.29 | 504.20 | 2358.80 | 2144.62 | 491.13 | 9710 |
| D · grouped attention | 726.89 | 500.81 | 2323.83 | 2113.88 | 487.76 | 9710 |

All time columns are in milliseconds. A and D differed by only 1.56 ms on average. B and C showed no end-to-end speedup over A on this workload. An earlier GDN experiment retained all 68 bounding-box hits but changed three coordinates. Preserving the original FP32 contraction order resolved those differences. These numbers measure one local workload with repeated screens.

### RTX A4000 decoder graph and short Q4 replay on 9fb3db4

The same 68 local requests and ten images were replayed against the optimized worker. Both versions used the four-slot prefix cache. Request hashes and both raw and refined coordinates matched 11d3739 for every request. Both scored 68/68 before and after refinement. The update reduced latency for 66 of 68 requests.

| UI-Venus-2-9B | Mean | Median | p95 | 10 first appearances | 58 prefix hits | Sampled VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 11d3739 | 1000.57 ms | 797.73 ms | 2635.52 ms | 2393.90 ms | 760.35 ms | 9656 MiB |
| Decoder graphs and short Q4 | 752.37 ms | 530.76 ms | 2370.78 ms | 2147.59 ms | 511.82 ms | 9710 MiB |

These are serial loopback HTTP timings excluding startup and cooldown. VRAM is the largest worker sample at about 200 ms intervals. The replay measures the two changes together. In a separate kernel test, all 19 Q4 shapes matched the original FP32 results. Timed projections with 4096 or 12288 channels were 2.15–4.24 times faster on SM86. The local sample contains repeated screens and does not estimate accuracy on other workloads.

### RTX A4000 prefix reuse replay on 11d3739

The same 68 local point requests over 10 static screenshots were replayed on an RTX A4000. Request digests, order and target rectangles matched the archived run of 6ab353c. Both versions hit 68/68 boxes before geometric refinement. The final implementation reproduced every original and refined coordinate.

| UI-Venus-2-9B | Mean | Median | p95 | First 10 distinct frames, mean | 58 revisits, mean | Sampled VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6ab353c | 2430.69 ms | 2625.86 ms | 2701.20 ms | 2387.08 ms | 2438.21 ms | 9186 MiB |
| Four slots and GPU argmax | 1000.57 ms | 797.73 ms | 2635.52 ms | 2393.90 ms | 760.35 ms | 9656 MiB |

These are client timings for serial loopback requests, excluding loading and cooldowns. VRAM is the largest worker sample at approximately 200 ms intervals. All 46 nonconsecutive returns and 12 consecutive repeats hit the cache. First appearances took about the same time. This comparison measures both changes together.

Splitting prefill at the image boundary initially shifted one answer by 0.9 pixels. To keep the text suffix aligned to the original 512-token chunks, the worker preserves projection dispatch across a split with scratch padding. Attention and recurrent layers process only actual tokens.

### RTX A4000 smoke test on 6ab353c

Tested with the unmodified BF16 [UI-Venus-2-9B snapshot](https://huggingface.co/inclusionAI/UI-Venus-2-9B/tree/90d6dfe13ece735f82793635b69bcc10c710e2ab), CUDA 12.8.1 and SM86. All four shard hashes matched. The release worker reported ready after 42 seconds including loading and quantization. `nvidia-smi` reported 9180 MiB for the GPU process after loading and 9182 MiB after the requests. The peak during loading was not measured.

The final run used the default hybrid settings, one request at a time, via loopback Edge and owl-point. The timing includes the HTTP round trip. Each example ran once after warm-up.

| Fixture | Pixel coordinates | Ground truth box | Elapsed |
| --- | --- | --- | ---: |
| vivado_windows_9 | 360.96, 1035.36 | 345, 1023 – 377, 1052 | 2545 ms |
| android_studio_macos_51 | 2142.72, 1276.56 | 2134, 1271 – 2152, 1292 | 2819 ms |
| pycharm_macos_60 | 771.84, 194.40 | 674, 181 – 882, 216 | 2714 ms |

A separate 1024×640 synthetic screen placed the same SAVE button at (220, 310), (800, 310), then (220, 310). At native resolution the model missed the button vertically. Scaling to a 50×31 grid produced the correct label on all three requests and coordinates within two pixels of each center. Point latency increased from roughly 0.8 s to 1.66 s. This small-screen policy is specific to the hybrid worker.
