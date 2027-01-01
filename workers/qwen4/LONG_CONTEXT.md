# Qwen4 MoE at 128K

## CPU first touch at 128K

This repeat of the [restart experiment](#ssd-restart-at-128k) uses [036d804](https://github.com/D4rk4/oktin/commit/036d80421af7f1a7c8757207e35bbfa5bd3283f0), including both weight digest reuse and CPU page preparation. The same 35B-A3B NVFP4 checkpoint and the same HTTP body were used on three machines. Each worker used one GPU, compact QSA, greedy sampling, no draft and no thinking. A cold request filled the cache, then a RAM hit preceded three fresh containers. The POST started after the endpoint became ready. TTFT ends on the first nonempty SSE content.

| Host | Cold TTFT, s | RAM hit, ms | SSD TTFT, s (three restarts) | Median, s | Previous SSD median, s |
| --- | ---: | ---: | --- | ---: | ---: |
| Thor | 23.447 | 33.6 | 3.348 / 3.251 / 3.244 | 3.251 | 4.767 |
| GB10 A | 55.611 | 21.8 | 2.416 / 2.691 / 2.821 | 2.691 | 25.168 |
| GB10 B | 54.878 | 22.0 | 2.457 / 2.749 / 2.745 | 2.745 | No prior run |

| Host | Startup to ready, s | Profile fingerprint, ms | KV restore, s | Startup + TTFT estimate, s | First save, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thor | 81.097 | 27.2 | 3.204 | 84.341 | 6.057 |
| GB10 A | 185.230 | 12.8 | 2.667 | 187.921 | 2.278 |
| GB10 B | 179.614 | 12.7 | 2.720 | 182.363 | 2.242 |

Startup, fingerprint and restore are medians over restarts. The estimate is the median of paired sums. Fingerprinting is included in startup. Restoring KV is included in HTTP TTFT. The first snapshot write happens after content starts streaming. All restarts reused all 11 weight digests, restored all 131072 prompt tokens and matched the device’s cold answer across 128 generated tokens. Both GB10s also matched the earlier GB10 control. Thor matched its own earlier control. The Thor and GB10 continuations differ after the correct retrieval code. The second GB10 ran the same worker image and native binary with a 78 GiB container limit.

Every restart followed file-specific eviction with mincore reporting 0 of 691841 pages resident. The checksum still covers the entire 2,833,779,520-byte snapshot. No system-wide cache flush was performed. These timings apply to the exact repeat. A changed prompt can require extra prefill. The earlier series used a different revision. The [controlled copy and restore probes](#cold-safetensors-mappings-on-cuda) isolate the transfer change. [Per-run results](ssd_128k_transfer.json) include the matching response hashes and runtime flags.

## Cold SafeTensors mappings on CUDA

The original [128K HTTP measurements](#ssd-restart-at-128k) include 24.771 s
inside the GB10 snapshot loader and 4.544 s on Thor. The following controlled
tests isolate the data transfers. Both hosts used PyTorch 2.14.0+cu130 and
SafeTensors 0.8.0 with 4096-byte host pages.

### First access

The checksum pass reads the file into the OS page cache. SafeTensors then
creates a fresh mapping. A CUDA copy can still pay for first access to the
virtual pages of that mapping. On GB10, a 128 MiB BF16 copy from a new
mapping took 709 ms. Copying the **same view** again took 2.4 ms. Closing
and reopening the mapping reproduced the long transfer.

For a separate control, reopen the same warm file before every timed row.
The table reports two trials per path. The destination was already allocated.
The CPU step reads one byte per page before the synchronized CUDA copy.

| GPU | Direct copy, ms | CPU first touch, ms | Copy after touch, ms |
| --- | ---: | ---: | ---: |
| Thor | 137.15 / 90.52 | 21.81 / 12.33 | 1.73 / 1.66 |
| GB10 | 738.66 / 715.20 | 7.71 / 1.74 | 2.85 / 2.92 |

The worker now touches the pages including the unaligned tail before each
large host-to-CUDA transfer. For the reverse direction it backs the host
output pages before copying the snapshot out of the device. Both paths use
the current stream and synchronous copies. No extra full-size pinned pool
is needed. File format, digest verification and model buffer addresses stay
unchanged. The updated worker source changes the cache fingerprint, so the
first request on the new build must create its own snapshot.

### Full-size restore probe

A synthetic state matching the 35B layout occupied exactly 2,833,779,520
bytes. Each process called the production loader with 131072 input IDs, ten
full-attention layers, 30 recurrent layers, PLE history and a final prediction.
The probe reset the buffers, evicted the test file and required zero resident
pages with mincore. It checked the restored tensor contents after timing.

| GPU | Path | Read + SHA-256, s | State validation and copy, s | Whole load, s |
| --- | --- | ---: | ---: | ---: |
| Thor | Original | 3.410 | 7.060 | 10.932 |
| Thor | CPU first touch | 3.393 / 3.020 | 1.610 / 0.602 | 5.335 / 3.943 |
| GB10 | Original | 3.429 / 3.301 | 26.544 / 29.377 | 30.619 / 33.659 |
| GB10 | CPU first touch | 3.566 / 3.717 | 0.846 / 1.491 | 4.501 / 5.345 |

After separating shape validation from the transfer helpers, the following
runs repeated the same probe in the order optimized, original, optimized.
The [original revision](https://github.com/D4rk4/oktin/commit/dcd4dd07c3f0796f49cfd08df5e86e26f2321a90)
and [optimized revision](https://github.com/D4rk4/oktin/commit/036d80421af7f1a7c8757207e35bbfa5bd3283f0)
use the same 2,833,779,520-byte file on each machine.

| GPU | Path | Read + SHA-256, s | State validation and copy, s | Whole load, s |
| --- | --- | ---: | ---: | ---: |
| Thor | CPU first touch | 2.916 / 2.715 | 0.238 / 0.264 | 3.406 / 3.213 |
| Thor | Original | 40.331 | 24.695 | 66.732 |
| GB10 | CPU first touch | 4.313 / 3.821 | 0.082 / 0.083 | 4.411 / 3.921 |
| GB10 | Original | 4.000 | 19.742 | 24.147 |

The [instrumented runs](ssd_transfer.json) shared the machines with other
GPU tests. The memory headroom check skipped a second Thor control in the
first set. The 40.331 s checksum on Thor in the second set is an outlier.
Do not infer a device speed ratio from these runs. They isolate the restore
path and exclude model loading, tokenization and HTTP. SHA-256 still covers
every byte before any model buffer is modified.

## Weight digest reuse

The follow-up to the [128K restart test](#ssd-restart-at-128k) measured the
weight-file portion of startup separately. Each row uses the same 11
SafeTensors files from RadixArk/Qwen4-35B-A3B-NVFP4 (`7d83fac3`, 46,877,915,780
bytes total). Every run started a fresh CPU-only container on the target
machine with a read-only model mount, a 3-CPU quota and 768 MiB of memory.
The serial and parallel passes each read all 11 files once. Each of the next
three processes reused all 11 digests and read zero weight bytes.

| Device | Sequential SHA-256 | First manifest build | Reuse, three runs (ms) | Median reuse |
| --- | ---: | ---: | --- | ---: |
| Jetson AGX Thor | 45.091 s | 19.660 s | 0.595 / 0.536 / 0.570 | 0.570 ms |
| DGX Spark GB10 | 54.058 s | 22.567 s | 0.265 / 0.233 / 0.241 | 0.241 ms |

The timer includes digest lookup or computation and combining the file
names and digests in sorted order. The combined SHA-256 matched across
all ten runs. The serial pass preceded the parallel pass without forcing
page eviction. Filesystem cache state and concurrent workloads may affect
both full-read timings. Excluded costs include process launch, model
loading, non-weight files, CUDA setup and KV restore. These measurements
do not establish a new HTTP TTFT or total startup time.

## SSD restart at 128K

The measurements below predate weight digest reuse and include a full
sequential fingerprint pass during each worker startup.

One fixed [orbit HTTP request](bench_ssd.py), 131072 input tokens and 128 generated tokens, Qwen4-35B-A3B-NVFP4, greedy decoding, thinking off, no speculative draft, one client. Each restart recreated both the worker and Edge. The client timed the POST through the first nonempty SSE content after the new endpoint was ready. The initial request had no prefix hit. Each repeat restored all 131072 tokens.

| GPU | Cold TTFT | RAM repeat | Restart TTFT, three runs | Median | Speedup over cold |
| --- | ---: | ---: | --- | ---: | ---: |
| Thor SM110 | 23.541 s | 35.7 ms | 4.767 / 4.764 / 5.325 s | 4.767 s | 4.94× |
| GB10 SM121 | 55.623 s | 22.4 ms | 25.168 / 22.252 / 25.345 s | 25.168 s | 2.21× |

| GPU | Process start to ready | Of which fingerprint | SSD restore in worker | Start + first content, estimate | First save |
| --- | ---: | ---: | ---: | ---: | ---: |
| Thor SM110 | 123.517 s | 42.839 s | 4.544 s | 128.281 s | 9.925 s |
| GB10 SM121 | 175.177 s | 21.287 s | 24.771 s | 200.522 s | 22.144 s |

The startup columns use medians over the three restarts. Two brief synthetic copy probes ran during the second GB10 model load and finished before that worker became ready. Startup costs may include contention. The estimate adds each observed readiness interval to its corresponding HTTP TTFT before taking the median. It excludes request construction and process teardown. Readiness includes loading weights, fingerprinting all shards and warming kernels. The first save runs after streamed content and before the final usage frame. This version reads the model files again to fingerprint them. That cost alone exceeded the TTFT saving on Thor. The speedups above apply only to requests submitted after readiness. A separate control with persistence disabled would be needed to compare total startup times.

Each SafeTensors snapshot was 2,833,779,520 bytes. The old process exited before file-specific eviction. Linux mincore reported 0 of 691841 pages resident before each restart. Other files, model weights, compiler caches and device-internal caches were not flushed. The worker logged a verified SSD restore for every new process. HTTP response text hashes were identical to the cold run on the same GPU. The two GPUs produced different continuations, both with the correct retrieval code on the first line.

See [measurements and execution flags](ssd_128k.json) and [SSD configuration and methodology](SSD_PREFIX.md). The measured source revision is [19b7c68](https://github.com/D4rk4/oktin/commit/19b7c68f8ace4f831709748207eaa24dc667a646). The cache format is specific to this experimental worker.

## BF16 sparse gather at 128K

The worker gathers selected keys directly into the transposed layout used by QK and values into the layout used by PV. Set `OKTIN_Q4_PACK_QSA=1` to enable it. The default is off. Both runs use the same top-k, masking, matrix products and softmax. The one-token path keeps its original layout.

These are fresh offline runs of the [same workload and inputs](#cross-platform-quality-and-timing) on `19b7c68` with and without the gather change. Each row uses a fresh process, one client, greedy decoding, 4096-token chunks and in-memory prefix reuse. Thinking, speculative decoding and disk prefix reuse are off. TTFT measures the wait for the first generated token on the uncached 131072-token prompt. Code throughput is the median of the four generation rates after the first token. The short column gives the median on three 384-token responses. Loading and HTTP time are excluded.

| GPU | Model | Engine | Code checks | Search | TTFT (s) | Code (tok/s) | Short (tok/s) | Peak (GiB) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SM110 | 35B-A3B | Oktin | 326/400 | 6/6 | 22.61 | 35.34 | 38.27 | 46.72 |
| SM110 | 35B-A3B | Oktin + pack | 326/400 | 6/6 | 22.34 | 35.53 | 37.85 | 46.72 |
| SM110 | 35B-A3B | vLLM platform build | 72/400 | 6/6 | 27.33 | 8.27 | 7.94 | — |
| SM110 | Flash Next | Oktin | 400/400 | 6/6 | 68.73 | 8.57 | 9.16 | 77.50 |
| SM110 | Flash Next | Oktin + pack | 400/400 | 6/6 | 71.31 | 8.51 | 9.19 | 77.50 |
| SM110 | Flash Next | vLLM platform build | 395/400 | 6/6 | 59.69 | 7.40 | 7.52 | — |
| SM121 | 35B-A3B | Oktin | 210/400 | 6/6 | 194.57 | 28.31 | 31.81 | 61.40 |
| SM121 | 35B-A3B | Oktin + pack | 210/400 | 6/6 | 115.51 | 28.45 | 31.79 | 53.38 |
| SM121 | 35B-A3B | vLLM upstream model | 211/400 | 6/6 | 24.72 | 36.55 | 35.40 | — |
| SM121 | Flash Next | Oktin | 400/400 | 6/6 | 258.07 | 14.31 | 15.89 | 93.82 |
| SM121 | Flash Next | Oktin + pack | 400/400 | 6/6 | 176.13 | 14.44 | 16.00 | 85.81 |
| SM121 | Flash Next | vLLM upstream model | 362/400 | 6/6 | 45.72 | 20.03 | 20.60 | — |

Across the four paired Oktin runs, all 56 generated token sequences and prefix hit lengths matched. All 1600 individual code checks kept the same pass or fail outcome. Peak memory is the maximum allocated by the PyTorch CUDA allocator after worker warmup, including resident weights. The vLLM rows use the same 14 input sequences per checkpoint. The SM110 build carries local patches. Its 35B score varied from 141 in the earlier run to 72 here. This time `paint` reached the 1536-token limit. All 36 SM121 Qwen4Exp model files matched the upstream version in [runtime and inputs](#runtime-and-inputs).

On SM121 the packed path ran on all full sparse blocks. TTFT fell 40.6% for 35B and 31.8% for Flash Next. Peak allocation fell by 8204 MiB on each model. Median generation rates changed by less than 1% on this GPU. Both models still have higher TTFT and lower code generation throughput than vLLM on this GPU.

The one-point 35B score gap on SM121 hides different failures. Both engines passed 7 paint and 79 dependency checks. Oktin passed 100 log and 24 rate-limit checks. vLLM passed 25 log and 100 rate-limit checks. On Flash Next, all 5 misses on SM110 and 38 misses on SM121 in these vLLM runs came from log parsing.

On SM110 the existing compact kernel handled the full 4096-token blocks. Only tails of 17 to 108 tokens reached the new gather. Single measurements of cold TTFT moved in opposite directions between models. The Flash Next run with packing took 2.57 s longer than the control.

To check the Flash Next timing difference on SM110, we loaded the model once and ran the original and packed sparse methods in the order original, packed, packed, original. Each pass started with an empty in-memory prefix cache. Cold TTFT was 69.71, 66.99, 61.07, 59.38 s in order. The means were 64.54 s for the original method and 64.03 s with packing. The gather counter stayed at zero during all four cold requests. TTFT declined with run order in both modes. These timings do not establish a cold-prefill gain or regression on SM110.

Each pass then generated 128 tokens per programming task. The average of the four-task median decode rates was 8.83 tok/s for the original method and 8.84 tok/s with packing. Token sequences and cached prefix lengths matched across all four passes. These shorter probes check timing only. Quality scores in the table come from the full runs.

## Cross-platform quality and timing

Each row uses one unbatched worker, one GPU, greedy decoding, no draft, no thinking, a 133120-ID context limit, 4096-ID chunks and prefix reuse within a single client. The inputs come from [bench_long.py](bench_long.py). Each engine received identical prompt IDs within a checkpoint. Six retrieval answers are graded. The question beyond the document cutoff does not count.

Each score covers **four generated programs** with 100 deterministic checks per program from [bench_cases.py](bench_cases.py), seed 74113. The generation limit is 1536 IDs per program. The programs ran separately in unprivileged, offline, read-only containers with CPU, memory, process and time limits. A change to one program can move the total by 100. Treat these as paired outcomes on one workload.

| GPU | Checkpoint | Engine | Paint | Deps | Log | Limit | Total | Retrieval | Cold TTFT (s) | Code (tok/s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SM110 | 35B-A3B | Oktin | 100 | 100 | 26 | 100 | 326/400 | 6/6 | 22.30 | 36.25 |
| SM110 | 35B-A3B | vLLM platform build | 7 | 100 | 8 | 26 | 141/400 | 6/6 | 27.29 | 8.51 |
| SM110 | Flash Next | Oktin | 100 | 100 | 100 | 100 | 400/400 | 6/6 | 70.00 | 8.11 |
| SM110 | Flash Next | vLLM platform build | 100 | 100 | 100 | 100 | 400/400 | 6/6 | 60.04 | 6.93 |
| SM121 | 35B-A3B | Oktin | 7 | 79 | 100 | 24 | 210/400 | 6/6 | 185.37 | 28.16 |
| SM121 | 35B-A3B | vLLM upstream model | 7 | 98 | 5 | 100 | 210/400 | 6/6 | 24.75 | 36.36 |
| SM121 | Flash Next | Oktin | 100 | 100 | 100 | 100 | 400/400 | 6/6 | 256.78 | 14.48 |
| SM121 | Flash Next | vLLM upstream model | 100 | 100 | 100 | 100 | 400/400 | 6/6 | 46.09 | 19.86 |

TTFT measures the first generated ID on the cold 131072-ID prompt. Oktin times the first yield from the worker. vLLM reports its request metric `first_token_latency`. Code throughput is the median of the four individual rates, using generated IDs after the first divided by elapsed time after the first. These offline measurements exclude loading and HTTP transport. The earlier HTTP measurements with speculation below use a different protocol.

### Runtime and inputs

- [Qwen4 35B-A3B NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/7d83fac3c8f038eebf69d6373e332853fb5001a7) uses the original document. The 14-prompt SHA-256 is `df97a8daa9935dc1235d81ec298f5d32223c03e548f17181c08a895c95b5d68e`.
- [Qwen3.8 Flash Next NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594) uses its own chat template. To reproduce the 131072-ID cutoff, insert `" contains 99 blue notebooks and 433 "` at character offset 383087 in each long user message before encoding. The 14-prompt SHA-256 is `a8715b5ae98c68e18eaf6f303874f36f9bea3113d30de15868146df5d9792d93`.
- The digest is SHA-256 of the concatenated lowercase hex digests of the 14 compact JSON ID arrays in request order. All rows use the same 400 fixtures.
- Both Oktin profiles use W4A4, BF16 QKVZ and shared experts, and FP32 gates. The 35B profile uses CUDA graph decode. Flash Next uses eager execution and mapped lexical rows.
- The SM110 build uses CuTe-DSL experts, FP8 HC, compact bulk attention, the FP32 vocabulary head and block FP8 output for 35B GDN. Flash Next keeps the GDN output in BF16.
- The SM121 measurements use FlashInfer CUTLASS and this worker's CUDA sources with a direct C ABI test wrapper. This checks worker inference. The full packaged Rust bridge and HTTP endpoint were outside this test. The primary rows use BF16 GDN output and the existing explicit gather. Only 35B enables `OKTIN_Q4_INDEXED_FP32_HEAD`. See the separate compact profiles below.
- The SM110 reference runs vLLM `0.34.0rc1.dev1133+g647a76866` with local patches. The installed upstream images lack the 35B model registration. The upstream development image also failed the CUDA SiLU smoke test with `cudaErrorNoKernelImageForDevice`. The table labels the working reference as a platform build. The 35B reference uses FP8 KV and side projections. Flash Next uses BF16 KV and side projections.
- The SM121 reference runs the installed vLLM `0.1.dev28226+gfb3ddf7fb.d20261222.cu130` with automatic backend and KV selection. The Git blob IDs for all 28 NVIDIA and 8 shared Python files under [upstream Qwen4Exp](https://github.com/vllm-project/vllm/tree/1264f003553934d9e99079ffca1dcfa9e055c01f/vllm/models/qwen4_exp) matched the installed files. The check covers the model implementation. It does not certify the entire container or compiled dependencies.
- Both references use the offline API with one sequence, eager execution, prefix caching, BF16 tensors, FP32 recurrent state, seed 7 and no speculative decoding. The 35B and Flash Next KV budgets are 10 and 4.5 GiB on SM110, 12 and 8 GiB on SM121.

### Quality and latency trade-offs

| Checkpoint and profile on SM121 | Paint | Deps | Log | Limit | Total | Cold TTFT (s) | Code (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 35B, BF16 head and gather | 7 | 65 | 100 | 24 | 196/400 | 185.79 | 28.29 |
| 35B, FP32 head and gather | 7 | 79 | 100 | 24 | 210/400 | 184.71 | 28.27 |
| 35B, FP32 head and gather, repeat | 7 | 79 | 100 | 24 | 210/400 | 185.37 | 28.16 |
| 35B, FP32 head and compact attention | 25 | 81 | 11 | 76 | 193/400 | 53.93 | 28.94 |
| 35B, FP32 head, compact attention and rotary option | 7 | 52 | 8 | 100 | 167/400 | 53.75 | 28.94 |
| Flash Next, BF16 head and gather | 100 | 100 | 100 | 100 | 400/400 | 256.78 | 14.48 |
| Flash Next, FP32 head and compact attention | 100 | 100 | 95 | 100 | 395/400 | 89.72 | 14.74 |

The one-row CUTLASS router and the shared-expert path are common to these SM121 comparisons. The FP32 head improved the 35B dependency solution from 65 to 79 checks. The repeat on the final worker revision reproduced all 14 output ID digests from the earlier FP32 run. The primary table reports the repeat. The compact path shortens prefill but changes the generated programs. The rotary variant adds `OKTIN_Q4_THOR_ROPE=1` to the compact profile. Despite better agreement on isolated operators, its 35B score fell to 167. Both compact profiles keep the same top-k algorithm. They remain opt-in.

On SM121, Flash Next scored 400/400 with the original BF16 head and gather, with 14/14 output ID digests identical to the earlier 400/400 run. Enabling the FP32 head and compact path together scored 395/400. All five failures were in `log`. The two settings changed together, so this comparison cannot attribute the loss to either one alone.

On SM110, both Oktin runs reproduced the previous 14 generated ID digests per model. The remaining 35B loss is concentrated in `log`. The generated parser failed all 70 fixtures containing a nonempty record without a separator. Repeating the vLLM reference changed the 35B score from 225 to 141 on SM110 and from 87 to 210 on SM121. These differences and the small number of programs limit conclusions about overall model quality.

### Same IDs through all 40 layers

For `paint` and `limit`, the shared prefix with the preceding retrieval request ends at 126976 IDs. A code request first establishes a 131072-ID checkpoint. Both Oktin workers then process the same complete prompt followed by 63 forced continuation IDs per task. The first logit vector comes from the last prefill row. Replay on the source device reproduced its original 64 greedy choices on both tasks.

| 35B trace | Prompt IDs | Same top 1 | First mismatch (zero-based) | Top 1 in source top 5 | Mean KL (nats) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paint | 131177 | 63/64 | 15 | 64/64 | 0.03416 |
| Limit | 131180 | 60/64 | 18 | 63/64 | 0.03082 |

The table compares the SM121 BF16 vocabulary head with the SM110 FP32 head. On identical SM121 hidden rows, rounding FP32 scores to BF16 reproduced every BF16 vocabulary score. Keeping FP32 changed only one argmax out of 128 and preserved the first mismatch on both tasks.

The next table shows the mean per-row relative L2 distance over 63 continuation steps, using the SM110 result in the denominator. Layers are numbered from zero. The residual after each layer includes both attention and MoE. The profiles use different precision settings. Neither is a full-precision oracle.

| 35B trace | First HC output | First GDN output | Residual after layer 20 | Residual after layer 26 | Final mixer output |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paint | 1.16% | 2.76% | 22.44% | 35.38% | 36.49% |
| Limit | 1.08% | 2.77% | 20.26% | 29.59% | 28.86% |

The first HC difference precedes routing. Applying the second HC mixer to identical post-attention residuals gave 1.12% and 1.13% mean differences over the 40 layers. With the same expert input, IDs and coefficients, the routed outputs differed by 2.44% and 2.46%.

On identical mixer outputs the one-row router missed 0 selected IDs on `paint` and 1 on `limit` out of 20160 per task. Padding to eight rows missed 161 and 157. The CUTLASS route now projects the actual row count. The check compares sets of IDs and ignores their order. Each task contributes 40 layers × 63 rows × 8 expert IDs.

### Rotary rounding

On SM121, synthetic BF16 queries and keys at positions starting at 131071 were compared with the installed vLLM `qsa_prepare` operator. The test covered one, eight and 109 rows with 16 and 24 attention heads, two KV heads and four index heads. Computing reciprocal frequencies and widening the rounded trigonometric table before the main Q/K products reduced differing main Q elements from 96069 to 1 out of 1208320. All 120832 main K and 120832 index query elements matched in this mode. The largest relative L2 distance for main Q was 0.00000955. This check isolates rotation and normalization. It does not cover index keys or the full model.

### Compact sparse attention

The grouped BF16 path follows the split counts and tile sizes of the [vLLM Qwen4Exp sparse operator](https://github.com/vllm-project/vllm/blob/deac4a4f50e71fe4e80bd55021f483d49e33aa2a/vllm/models/qwen4_exp/nvidia/ops/qsa.py#L595-L611). The split boundaries determine the local maximum used before a probability is rounded to BF16 for the value product. The reduction masks unused lanes for 33 or 48 partials. Only valid partials occupy memory. The indexer and its top-k result are unchanged.

On SM121 the earlier schedule gave relative L2 distances of 0.00114–0.00292 on identical groups in eight comparisons. The grouped path passed all 21 BF16 checks below 0.00005 with one or two KV heads, 8, 16 or 24 query heads and 1–512 rows. Run `python3 -m unittest -v test_fast_qsa.GroupedQSA` with the grouped vLLM reference installed.

A 4096-row chunk with 2051 selected positions, two KV heads and 256 BF16 channels would materialize 8.012 GiB each for K and V in the generic gather path. Compact attention reads selected rows directly. The resulting 16.023 GiB per layer per full chunk counts logical gather writes. Peak allocation and memory-controller traffic require separate measurements.

### Build coverage

CUDA 13.0 compiled and linked the seven worker CUDA translation units for SM86, SM89 and SM120. The resulting library contained seven device images per target. Physical inference measurements cover SM110 and SM121 only. W4A32 is the default. The opt-in W4A4 backend uses CuTe-DSL on SM110 or FlashInfer CUTLASS on SM120 and SM121. Specialization also depends on the weight layout and installed operators.

## Gate arithmetic and compact attention on SM110

The [HTTP prefill measurements](#sm110-prefill-with-fewer-intermediate-tensors) include a single run with **326/400** and **22.7618 s** to first content on a cold 131072-token prompt. Earlier experiments below isolate precision and performance changes.

The January 2027 experiments use a single client, the RadixArk NVFP4 35B-A3B checkpoint, context 262144, DFlash2 up to seven proposals, greedy decoding and thinking disabled. The benchmark checks the token IDs of 14 prompts, runs three short requests and measures the time to the first nonempty HTTP response fragment of a 131072-token prompt with zero cached tokens. Four generated programs have 100 checks each. The two thresholds apply to one configuration.

| HTTP run | Cold TTFT (s) | Repeat (s) | Paint | Deps | Log | Limit | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| Archived vLLM | 24.8681 | — | 23 | 97 | 100 | 100 | 320 |
| W4A4, FP32 gates and FLA | 30.5990 | 0.0710 | 24 | 100 | 15 | 100 | 239 |
| W4A4, FP32 gates, CuTe DSL, E4M3 QKVZ and fused main Q/K | 27.9437 | 0.0722 | 7 | 81 | 15 | 100 | 203 |

Neither run passed the quality floor or the cold TTFT threshold. Both had six exact document answers. Median code generation was 104.94 and 102.26 tokens/s respectively. These are individual runs. The faster combination lost 36 checks. Its dependency program started with the targets only and omitted the transitive closure of prerequisites.

Use the served worker's ordinary checkpoint and tokenizer settings, single-tenant prefix cache and the following environment for the first Oktin row. Warmup compiles bulk operators on zero rows and resets the recurrent states before accepting traffic. These runs keep the worker's existing chunk boundaries. No question-specific suffix optimization is used.

```sh
export OKTIN_CONTEXT=262144 OKTIN_PREFILL_CHUNK=4096 OKTIN_SPECULATIVE=dflash2
export OKTIN_CUDA_NVFP4_MOE=w4a4 OKTIN_Q4_VERIFY_QSA=1 OKTIN_Q4_SCREENED_HEAD=1
export OKTIN_Q4_FUSED_QSA=1 OKTIN_Q4_FUSED_TOPK=1 OKTIN_Q4_INDEXED_FP32_HEAD=1
export OKTIN_Q4_SPLIT_ROUTER=1 OKTIN_Q4_SPLIT_GDN=1 OKTIN_Q4_FP32_GATES=1
export OKTIN_Q4_PAD_HC=1 OKTIN_Q4_THOR_ROPE=1 OKTIN_Q4_FAST_QSA=1 OKTIN_Q4_FAST_INDEX=1
export OKTIN_Q4_FLA_GDN=1 VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512
```

For the second row, replace the GDN backend and enable the two prefill changes.

```sh
unset OKTIN_Q4_FLA_GDN
export OKTIN_Q4_CUTE_GDN=1 OKTIN_Q4_FP8_QKVZ=1 OKTIN_Q4_QK_PREP=1
```

On the second profile the prepared main Q matched the reference on the last block. The input projections and caches still differ from the vLLM setup. In particular, both Oktin runs keep the main KV cache in BF16. The second profile quantizes QKVZ with a scale per activation row and per output channel. It leaves the small A/B projection, HC projections and shared expert weights in BF16. The live test does not isolate those effects.

### What the arithmetic checks establish

The differential check below uses the default W4A32 expert implementation, the gate, index and projection switches above and the installed low-level reference operators. Every comparison uses identical local inputs on both sides. A full HTTP request can diverge upstream of these operations.

* **Routing.** On the last 4096 rows of layer zero, 2166 rows had equal eighth and ninth logits with the joined projection. Compared with FP64 GEMM rounded through FP32 to BF16, joining the shared gate changed expert sets on 714 rows. Splitting it reduced this to two. The stable router matched the ordered top eight from the reference on all rows of the split projection.
* **GDN.** Widening B before sigmoid reduced mean absolute error against the FP32 reference from 0.000828826 to 9.76e-9. A gated RMS test on the convolution's V slice gave zero differing BF16 elements. The reference overwrites its input, so it receives a private copy. This comparison isolates normalization and the gate from differences between recurrent and chunked evaluation.
* **HC.** Per-stream normalization, gated mixing and residual injection matched the three reference operators element for element on these rows. The normalized projection output and the updated residual are still BF16. Sigmoids, the four products and their sum, and the residual multiply-add use FP32.
* **Indexer.** With identical prepared Q and compressed K, all 2097152 slots matched the original CUDA selector, including order. In one run the new selector took 10.94 ms, the old one 26.28 ms and the reference 5.63 ms. These are isolated timings. Compact attention took 18.56 ms including the output gate, versus 35.78 ms for the previous sparse core alone and 15.64 ms for the BF16 reference with gating. Relative L2 error against the latter was 1.48e-5.

One selection differed from vLLM in the first profile. At row 1061 group 25543 beat 2419 by one FP32 step under the native left-to-right reduction. The FP64 scores on the same inputs favored 2419 by about 1.07e-6. Pairing heads 0+2 and 1+3 produced a tie, resolved to 2419. This removed that discrepancy but changed one slot against the native selector. On the CuTe DSL and E4M3 input variant, a different row (1794) still differed under both summation orders. Keep `OKTIN_Q4_PAIRED_INDEX` off when preserving the native order.

The new sparse path applies tiled online softmax from Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré, [FlashAttention](https://arxiv.org/abs/2205.14135). The index uses the installed persistent top-k operator only for the threshold. A scan reconstructs the native order above the threshold and takes the earliest tied IDs. It still materializes transient score tiles up to 512 MiB. No claim about total DRAM traffic follows from these latency measurements.

### Isolating the GDN changes

The second profile's `bench_parity.py` run saves the incoming layer-zero convolution history and state, then restores both before each variant. The table compares each output with BF16 QKVZ and FLA on the same last block, even though the incoming state came from the second profile. The router sees the new output after HC injection and the next mix.

| Change on 4096 rows | Relative L2, output | Relative L2, state | Changed expert sets |
|---|---:|---:|---:|
| CuTe DSL only | 0.00364 | 0.00278 | 345 |
| E4M3 QKVZ only | 0.01497 | 0.02501 | 815 |
| Both | 0.01503 | 0.02504 | 805 |

These are local sensitivity measurements. The errors interact, so the two individual counts do not add up to the joint count.

### Chunk boundary regression

`bench_mixer.py --mode strict --first-layer` compares 4096 rows with the same rows split into 3968 and 128. Use W4A32, `OKTIN_Q4_MOE_TAIL=1`, the FP32 gate settings above and either chunk backend. The old 512-row cutoff silently switched the last 128 rows back to the recurrent decode implementation. With FLA this changed 362789 of 1048576 final stream elements and 524278 of 524288 state entries. The projection's convolution history still matched. Keeping the same chunk backend from 128 rows, and preserving E4M3 on aligned tails when enabled, removed all differences in that test for FLA and CuTe DSL. Rewind and one-to-eight-row verification retain the native recurrence.

This boundary fix was tested separately after the two HTTP measurements. It is not a new end-to-end score. In particular, the strict W4A32 test establishes first-layer parity at that specific split, without a guarantee about arbitrary block sizes or W4A4 routing.

### BF16 QKVZ with the corrected GDN boundary

The HTTP runs below kept the split QKVZ projection in BF16. They used CuTe DSL prefill, FP32 gates, W4A4, the compact index and sparse attention and fused main Q/K preparation. The code suffixes have 105, 95, 103 and 108 tokens after the last complete chunk. None exercises the 128-row cutoff, so these numbers cannot measure that fix in isolation.

| HC projections | Cold TTFT (s) | Repeat (s) | Paint | Deps | Log | Limit | Total |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 27.3862 | 0.0714 | 8 | 52 | 6 | 26 | 92 |
| Block FP8 down, MXFP8 up, original split-K | 29.6966 | 0.0389 | 7 | 41 | 4 | 0 | 52 |
| Block FP8 down, MXFP8 up, aligned split-K | 28.5145 | 0.0716 | 8 | 52 | 14 | 100 | 174 |

All three configurations missed both thresholds. The four programs are separate generations with 100 checks each. The 400 checks do not represent 400 independent generations. Changing the first HC mixer to match the reference is insufficient to predict the score.

For BF16 HC the stored logits agreed on **243/256** top choices. All 13 disagreements occurred at a top-two margin of at most 1.125 in vLLM. The first different token in each task also matched the first difference seen when re-encoding the served Oktin answer. On identical final hidden rows the indexed FP32 head agreed with 254/256 reference winners. Projecting those same rows with a single-row BF16 linear layer reproduced all 256 reference vectors exactly. The screened head agreed with the full FP32 head on all 256 candidate rows. Rounding the candidate logits to BF16 gave 242/256 matches.

| Task | Top-1 matches | First difference (zero-based) | Rank of vLLM token in Oktin | KL (nats) |
|---|---:|---:|---:|---:|
| paint | 61/64 | 15 | 2 | 0.02158 |
| deps | 59/64 | 12 | 4 | 0.05146 |
| log | 61/64 | 35 | 9 | 0.12450 |
| limit | 62/64 | 18 | 2 | 0.02401 |

### Replaying the same token IDs

Use separate processes and fresh directories. Set `CK` to the same pinned RadixArk snapshot with its tokenizer-compat directory. For Oktin set `Q4_ENCODER_SHA256` and `OKTIN_NATIVE` as for the worker. Start with the first HTTP profile above. Change only the following options for the BF16 QKVZ comparison. Keep the 14 HTTP prompts unchanged.

```sh
export OKTIN_Q4_CUTE_GDN=1 OKTIN_Q4_FLA_GDN=0 OKTIN_Q4_FP8_QKVZ=0
export OKTIN_Q4_QK_PREP=1 OKTIN_Q4_FP8_HC=0
python3 bench_logits.py ids.json
```

Capture the reference in the Qwen4Exp vLLM image with its usual Thor FP8 settings. This uses a single offline sequence, eager execution, no speculative sampling, a 10 GiB KV allocation, 8192-token prefill chunks and full unmasked BF16 logits. The served vLLM benchmark used DFlash2, a screened head and a larger KV allocation. The diagnostic sequence has its own greedy continuation and provides no HTTP timing or new sandbox score.

```sh
export VLLM_ENABLE_V1_MULTIPROCESSING=0 QWEN4EXP_LM_HEAD_SCREENED=0
export QWEN4EXP_SIDE_FP8=1 QWEN4EXP_SIDE_FP8_SKIP=self_attn.indexer.index_qk_proj
export QWEN4EXP_HC_FP8=1 QWEN4EXP_SKINNY_GEMM=hc_down,hc_up
export MJOLNIR_MXFP8_TACTIC=256:8 VLLM_MOE_SKIP_PADDING=1
export VLLM_DISABLED_KERNELS=CutlassFP8ScaledMMLinearKernel
python3 bench_reference.py ids.json ref --steps 64
```

Return to the Oktin environment. Keep the same `ref` files for both comparisons.

```sh
python3 bench_logits.py bfrows --reference ref
python3 bench_isolate.py ref bfrows --hc-only
python3 bench_isolate.py ref bfrows
OKTIN_Q4_FP8_HC=1 MJOLNIR_MXFP8_TACTIC=256:8 python3 bench_logits.py hcrows --reference ref
```

Each saved reference prompt must match the pinned HTTP token IDs. The hook discards incomplete prefill rows and verifies that all retained argmaxes exactly reproduce vLLM's sampler output. At position i Oktin consumes the prompt and the first i vLLM tokens, even if an earlier prediction differed. KL is computed from full-vocabulary softmax distributions in the reference-to-Oktin direction. The head control replaces only the input to the final vocabulary projection with vLLM's hidden vector. The layer controls use positions 1–63 because position zero is a prefill row with a different GEMM shape. Route changes count two runs of the **Oktin** router on the two recorded inputs, without assuming that either recorded the actual vLLM route IDs. Retain the local tensor files for debugging only.

### Layer and width controls

The layer-zero attention input already differs before GDN. On the 252 decode rows, the relative L2 distance was 1.1113% in BF16. Substituting only FP8 down gave 1.0791%, only MXFP8 up gave 0.7316% and both gave exactly zero. With these same inputs and BF16 QKVZ the first GDN output differed by 3.0668% for CuTe and 3.0664% for FLA. Replacing just the GDN output projection with a block FP8 product reduced those errors to 2.4200% and 2.4184%. Rounding the state to BF16 at chunk and decode boundaries gave 3.0554% and 3.0513% with the regular BF16 output projection. These are isolated replay controls.

On 10080 pairs of layer and decode step the recorded Oktin MoE outputs replayed exactly. Feeding the reference inputs instead changed the selected expert set of the Oktin router on 6011 pairs. Median per-layer relative L2 fell from 40.54% to 1.619%. Replacing the two shared expert GEMMs with block FP8 on those same fixed inputs reduced the median to 0.641%, with a decrease on all 40 layers. The worker keeps the shared expert in BF16 by default.

| GDN | HC | Top-1 out of 256 | Mean KL (nats) | Top-5 overlap |
|---|---|---:|---:|---:|
| CuTe | BF16 | 243 | 0.05539 | 81.33% |
| CuTe | FP8 | 246 | 0.05621 | 82.11% |
| FLA | BF16 | 243 | 0.05676 | 82.34% |
| FLA | FP8 | 245 | 0.05188 | 82.03% |

For the two FLA controls disable CuTe and enable FLA, leaving all other options unchanged. Run the following in the FP8 HC profile for the layer-zero GDN and verification-width probes. The latter reconstructs the residual streams from saved inputs and outputs, seeds the lexical token history and skips rows still affected by missing convolution history. Its columns are the layer, boundary, valid rows, self-replay mismatches, old width-dependent changes and current changes.

```sh
export OKTIN_Q4_FP8_HC=1 MJOLNIR_MXFP8_TACTIC=256:8
python3 bench_gdn_replay.py ref hcrows
python3 bench_hc_width.py ref hcrows
python3 -m unittest test_hc_precision test_logits
```

The original HC down kernel picked four splits for one token and eight for a verification block. This changed 12 of 17568 valid rows across ten mixers, including differences in the injection coefficients or the mixed stream. The FP8 HC option now uses the single-token reduction for all one-to-eight-row projections. The local width check compares exactly, with no tolerance. Neither diagnostic alters QKVZ.

In the synthetic width regression the old two-row case already differed from running each anchor alone at 50 output elements of the 256-column down projection. The new test compares every width 2–8 with one-row projections, for both 256 and 272 columns. The captured 81-mixer replay went from 12 to zero changed rows. This addresses a distinct width dependency in the optional FP8 HC profile. It cannot explain the earlier BF16 HC losses.

After fixing the reduction, the first differences with vLLM in the served answers agreed with the single-token control in all four cases over the 64-token window. For deps the previous server chose a seventh-ranked token at position 12. For limit it chose a second-ranked token at position 25 even though all 64 single-token choices matched vLLM. The new limit program retained the first decision on duplicate requests and passed 100/100. The overall run still missed both thresholds. The measurements are individual runs and the change in short-block arithmetic does not establish a prefill speedup.

### Independent block FP8 side projections

These opt-in paths use the installed Qwen4Exp vLLM operators on Thor. Pack the BF16 matrix once with a floating-point scale per 128 × 128 block. Quantize contiguous activations to E4M3 per token and group of 128 features with column-major scales. Use CUTLASS scaled matrix multiplication with BF16 output. Neither scale is rounded to a power of two. Both paths apply to prefill, speculative verification and decode. They do not use the older, sampled per-tensor prefill mode.

* `OKTIN_Q4_FP8_SHARED` changes the shared gate/up and down matrices on the 40 target MoE layers. Routing, the scalar shared gate, activation, W4A4 experts and draft stay unchanged.
* `OKTIN_Q4_FP8_GDN_OUT` changes only the output matrix in the 30 GDN layers. It does not change the recurrent state, QKVZ, A/B or the sparse attention output. Combining this switch with `OKTIN_Q4_FP8_OUT=1` is an error.

Start with the first HTTP environment above and apply these common overrides. Start a fresh worker for each row and replay all 14 HTTP requests in their original order. Check ID digests before each run. Leave the two switches off for the baseline.

```sh
export OKTIN_Q4_FLA_GDN=0 OKTIN_Q4_CUTE_GDN=1 OKTIN_Q4_QK_PREP=1
export OKTIN_Q4_FP8_HC=1 MJOLNIR_MXFP8_TACTIC=256:8
export OKTIN_Q4_FP8_QKVZ=0 OKTIN_Q4_FP8_OUT=0
export OKTIN_Q4_FP8_SHARED=0 OKTIN_Q4_FP8_GDN_OUT=0
```

| Shared | GDN out | Cold (s) | Repeat (s) | Paint | Deps | Log | Limit | Total |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | BF16 | 28.5285 | 0.0717 | 8 | 52 | 14 | 100 | 174 |
| FP8 | BF16 | 28.3468 | 0.0368 | 7 | 99 | 13 | 26 | 145 |
| BF16 | FP8 | 28.2098 | 0.0531 | 100 | 100 | 26 | 100 | **326** |
| FP8 | FP8 | 28.3462 | 0.0721 | 36 | 99 | 13 | 100 | 248 |

Only the GDN-only change cleared the 320/400 quality floor. It still missed the archived 24.8681 s vLLM cold TTFT by 3.3417 s. Its records program treated a trailing backslash as a literal at a chunk boundary. Both runs with the shared option reached the 1536-token limit on paint. The scorer evaluated the first fenced program in every response, using the same sandbox and the unchanged [400 checks](bench_cases.py). All four runs had six exact document answers. No speedup is inferred from differences of a few tenths of a second in a single series.

Use `python3 -m unittest test_block_fp8` for the switch, shape and graph checks. For the matched-input controls use `bench_isolate.py` and `bench_gdn_replay.py` with both switches off and the corresponding BF16 side-projection rows. Set the switches as in each row before running `python3 bench_logits.py OUTPUT --reference ref` in a fresh process. Each continuation consumes the reference tokens regardless of the previous prediction.

The replay uses four continuations of 64 positions. The baseline uses the saved FP8 HC, BF16 QKVZ rows from the earlier single-token control. The three new runs replay the same vLLM tokens in separate processes. Agreement counts compare the greedy ID over all 248320 scores. KL is the mean in nats, reference to candidate.

| Profile | Paint | Deps | Log | Limit | Total / 256 | Mean KL | Top-5 overlap |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 sides | 62 | 59 | 61 | 64 | 246 | 0.056210 | 82.11% |
| Shared FP8 | 62 | 60 | 58 | 62 | 242 | 0.051467 | 83.12% |
| GDN out FP8 | 63 | 60 | 59 | 62 | 244 | 0.054841 | 82.19% |
| Both FP8 | 62 | 59 | 61 | 61 | 243 | 0.057195 | 81.48% |

Top-1 agreement is not a pass criterion. Of the 16 task and profile pairs, 15 had a different first token somewhere in the 64-step window. In each case the HTTP response and the single-step target first departed from the vLLM continuation at the same position, with the same selected ID. The remaining case, baseline limit, kept the whole reference prefix.

For each MoE layer, feed 252 recorded decode activations from each run to the same one-token split router. Compare the sets of eight IDs, ignoring order. Switching on shared FP8 alongside GDN FP8 changes no set at layer 0, 53 at layer 1 and 5698 of 10080 across the model. The relative L2 distance of layer-zero MoE output to vLLM drops from 3.94% to 3.77%, yet the final hidden distance rises from 35.64% to 36.54%. This replay observes the sensitivity of the Oktin router to upstream arithmetic. It does not expose vLLM's internal IDs.

A separate CUDA event profile of the GDN-only replay averaged 902.79 ms per full model block of 4096 tokens over blocks 5–31 (zero-based). The first block and the first large-index block at index 4 have substantial initialization costs. QSA took 278.07 ms including 177.99 ms for compact attention and 65.45 ms for selection. HC mixing and residual updates took 237.03 ms. GDN took 194.34 ms including 16.80 ms for the output. MoE took 162.49 ms including 136.10 ms for the routed experts. The profile includes instrumentation overhead. Use HTTP to measure TTFT.

### SM110 prefill with fewer intermediate tensors

Keep the common overrides from the block FP8 comparison above, including BF16 QKVZ and BF16 shared experts. Enable only the GDN output among the two side projections. Keep the native index reduction order. The middle row below uses the new index, sparse attention and HC step. The final row also enables the GDN, shared addition, PLE and last-layer changes.

```sh
export OKTIN_Q4_FP8_GDN_OUT=1 OKTIN_Q4_FP8_SHARED=0 OKTIN_Q4_FP8_QKVZ=0
export OKTIN_Q4_PAIRED_INDEX=0 OKTIN_Q4_HC_STEP=1 OKTIN_Q4_PREFILL_IO=1
```

| SM110 HTTP profile | Cold TTFT (s) | Repeat (s) | Median code tok/s | Paint | Deps | Log | Limit | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| vLLM, archived | 24.8681 | 0.3549 | 128.36 | 23 | 97 | 100 | 100 | 320 |
| Previous GDN output FP8 run | 28.2098 | 0.0531 | — | 100 | 100 | 26 | 100 | 326 |
| HC step and compact QSA changes | 25.4646 | 0.0530 | 102.72 | 100 | 100 | 26 | 100 | 326 |
| Also enable `OKTIN_Q4_PREFILL_IO` | **22.7618** | 0.0553 | 105.36 | 100 | 100 | 26 | 100 | **326** |

Both new workers passed the token ID check on all 14 inputs. Each produced the same 14 response texts and cache hit counts as the previous GDN output FP8 run, including six exact document answers. The first long input had zero cached tokens and the repeat had 131072. The final cold TTFT was 2.1063 s below the archived reference. Each row represents one HTTP series. These numbers do not estimate run-to-run variance. Code decoding remains slower than vLLM and the records task still fails 74 checks.

The following isolated CUDA measurements compare the previous implementation with each change on 4096 rows. HC and QSA use checkpoint data. The other three use synthetic inputs. Times are in milliseconds.

| Operation | Previous | New | What changed |
|---|---:|---:|---|
| HC update and mixing | 3.747 | 2.623 | Carry the residual into the next mixer, save four FP32 inverse RMS values per token and reconstruct the rounded normalized streams during mixing. |
| Index, 32768 groups | 10.794 | 9.330 | Order the returned IDs above the cutoff and stop scanning once the earliest ties fill the remaining slots. |
| Sparse attention | 17.616 | 13.870 | Pipeline three stages and omit the extra K/V tile when the last group is complete. |
| GDN norm, gate and packing | 0.646 | 0.343 | Feed the rounded gate output directly to E4M3 packing. |
| Shared expert addition | 0.376 | 0.202 | Keep BF16 product rounding before adding to the routed output. |
| Dilated PLE | 17.446 | 1.148 | Read four taps from history and source directly and combine both residual additions before storing. |

For 32 chunks of 4096 tokens the 80 HC mixers each avoid a 64 MiB normalized BF16 write and a 64 MiB read for packing. This accounts for 160 GiB of writes and 160 GiB of reads. Combining the residual with the next RMS avoids another 156 GiB of reads across 78 boundaries per chunk. Mixing reads the residual in place of the old normalized tensor. The inverse RMS array costs 64 KiB per mixer per chunk. These are tensor byte counts before caching and kernel overhead. No hardware DRAM counter was used. Releasing redundant BF16 HC weights after packing freed 993 MiB by shape. Worker allocation at startup fell from 50.73 to 49.76 GiB.

The index still stores up to 512 MiB of scores. On the measured final slice of layer 3, the tie scan visited 323.1 MiB of that matrix. All 2097152 selected IDs, their order and the BF16 attention output matched the preceding compact path. For the early chunks, the last target layer writes K/V and both index caches before returning. With a 2048-token sliding draft window and prefix caching, 30 chunks can skip the last attention result and MLP. The boundary and endpoint chunks still produce complete snapshots. Smaller chunks and arbitrary suffixes use the actual window and snapshot boundaries.

For focused checks on Thor with the checkpoint and native bridge available, run `python3 -m unittest test_hc_step test_fast_qsa test_prefill_io test_prefix` from this directory. The tests cover exact low-precision boundaries, ties, partial groups, convolution history and the first visible suffix after a cache-only append.

### SM110 short verification and pooled index

Use the HC step and prefill I/O profile above with the following additional opt-ins. All six switches default to off. The target retains BF16 QKVZ and shared experts, block FP8 GDN output, the same full vocabulary decision and the same cache and rewind rules.

```sh
export OKTIN_Q4_VERIFY_MOE=1 OKTIN_Q4_PREFILL_MOE=1 OKTIN_Q4_VERIFY_IO=1
export OKTIN_Q4_FP8_DRAFT=1 OKTIN_Q4_DRAFT_RECENT=1 OKTIN_Q4_POOLED_INDEX=1
```

- The two MoE settings request FlashInfer tactics only when the installed wrapper advertises them. Use the two-CTA configuration on both GEMMs for 4–8 rows. Use a 2 × 2 cluster on GEMM2 for exactly 4096 rows. Other sizes use the original plan.
- Short verification combines the GDN convolution and SiLU, expands selected groups and the causal tail together, and fuses Q/K normalization scaling and rotary operations after the original RMS reduction. The order of the four head sums, BF16 product boundaries and accepted history remain significant.
- DFlash2 uses block FP8 for Q, O and both MLP projections. The optional draft head searches the first 131072 INT8 vocabulary rows plus a 4096-entry ring seeded with the final rows of the vocabulary. It observes IDs from the final 4096 prompt tokens and committed outputs. It rescores 64 global IDs using the BF16 head. The private ring resets between requests while CUDA graph buffer addresses stay fixed. Draft proposals can change. Every proposed token still passes through the target verifier.
- With the fast index enabled, score adjacent ranges of four groups for widths above 4096 groups. Keep the 512 best ranges, recover source order and rescore their members. Any excluded range already loses to 512 distinct groups, one per retained range, including the lower-ID rule at equal scores. The final pass emits IDs above the cutoff in source order, then the earliest ties. Shorter rows retain direct selection.

At 131072 tokens, 254 large index calls formerly wrote 73.828125 GiB of FP32 scores. With the 4096-group threshold these calls write a combined 26.39453125 GiB for maxima and refined scores, saving 47.43359375 GiB. At 32768 groups the reusable score workspace falls from 512 to 128 MiB. These are tensor sizes. They exclude IDs, top-k workspaces, extra key reads during refinement and cache effects. No hardware DRAM counters were collected.

To compare the same 28 widths across strategies, unset `OKTIN_Q4_POOLED_INDEX` and run `python3 bench_pooled_index.py` on Thor. The benchmark checks the full ordered group IDs, runs the strategies in both orders and weights them by the number of calls. Pass `--tensors` with a saved layer-3 pair to use checkpoint queries and successively truncated keys. The filtering and selection references are [LiteTopK](https://arxiv.org/abs/2607.11976) by Ziqi Yin, Jianyang Gao, Peiqi Yin, Jiangneng Li and Gao Cong and [RadiK](https://arxiv.org/abs/2501.14336) by Yifei Li, Bole Zhou, Jiejing Zhang, Xuechao Wei, Yinghan Li and Yingda Chen.

| SM110 HTTP profile | Cold TTFT (s) | Repeat (s) | Median code tok/s | Checks |
|---|---:|---:|---:|---:|
| Archived vLLM | 24.8681 | 0.3549 | 128.36 | 320 |
| Earlier HC and prefill I/O | 22.7618 | 0.0553 | 105.36 | 326 |
| Short verification with fixed ranges of four above 4096 groups | 23.0779 | 0.0535 | 118.36 | 326 |
| Ranges of two or four with a new HC reduction | 23.1775 | 0.0542 | 117.42 | 326 |
| Paired control at 1e9fea22b162 | 22.7588 | 0.0494 | 102.715 | 326 |
| Paired candidate with the 16384-group threshold | 23.6178 | 0.0556 | 117.895 | 326 |

The fixed-range experiment wrote 26.39453125 GiB of scores but increased cold TTFT by 316.1 ms against the earlier test. The next experiment refined only 1024 groups on shorter rows, changed the HC launch shape, trimmed the cache-only projection and fused bulk rotation. It wrote 35.2890625 GiB. The paired candidate retained the original HC kernel and used direct selection through 16384 groups. Several settings changed together. These times do not isolate the impact of a single kernel.

For the last two rows the control and candidate ran sequentially on SM110 in the same container image with a fresh worker and cold prefix cache for each. Both passed the same 14 input token digests. The 14 output strings and cache hit counts matched, including six exact document answers and 100/100/26/100 program checks. The four candidate code rates were 102.32, 118.12, 132.98, 117.67 tokens/s in paint, deps, log and limit order. The control and candidate each generated 2115 tokens across these four tasks and accepted 1677 draft tokens. The rejected counts were 529 and 551. These are individual series. They do not establish timing variance. The candidate remained below the archived vLLM code rate. vLLM generated different programs. The 4096-group version passed 137 worker tests on Thor and another 32 checks with the experimental settings active. The paired candidate passed 140 and 37 respectively. The two versions are alternatives. Neither satisfied the cold latency requirement against the existing Oktin profile.

### SM110 fused HC up projection and DFlash2 verification

For the measured build, start with the 4096-group threshold and the six settings in the short verification section. Add the four optional settings below. The target still uses BF16 for QKVZ and shared experts and block FP8 for the GDN output.

```sh
export OKTIN_Q4_HC_UP_MIX=1 OKTIN_Q4_SHORT_BUCKET=1
export OKTIN_Q4_DRAFT_RING=1 OKTIN_Q4_DRAFT_COMPACT=1
```

- HC projects the four gates in 128-row MXFP8 tiles and accumulates the stream mixture in FP32. Both the normalized stream and gate round to BF16 first. This avoids writing and reading a 64 MiB gate tensor per 4096-token mixer call. Row counts that are not multiples of 128 use the original projection. Short GDN verification also computes decay and beta in one kernel.
- The verifier and single-token path share a smaller first interval after each doubling above 128K. At 131073 tokens both score 33792 groups. Tests compare ordered IDs and FP32 scores, including ties.
- The draft reads its circular KV cache directly and searches 98304 base vocabulary rows plus 4096 recent rows. Its sliding-window kernel uses online normalization from [FlashAttention](https://arxiv.org/abs/2205.14135) by Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré. Only the target commits tokens.

In one fresh SM110 HTTP series, all 14 input digests, output strings and cache hit counts matched the earlier HC and prefill I/O run. Cold TTFT to first content was **22.3392 s** on 131072 input tokens with zero cached tokens. The repeat used all 131072 cached tokens and took 0.0555 s. Six document answers matched exactly.

| Program | Checks passed out of 100 | Tokens/s after first content |
|---|---:|---:|
| Paint | 100 | 107.50 |
| Deps | 100 | 122.33 |
| Log | 26 | 138.59 |
| Limit | 100 | 120.05 |

The total was **326/400**. The median of the four rates was **121.19 tokens/s**, 7.17 below the archived vLLM median. The verifier accepted 1675 proposals and rejected 543 across 2115 output tokens. The worker suite passed 142 tests on Thor, with a separate 50-test run under the measured flags. These timings describe one series and do not estimate run-to-run variance.

### SM110 column layout and on-device verification

Start with the fused HC and DFlash2 profile above. Enable the two additional opt-ins for the draft and CUDA graph verifier.

```sh
export OKTIN_Q4_DRAFT_FUSED=1 OKTIN_Q4_GRAPH_COMMIT=1
```

- With `OKTIN_Q4_VERIFY_IO=1`, large QSA caches keep the same BF16 keys in row and column order. Both views together take four bytes per key element plus column alignment. At 262144 tokens this costs about 318 KiB of extra alignment across ten layers. Prefill reads contiguous rows. Verification reads columns, uses IEEE FP32 dot products and sums the four rectified head scores from left to right. Widths below 8192 groups and partial 128-column tiles use the original matrix product. The reduction order on short matrices depends on the number of query rows.
- Short GDN output packing and the shared expert addition preserve the intermediate BF16 rounding. The QKVZ projection and shared expert weights stay in BF16. The output projection uses block FP8.
- DFlash2 combines normalization and rotation for short Q and K. The optional draft kernels also combine causal convolution taps and residual addition, preserve separate BF16 product rounding, and follow the seven predecessor decisions on device. The target still verifies each proposed token.
- With CUDA graphs and GDN replay enabled, the target computes the accepted length once. Each convolution and lexical history receives only the accepted prefix. The replay bank switches once per block. The host receives one packet with the length and the target decisions.

From the worker directory, run `python3 -m unittest test_verify_io test_prefill_io test_draft_fused test_draft_speed test_graph_commit test_speculative` on Thor. These tests cover masked suffixes, ties, group boundaries, partial rejections, graph reuse and the two key layouts.

One SM110 HTTP series used the same 14 input token digests and a fresh worker. The cold 131072-token request had zero cached tokens and 22.2611 s to the first nonempty fragment. The repeat reused the entire prompt and took 0.0582 s. All 14 response strings and prefix hit counts matched the previous run. All six retrieval answers matched.

| SM110 HTTP series | Cold TTFT (s) | Paint (tok/s) | Deps (tok/s) | Log (tok/s) | Limit (tok/s) | Median (tok/s) | Checks |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2a50cabc | 22.3392 | 107.50 | 122.33 | 138.59 | 120.05 | 121.19 | 326/400 |
| Updated verifier | 22.2611 | 119.11 | 134.91 | 152.44 | 132.22 | 133.565 | 326/400 |

The rate for each program excludes its first content fragment. The four programs used 2115 output tokens, with 1675 accepted proposals and 552 rejected proposals. These timings describe one run. The archived vLLM median was 128.36 tokens/s.

The four scores were 100, 100, 26 and 100. The first long request exposed a separate startup cost after first content. Seven more shapes of each of the group completion and column scoring kernels compiled while it was generating. It ran at 22.82 tokens/s on the first request and 97.28 tokens/s on its cached repeat. Neither of these two rates contributes to the code median. All 152 worker tests passed on Thor. A separate 60-test run used the measured settings.

## Reducing memory traffic on SM110

This earlier comparison predates the precision and prefill changes above. Each of the four long-context programs gets 100 checks. Only the vLLM reference in the following table reached **320/400**.

The target is RadixArk/Qwen4-35B-A3B-NVFP4 with RadixArk/Qwen4-35B-A3B-Dflash2, up to seven proposals, greedy decoding, thinking off, one client and 262144 context slots. We replayed the same 14 HTTP bodies and checked all token ID digests against [bench_long.py](bench_long.py). Each cold prompt had 131072 tokens and zero cache hits. These are first-content times with weights loaded. Cold input rate is prompt length divided by TTFT. Code rate is the median decode rate over the four programs. Changes in their lengths and draft acceptance affect that rate.

| Configuration | Cold TTFT (s) | Input tok/s | Repeat (ms) | Cold decode tok/s | Code tok/s | Code total (s) | Checks / 400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM, archived | 24.8681 | 5271 | 354.9 | 80.34 | 128.36 | 2.338 | **320** |
| Oktin, PR #145 control | 80.5430 | 1627 | 71.8 | 53.47 | 94.12 | 3.775 | 139 |
| Oktin, new kernels | 59.6412 | 2198 | 70.1 | 57.50 | 93.93 | 3.790 | 139 |
| Control + stable suffix, archived | 79.9958 | 1639 | 41.9 | 56.51 | 94.48 | 3.188 | 280 |
| New kernels + stable suffix | 59.8866 | 2189 | 53.5 | 56.84 | 93.62 | 3.172 | 280 |
| New kernels + stable suffix + FP32 bulk router | 59.6132 | 2199 | 71.2 | 60.16 | 92.72 | 2.764 | 197 |
| New kernels + stable suffix + FP32 target head | 59.9351 | 2187 | 72.7 | 56.84 | 93.67 | 3.132 | 294 |

The control dispatches the previous worker paths from [211f29b](https://github.com/D4rk4/oktin/commit/211f29b914e949178c7056c8d1a327a5dfae83f6). Stable suffix means the prefill schedule from the [separate cache draft](https://github.com/D4rk4/oktin/pull/1) at `2efd111`. It changes the GEMM shapes near the prompt boundary. Reproducing those rows requires that schedule. All Oktin runs here used 4096-token chunks on SM_110a. vLLM used W4A4 experts and FP8 KV, Oktin used row-major NVFP4 experts and BF16 KV. All configurations got the three answerable document probes right. Shelf 5189 lies outside the input.

The archived rows are previous HTTP captures on this same device. We rechecked their token digests and rescored their programs. The five fresh sequences ran serially in one isolated process, resetting the prefix cache and target graphs between modes. The first large allocation and the state of the CUDA allocator may differ across runs. There is one cold sample per configuration. The immediate repeat reused 131072 tokens on Oktin and 131008 on vLLM.

The new kernels reduced TTFT by 26.0% on the original schedule and 25.1% with the stable suffix. In each pair all 14 answer texts and speculative acceptance counts matched. The stable-suffix run still takes 2.41 times as long as vLLM to first content. Code generation has no demonstrated speedup from these prefill changes.

| Configuration | Paint | Dependencies | Records | Limiter | Accepted / proposed on code |
| --- | ---: | ---: | ---: | ---: | ---: |
| vLLM | 23 | 97 | 100 | 100 | 768 / 1218 |
| PR #145, before and after | 7 | 17 | 15 | 100 | 936 / 1198 |
| Stable suffix, before and after | 7 | 79 | 94 | 100 | 778 / 1025 |
| Stable suffix + FP32 bulk router | 7 | 81 | 9 | 100 | 819 / 1111 |
| Stable suffix + FP32 target head | 21 | 79 | 94 | 100 | 788 / 1011 |

The [Infernix Qwen4 design, D12](https://github.com/Wallawalla47/Infernix/blob/main/docs/maintainer/qwen4_35b_a3b-design.md) motivated the precision controls. The router experiment kept FP32 output for top-eight selection at 512 or more rows and rounded the shared gate to BF16. The head experiment stored the target projection accumulator as FP32 through argmax. Its 14 extra checks all came from interval painting. The remaining gap is 2 interval, 18 dependency and 6 record checks. A small number of different greedy choices can change a whole function. Each set of 100 checks evaluates a single generated program. The FP32 head prototype also ran on the three short warm-ups. The opt-in worker flag `OKTIN_Q4_INDEXED_FP32_HEAD=1` limits the change to indexed requests, keeping the previous short path.

A separate host-staged diagnostic with the original schedule scored 139 with the original rounding, 174 with a single rounding after GDN normalization, gain and gate, and 179 with the FP32 bulk router alone. These runs used the same long prompts and omit the three short requests. Their times are excluded from the HTTP table.

With the stable suffix and FP32 target head, a second diagnostic let the HC sigmoid, gated mean and residual update stay in FP32 until the final BF16 store. That configuration scored 162. Using FP32 routing at all widths and one final GDN rounding instead scored 120, hitting the 1536-token limit on paint. Combining those changes scored 165. All three kept 3/3 document answers. The worker retains the previous routing, HC and GDN rounding.

The integrated FP32 head was then replayed against the same 11 long prompts. With the stable suffix all 11 texts, lengths, accepted and rejected counts matched the HTTP prototype. Rescoring reproduced 294/400. With the original PR schedule the integrated head scored 156/400 (7, 17, 32, 100). Both replays used host-staged lexical rows and are excluded from the timing table. With the stable suffix and FP32 target head we also rounded K and V to E4M3 at unit scale, converting back to BF16 for storage. That precision proxy scored 145/400 (7, 66, 46, 26). This isolates a rounding choice. It does not measure a compressed cache implementation. A final run with BF16 KV, the stable suffix, FP32 head and 2048-token blocks scored 269/400 (21, 100, 48, 100). All four replays got the three supported probes right.

### Which writes disappear

All large-batch paths are opt-in. The 128-token default, the speculative verifier, KV precision, the 512 winning index groups and the checkpoint stay unchanged. These are isolated CUDA event medians at 4096 rows, measured independently from the HTTP runs.

| Operation | Previous ms | New ms | Removed temporary writes per call | Per 128K |
| --- | ---: | ---: | ---: | ---: |
| GDN convolution through SiLU, including history | 4.6756 | 0.6942 | 320 MiB | 300 GiB |
| GDN RMSNorm through sigmoid gate | 6.0240 | 0.4331 | 192 MiB | 180 GiB |
| Routed MLP, same grouped MMA path | 19.1755 | 15.1491 | 32 MiB | 40 GiB |

We sampled [tegrastats](https://docs.nvidia.com/jetson/archives/r39.2.2/DeveloperGuide/AT/JetsonLinuxDevelopmentTools/TegrastatsUtility.html) every 500 ms over the common 40–90% interval of each cold request on the original schedule. At 4266 MHz, mean system-wide EMC bandwidth utilization went from 42.2% (76 samples) to 45.8% (58 samples). The device spent less time processing the request. These coarse samples cannot identify kernel bottlenecks or establish bandwidth saturation.

The 520 GiB sum counts selected temporary stores for 32 full blocks, 30 GDN layers and 40 MLPs. It excludes corresponding reads, other intermediates, allocator effects and caches. It is an estimate from tensor shapes. Hardware DRAM traffic can differ.

- Read a strided 8192-wide BF16 projection with three history rows. Slide four taps across four outputs per thread, then write the BF16 result. This skips the padded copy (64 MiB plus history), the FP32 convolution output and the FP32 SiLU output (128 MiB each). The stream copies the last three raw rows only after the kernel. Rollback still uses the original implementation.
- Keep a 128-column head in one warp. Count just the FP32 gate input, sigmoid and final product at width 4096 (64 MiB each). Keep normal CUDA division and exponential precision, the contiguous FP32 reduction order and both intermediate BF16 roundings. The tests compare the BF16 bits on strided inputs, including partial tiles.
- Feed aligned BF16 activations directly into the grouped gate/up projections. The previous widening to FP32 wrote 32 MiB per layer and the kernel split the widened values back into BF16 terms. The low term was zero. Two vector loads now stage 16 elements in half the shared memory. The down projection still uses two terms and keeps the FP32 sum. On a bank of 256 real experts the new path matched both the valid intermediates and the final FP32 outputs of the previous grouped kernel.

### Related implementations and next experiments

The four-tap activation follows the fusion used in [causal-conv1d](https://github.com/Dao-AILab/causal-conv1d/blob/main/csrc/causal_conv1d_fwd.cu). [FLA](https://github.com/fla-org/flash-linear-attention/blob/main/fla/modules/norm/layernorm_gated.py) and [Mamba](https://github.com/state-spaces/mamba/blob/main/mamba_ssm/ops/triton/layernorm_gated.py) fuse gates with normalization. [Marlin](https://arxiv.org/abs/2408.11743) by Elias Frantar et al. and its [kernel](https://github.com/IST-DASLab/marlin/blob/master/marlin/marlin_cuda_kernel.cu) illustrate vectorized staging and reuse across rows. The Qwen4 kernels here use the existing Oktin layouts and NVFP4 scale convention.

A diagnostic replay with host-staged lexical rows timed the last full block at 2.10 s. Across layers, experts used 567 ms, sparse attention 392 ms, index selection 309 ms and GDN 319 ms. These timings include different memory residency from HTTP and identify candidates for further experiments.

### Fused sparse prefill on Thor

The optional QSA kernel follows [FlashAttention](https://arxiv.org/abs/2205.14135) by Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra and Christopher Ré. It keeps scores and probabilities on chip. A complete sparse row fits on Thor. Four warps load selected K tiles for the eight query heads sharing a KV head. All eight warps use the original FP32 softmax reduction and BF16 probability rounding, then stream V in the original order. This keeps the previous arithmetic without an online rescaling step. The two global tensors cost 4096 × 16 × 2051 × (4 + 2) bytes, or 769.125 MiB per layer and full chunk. Across 32 full indexed chunks and ten layers this removes 240.35 GiB of logical stores. Actual DRAM traffic depends on caching.

[LiteTopK](https://arxiv.org/abs/2607.11976) by Ziqi Yin, Jianyang Gao, Peiqi Yin, Jiangneng Li and Gao Cong motivated filtering close to the indexer. [RadiK](https://arxiv.org/abs/2501.14336) by Yifei Li, Bole Zhou, Jiejing Zhang, Xuechao Wei, Yinghan Li and Yingda Chen motivated radix selection. Each CTA computes all four index heads for eight queries over up to 4096 groups. A warp selects each query's exact local top 512 after causal masking. It retains source order for the merge. Every discarded candidate already loses to 512 in its own segment. The final gather emits all scores above the cutoff by increasing group ID, followed by just enough equal scores in that same ID order. This matches the tested CUDA PyTorch `topk(sorted=False)` path. At 4096 × 32768 the shortlist scratch uses 128 MiB in place of the 512 MiB score matrix. Up to 4096 groups need no global shortlist.

Below are synthetic CUDA event medians in milliseconds on SM110 with an SM_110a build, CUDA 13.2 and PyTorch 2.14.0. The attention fixture uses BF16 K/V for 131072 positions. The grouped variant chooses 512 groups of four consecutive positions per query and shares 384 groups across queries. The random variant samples each position independently. Both include mask and tail checks. The index control times scoring, causal masking and PyTorch selection. Its fused counterpart includes the shortlist merge. These measurements exclude checkpoint loading, other layers and HTTP.

| Operation | Queries | Input | Original ms | Fused ms |
| --- | ---: | --- | ---: | ---: |
| QSA | 128 | Random | 2.168 | 2.045 |
| QSA | 128 | Grouped | 1.199 | 1.074 |
| QSA | 4096 | Random | 70.079 | 65.456 |
| QSA | 4096 | Grouped | 38.032 | 31.965 |
| Index + top-512 | 128 | 32768 groups | 0.700 | 0.911 |
| Index + top-512 | 4096 | 1024 groups | 1.170 | 0.857 |
| Index + top-512 | 4096 | 4096 groups | 4.286 | 2.950 |
| Index + top-512 | 4096 | 8192 groups | 7.926 | 6.307 |
| Index + top-512 | 4096 | 16384 groups | 14.925 | 12.479 |
| Index + top-512 | 4096 | 24576 groups | 22.557 | 18.840 |
| Index + top-512 | 4096 | 32768 groups | 29.357 | 25.400 |
| Index + top-512 | 4096 | 65536 groups | 58.082 | 53.874 |

BF16 outputs matched bitwise at 32, 33, 128 and 4096 queries. Every selected ID matched in order across the tested shapes, including all-zero scores, cutoff ties, incomplete groups and segment tails. The fused selector slowed down on some short batches, so worker dispatch starts at 2048 queries. See the [worker instructions](README.md#optional-sparse-prefill-fusion) for both switches and [the test](../../crates/oktin-cuda/tests/qwen4_qsa.py) to rerun the comparison. An end-to-end claim still requires the fixed HTTP workload, matched logits and the program checks.

An offline worker replay on SM110 with both switches enabled used the same 14 input digests and generated the 11 long answers with the [stable suffix](https://github.com/D4rk4/oktin/pull/1) at `2efd111`, the FP32 indexed head, 4096-token chunks and DFlash2. The worker called the fused selector 320 times and the fused attention kernel 410 times. All 11 answer texts, token counts, accepted counts and proposal counts matched the earlier staged run. The texts and token counts also matched the archived HTTP capture. Rescoring the saved results for those identical programs gave 21, 79, 94 and 100 checks, **294/400**. The four programs are still below the 320-check floor. This replay staged lexical rows from host memory and bypassed HTTP. Its one cold first-token observation was 66.24 s versus 65.14 s in the earlier staged diagnostic. These separate runs do not demonstrate a full-request speedup. The original HTTP times above remain the reference.

In a second diagnostic, each of the ten real sparse-attention layers processed the same last 4096 input rows ending at position 131072 with both paths. Each layer ran once per path as warm-up, then two measured pairs with reversed order. Whole-layer BF16 outputs were bitwise identical for every pair. CUDA event means summed across those ten layers were 410.52 → 392.79 ms for sparse attention and 319.66 → 303.48 ms for indexing, including preparation and row expansion. The ten complete layers, including their non-attention work, took 1070.05 → 1036.20 ms. This comparison covers one block. The earlier blocks have fewer groups to score.

### Differences in the measured runtimes on SM110

The reference container used a Thor build with Mjolnir patches, vLLM `0.34.0rc1.dev1133+g647a76866`. The startup log reported 40 FlashInfer CuteDSL W4A4 expert layers, 160 FP8 projections including shared experts and GDN projections, and 81 FP8 down plus 81 MXFP8 up projections in the hyper-connections. The ten main QSA caches used FP8 E4M3. GDN used Triton/FLA for prefill. The runtime enabled adaptive verification and a screened target vocabulary head. The head first uses FP8 bounds to discard rows that cannot reach top-k, then evaluates the remaining rows with the BF16 weights. Eligibility depends on sampling options. Oktin screens the draft and computes the full target vocabulary. Its short indexed verifier still gathers selected BF16 K/V rows and uses per-token matrix products. Both engines can use graphs and speculative verification.

In the four archived HTTP code answers the draft acceptance fractions were 788/1011 for Oktin with stable suffix and FP32 head and 768/1218 for vLLM. The policies send different numbers of candidates for verification. The matched Oktin replay recorded 175 target verification calls (40, 51, 54, 30), while the vLLM HTTP counters recorded 174 draft rounds (37, 49, 51, 37). The four HTTP decode intervals totaled 10.1472 s for 961 completion tokens on Oktin and 7.3299 s for 945 on vLLM, counting output lengths including the first token. Dividing by the round counts gives about 58 and 42 ms per round, respectively. This is a cross-run estimate of whole-cycle cost including host overhead. The kernels added here affect prefill, outside those verification calls.

Matching the 400 test cases by ID gives 293 joint passes, 79 joint failures, 27 passes exclusive to vLLM and one exclusive to Oktin. Of the 26 net lost checks, 18 concern dependency scheduling. The Oktin answer follows edges from each dependent to its prerequisites when it needs the reverse adjacency to decrement degrees. Six checks concern escaped values that never set the parser's nonempty flag. The remaining two are the net difference on painting. Both engines missed 76 of the same paint checks. The benchmark measures four generated algorithms, each exercised 100 times.

### First divergence with a fixed prefix

An offline diagnostic replayed the dependency prompt (131167 tokens) one layer at a time on SM110. The first 126976 tokens were common. For the next 4096 rows, path A used one block and path B used 3968 + 128. Both then processed the same 95 remaining prompt tokens, followed by the same first 63 output tokens one at a time. Both used the indexed FP32 target head. No drafter was involved. The two paths used the reference attention and index kernels on the differing suffix. Earlier common blocks ran with fusion enabled.

At layer 0 the normalized inputs for the final 128 rows matched exactly. The first measured difference was the hyper-connection down projection (8192 to 260). The BF16 result after division by four differed in 10880 of 33280 elements, with maximum absolute difference 0.5. Replaying the up projection with identical inputs gave identical results. The mixed input to GDN differed in 42444 of 262144 elements. The eight-expert **sets** differed for 21 of the 128 rows at layer 0. By the first sparse attention layer (index 3), the 512-group sets differed on every one of those rows. The input to the selector had already changed.

The argmax at the end of the prompt was identical. The first different decision under the common output history was token 64, as in the archived pair with the FP32 head. After `for`, the margin of token 803 (` name`) over token 259 (` t`) was +0.29457 for A and −0.02030 for B. The initial variable choice is harmless by itself. This reproduces sensitivity to batch shape inside Oktin, without assigning the vLLM quality gap to one operator.

[bench_mixer.py](bench_mixer.py) isolates the first mixer. Run the following in the worker directory with the 35B-A3B checkpoint in `CK`, the approved `Q4_ENCODER_SHA256` and the built `OKTIN_NATIVE` library. Each command runs in a separate process.

```sh
python3 bench_mixer.py
python3 bench_mixer.py --mode full-reduction
python3 bench_mixer.py --mode lt-full-reduction
python3 bench_mixer.py --mode strict
python3 bench_mixer.py --mode panel
```

On PyTorch 2.14.0+cu130, disabling reduced-precision BF16 reductions changed the down-projection discrepancy count from 10880 to 25 and the mixed-output count from 42444 to 28. Combining that setting with the experimental cuBLASLt preference brought both counts to zero. The two batch sizes agreed within that mode. Its absolute results differed from the original 4096-row output. This is a first-layer control only. It does not establish that changing the backend improves the four programs. The worker retains its existing math settings.

### Thor experiments with 4096-token chunks

On 2026-12-31 we ran five HTTP configurations with the two sparse prefill switches and the indexed FP32 vocabulary head enabled. Each used the same loaded target and DFlash2 checkpoints, all 14 token-ID digests, 262144 context slots, a fresh prefix cache and new verification graphs. The client ran in an isolated container through Edge. We evaluated each generated program in a separate sandbox. The last column is the sum of the four adjacent counts, with exactly one generation per task. The suffix rows additionally load [D4rk4/oktin#1](https://github.com/D4rk4/oktin/pull/1) at `2efd111` in the benchmark harness. That change remains separate.

| HTTP configuration | Cold TTFT (s) | Code tok/s | Retrieval / 7 | Paint | Deps | Log | Limit | Checks / 400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Strict GEMM | 64.9563 | 84.70 | 5 | 23 | 100 | 32 | 100 | 255 |
| Strict GEMM + suffix | 65.0573 | 82.34 | 6 | 21 | 9 | 8 | 100 | 138 |
| W4A4 + screened head + short QSA | 48.5164 | 100.92 | 6 | 7 | 9 | 25 | 26 | 67 |
| Same three + fixed HC | 53.0720 | 103.64 | 6 | 20 | 100 | 12 | 100 | 232 |
| Same three + suffix | 45.8799 | 108.94 | 6 | 22 | 100 | 8 | 100 | 230 |

Strict mode uses the original W4A32 expert kernel, full vocabulary projection and original short attention. The other three rows use the ordinary PyTorch GEMM settings. None enable WY or checked FP8. Code throughput is the median of four decode rates. For example, the W4A4 run generated 879 code tokens and adding fixed HC produced 1593. Each row represents one trial on a shared device. Some CPU test jobs overlapped these measurements. Model decisions, output length and speculative acceptance vary, so these rows do not isolate kernel speedups.

#### Offline quality checks

Four additional runs used W4A32, both sparse prefill switches, the screened FP32 target head and the ordinary GEMM settings. They matched all 14 input digests and generated the 11 long answers per run. These runs staged lexical rows from host memory and bypassed HTTP. The suffix row used the same companion change as above.

| Additional options | Paint | Deps | Log | Limit | Checks / 400 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed HC and short QSA | 20 | 81 | 39 | 26 | 166 |
| Short QSA | 7 | 100 | 4 | 26 | 137 |
| Short QSA and suffix | 7 | 81 | 6 | 100 | 194 |
| Fixed HC | 7 | 81 | 20 | 26 | 134 |

None of the nine configurations reached 320/400. The earlier 294/400 run with the companion suffix still leads the Oktin comparisons. All new options remain disabled by default.

#### Kernel checks

On SM110 the worker discovery suite passed 72 tests, including the shared DFlash2 table and window rollover. The CUDA bridge passed three Rust tests. The standalone layer, selected-group, recurrence and expert checks also passed. Timings below are individual observations on a shared Thor.

- **Hyper-Connection.** Both strict GEMM and fixed HC produced identical first-mixer values across 4096 versus 3968 + 128 rows on the dependency prompt. Fixed HC also matched suffixes of length 9, 95, 128, 129, 512 and 3968 in synthetic down and up projections. It makes both products use the same matrix geometry and casts their FP32 outputs back to BF16. It leaves the single-token and short-block kernels intact. This check covers the mixer only. Model quality still depends on arithmetic elsewhere.
- **Screened target.** At widths 1–8, CUDA graph replay kept the dense argmax and exact retained scores for both BF16 and FP32 output, including ties and changed inputs. For eight random inputs and the real head, the FP32 graph kept 3.58% of tiles and took 2.53 ms versus 4.09 ms for the full projection. The retention fraction depends on the inputs.
- **NVFP4.** For layer 0 with synthetic BF16 activations and routing, 4096 rows took 15.89 ms with W4A32 and 5.15 ms with W4A4. Eight rows took 2.19 and 1.36 ms respectively. A single row slowed from 0.35 to 0.53 ms. Relative L2 drift was 13.44%. The same anchor matched at widths 1–8. Eight live graphs of 40 calls alternating two different layers reserved an additional 96 MiB. All 10240 experts had finite positive activation and second weight scales and matching gate/up second scales. The implementation uses [FlashInfer CuTe-DSL](https://github.com/flashinfer-ai/flashinfer/tree/main/flashinfer/fused_moe/cute_dsl).
- **Chunked recurrence.** [Gated Delta Networks](https://arxiv.org/abs/2412.06464) by Songlin Yang, Jan Kautz and Ali Hatamizadeh and the [WY representation](https://arxiv.org/abs/2406.06484) by Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen and Yoon Kim motivate the 32-row triangular solves. FP32 factors take 34 MiB at 4096 rows. On that shape the worst synthetic chunk-boundary relative state error was 3.39e-7. The layer-0 projection test gave 2.10e-6 state and 1.36e-4 output relative error. Both rollback paths reproduced the next token's state and output. WY took 8.09 ms compared with 7.19 ms for the existing recurrent kernel.
- **E4M3.** Checked output projections used real weights and 4096 random BF16 rows. Layer-0 GDN and layer-3 attention had 3.75% and 3.77% relative L2 output error. Quantization, GEMM and the sampled BF16 comparison together took 2.96 and 2.87 ms versus 1.39 and 0.49 ms for BF16. Sampling eight evenly spaced rows requires a host decision and gives no guarantee on other rows. Decode, captures, unaligned sizes and rejected blocks keep BF16.
- **Short QSA.** The short kernel rounds the QK result to BF16 before FP32 scaling. At eight rows with random indices in 131072 KV slots the worker graph took 0.114 ms versus 0.890 ms. Of 32768 BF16 outputs, 25 differed from the PyTorch path. All widths passed the elementwise comparison at rtol 0.01 and atol 0.002, and the anchor matched bitwise across widths. This test is separate from the exact selected-group comparison and the bitwise prefill comparison.


### Following the split through the first MoE

With identical layer-0 inputs, fixing the HC panels removed the GDN state difference, but 3416 router logits and 20 of the 128 sets of experts still changed in the tail. Strict GEMM narrowed the difference to 15 router logits and preserved all expert IDs. It still changed 75 routing probabilities. Even with identical inputs, IDs and probabilities, executing the short expert kernel instead of the bulk kernel changed 512 BF16 values in the strict run.

On this device the router matched the full block at 1024 rows. The grouped W4A32 kernel starts at 512. The optional tail path pads only the feed-forward inputs, runs the router at 1024 rows and the experts at their actual length or 512, whichever is greater. It drops the extra rows before the residual addition. The table counts differing BF16 elements in the final 128 × 4 × 2048 output of layer 0. Both partitions started from the same recurrent state after 126976 tokens of the dependency prompt.

| Setting | Original MoE | Aligned MoE tail |
| --- | ---: | ---: |
| Fixed HC | 207469 | 0 |
| Strict GEMM | 151 | 0 |

The first 3968 outputs and final GDN state also matched in both aligned runs. This comparison covers one layer. Padding can add substantial latency on small inputs. With strict GEMM the layer-0 MoE took 4.34 → 6.78 ms at 95 rows and 22.52 → 5.97 ms at 511 rows in an isolated timing run. The latter crosses the dispatch threshold for the grouped kernel.

To repeat the comparison, set `OKTIN_PREFILL_CHUNK=4096`, keep W4A32 and run the [mixer diagnostic](bench_mixer.py) with the checkpoint and library variables above.

```sh
for mode in panel strict
do
    OKTIN_Q4_MOE_TAIL=0 python3 bench_mixer.py --mode "$mode" --first-layer
    OKTIN_Q4_MOE_TAIL=1 python3 bench_mixer.py --mode "$mode" --first-layer
done
```

### Separating target screening and short attention

We repeated the host-staged 294/400 run with target screening enabled, the original short attention and the same companion suffix. All 14 input digests matched. For all 11 long outputs the text, token count and accepted and proposed token counts matched the dense-target replay. The code subset again used 961 generated tokens and accepted 788 of 1011 proposals. The sandbox produced the same 400 results.

On the synthetic eight-row verification fixture, applying the fused PV kernel to the reference probabilities changed 23 BF16 output elements. Using the fused softmax on the reference scores followed by the reference PV changed two. The complete fused path changed 25. Batching QK in PyTorch also changed some scores. `OKTIN_Q4_BATCHED_PV=1` therefore preserves the original K gather and QK product and gathers V directly into the batched layout. On the tested Thor build this matched the original outputs at widths 1–8. The eight-row graph took 0.67 ms versus 0.85 ms for the original path and 0.11 ms for the fully fused kernel. Check numerical agreement again after changing the hardware or PyTorch version.

We then ran three fresh HTTP sequences on SM110 with W4A32, both prefill fusions, the screened indexed FP32 head and batched PV. Each used a fresh prefix cache and new verification graphs. We checked all 14 token-ID digests and ran every generated program in the same sandbox. As above, suffix means [D4rk4/oktin#1](https://github.com/D4rk4/oktin/pull/1) at `2efd111` in the harness. The run without that suffix used the schedule in this PR.

| Extra options | Cold TTFT (s) | Repeat (ms) | Code tok/s | Retrieval / 7 | Paint | Deps | Log | Limit | Checks / 400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Suffix | 64.0840 | 72.3 | 91.34 | 6 | 21 | 79 | 94 | 100 | 294 |
| Strict GEMM + aligned MoE | 64.9970 | 71.9 | 84.63 | 5 | 25 | 65 | 4 | 100 | 194 |
| Strict GEMM + aligned MoE + suffix | 60.5392 | 50.4 | 91.34 | 5 | 25 | 65 | 4 | 100 | 194 |

The first run reproduced all 11 long outputs from the 294/400 replay. It retained the same 788 accepted proposals out of 1011 on code. The reduced time for PV in isolation did not translate into a faster median code rate than the earlier 93.67 tok/s.

In the last two runs the cache reused 126976 versus 130944 tokens on four requests. The two schedules produced identical text, token counts, finish reasons and speculation counts for all 14 requests, including 765 of 1023 proposals accepted on code. The first-token time for the painting task fell from 2.5778 s to 0.5228 s with the longer reuse. Equality of decoded text does not establish equality of all logits. Each row represents a single run on a shared device. The two aligned schedules agreed on this fixture and scored below the earlier strict-only run at 255/400. These comparisons change several options at once. No setting met the 320/400 deployment floor.

The expanded worker suite passed 78 tests, including a BF16 MTP fallback check. The HTTP measurements used DFlash2. The only subsequent runtime change protects the MTP draft, which has no grouped-prefill capability flag. CPU tests detected 39 of 41 mutations in the changed runtime lines. The two survivors selected axis 2 instead of −2 on a rank-four tensor and returned a full-length view instead of the original tensor.

## Comparing the arithmetic on identical inputs

The standalone `bench_parity.py` compares the last 4096 rows of the first 131072 tokens of the fixed dependency prompt. It needs the installed Qwen4Exp build of vLLM (0.34.0rc1.dev1133+g647a76866), Triton, the CUDA bridge and the checkpoint. The default worker is independent of vLLM. The experimental fast index, FLA and CuTe DSL prefill options import low-level operators from this build.

Run in a fresh process with `CK`, `Q4_ENCODER_SHA256` and `OKTIN_NATIVE` set. Leave the other numerical options at their defaults.

```sh
OKTIN_PREFILL_CHUNK=4096 OKTIN_Q4_FUSED_TOPK=1 OKTIN_Q4_FUSED_QSA=1 \
  VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512 python3 bench_parity.py
```

On SM110 the joined 257-output router and separate 256-output router selected different expert sets on 656 rows. Scoring the same logits with PyTorch and vLLM changed zero sets, including 2170 ties across the cutoff. The joined and separate projections differed from a double-precision product rounded through FP32 to BF16 on 655 and 3 rows respectively. A split-router replay scored 177/400. Leave it disabled.

On layer 3, identical prepared index tensors yielded identical sets. Starting from the same projections, the original preparation displaced 5266 groups across 3417 rows. The order of rounding at rotation matters. For the real component round the sine product first. For the imaginary component round the sine product on queries and the cosine product on compressed keys. The probe reports the two components separately, in the order neither product, left only, right only, both. These boundaries were observed on this compiler and device. Check them again when changing either.

The Thor option reproduced all 4096 sets after passing through the worker's streaming index. One index query component outside the rotated prefix still differed. Against a double-precision rotation and score on every 16th row, the reference displaced 354 groups, the default 394 and fully widened rotation 306. This check starts at the BF16-normalized input and covers only rotation and scoring. It does not measure generated answer quality.

The control from the earlier W4A4, screened-head, short-QSA and stable-suffix experiment scored 230 (22/100/8/100) in 45.8799 s to first token. Adding only `OKTIN_Q4_THOR_ROPE=1` to that configuration scored 248 (38/100/10/100) in 48.9511 s on SM110. We checked all 14 HTTP prompt digests. The first 131072-token request reused zero tokens. The repeat reused the entire prompt and took 71.6 ms to first token. The code generation median was 94.61 tokens/s. These are single runs. Neither configuration meets the joint quality and latency requirements.

On the identical final block in the differential test, scoring and selecting took 26.25 ms in Oktin and 5.84 ms in vLLM. Sparse BF16 attention with the same indices took 34.43 ms versus 15.56 ms. The latter includes the output gate. An FP8 KV microbenchmark with unit scales took 13.69 ms in vLLM. These timings exclude projections, key preparation and all HTTP overhead.

## Earlier SM_110a bulk prefill experiments

The bulk settings below are opt-in. The 128-token path remains available. All HTTP rows use the same 14 request bodies, matching token ID digests, the same checkpoint and up to seven DFlash2 proposals. The first large-chunk prototype changed grouped experts and sparse attention. The subsequent runs added the direct index kernel, four-tap convolution, recurrent prefill and the stable restart schedule in the companion prefix-cache draft. The last two columns measure four generated programs. Reported speed is the median of the four decode rates, so it depends on what the model generated.

| Engine and settings | Cold TTFT (s) | Repeat TTFT (s) | Cold tok/s | Repeat tok/s | Code tok/s | Checks / 400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vLLM | 24.8681 | 0.3549 | 80.34 | 89.14 | 128.36 | 320 |
| Oktin, 128-token chunks | 400.2356 | 0.0724 | 56.63 | 77.82 | 88.24 | 160 |
| Oktin, initial 4096 prototype | 111.4294 | 0.0465 | 49.57 | 68.12 | 88.05 | 139 |
| Oktin, FP64 phase, fixed splits in each block | 87.3331 | 0.0718 | 55.65 | 75.29 | 93.32 | 224 |
| Oktin, original rotation, stable bulk and suffix | 81.1112 | 0.0740 | 50.81 | 72.80 | 91.23 | 280 |
| Oktin, stable schedule and smaller decode buckets | 79.9958 | 0.0419 | 56.51 | 76.61 | 94.48 | 280 |

The 81.11 s row reduces cold TTFT by 79.7% relative to the 128-token path. That is still 3.26× as long as vLLM. This corresponds to about 1,616 prompt tokens/s on the cold request. The short decode median was 81.67 tokens/s. The four programs passed 7, 79, 94 and 100 checks. The code median improved, but decode on the 128-token ORBIT answer slowed relative to the original Oktin run. Five additional exact repeats all returned identical text and reported 131,072 cached tokens. Median TTFT was 70.9 ms and median generation was 68.40 tokens/s. Generation depends on both target cost and proposal acceptance. These comparisons do not establish parity or a regression-free default.

The 81.11 s run passed all three supported questions. The FP64 run missed shelf 3125 and hit the 1536-token limit on interval painting. The extracted program failed to parse and scored zero. We did not adopt FP64. The schedules also differ, so this is not an isolated comparison of phase precision.

To reproduce the final row, apply the companion cache draft, build with `OKTIN_CUDA_ARCH=sm_110a` and set `OKTIN_PREFILL_CHUNK=4096` in addition to the configuration below. The base draft alone uses the original restart interval and can replay a much larger suffix. The cache draft includes the last bulk cut in the reuse key and keeps short 128-token steps after it. A changed layout must miss. In an earlier prototype, a warm 4112-token request after a 4096-token document reused 3968 tokens. It chose different GEMM shapes from a cold request. In that diagnostic 247,043 logits changed, with a maximum absolute difference of 4.65625 despite an unchanged top token. The corrected schedule matched all logits at those lengths. This was an experimental long-chunk issue, absent in the original 128-token baseline.

We also replayed all 11 long prompts with the same bulk worker and `temperature=1, top_k=1`, which bypasses DFlash2. All 11 answer strings were byte-identical to the 81.11 s run. Median code generation was 30.67 tokens/s without DFlash2 compared with 91.23 with it. This is evidence against incorrect draft acceptance as the source of the program differences on this workload. At 128K, the original vLLM and Oktin records and rate-limit answers already differ in the first output character. We did not capture paired teacher-forced logits from vLLM. The individual contributions of expert quantization, mixing, recurrence and attention are still open.

### Remaining program failures

On the 280/400 run the gap to vLLM is 16 interval, 18 dependency and 6 parser checks. The limiter passed all checks on both systems. Three minimal examples illustrate what the generated functions do.

| Input | Expected | Generated behavior |
| --- | --- | --- |
| One paint interval `[[0,2,7]]` | `[[0,2,7]]` | Returns an empty list. The code only emits when the label changes and has no priority structure for overlaps. |
| Target A requires B | Install B, then A | Returns `None`. The code increments the dependent's degree, but then traverses edges from dependent to prerequisite. |
| One record `k=\;` | A literal semicolon value | Returns an empty string. The escaped character is appended without setting the nonempty flag. |

These are generated-program defects. They explain which checks were lost, without establishing which target layer caused the generation to diverge.

### Decode immediately after 128K

Previously the first decode step after 131,072 tokens selected a CUDA graph with capacity for 262,144. The indexer scored 65,536 compressed keys before applying the causal mask. Splitting later doublings into four intervals reduces this first span to 163,840 positions, or 40,960 keys. The target and verifier share the same limit. Verification stops before it crosses the anchor's bucket. The change allows up to three more graph shapes per doubling. It changes no learned attention budget or model context limit.

In an isolated CUDA graph at position 131,072 with four query rows, scoring and top-k took 0.798 ms per layer with the old span and 0.196 ms with the smaller one. The selected indices matched on synthetic inputs including ties. We then replayed the 14 HTTP requests. All 14 outputs and speculative acceptance counts matched the previous bulk run. The same four programs passed 280/400 checks again. Median code decode rose from 91.23 to 94.48 tokens/s and median total code time fell from 3.2784 to 3.1877 s. On five additional exact repeats, median generation rose from 68.40 to 76.80 tokens/s. Their median TTFT was 68.4 ms. The short decode median was 81.76 tokens/s.

Overall, the final cold TTFT is 5.00× faster than the original 128-token configuration and still takes 3.22× as long as vLLM. The cold prompt rate is about 1,638 tokens/s. The small change from 81.11 to 80.00 s includes run-to-run noise, since the bucket change applies to decode only. The first cold decode and immediate repeat remain slightly below the original Oktin rates of 56.63 and 77.82. The gap to vLLM on code generation is 26.4%.

### What the vLLM comparison isolates

We inspected the code inside the measured vLLM image (`0.34.0rc1.dev1133+g647a76866`) and its kernel selection logs. The corresponding upstream paths are [QSA preparation](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py), [attention](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/qsa.py) and [hyper-connections](https://github.com/vllm-project/vllm/blob/main/vllm/models/qwen4_exp/nvidia/ops/hc.py). Branch links may move. Both servers launch GPU kernels from Python.

| Stage | Measured vLLM | Oktin |
| --- | --- | --- |
| Routed MLP | 40 FlashInfer CuteDSL MoE layers, NVFP4 weights and activations | Row-major NVFP4 weights, weight-only arithmetic. Long prefill optionally uses two BF16 terms per activation. |
| QSA | Triton, E4M3 KV, FP32 score accumulation and online normalization | BF16 KV. Bulk kernels read selected rows in tiles with FP32 scores and softmax. Decode keeps the original BF16 products. |
| Gated DeltaNet | 30 linear attention layers, chunked FLA/Triton prefill | Sequential recurrent update. Grouped Thor kernel preserves the FP32 update order. |
| Mixing | FP32 sigmoid, gated accumulation and scaled residual update. Some projections run through FP8 kernels. | BF16 projections, sigmoid and product rounding before summation. |
| Rotation | Reciprocal of positive powers for inverse frequencies, widened rotation in main QSA | Original negative powers in FP32. The rejected experimental table computed phases in FP64 once and rounded sin/cos to BF16, then widened the operands before the rotation. |

Token arrays, truncation and speculative acceptance can be checked independently. The matching top-1 control rules out a changed final answer from DFlash2 in that run. It cannot attribute a program's failure to a particular rounding step. A difference in early logits can change all later generated tokens. Counting 100 checks on one generated function magnifies that effect.

### Cost of the original path

On one bank of 256 real experts, random routes and a 4096-token batch, median routed MLP time fell from 182.55 to 19.09 ms. The output norm relative error was 2.50e-6 and 0.2361% of the final BF16 elements changed. The 128-token control used the original route kernel. Repeated launches with the same inputs matched. At 4096 tokens the new GDN recurrence took 7.18 ms versus 17.04 ms with exact output and state. These microbenchmarks exclude projection and host time.

The new index kernel writes one FP32 score per compressed key instead of four. At 4096 queries and 32768 keys this reduces the intermediate from 2 GiB to 512 MiB. It took about 3.8 ms in isolation on SM110. We kept the four trained heads, all candidates, the causal mask and the 512 winning groups. On a near tie, a different FP32 reduction can still swap keys at the cutoff. The long-prefill tests include partial tiles, a known top-512 set, a single valid key in the last column and non-aligned verification after rejection.

### Precision controls on identical prompts

To test the phase calculation we kept one target loaded, turned off speculative sampling, staged only the requested lexical rows from host RAM, and ran the same ordered long prompts with new grouped experts, sparse QSA and native index scoring. The phase table always stored BF16 sin/cos. We compared the unchanged rotation against two variants, both doing the multiply and add in FP32 before rounding once. The last two rows isolate phase construction with the same arithmetic for the rotation. The first row also differs in intermediate rotation precision.

| Phase and rotation | Paint | Dependencies | Records | Limit | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP32 negative powers, BF16 rotation | 7 | 79 | 94 | 100 | 280 |
| FP32 reciprocal, FP32 rotation | 7 | 81 | 13 | 0 | 101 |
| FP64 phase, FP32 rotation | 22 | 79 | 15 | 100 | 216 |

All three retrieved the same correct first line and answered 3/3 supported questions. In the reciprocal run, a generated TypeError lost all 100 rate-limit checks. A higher precision phase by itself does not predict better programs. This diagnostic used the initial experimental split of the final prefill chunk. The cold and warm runs in this comparison share an input order and a schedule. Changing the schedule changes the numerical experiment. Host staging also makes these timings unsuitable for comparison to HTTP service latency.

The final four-tap convolution kernel below the input projection uses separate rounded FP32 products and sums before SiLU. At 4096 tokens it cut that step from 13.77 to 3.15 ms. The FP32 sums matched the reference bitwise at 33, 128, 512, 3968 and 4096 tokens on Thor. It was added after the controls above.

### TensorFold prefill comparison

The source comparison used [npushkarev's TensorFold changes for MiaAI-Lab, PR #257](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/pull/257) and the [v1.6.1 changelog](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d44/CHANGELOG.md). The PR labels the patches 0119 and 0120. In revision `1035d44` these are [0129, E4M3 MoE](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d44/zig/patches-upstream/0129-dsv41-0129-x3gm-fp8-qmma.patch) and [0130, BF16 down outputs, router and workspace](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks/blob/1035d44/zig/patches-upstream/0130-dsv41-0130-pf-bf16y-router-tc-ws-keep.patch). The original workload is DeepSeek-V4.1-Flash with EXL3 and two GB10 devices. That system's throughput cannot be compared directly to a single SM_110 with NVFP4 Qwen4.

We tested the following changes in isolation on SM110. We did not enable any of the precision-reducing variants in the worker.

- BF16 down outputs halve the temporary from 256 to 128 MiB at 4096 tokens. With the same bank of real experts, random activations and routes, nine timed iterations per kernel gave 19.16 ms for FP32 and 18.63 ms for BF16. The relative L2 output difference was 0.00159. After the final BF16 cast, 37.02% of the values differed. Storing FP32 pairs instead was bitwise exact but took 19.18 ms versus 19.16 ms.
- The worker already batches the router as a matrix multiply. On 4096 random rows with 257 outputs including the shared gate, switching the output from BF16 to FP32 changed the top-eight set for 227 rows. This tests rounding sensitivity, not which routing precision is best.
- In a synthetic check of 1600 allocations at fixed size, the PyTorch allocator returned the same device address every time. Creating a 320 MiB scratch tensor at 4096 tokens took a median 1.54 microseconds of host time versus 0.90 for a persistent view. The potential savings over 40 layers and 32 blocks are under one millisecond at those medians. Reserved memory and first-use costs can differ on other workloads.
- Four real layer-zero experts with random BF16 inputs were tested in a software E4M3 proxy. We normalized each activation and dequantized weight row by its maximum absolute value over 448, rounded to E4M3 and then computed FP32 projections. Relative L2 output differences were 6.09–6.41%. This is neither an implementation nor a throughput measurement of the EXL3 kernel. NVFP4 uses a different per-16 scale layout. Its decoded products cannot in general be represented exactly in E4M3.

## Original matched DFlash2 comparison on SM110

One client sent the same 14 HTTP requests in the same order to each server on the same Jetson AGX Thor (SM_110). Only one inference server ran at a time. We verified all 14 token arrays against the same SHA-256 digests before timing. Three short requests preceded a cold 131,072-token prompt, an immediate repeat, four questions, four programming tasks with the document attached and a final repeat. The long requests span 131,072–131,180 input tokens. This is one sequence of runs, with no estimate of run-to-run variance.

Both servers used RadixArk/Qwen4-35B-A3B-NVFP4, RadixArk/Qwen4-35B-A3B-Dflash2, up to seven proposals, 262,144 context slots, temperature zero and thinking off. The vLLM target used W4A4 experts and FP8 E4M3 KV. Oktin + Edge used W4A32 experts, BF16 KV and 128-token prefill chunks. The two targets can make different greedy decisions. These measurements compare deployed systems and do not isolate the effect of any one kernel.

### Time to first content and generation speed

TTFT starts before sending the HTTP request. Decode is (completion tokens − 1) divided by the time from the first nonempty SSE content to the event with a finish reason. End-to-end time ends at that same event. Each repeated ORBIT request generated exactly 128 tokens. Code and short rows show separate medians.

| Input | Oktin cached | vLLM cached | Oktin TTFT (s) | vLLM TTFT (s) | Oktin tok/s | vLLM tok/s | Oktin total (s) | vLLM total (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 51 tokens, 3 short prompts | 0 | 0 | 0.1538 | 0.1247 | 81.45 | 88.66 | 4.8562 | 4.4447 |
| ORBIT cold | 0 | 0 | 400.2356 | 24.8681 | 56.63 | 80.34 | 402.4782 | 26.4488 |
| ORBIT immediate repeat | 131,072 | 131,008 | 0.0724 | 0.3549 | 77.82 | 89.14 | 1.7044 | 1.7796 |
| New code task, 4 prompts | 130,944–131,072 | 131,008 | 0.4085 | 0.5235 | 88.24 | 128.36 | 3.5786 | 2.3382 |
| ORBIT after 8 other requests | 130,944 | 131,008 | 0.4680 | 0.3420 | 76.95 | 88.68 | 2.1183 | 1.7742 |

Oktin took 16.1 times as long to return first content on the cold document (about 327.5 input tokens/s versus 5,270.7). Its immediate repeat reached first content 4.9 times faster and finished 75 ms earlier. After intervening requests it needed to reprocess 128 tokens. A checkpoint near the end of one document helps only if the next prompt still matches through that point. On three answerable short questions with changed suffixes, median TTFT was 0.5823 s for Oktin and 0.3931 s for vLLM. Decode rates on three- to eight-token completions are too noisy for comparison.

DFlash2 was active in the long run. On the cold ORBIT request Oktin accepted 97 of 135 verified proposals. Its generation rate was twice the earlier 28.28 tokens/s on this input with the previous target-only build. Cold TTFT increased by 12.35 s. First use of indexed verification graphs is included in cold decode. The timing difference spans multiple code changes.

### Answer checks

Both servers returned the exact archive code on the first line of all three ORBIT requests. The Oktin completions were byte-identical across those requests. The vLLM completions differed after the first line. Oktin's validator still omitted the final letter from the pattern. The 128-token cap truncates the validators, so these checks score only the first line.

Both servers answered 3/3 standalone questions exactly (archive code, shelf 38 and shelf 3125). The text ends after the last complete record for shelf 4940. The question about shelf 5189 stayed in the workload but was excluded from both scores. Both servers invented an answer (Oktin 250, vLLM 397).

| Programming task with document | Oktin checks / 100 | vLLM checks / 100 | Oktin output tokens | vLLM output tokens |
| --- | ---: | ---: | ---: | ---: |
| Interval painting | 7 | 23 | 254 | 203 |
| Dependency waves | 52 | 97 | 275 | 279 |
| Escaped records | 1 | 100 | 312 | 264 |
| Rate limiting | 100 | 100 | 151 | 199 |
| **Total** | **160 / 400** | **320 / 400** | **992** | **945** |

These are four generated programs, each checked against 100 examples. They are not 400 independent generations. Oktin's interval code used the end coordinate to remove an entry indexed by its start, causing 93 key errors. Its dependency traversal lacked a visited set and timed out on 48 examples. Its record parser failed to switch from key to value at the first separator after a nonempty key. The initial whole-suite dependency process exited with status 137. We reran both sets of unchanged programs with a per-example CPU limit to count completed examples fairly.

### Same-build Oktin control

We repeated all 11 long requests through the same Oktin endpoint with `temperature=1, top_k=1`. This selects the single-token target path and restricts sampling to one candidate. The target can resolve an exact tie differently from greedy argmax. All 11 answer strings matched the DFlash2 run byte for byte, including the four programs and the unsupported shelf answer. This points away from speculation as the source of the code failures on these inputs. It does not establish equivalence to vLLM or identify which target computation caused the gap.

| Workload | Target tok/s | DFlash2 tok/s | Decode speedup |
| --- | ---: | ---: | ---: |
| ORBIT cold | 30.18 | 56.63 | 1.88× |
| Immediate repeat | 30.61 | 77.82 | 2.54× |
| Code median | 30.60 | 88.24 | 2.88× |

Cold TTFT was 387.0741 s for this control and 400.2356 s with DFlash2. The extra 13.16 s outweighed the decode savings for the 128-token cold answer. On a separate 3,160-token input we compared JSON and SSE, full cache hits, a 3,072-token shared prefix with a changed question, and a fresh recomputation. The corresponding completions matched byte for byte.

### What changes in the worker

The target stores completed four-token index groups and masks any uncommitted suffix. A scratch group absorbs incomplete writes during graph replay. Verification stops at the current attention length bucket. On Thor we use the one-row BF16 matrix products for each verified row while batching sparse gathers and softmax. The DFlash2 sliding window retains 2,047 prior target feature rows. Only the draft KV slots wrap, with eight additional slots for the anchor and proposals. Rotary positions stay absolute. On Thor the ring matched linear KV storage through 128K and two complete wraps with the real draft weights and synthetic features. The target tests also cover rejected suffixes and non-aligned starts.

### Reproduce the comparison

Run from `workers/qwen4` against each idle service separately. Use the same model alias on both, or pass `--model`. Start with a cold document cache. For Oktin set `OKTIN_CONTEXT=262144`, `OKTIN_SPECULATIVE=dflash2` and configure [cache scope](README.md#reusing-a-document). The measured endpoint used the explicit single-tenant option. For vLLM enable prefix caching, usage details and the same DFlash2 checkpoint with seven proposals. The client checks token IDs before timing and accepts a bearer token in `OKTIN_SMOKE_BEARER`.

```sh
python3 bench_long.py --url http://127.0.0.1:8000 --check-only
python3 bench_long.py --url http://127.0.0.1:8000 > run.log
python3 bench_long.py --url http://127.0.0.1:8000 --target-top1 > control.log
python3 bench_cases.py > cases.jsonl
# Feed the returned values from the separate sandbox to the quality check
python3 bench_cases.py --score results.jsonl
```

Record one JSON array per case in the original order, for example `["paint", 0, []]`. Indices restart at zero for each program. Use a two-element row such as `["paint", 1]` for a failed execution, including a timeout or a missing function. A returned JSON null is a value and can be correct for a cycle. The scorer rejects missing, extra and reordered rows. It exits with status 1 below 320/400. Each run must use a single configuration and a single generation per task.

The third command is an additional Oktin diagnostic. The scripts emit model text and reference vectors without executing generated source. For each task we took the first fenced Python block or the entire answer if unfenced. An isolated, unprivileged, read-only container without networking ran `solve(*args)` with a 192 MiB memory limit and one CPU. We compared JSON values after sorting object keys. Errors and timeouts scored zero for that example. The CPU allowance was 0.2 s per example and 5 s for the 2,700-node chain. The reference vectors use seed 74113 in fixed task order.

## Earlier target-only baseline

The 131,072-token input was a synthetic inventory with an archive code near token 83,820. We used RadixArk/Qwen4-35B-A3B-NVFP4, W4A32 experts, BF16 KV, greedy decoding, thinking off, 128-token prefill chunks and 128 requested output tokens. The worker's configured context was 262,144. DFlash2 was inactive for this request. The first line gave the correct code. In both the profiling and HTTP runs the subsequent validator description omitted the last letter of the code. A single retrieval is a smoke test only.

### Single-client HTTP measurements

| Prompt | Previous TTFT (s) | Paired prefill TTFT (s) |
| --- | ---: | ---: |
| 51 tokens, median of three | 0.183 | 0.152 |
| 4,092 tokens | 14.826 | 10.876 |
| 4,094 tokens | 14.814 | 10.912 |
| 4,096 tokens | 14.811 | 10.909 |
| 131,072 tokens | — | 387.882 |

At 131,072 tokens the service returned 128 tokens in 392.373 s, with 28.28 tokens/s after first content. The first-token latency corresponds to 337.9 input tokens/s including the HTTP overhead. The HTTP run had the full lexical table in device memory. There is no matched earlier HTTP run at this length. At approximately 4K the median TTFT fell 26.4%. The retrieval answers matched the previous build. All four codes were present across the 2K and 4K probes, two without extra text. Short exact matches remained 10/12. The four generated functions matched byte for byte and still scored 266/400. No code generated by the 128K probe was executed.

## Where the time goes

To profile the earlier build alongside a running service, we loaded only addressed lexical rows from the CPU. This instrumented run needed 948.16 s to the first token and produced 18.57 tokens/s. Its wall times include host staging and are unsuitable for an HTTP speedup comparison. Across 16 sampled chunks the median routed expert time was 308.02 ms, sparse attention 195.19 ms and indexing 17.18 ms. Indexing reached 32.46 ms on the last chunk.

At 131,072 input tokens the 35B model has 32,768 complete four-token index groups. The indexer selects 512 groups per query and includes the partial tail separately. With two KV heads of width 256, one 128-token prefill chunk gathers 2 × 128 × 2,051 × 2 × 256 BF16 elements for keys and values per QSA layer. That is about 513 MiB of temporary writes per layer. Across ten such layers and 1,008 indexed chunks beyond the initial dense budget the original gather alone writes about 4.93 TiB. This count excludes additional layout conversions and reads. It is not a hardware bandwidth measurement.

## Component measurements

We replayed the recorded 40 layers of route IDs with the same bank of 256 real experts, random activations and routing coefficients. The paired kernel writes to the original scratch slots. Integer atomics assign routes to pairs, with no atomic floating-point reductions. Masked, duplicate and tail cases matched the original FP32 values bit for bit through 1,024 tokens.

| Route sample | Original (ms) | Pairs (ms) | Groups of four (ms) |
| --- | ---: | ---: | ---: |
| 4,096 | 299.94 | 216.14 | 263.90 |
| 65,536 | 298.94 | 215.27 | 261.73 |
| 131,072 | 306.07 | 217.15 | 269.95 |

The QSA change folds each KV head into the row index before gathering. This removes a layout copy in each batched matrix product. A 128-query microbenchmark over 131,072 cache entries took 9.53 ms per layer versus 19.40 ms and used 285 MiB versus 538 MiB of temporary allocations. Scores and weighted outputs matched bitwise on six random trials at each of seven lengths from 2,049 to 262,144. Small batches changed some BF16 scores with this layout, so the fast path requires at least 32 queries and the tested Thor geometry. The kernel timings exclude other layers, HTTP and tokenization.

## Reproduce the input

Run inside the worker container with the checkpoint and encoder digest configured. Adjust the loopback port to match Edge. The probe occupies the single worker for the entire request. Reserve at least 131,200 token slots and account for a long prefill in client and worker timeouts.

```python
import json
import os
from pathlib import Path
from codec import Codec
from smoke import client, prompt, streamed

root = Path(os.environ["OKTIN_MODEL_DIR"])
cfg = json.loads((root / "config.json").read_text())
codec = Codec(root, os.environ["Q4_ENCODER_SHA256"], cfg.get("text_config", cfg)["vocab_size"])
model = os.environ["OKTIN_MODEL_ID"]
request = client("http://127.0.0.1:8000")
log = "".join(f" Shelf {i} in section {i%117} contains {i*39%535} blue notebooks "
              f"and {i*57%913} yellow folders.\n" for i in range(9500))
mid = log.index("\n", len(log) // 3) + 1
ids = codec.encode(log[:mid] + "The only ORBIT archive code is XQT84P9K.\n" + log[mid:])

def question(n):
    return ("Read this log. Find the single ORBIT archive code.\n" + codec.decode(ids[:n])
            + "\nPrint just the ORBIT archive code on the first line. Then write a Python "
              "validator for codes of this format and include ten example test cases.")

def encode(n):
    return codec.chat(prompt(model, question(n))["messages"], enable_thinking=False)

n = 131072 - len(encode(0)) - 8
for _ in range(4):
    delta = 131072 - len(encode(n))
    if not delta:
        break
    n += delta
assert len(encode(n)) == 131072
answer, reason, actual = streamed(request, model, question(n), 128)
assert actual == 131072
print(answer.splitlines()[0] == "XQT84P9K", reason, answer)
```

## Related research and open questions

- [Infernix Qwen4 notes](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) motivated the FP64 phase test. The [Infernix column kernel](https://github.com/Wallawalla47/Infernix/blob/main/src/ops/qsa/qsa_prompt_column8.cu) and [Neroued/ninfer sparse GQA](https://github.com/Neroued/ninfer/blob/master/src/ops/shared/sm12x/attention/qsa/sparse_gqa.cu) informed the tiled gather. The reference path keeps selected order and uses separate FP32 score, softmax and value stages. The optional fused path above preserves that arithmetic in one kernel.
- Ran Yan, Youhe Jiang, Zhuoming Chen, Haohui Mai, Beidi Chen and Binhang Yuan, [FSA](https://arxiv.org/abs/2508.18224). This work discusses sparse attention utilization with small GQA groups. Here eight query heads share each KV head.
- Haonan Wang, Qian Liu, Chao Du, Tongyao Zhu, Cunxiao Du, Kenji Kawaguchi and Tianyu Pang, [When Precision Meets Position](https://arxiv.org/abs/2411.13476). This motivated a separate phase-precision check. Their training results do not establish the cause of the inference gap on Thor.
- Xiangzhong Ye, Qiuzhen Lin, Xiangtao Li and Ka-Chun Wong, [MappedAttention](https://arxiv.org/abs/2612.30315), Table 16. The 128K RepoBench-P result on Qwen4-35B-A3B changes from 52.0 to 47.5 for FP32 mapped attention. We kept the original candidate set.
- Xi Ye, Wuwei Zhang, Fangcong Yin, Howard Yen and Danqi Chen, [DySCO](https://arxiv.org/abs/2602.22175). Adaptive scaling would change the target distribution and add scoring work. It was excluded from this comparison.

- Divakar Kumar Yadav, Deepak Kumar and Tian Zhao, [Qwen4-35B-A3B on One H100](https://arxiv.org/abs/2612.17856), §5.6. Their measurements separate time to first token from decode on a single H100 NVL. They used vLLM, FP8 weights and MTP-3. In their [results](https://github.com/divakar-yadav/qwen4-h100-serving/blob/main/results/summary.csv), three single-client 131,072-input runs averaged 3.854 s to first token with FP8 KV and 4.240 s with NVFP4 KV. Per-output-token times were 3.716 and 3.419 ms respectively.
- Mikhail Shirokikh and Sergey Nikolenko, [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](https://arxiv.org/abs/2605.05219). This motivated retaining sparse state checkpoints. The worker keeps at most three points near the end of one prompt, without an eviction optimizer. It reuses the exact KV and index prefix in place, restores recurrent, convolution and lexical state, and recomputes the unmatched suffix. DFlash2 restarts from the bounded target feature window.
- Dongfang Zhao, [AttnEx](https://arxiv.org/abs/2612.01233). Streaming exact top-k is a candidate if index selection comes to dominate. Preserve all four trained index heads and validate equal-score tie handling. The paper's measured gains on DeepSeek and GLM are workload-specific.
- Haohui Zhang, Keyu Chen, Bo Ke, Yuchen Shi, Jianfeng He, Dahu Feng, Wei Wen, Di Yin, Bo Jiang, Ruizhi Qiao, Zhifeng Shen, Wensheng Lu, Taian Guo, Longhui Zhang, Qiang Liu, Jiahao Wang, Shuhao Chen, Zhenglei Zhou, Xinpeng Zhang, Junru Lu, Lingfeng Qiao, Zihan Xu, Mengdan Zhang, Peixian Chen, Sihan Liu, Pengcheng Yang, Xiaoqian Ma, Ke Li, Weibo Gu and Fan Ye, [DSpine2](https://arxiv.org/abs/2612.42290), §5.4. The study distinguishes retrieval beyond a local window from ordinary next-token prediction. Our [DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json) has a 2,048-token draft window. The indexed verifier handles partial groups, rejection and graph boundaries with the original DFlash2 weights. We did not train or deploy DSpine2.
