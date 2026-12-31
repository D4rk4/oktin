# Qwen4 MoE on Jetson AGX Thor at 128K

## SM_110a bulk prefill experiments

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

The new index kernel writes one FP32 score per compressed key instead of four. At 4096 queries and 32768 keys this reduces the intermediate from 2 GiB to 512 MiB. It took about 3.8 ms in isolation on AGX1. We kept the four trained heads, all candidates, the causal mask and the 512 winning groups. On a near tie, a different FP32 reduction can still swap keys at the cutoff. The long-prefill tests include partial tiles, a known top-512 set, a single valid key in the last column and non-aligned verification after rejection.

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

We tested the following changes in isolation on AGX1. We did not enable any of the precision-reducing variants in the worker.

- BF16 down outputs halve the temporary from 256 to 128 MiB at 4096 tokens. With the same bank of real experts, random activations and routes, nine timed iterations per kernel gave 19.16 ms for FP32 and 18.63 ms for BF16. The relative L2 output difference was 0.00159. After the final BF16 cast, 37.02% of the values differed. Storing FP32 pairs instead was bitwise exact but took 19.18 ms versus 19.16 ms.
- The worker already batches the router as a matrix multiply. On 4096 random rows with 257 outputs including the shared gate, switching the output from BF16 to FP32 changed the top-eight set for 227 rows. This tests rounding sensitivity, not which routing precision is best.
- In a synthetic check of 1600 allocations at fixed size, the PyTorch allocator returned the same device address every time. Creating a 320 MiB scratch tensor at 4096 tokens took a median 1.54 microseconds of host time versus 0.90 for a persistent view. The potential savings over 40 layers and 32 blocks are under one millisecond at those medians. Reserved memory and first-use costs can differ on other workloads.
- Four real layer-zero experts with random BF16 inputs were tested in a software E4M3 proxy. We normalized each activation and dequantized weight row by its maximum absolute value over 448, rounded to E4M3 and then computed FP32 projections. Relative L2 output differences were 6.09–6.41%. This is neither an implementation nor a throughput measurement of the EXL3 kernel. NVFP4 uses a different per-16 scale layout. Its decoded products cannot in general be represented exactly in E4M3.

## Original matched DFlash2 comparison on AGX1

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
```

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

- [Infernix Qwen4 notes](https://github.com/Wallawalla47/Infernix/blob/main/docs/qwen4-35b-a3b.md) motivated the FP64 phase test. The [Infernix column kernel](https://github.com/Wallawalla47/Infernix/blob/main/src/ops/qsa/qsa_prompt_column8.cu) and [Neroued/ninfer sparse GQA](https://github.com/Neroued/ninfer/blob/master/src/ops/shared/sm12x/attention/qsa/sparse_gqa.cu) informed the tiled gather. This implementation keeps the selected order and uses separate FP32 score, softmax and value stages.
- Ran Yan, Youhe Jiang, Zhuoming Chen, Haohui Mai, Beidi Chen and Binhang Yuan, [FSA](https://arxiv.org/abs/2508.18224). This work discusses sparse attention utilization with small GQA groups. Here eight query heads share each KV head.
- Haonan Wang, Qian Liu, Chao Du, Tongyao Zhu, Cunxiao Du, Kenji Kawaguchi and Tianyu Pang, [When Precision Meets Position](https://arxiv.org/abs/2411.13476). This motivated a separate phase-precision check. Their training results do not establish the cause of the inference gap on Thor.
- Xiangzhong Ye, Qiuzhen Lin, Xiangtao Li and Ka-Chun Wong, [MappedAttention](https://arxiv.org/abs/2612.30315), Table 16. The 128K RepoBench-P result on Qwen4-35B-A3B changes from 52.0 to 47.5 for FP32 mapped attention. We kept the original candidate set.
- Xi Ye, Wuwei Zhang, Fangcong Yin, Howard Yen and Danqi Chen, [DySCO](https://arxiv.org/abs/2602.22175). Adaptive scaling would change the target distribution and add scoring work. It was excluded from this comparison.

- Divakar Kumar Yadav, Deepak Kumar and Tian Zhao, [Qwen4-35B-A3B on One H100](https://arxiv.org/abs/2612.17856), §5.6. Their measurements separate time to first token from decode on a single H100 NVL. They used vLLM, FP8 weights and MTP-3. In their [results](https://github.com/divakar-yadav/qwen4-h100-serving/blob/main/results/summary.csv), three single-client 131,072-input runs averaged 3.854 s to first token with FP8 KV and 4.240 s with NVFP4 KV. Per-output-token times were 3.716 and 3.419 ms respectively.
- Mikhail Shirokikh and Sergey Nikolenko, [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](https://arxiv.org/abs/2605.05219). This motivated retaining sparse state checkpoints. The worker keeps at most three points near the end of one prompt, without an eviction optimizer. It reuses the exact KV and index prefix in place, restores recurrent, convolution and lexical state, and recomputes the unmatched suffix. DFlash2 restarts from the bounded target feature window.
- Dongfang Zhao, [AttnEx](https://arxiv.org/abs/2612.01233). Streaming exact top-k is a candidate if index selection comes to dominate. Preserve all four trained index heads and validate equal-score tie handling. The paper's measured gains on DeepSeek and GLM are workload-specific.
- Haohui Zhang, Keyu Chen, Bo Ke, Yuchen Shi, Jianfeng He, Dahu Feng, Wei Wen, Di Yin, Bo Jiang, Ruizhi Qiao, Zhifeng Shen, Wensheng Lu, Taian Guo, Longhui Zhang, Qiang Liu, Jiahao Wang, Shuhao Chen, Zhenglei Zhou, Xinpeng Zhang, Junru Lu, Lingfeng Qiao, Zihan Xu, Mengdan Zhang, Peixian Chen, Sihan Liu, Pengcheng Yang, Xiaoqian Ma, Ke Li, Weibo Gu and Fan Ye, [DSpine2](https://arxiv.org/abs/2612.42290), §5.4. The study distinguishes retrieval beyond a local window from ordinary next-token prediction. Our [DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json) has a 2,048-token draft window. The indexed verifier handles partial groups, rejection and graph boundaries with the original DFlash2 weights. We did not train or deploy DSpine2.
