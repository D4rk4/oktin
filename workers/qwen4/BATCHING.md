# Continuous batching for Qwen4-MoE

The [normal launch](README.md#run) serves one sequence at a time. For concurrent chat, use a CUDA PyTorch image with Triton and replace the context and speculative settings in the Docker example with the following options.

```sh
-e OKTIN_Q4_BATCH=1 -e OKTIN_MAX_CONCURRENT=4 -e OKTIN_CONTEXT=2048 \
-e OKTIN_SPECULATIVE=off -e OKTIN_ALLOW_PREFIX_CACHE=0
```

Set `"temperature": 0` on each generation request. The worker rejects non-greedy requests, including requests that omit temperature. The combined prompt and generation budget must fit the smaller of 2048 tokens and the checkpoint's dense attention budget. The tested layout has 16 query heads, two KV heads of width 256, BF16 KV and device-resident lexical tables. Qwen4Exp, mapped lexical tables, speculative decoding and prefix reuse are outside these modes.

| OKTIN_Q4_BATCH | Prompt handling | Decode |
| --- | --- | --- |
| `0` (default) | Standard worker | Standard worker |
| `1` | Run ordinary dense prefill in chunks of 128 and copy the state into private pages | Gather each slot's pages for PyTorch SDPA. Use CUDA graphs through 512 positions and eager execution for larger buckets. |
| `grouped` | Process 128-token blocks across active slots with causal SDPA and private GDN states. Group the remaining tokens separately. | Read private KV pages directly with Triton for all slots. |

Both batch modes use the [shared worker modules](../continuous/README.md) from #149. Slots own their KV pages, recurrent state, convolution and lexical history. A request can join between decode steps. A new prefill can delay a running stream. The scheduler releases slots on completion, disconnect or failure. Each socket has a bounded writer queue.

Capacity defaults to four slots and accepts 1–16. Start small. Each prefill step processes up to 128 new tokens per slot. The attention history grows with the number of previous blocks. The optional collection delay `OKTIN_BATCH_DELAY_MS` defaults to 3 ms and accepts 0–5 ms. Set `OKTIN_GRAPHS=0` to disable graph capture.

## Checks

The Containerfile builds the native segmented recurrence for the selected GPU. For a source checkout, build it in `workers/continuous` as described in the shared README or use the Triton fallback. Run `python3 -m unittest discover` separately in each worker directory.

Set `OKTIN_BATCH_VALIDATE` to a writable JSON file path to compare greedy decisions against serial prefill and three teacher-forced continuation steps before startup. The probe repeats the batch in reverse order after releasing pages. It records the number of exactly matching first-token logit vectors in `first_logits_equal`. It rejects first-token greedy mismatches, reordered decision changes, nonfinite output or page leaks. Set `OKTIN_BATCH_TRACE` to a writable JSONL path to log slot numbers, prompt lengths and decode positions.

Run the streaming benchmark on the worker's loopback interface after readiness. Use `--rounds 5` for the follow-up measurement.

```sh
python3 bench_batch.py --url http://127.0.0.1:8080/v1 --model Qwen/Qwen4-35B-A3B \
  --output /tmp/batch.json --seed agx1-dual145-z3 --rounds 3 --tokens 128 --levels 1,2,4
```

## Long grouped prefill on AGX1

Set `OKTIN_Q4_BATCH=grouped` in the launch above. The existing limit of 2048 tokens includes both prompt and completion. A 2047-token prompt leaves room for one generated token.

The worker reserves pages once. At each offset it packs one 128-token block from every prompt that still has a full block. CuTe receives cumulative sequence lengths and one initial GDN state per active slot. Slot order can change as shorter requests finish. Attention uses absolute positions, reads the preceding pages of that slot and writes only live rows. The last hidden row of each prompt feeds the output head in request order.

Partial blocks use segmented recurrence and right padding. Tails of up to eight tokens use groups of at most eight total rows to retain the short kernels. A last group can contain just one slot. All groups follow the same paged path. Mode `1` retains serial prefill.

Thor can select a different reduction for the 64 GDN gates at 384 rows and a different Q/K rotation kernel at 512 rows. The worker preserves the per-prompt gate projection and avoids selecting bulk rotation from the combined row count. The final mixer and vocabulary head use panels of up to eight rows.

### Paired prefill measurements

On the Thor profile below, the comparison used the same loaded weights, the previous serial prefill plus state transfer from `ab866c5`, and the new grouped prefill from `bc81748`. Timings include page allocation and first-token logits. They exclude tokenization, HTTP, slot release and subsequent decode. CUDA was synchronized before and after each call. Order alternated over three pairs per four-slot case and five pairs per single-slot case.

| Prompt tokens per slot | Slots | Previous median, ms | Grouped median, ms | Speedup |
| --- | ---: | ---: | ---: | ---: |
| 128 | 1 | 117.31 | 113.28 | 1.04× |
| 512 | 1 | 431.02 | 428.88 | 1.00× |
| 128 | 4 | 419.02 | 141.42 | 2.96× |
| 256 | 4 | 878.55 | 278.36 | 3.16× |
| 512 | 4 | 1723.04 | 552.91 | 3.12× |
| 1024 | 4 | 3062.34 | 1072.96 | 2.85× |
| 2047 | 4 | 6743.23 | 2246.42 | 3.00× |
| 128, 257, 513, 1025 | 4 | 1886.17 | 1209.85 | 1.56× |

All paired first-token logit vectors matched exactly. Separate 128-token probes at widths 5, 8 and 16 also matched with reversed slot assignments. A continuation check compared the previous prefill and the new prefill with the same direct paged decode, using 16 greedy choices per request. All 256 choices matched across four groups with lengths `[128,128,128,128]`, `[129,199,258,511]`, `[512,512,512,512]` and `[1024,1025,1087,1101]`. These are checkpoint-specific samples. The non-CuTe FLA backend was not benchmarked.

### Streaming HTTP measurements

Run the command above with `--levels 4 --warmup 0 --prompt-repeats 112` for the 534-token case. The client adds repeated text after a unique request ID. Actual prompt lengths come from the server usage records.

Median results over three rounds per prompt length with four concurrent streaming requests, 128 completion tokens per request and no additional warm-up wave. The rate includes prefill. The trace showed four active slots at all 18 admissions and 2,286 decode steps. All 72 requests completed without error or truncation.

| `--prompt-repeats` | Input tokens per slot | Time to first token, ms | Aggregate output tokens/s |
| ---: | ---: | ---: | ---: |
| 0 | 86 | 179 | 121.18 |
| 12 | 134 | 510 | 113.83 |
| 48 | 278 | 472 | 122.25 |
| 112 | 534 | 728 | 114.89 |
| 240 | 1046 | 1197 | 104.81 |
| 420 | 1766 | 1721 | 94.67 |

The 134-token case has a six-token tail per request. Each of those tails runs in its own verification-sized group. The 278-token case has a 22-token tail that can run across all four slots. Latency can therefore vary across block boundaries.

## First-token parity on Thor

With `OKTIN_Q4_BATCH=grouped` at `7f6bd2c`, three of four first tokens differed from serial execution. Reordering the prompts preserved those choices. Two changes resolved the discrepancy on the four-slot probe.

1. With identical inputs, the first difference was at layer 3 (zero-based), the first grouped-query attention layer. The paged Triton prefill kernel rounds unnormalized softmax weights to BF16 before the value product. Its results differed from PyTorch SDPA even when applying the same output gate. On a 37-token prompt, 3,342 projected values differed at that layer. The other 30 recurrent layers and the lexical layer matched on fixed inputs. Using the serial SDPA operation over a batch with a common triangular mask restored the single-prompt logits. Only live K/V rows are written to pages.
2. With SDPA alone, one of the four first tokens still differed. Flattening four padded prompts into 196 rows changed the BF16 matrix reduction for the 256-way router. Keeping each prompt's live row count for that projection restored the missing choice. Independent probes at 86 and 127 tokens also exposed differences in the shared gate and shared expert input projection. The split-router path now preserves all three projection shapes. The routed experts still run once per layer for the group.

The earlier fix at `080485c` still processed full chunks one prompt at a time. The long grouped update above replaces that path. The following historical results cover the earlier implementation.

The first logit vector matched exactly in all 36 rows across nine four-slot probes, covering lengths 34–243, including a mixed short/long batch. The three continuation steps use the same reference input tokens. Direct paged decode still has different rounding, so matching greedy decisions on these probes does not imply identical logits throughout an arbitrary continuation.

## Earlier AGX1 measurements and test configuration

The runs used the RadixArk Qwen4-35B-A3B-NVFP4 snapshot `7d83fac3c8f038eebf69d6373e332853fb5001a7`, four slots, a 2048-token context, greedy decoding, CUDA graphs, BF16 KV, W4A4 experts and FlashInfer 0.7.4. Thinking, draft decoding and prefix caching were disabled. The tests used the existing Edge executable and Thor native bridge, and a freshly built SM110 segmented recurrence. The shared modules match `ba0fb1b` in #149. The initial grouped run predates the mode selector split.

The table reports median aggregate completion tokens per second over three rounds for the original runs and five rounds for the fix. Each round launched concurrent streaming HTTP requests after a single warm-up wave. Elapsed time includes prefill. Every measured request completed all 128 tokens, with 21 requests per original run and 35 for the fix.

| Mode | 1 session | 2 sessions | 4 sessions | Median first token at 4 |
| --- | ---: | ---: | ---: | ---: |
| `1` | 36.96 | 65.12 | 110.14 | 437 ms |
| `grouped` before | 37.55 | 68.47 | 123.23 | 166 ms |
| `grouped` fixed | 38.55 | 68.61 | 122.46 | 164 ms |

The three four-session rounds measured 110.14, 110.33 and 109.48 tokens/s with serial prefill, compared with 111.78 for the original AGX1 prototype. Grouped prefill measured 122.89, 123.95 and 123.23 tokens/s. The traces recorded 381 four-slot decode steps in each original run and 635 in the five-round follow-up.

### Paired throughput check

A second run compared the grouped adapter from `7f6bd2c` with the fix at `080485c` using one loaded checkpoint and separate slot pools and CUDA graphs. The order alternated each round after one warm-up per adapter. The client sent the same four 86-token prompts to both adapters in each pair and checked the prompt hashes. All 64 measured requests returned 128 tokens with no errors or short responses.

| Grouped adapter | Aggregate tokens/s by round | Median tokens/s | Median first token |
| --- | --- | ---: | ---: |
| Before | 121.45, 122.07, 121.30, 122.39, 121.78, 121.31, 122.10, 121.10 | 121.62 | 162 ms |
| Fixed | 120.92, 121.63, 121.42, 123.92, 121.99, 122.13, 121.78, 122.15 | 121.88 | 171 ms |

Median aggregate throughput changed by +0.22%, within the observed variation. Median time to first token increased by 9 ms in the paired run. These figures do not measure simultaneous long prefills.

### Greedy validation

| Greedy matches with the serial worker | Width 1 | Width 2 | Width 4 | Minimum logit cosine at width 4 |
| --- | ---: | ---: | ---: | ---: |
| `1` | 4/4 | 8/8 | 16/16 | 0.99999982 |
| `grouped` before | 4/4 | 7/8 | 13/16 | 0.80934489 |
| `grouped` fixed | 4/4 | 8/8 | 16/16 | 0.97822833 |

In the original grouped run the mismatches occurred on the first token. All subsequent comparisons used the same reference input tokens. Both modes preserved all 28 greedy decisions when prompts were reordered. These small probes do not establish full-sequence equivalence or quality on other workloads. Full-checkpoint throughput above four slots was not measured.

<details>
<summary>Thor profile used for the measurements</summary>

Use these environment settings with the four-slot launch above. Some flags from the original profile only affect indexed attention or speculative decoding and remain inactive here.

```sh
OKTIN_GRAPHS=1
OKTIN_PREFILL_CHUNK=4096
OKTIN_Q4_FUSED_QSA=1
OKTIN_Q4_FUSED_TOPK=1
OKTIN_Q4_INDEXED_FP32_HEAD=1
OKTIN_Q4_FP32_GATES=1
OKTIN_Q4_SPLIT_ROUTER=1
OKTIN_Q4_SPLIT_GDN=1
OKTIN_Q4_PAD_HC=1
OKTIN_Q4_THOR_ROPE=1
OKTIN_Q4_FAST_QSA=1
OKTIN_Q4_FAST_INDEX=1
OKTIN_Q4_CUTE_GDN=1
OKTIN_Q4_FP8_QKVZ=0
OKTIN_Q4_QK_PREP=1
OKTIN_Q4_FP8_HC=1
OKTIN_CUDA_NVFP4_MOE=w4a4
OKTIN_Q4_VERIFY_QSA=1
OKTIN_Q4_SCREENED_HEAD=1
OKTIN_Q4_FP8_SHARED=0
OKTIN_Q4_FP8_GDN_OUT=1
OKTIN_Q4_FP8_OUT=0
OKTIN_Q4_HC_STEP=1
OKTIN_Q4_PREFILL_IO=1
OKTIN_Q4_VERIFY_MOE=1
OKTIN_Q4_FP8_DRAFT=1
OKTIN_Q4_DRAFT_RECENT=1
OKTIN_Q4_PREFILL_MOE=1
OKTIN_Q4_POOLED_INDEX=1
OKTIN_Q4_VERIFY_IO=1
OKTIN_Q4_SHORT_BUCKET=1
OKTIN_Q4_DRAFT_RING=1
OKTIN_Q4_DRAFT_COMPACT=1
OKTIN_Q4_HC_UP_MIX=1
OKTIN_Q4_DRAFT_FUSED=1
```

</details>
