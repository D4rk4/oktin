# Qwen4 MoE on Jetson AGX Thor at 128K

## Matched DFlash2 comparison on AGX1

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

- Divakar Kumar Yadav, Deepak Kumar and Tian Zhao, [Qwen4-35B-A3B on One H100](https://arxiv.org/abs/2612.17856), §5.6. Their measurements separate time to first token from decode on a single H100 NVL. They used vLLM, FP8 weights and MTP-3. In their [results](https://github.com/divakar-yadav/qwen4-h100-serving/blob/main/results/summary.csv), three single-client 131,072-input runs averaged 3.854 s to first token with FP8 KV and 4.240 s with NVFP4 KV. Per-output-token times were 3.716 and 3.419 ms respectively.
- Mikhail Shirokikh and Sergey Nikolenko, [Sparse Prefix Caching for Hybrid and Recurrent LLM Serving](https://arxiv.org/abs/2605.05219). This motivated retaining sparse state checkpoints. The worker keeps at most three points near the end of one prompt, without an eviction optimizer. It reuses the exact KV and index prefix in place, restores recurrent, convolution and lexical state, and recomputes the unmatched suffix. DFlash2 restarts from the bounded target feature window.
- Dongfang Zhao, [AttnEx](https://arxiv.org/abs/2612.01233). Streaming exact top-k is a candidate if index selection comes to dominate. Preserve all four trained index heads and validate equal-score tie handling. The paper's measured gains on DeepSeek and GLM are workload-specific.
- Haohui Zhang, Keyu Chen, Bo Ke, Yuchen Shi, Jianfeng He, Dahu Feng, Wei Wen, Di Yin, Bo Jiang, Ruizhi Qiao, Zhifeng Shen, Wensheng Lu, Taian Guo, Longhui Zhang, Qiang Liu, Jiahao Wang, Shuhao Chen, Zhenglei Zhou, Xinpeng Zhang, Junru Lu, Lingfeng Qiao, Zihan Xu, Mengdan Zhang, Peixian Chen, Sihan Liu, Pengcheng Yang, Xiaoqian Ma, Ke Li, Weibo Gu and Fan Ye, [DSpine2](https://arxiv.org/abs/2612.42290), §5.4. The study distinguishes retrieval beyond a local window from ordinary next-token prediction. Our [DFlash2 checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/main/config.json) has a 2,048-token draft window. The indexed verifier handles partial groups, rejection and graph boundaries with the original DFlash2 weights. We did not train or deploy DSpine2.
