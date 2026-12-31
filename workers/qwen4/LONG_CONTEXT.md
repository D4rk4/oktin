# Qwen4 MoE on Jetson AGX Thor at 128K

## Reducing memory traffic on AGX1

The quality floor for the four long-context programs is **320/400** in one run. Each program gets 100 checks. Only the vLLM reference clears the floor in this HTTP comparison. No experimental mode below qualifies for rollout.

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

Below are synthetic CUDA event medians in milliseconds on AGX1, SM_110a, CUDA 13.2 and PyTorch 2.14.0. The attention fixture uses BF16 K/V for 131072 positions. The grouped variant chooses 512 groups of four consecutive positions per query and shares 384 groups across queries. The random variant samples each position independently. Both include mask and tail checks. The index control times scoring, causal masking and PyTorch selection. Its fused counterpart includes the shortlist merge. These measurements exclude checkpoint loading, other layers and HTTP.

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

An offline worker replay on AGX1 with both switches enabled used the same 14 input digests and generated the 11 long answers with the [stable suffix](https://github.com/D4rk4/oktin/pull/1) at `2efd111`, the FP32 indexed head, 4096-token chunks and DFlash2. The worker called the fused selector 320 times and the fused attention kernel 410 times. All 11 answer texts, token counts, accepted counts and proposal counts matched the earlier staged run. The texts and token counts also matched the archived HTTP capture. Rescoring the saved results for those identical programs gave 21, 79, 94 and 100 checks, **294/400**. The four programs are still below the 320-check floor. This replay staged lexical rows from host memory and bypassed HTTP. Its one cold first-token observation was 66.24 s versus 65.14 s in the earlier staged diagnostic. These separate runs do not demonstrate a full-request speedup. The original HTTP times above remain the reference.

In a second diagnostic, each of the ten real sparse-attention layers processed the same last 4096 input rows ending at position 131072 with both paths. Each layer ran once per path as warm-up, then two measured pairs with reversed order. Whole-layer BF16 outputs were bitwise identical for every pair. CUDA event means summed across those ten layers were 410.52 → 392.79 ms for sparse attention and 319.66 → 303.48 ms for indexing, including preparation and row expansion. The ten complete layers, including their non-attention work, took 1070.05 → 1036.20 ms. This comparison covers one block. The earlier blocks have fewer groups to score.

### Differences in the measured runtimes on AGX1

The reference container used a Thor build with Mjolnir patches, vLLM `0.34.0rc1.dev1133+g647a76866`. The startup log reported 40 FlashInfer CuteDSL W4A4 expert layers, 160 FP8 projections including shared experts and GDN projections, and 81 FP8 down plus 81 MXFP8 up projections in the hyper-connections. The ten main QSA caches used FP8 E4M3. GDN used Triton/FLA for prefill. The runtime enabled adaptive verification and a screened target vocabulary head. The head first uses FP8 bounds to discard rows that cannot reach top-k, then evaluates the remaining rows with the BF16 weights. Eligibility depends on sampling options. Oktin screens the draft and computes the full target vocabulary. Its short indexed verifier still gathers selected BF16 K/V rows and uses per-token matrix products. Both engines can use graphs and speculative verification.

In the four archived HTTP code answers the draft acceptance fractions were 788/1011 for Oktin with stable suffix and FP32 head and 768/1218 for vLLM. The policies send different numbers of candidates for verification. The matched Oktin replay recorded 175 target verification calls (40, 51, 54, 30), while the vLLM HTTP counters recorded 174 draft rounds (37, 49, 51, 37). The four HTTP decode intervals totaled 10.1472 s for 961 completion tokens on Oktin and 7.3299 s for 945 on vLLM, counting output lengths including the first token. Dividing by the round counts gives about 58 and 42 ms per round, respectively. This is a cross-run estimate of whole-cycle cost including host overhead. The kernels added here affect prefill, outside those verification calls.

Matching the 400 test cases by ID gives 293 joint passes, 79 joint failures, 27 passes exclusive to vLLM and one exclusive to Oktin. Of the 26 net lost checks, 18 concern dependency scheduling. The Oktin answer follows edges from each dependent to its prerequisites when it needs the reverse adjacency to decrement degrees. Six checks concern escaped values that never set the parser's nonempty flag. The remaining two are the net difference on painting. Both engines missed 76 of the same paint checks. The benchmark measures four generated algorithms, each exercised 100 times.

### First divergence with a fixed prefix

An offline diagnostic replayed the dependency prompt (131167 tokens) one layer at a time on AGX1. The first 126976 tokens were common. For the next 4096 rows, path A used one block and path B used 3968 + 128. Both then processed the same 95 remaining prompt tokens, followed by the same first 63 output tokens one at a time. Both used the indexed FP32 target head. No drafter was involved. The two paths used the reference attention and index kernels on the differing suffix. Earlier common blocks ran with fusion enabled.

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

On AGX1 the worker discovery suite passed 72 tests, including the shared DFlash2 table and window rollover. The CUDA bridge passed three Rust tests. The standalone layer, selected-group, recurrence and expert checks also passed. Timings below are individual observations on a shared Thor.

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

We then ran three fresh HTTP sequences on AGX1 with W4A32, both prefill fusions, the screened indexed FP32 head and batched PV. Each used a fresh prefix cache and new verification graphs. We checked all 14 token-ID digests and ran every generated program in the same sandbox. As above, suffix means [D4rk4/oktin#1](https://github.com/D4rk4/oktin/pull/1) at `2efd111` in the harness. The run without that suffix used the schedule in this PR.

| Extra options | Cold TTFT (s) | Repeat (ms) | Code tok/s | Retrieval / 7 | Paint | Deps | Log | Limit | Checks / 400 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Suffix | 64.0840 | 72.3 | 91.34 | 6 | 21 | 79 | 94 | 100 | 294 |
| Strict GEMM + aligned MoE | 64.9970 | 71.9 | 84.63 | 5 | 25 | 65 | 4 | 100 | 194 |
| Strict GEMM + aligned MoE + suffix | 60.5392 | 50.4 | 91.34 | 5 | 25 | 65 | 4 | 100 | 194 |

The first run reproduced all 11 long outputs from the 294/400 replay. It retained the same 788 accepted proposals out of 1011 on code. The reduced time for PV in isolation did not translate into a faster median code rate than the earlier 93.67 tok/s.

In the last two runs the cache reused 126976 versus 130944 tokens on four requests. The two schedules produced identical text, token counts, finish reasons and speculation counts for all 14 requests, including 765 of 1023 proposals accepted on code. The first-token time for the painting task fell from 2.5778 s to 0.5228 s with the longer reuse. Equality of decoded text does not establish equality of all logits. Each row represents a single run on a shared device. The two aligned schedules agreed on this fixture and scored below the earlier strict-only run at 255/400. These comparisons change several options at once. No setting met the 320/400 deployment floor.

The expanded worker suite passed 78 tests, including a BF16 MTP fallback check. The HTTP measurements used DFlash2. The only subsequent runtime change protects the MTP draft, which has no grouped-prefill capability flag. CPU tests detected 39 of 41 mutations in the changed runtime lines. The two survivors selected axis 2 instead of −2 on a rank-four tensor and returned a full-length view instead of the original tensor.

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
