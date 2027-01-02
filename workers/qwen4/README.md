# Qwen4-MoE NVFP4 text worker

This experimental worker runs one sequence at a time by default on one CUDA GPU. [Continuous batching](BATCHING.md) supports greedy Qwen4-MoE requests with up to 262144 tokens in grouped mode. Oktin Edge handles HTTP and admission. It starts the worker over a private Unix socket. Python and PyTorch run the graph and the Rust `oktin-cuda` library launches the native kernels on the current PyTorch stream. No external inference server is needed.

## Checkpoint contract

Use an unmodified local ModelOpt snapshot with a sharded SafeTensors index, `config.json` and `tokenizer_config.json`. The Qwen4-MoE protocol also requires `tiktoken.model` and an audited `encoding_qwen4.py`. The chat encoder is executable Python. Pass its SHA-256 digest from a trusted source. The worker verifies the bytes before executing them. Mount the snapshot read-only and use trusted weights.

For `qwen4_exp_text` and `qwen4_exp`, use the checkpoint tokenizer and set `Q4_ENCODER_SHA256` to the trusted digest of `chat_template.jinja`. Transformers loads local files with remote code disabled. This text interface supports chat without tools or reasoning-effort overrides. Recheck prompt IDs on both servers when switching protocols.

The loader accepts the `qwen4_moe_text`, `qwen4_moe`, `qwen4_exp_text` and `qwen4_exp` text layouts. It reads layer types, stream counts, widths, expert counts and routing fan-out from the configuration. The routed gate, up and down projections use E2M1 packed low nibble first, E4M3FN scales per 16 weights and one FP32 scale per projection. The shared expert, attention and hyper-connection projections are BF16. The lexical table uses split FP8 shards.

| Parameter | Supported range |
| --- | --- |
| Hidden and expert widths | Multiples of 16 through 32768 |
| Experts and top-k | 1–4096 experts, 1–32 routes per token |
| Hyper-connection streams | 1–16 |
| DeltaNet heads | Key width 64, 128 or 256, value width a multiple of 16 |
| Output gate | Sigmoid or SiLU |
| Indexed attention | One index KV head, aligned compressed blocks, partial NeoX RoPE |

The [128K benchmarks](LONG_CONTEXT.md) cover RadixArk Qwen4 35B-A3B and Qwen3.8 Flash Next. Other compatible shapes have kernel coverage only. Unsupported quantization layouts and missing tensors fail at startup.

The default W4A32 expert kernel reads packed weights and accumulates in FP32. The optional W4A4 paths also quantize activations. They can select different continuations. The native short projection uses the same tiled BF16 Tensor Core projection for 1–8 rows at input widths 2048 and 4096 when the output is at least 2048 and divisible by 16. Single-row projections outside these tile sizes can use BF16 GEMV. The 8192-wide hyper-connection down projection uses one fixed reduction order for 1–8 tokens and 256 or 260 outputs. Other shapes fall back to PyTorch.

## Run

Build from the repository root. Supply a CUDA development image for the host architecture with nvcc, a C++17 compiler, Python, CUDA PyTorch with GQA support, safetensors, tiktoken and its local file loading dependencies. Set `OKTIN_CUDA_ARCH` to an nvcc target for the GPU that will run the worker. When building on the target machine with a CUDA-enabled PyTorch installation, the command below reads its compute capability. For a cross-build, export the destination target first.

Start with the default W4A32 profile. Check that the selected operators support the weight layout and that the weights, lexical table and context cache fit on the GPU. See [build coverage](LONG_CONTEXT.md#build-coverage) for the targets checked.

```sh
if [ -z "${OKTIN_CUDA_ARCH:-}" ]; then
  OKTIN_CUDA_ARCH=$(python3 -c 'import torch; print("sm_%d%d" % torch.cuda.get_device_capability())') || exit 1
fi
docker build -f workers/qwen4/Containerfile \
  --build-arg CUDA_TORCH_IMAGE="$CUDA_TORCH_IMAGE" \
  --build-arg OKTIN_CUDA_ARCH="$OKTIN_CUDA_ARCH" -t oktin-q4 .
docker run --rm --name oktin-q4 --runtime=nvidia \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -v "$CHECKPOINT:/model:ro" -e OKTIN_MODEL_DIR=/model \
  -e Q4_ENCODER_SHA256 -e OKTIN_MODEL_ID=Qwen/Qwen4-35B-A3B \
  -e 'OKTIN_MODEL_ALIASES=example/chat example/legacy' \
  -e OKTIN_CONTEXT=32768 -e OKTIN_SPECULATIVE=off \
  --tmpfs /tmp/oktin-qwen4:mode=0700 -d oktin-q4
docker exec oktin-q4 python3 smoke.py --url http://127.0.0.1:8080 \
  --alias example/chat --tools --bench-code --long 4096
```

The example binds to container loopback. For network access configure Edge authentication and binding explicitly. Keep the socket in a private, ephemeral directory. Each worker advertises its own public names, including slash-qualified IDs. The daemon alias flag does not apply to a dedicated worker.

`OKTIN_CONTEXT` controls allocated KV capacity. Start small and measure memory on your hardware. `OKTIN_PREFILL_CHUNK` defaults to 128, must align to the compression ratio and cannot exceed 4096. Set `OKTIN_GRAPHS=0` for eager execution.

### Experimental long prefill on Thor

Use CUDA 13.2 or newer and build with `--build-arg OKTIN_CUDA_ARCH=sm_110a`. Set `OKTIN_CONTEXT=262144`, `OKTIN_PREFILL_CHUNK=4096` and keep `OKTIN_CUDA_NVFP4_MOE=w4a32` for the row-major checkpoint. DFlash2, prefix reuse and the prefill chunk size are independent settings. The default 128-token setting keeps the original routing and attention arithmetic. Dense requests keep their small projection shapes when the compression ratio permits it.

On Thor, a chunk setting of at least 512 enables the direct sparse attention and index kernels on supported shapes. These kernels score every compressed key with all four heads, keep the causal mask and top-k, load the selected KV rows straight into shared memory and use FP32 attention scores through softmax. The larger matrix products and the changed rounding can alter greedy outputs. The accelerated paths are experimental. See [measurements and limitations](LONG_CONTEXT.md) before choosing a chunk size.

The same setting enables two GDN kernels on matching 512–4096 row batches. The four-tap convolution reads the QKV slice and three history rows directly and writes the BF16 SiLU result. The second kernel combines RMSNorm, gain and the sigmoid gate for 32 heads of width 128. It keeps both intermediate BF16 rounding steps. Rewinding a speculative block still uses the original convolution history path.

Set `OKTIN_Q4_INDEXED_FP32_HEAD=1` to keep vocabulary scores in FP32 until greedy selection on indexed requests. This can distinguish scores that round to the same BF16 value. The specialized native path requires the vocabulary kernel in the bridge. The generic CUDA path uses `torch.mm` with BF16 operands and FP32 output. It does not expand the vocabulary matrix to FP32. Dense requests and the draft keep their existing projections. Leave this option off to reproduce the BF16 output boundary of the reference head.

### Matching BF16 GDN output on Thor

For an unquantized GDN output projection, keep the side conversion off with `OKTIN_Q4_SIDE_FP8=0`, `OKTIN_Q4_FP8_GDN_OUT=0` and `OKTIN_Q4_FP8_OUT=0` even with `OKTIN_Q4_PREFILL_IO=1`. The latter flag can still fuse shared-expert addition and PLE. It does not choose the precision of the output weight. `OKTIN_Q4_FP32_GATES=1` and bulk prefill are required.

On [RadixArk Qwen3.8 Flash Next NVFP4](https://huggingface.co/RadixArk/Qwen3.8-Flash-Next-NVFP4/tree/7b719225242aacd3dbd3f9407468c2ee9a9d2594), the Thor vLLM build kept QKVZ, GDN output and the shared expert in BF16. On identical inputs from 63 decode steps across all 36 GDN blocks, BF16 reproduced all 5,806,080 projected values. Block FP8 had relative L2 error 0.04875. This comparison isolates the projection and excludes errors in the recurrent state. For a full-vocabulary comparison on identical hidden rows, leave `OKTIN_Q4_INDEXED_FP32_HEAD` unset to match the reference's BF16 rounding.

### Choosing projection precision and MLP layout

The Qwen4Exp comparison uses vLLM g647a76866 on Thor. The optional online conversion checks the ModelOpt quantization metadata before packing any side weights. A target side matrix that is already quantized disables conversion. The loader still requires BF16 tensors for these projections. The local worker supports NVFP4 routed experts and BF16 dense feed-forward blocks. Layer selection uses the zero-based indices in `mlp_only_layers` and the one-based `decoder_sparse_step`. A shared width of zero skips the shared branch and feeds all the router logits to top-k. Both `qwen_sparse_attention` and `indexed_attention` select QSA.

On RadixArk Qwen4-35B-A3B-NVFP4, the measured long-code profile uses `OKTIN_Q4_FP8_GDN_OUT=1`, BF16 QKVZ and shared experts, BF16 KV, and bulk compact attention. Keep `OKTIN_Q4_SHORT_QSA`, `OKTIN_Q4_SIDE_FP8`, `OKTIN_Q4_BLOCK_QKVZ` and `OKTIN_Q4_FP8_KV` off for this profile. These switches are for controlled arithmetic comparisons. Running the same low-level projection operations as vLLM does not guarantee the same end-to-end greedy output. For example, enabling just block QKVZ changed the four-program score from 326 to 241 on this checkpoint.

### Optional sparse prefill fusion

Both switches default to `0`. Enable them separately or together on Thor with the bulk settings above. The worker keeps the existing paths for missing symbols, unsupported PTX, insufficient per-block shared memory and other shapes.

- `OKTIN_Q4_FUSED_QSA=1` keeps QK, softmax and PV in one CUDA block per query and KV head. This requires 32–4096 rows, 16 query heads, two KV heads, width 256 and 2051 selected positions.
- `OKTIN_Q4_FUSED_TOPK=1` scores four index heads of width 128 and selects 512 complete groups of four tokens when available. It preserves the original padding mask and separate partial tail. The worker uses this path for 2048–4096 queries with 512–65536 candidate groups. It checks the installed CUDA PyTorch top-k tie order on two shapes at startup and disables the path if either probe disagrees.

Check [synthetic results and limits](LONG_CONTEXT.md#fused-sparse-prefill-on-thor) before enabling these experiments. Test the installed PyTorch build because its public API does not guarantee tie ordering. Neither switch changes single-token decode or short speculative verification.

### Thor experiments on the 35B-A3B checkpoint

Each control defaults to off. The table lists dependencies. Use the SM_110a bridge and bulk settings above for the measured paths. See [measurements and limitations](LONG_CONTEXT.md#thor-experiments-with-4096-token-chunks) before choosing a configuration. The programming gate is 320 passing cases in a single 400-case run.

| Setting | Scope | Arithmetic and requirements |
| --- | --- | --- |
| `OKTIN_Q4_SPLIT_ROUTER=1` | MoE on Thor | Run the shared gate separately from the expert projection. Keep the same weights, BF16 output and FP32 softmax. This changes rounding and selected experts. |
| `OKTIN_Q4_FP32_GATES=1` | HC, GDN and MoE | Use Triton for FP32 gate math on the 35B shapes. Round the mixed streams, residual sum, gated RMS result and shared SwiGLU once each. Route ties to the lower expert ID. |
| `OKTIN_Q4_PAD_HC=1` | HC on Thor | Pad the 260-column down projection to 272 above eight rows. Discard padding before splitting off the four injection logits. |
| `OKTIN_Q4_SPLIT_GDN=1` | GDN on Thor | Project QKVZ and the two gates of width `linear_num_value_heads` separately. Use the checkpoint's A and B semantics and eight-row gate GEMM for short verification. |
| `OKTIN_Q4_GDN_BF16_PRODUCT=1` | GDN prefill and decode | Diagnostic option. Round each BF16 convolution product before adding it to the FP32 sum as in vLLM causal_conv1d. The four-tap CUDA path requires Triton. Other layouts use PyTorch. Disabled by default because full-logit agreement depends on the prefill kernel. |
| `OKTIN_Q4_FLA_GDN=1` | GDN bulk | Use the installed Qwen4Exp build's FLA operators. Requires FP32 gates. Rewind and decode still use the native recurrent kernel. |
| `OKTIN_Q4_CUTE_GDN=1` | GDN bulk | Use the same preparation followed by the CuTe DSL chunk operator. Takes precedence over FLA. Both modes require the same installed build and reject `OKTIN_Q4_CHUNK_GDN=1`. |
| `OKTIN_Q4_FP8_HC=1` | Hyper-connection mixers | Opt into 128 × 128 block FP8 down and MXFP8 up on the Qwen4Exp Thor build. Requires its mjolnir, FlashInfer and vLLM operators, FP32 gates, padded HC and no fixed panels. Leaves GDN QKVZ precision unchanged. |
| `OKTIN_Q4_HC_STEP=1` | Thor prefill, 512–4096 rows aligned to 16 | Combine the residual update, stream RMS and block FP8 packing. Requires FP8 HC. Verification and rewind keep their existing paths. |
| `OKTIN_Q4_PLE_BF16_SILU=1` | BF16 PLE | Round the FP32 convolution sum to BF16 before SiLU in ordinary and fused paths. Each tap still uses FP32 operands. This independent diagnostic option is disabled by default. |
| `OKTIN_Q4_PREFILL_IO=1` | Thor prefill, 512–4096 rows | Fuse shared-expert addition and dilated PLE convolution with adjacent operations. Requires FP32 gates. Fuse GDN packing only for an actual block-FP8 output projection. With HC step, skip unused last-layer outputs outside snapshots and draft history. See the [prefill measurements](LONG_CONTEXT.md#sm110-prefill-with-fewer-intermediate-tensors). |
| `OKTIN_Q4_FP8_QKVZ=1` | GDN bulk | Requires split GDN. Use E4M3 per row and per output channel for 128–4096 QKVZ rows aligned to 16. Keep A, B and small inputs in BF16. Requires extra weight memory. |
| `OKTIN_Q4_BLOCK_QKVZ=1` | Target GDN | Pack QKVZ in 128 × 128 E4M3 blocks and quantize each activation in groups of 128 at every width, including one token. Keep A and B in BF16. Requires the Thor vLLM operators. Incompatible with `FP8_QKVZ`. |
| `OKTIN_Q4_SIDE_FP8=1` | Target ModelOpt mixed NVFP4 checkpoints | Reproduce the optional Qwen4Exp online policy on Thor. Pack GDN QKVZ and output, QSA QKV with indexer and output, and shared-expert gate/up and down. Excludes A/B, router, shared gate, draft and HC. Plain NVFP4 retains its BF16 projections. Leave explicit QKVZ, GDN output, shared and legacy output overrides off. |
| `OKTIN_Q4_FAST_INDEX=1` | QSA index, 512–4096 rows | Triton scores, the installed vLLM persistent top-k operator, group ID ordering above the cutoff and a scan for the earliest ties. Up to 512 MiB of score storage. Keeps the native fused path for small indexes when possible. |
| `OKTIN_Q4_PAIRED_INDEX=1` | Fast index only | Diagnostic for a different sum over the four heads. May change the selected groups. Leave off for native equivalence. |
| `OKTIN_Q4_MAPPED_PLE=1` | Split FP8 lexical tables | Gather the requested rows from the memory-mapped shards on CPU and copy the selected bytes to the GPU. For mapped data, the loader requests random access from the OS when available to reduce readahead. This mode disables graph capture because the lookup depends on the current token IDs. |
| `OKTIN_Q4_PACK_QSA=1` | BF16 sparse fallback | Gather K and V into the layouts used by the two matrix products to avoid extra copies. Requires Triton, contiguous GPU caches, 256-wide heads, multiple KV heads and multiple rows. Keeps the existing top-k, softmax and single-token path. Off by default. |
| `OKTIN_Q4_FAST_QSA=1` | QSA bulk | Use compact group IDs, online softmax, BF16 probability tiles and the FP32 output gate. No expanded table of token IDs. Requires Triton. |
| `OKTIN_Q4_SHORT_QSA=1` | QSA with `FAST_QSA` | Use compact attention for 1–4096 rows on compatible layouts. Match SM110 tile sizes and split counts by row count and KV heads. Keep the one-token plan for speculative widths up to eight. Round attention to BF16, then multiply by the FP32 sigmoid before storing BF16. Also applies that gate order to dense and fallback paths. Overrides `VERIFY_QSA` on compact layouts. |
| `OKTIN_Q4_FP8_KV=1` | Target QSA with `FAST_QSA` and `SHORT_QSA` | Experimental unit-scale E4M3 main cache. Store K after RoPE and V directly. Keep the index cache unchanged. Use FP16 operands for sparse QK and PV with FP32 accumulators. Requires compact geometry and chunks at most 4096. Unsupported sparse calls fail before dispatch to BF16 kernels. |
| `OKTIN_Q4_QK_PREP=1` | Main QSA Q and K | Fuse RMS normalization and rotation on 256-wide heads with `OKTIN_Q4_THOR_ROPE=1`. The rotated prefix has 64 features. |
| `OKTIN_Q4_THOR_ROPE=1` | Target and any draft sharing its QSA positions | Use reciprocal frequencies and a BF16 trig table with FP32 products. Reproduce the distinct product rounding seen in the Thor QSA index queries and compressed keys. This experimental arithmetic is specific to the measured reference. |
| `OKTIN_Q4_FIXED_HC=1` | Hyper-Connection projections above eight rows | Pad the final panel to 128 rows and accumulate both matrix products into FP32. Keep BF16 rounding at the mixer boundaries. Short blocks still use their original reductions. |
| `OKTIN_Q4_STRICT_GEMM=1` | Worker process | Prefer cuBLASLt. Disable both reduced-precision BF16 reductions and split-K before graph capture. This also changes GEMMs outside the mixer. Requires the tuple setter tested on PyTorch 2.14. |
| `OKTIN_Q4_MOE_TAIL=1` | Grouped W4A32 prefill, 9–1023 rows, top-8 | Pad router input to 1024 rows and compute at least 512 expert rows. Discard padding before returning the layer output. Adds work on short suffixes. |
| `OKTIN_Q4_SCREENED_HEAD=1` | Speculative target argmax, 1–8 rows | Use the DFlash2 INT8 table to exclude 16-row tiles, then run the ordinary projection for all remaining rows. Full-logit requests bypass screening. |
| `OKTIN_CUDA_NVFP4_MOE=w4a4` | Routed experts, all widths | Use FlashInfer 0.7.4 and NVIDIA CUTLASS DSL 4.8.0 with a writable JIT cache. Replaces W4A32. Changes activation precision. |
| `OKTIN_Q4_CHUNK_GDN=1` | 512–4096 prefill rows | Use a Triton WY solve with 32-token chunks and FP32 state. Requires a writable Triton cache. Rewind and decode use the native recurrence. |
| `OKTIN_Q4_FP8_OUT=1` | GDN and sparse-attention output projections | Quantize input and weight to E4M3 for aligned bulk calls outside graph capture. Fall back to BF16 if a sampled row exceeds 5% relative L2 error. |
| `OKTIN_Q4_FP8_SHARED=1` | Target MoE shared expert | Use vLLM block E4M3 for the combined gate/up and the down matrix at every width on Thor. Leaves router, shared gate, routed experts and draft unchanged. |
| `OKTIN_Q4_FP8_GDN_OUT=1` | GDN output only | Requantize the checkpoint projection using block E4M3 for prefill, verification and decode on Thor. Independent of QKVZ. Incompatible with `OKTIN_Q4_FP8_OUT=1`. Leave this unset for BF16 checkpoints when matching vLLM's unquantized output projection. |
| `OKTIN_Q4_BATCHED_PV=1` | Indexed attention, 2–8 rows | Keep QK per token. Gather V by KV head, then batch the value product across tokens. When both options are enabled, a successful fused verification kernel takes priority. |
| `OKTIN_Q4_VERIFY_QSA=1` | Indexed attention, 1–8 rows | Fuse gather, QK, softmax and PV with BF16 QK rounding before scaling. The anchor uses the same kernel at every verification width. |

Thor W4A4 requires hidden width divisible by 128 and intermediate width divisible by 64. An unsupported shape selects the row-major W4A32 implementation before uploading any weights. Check the effective expert mode in the startup log. Each projection must supply positive finite FP32 scalar `input_scale` and `weight_scale_2`. Gate and up weights must share their second scale within each expert. The loader interleaves up/gate groups in 64-row tiles, swizzles the scale blocks and shares the CuTe-DSL runner across layers with the same expert count, hidden width, intermediate width and routing fan-out. The first layer warms all eight capture widths. The two-stage final reduction avoids unordered floating-point atomics. An unavailable W4A4 backend or incompatible checkpoint fails startup.

Screening keeps tiles whose conservative score estimate could win for any query in the block. Each tile stores maximum weight and residual norms. For a query norm X and an INT8 residual norm E, with analogous weight norms W and R, the dot-product error is bounded by E·W + (X + E)·R before rounding. Re-evaluating the INT8 winner in FP32 gives a lower bound with a numerical margin. The implementation uses additional rounding margins, retains ties and rechecks uncertain tiles. These margins require validation on new hardware. The 248320-row checkpoint needs 124160 bytes of bounds in addition to the shared packed table. Without a packed draft table the INT8 copy costs another 485 MiB plus row scales.

### CUTLASS routed experts

For a compatible GPU, select `OKTIN_CUDA_NVFP4_MOE=w4a4` and `OKTIN_Q4_FP32_GATES=1`. The CUTLASS backend requires FlashInfer NVFP4 support and the vLLM Qwen4Exp NVIDIA custom operators. These operators run in the worker process. There is no separate vLLM server. See [backend coverage](LONG_CONTEXT.md) for the compute capabilities and versions checked.

CUTLASS stores the up and gate matrices consecutively and swizzles their block scales. The worker runs top-k softmax on the actual row count, quantizes both expert inputs and folds the calibrated ranges into the two GEMM multipliers. The shared expert rounds SiLU to BF16 before multiplication. With FP32 gates the shared output enters the residual update directly.

Incompatible tile widths select W4A32 before upload. A device without a supported W4A4 backend rejects an explicit W4A4 request. Kernel selection can affect the BF16 reduction even with identical expert IDs and weights.

Run `python3 -m unittest -v test_cutlass_nvfp4 test_w4a4 test_gate_math test_indexed_head test_gdn_products test_ple_sum` from this directory.

### Compact attention with BF16 KV

For a compatible grouped attention backend, set `OKTIN_PREFILL_CHUNK=4096`, `OKTIN_Q4_FAST_QSA=1` and `OKTIN_Q4_SHORT_QSA=1`. The loader requires a chunk size of at least 512 and BF16 KV for this path. These settings keep the existing indexer and top-k. They do not enable the native prefill fusions. The reduction schedule affects rounding and can change the generated code. See the [paired results](LONG_CONTEXT.md#cross-platform-quality-and-timing) before enabling it.

The existing `OKTIN_Q4_THOR_ROPE=1` option also works with the grouped path. It computes reciprocal frequencies, widens the BF16 sine and cosine tables and uses FP32 products for the main rotation. The indexer retains its own product rounding. This flag and `OKTIN_Q4_INDEXED_FP32_HEAD` are independent.

## Routed expert precision

With the default 128-token chunks, `OKTIN_CUDA_NVFP4_MOE=w4a32` uses the FP32 arithmetic of the original packed kernel. With hidden size 2048, expert width 512 and top-k 8, verification blocks of 2–8 tokens now group routes on the GPU. Pairs of routes for the same expert share the packed gate and up loads. The down projection retains the original slot order and reduction tree. With 32 or more prefill tokens and at most 256 experts, the same geometry now pairs routes in chunks of up to 128 tokens. On an SM_110a build the row-major path can instead group 16 or 32 routes for 512–4096 prefill tokens. The gate and up projections read aligned contiguous BF16 inputs directly. FP32 inputs and the down projection still split each activation into a BF16 value and a BF16 residual. Products accumulate in FP32 and routed results reduce in slot order. The extra down-projection scratch costs 256 MiB at 4096 tokens. Other shapes retain the original path.

For the experimental Thor W4A16 path, build with `--build-arg OKTIN_CUDA_ARCH=sm_110a` (CUDA 13.2 or newer) and run with `-e OKTIN_CUDA_NVFP4_MOE=w4a16`. These choices are independent of `OKTIN_SPECULATIVE`. The loader rejects an unsupported build or device. W4A16 uses the specialized 2048 × 512 top-8 layout. Other shapes select W4A32. Tiling the weights and scales at load time preserves the on-disk checkpoint and packed size. A tiled table always uses the matching kernels, including for single-token decode and prefill tails.

On SM_110a the W4A16 kernel groups up to eight routes for each expert. Producer warps unpack weights and block scales into BF16 in Tensor Memory. A separate warp issues `tcgen05.mma` with FP32 accumulators. The projection scale stays in FP32. The intermediate is rounded to BF16 for the down projection, which uses 512 KiB of temporary output storage per launch. This rounding can change greedy decisions. Use W4A32 for the measured accuracy baseline.

## Generation

The worker consumes the global `OKTIN_SPECULATIVE` selection. Omission or `off` runs only the target. This skips draft weights and verification snapshots. Prompt caching is a separate opt-in.

- `ngram` reuses the bounded suffix proposer from Oktin's protocol crate.
- `mtp` needs the checkpoint's single BF16 prediction layer with shared target embeddings and head.
- `dflash2` needs a separately mounted `OKTIN_DFLASH2_DIR` containing a compatible causal, eight-position DFlash2 SafeTensors snapshot. It proposes up to seven tokens along the greedy path through the candidate scores and truncates low-confidence suffixes before verification.

On Thor with 2048 hidden channels the DFlash2 proposer screens the full vocabulary using signed INT8 dot products with per-row scales. It recomputes 64 candidates per position with the original BF16 head before passing the best 16 to the checkpoint selector. For 248,320 vocabulary entries the extra INT8 table takes 485 MiB plus about 1 MiB for scales. It is allocated only with DFlash2. The target still projects the entire vocabulary with its original weights. This optimization can change proposed tokens. Only target decisions are committed.

Greedy DFlash2 requests can use indexed target attention beyond the dense budget, including 128K prompts. This requires a draft with all sliding-attention layers and a declared maximum position covering the prompt and requested output. Only its visible window of target features is retained. The draft uses absolute rotary positions with a circular KV buffer. MTP, n-gram and other draft layouts stay within the dense budget. Sampling and ineligible requests use the target alone. The target verifies every proposed block. On Thor, when the bridge exports replay and the proposer uses at most seven positions, each GDN layer commits the first verified input and records FP32 factors for the rest. The next verification first applies the accepted suffix. Request reset discards pending updates. Other paths snapshot the recurrent state, restore it on rejection and rerun the accepted prefix. Both paths rewind convolution and lexical history on rejection. Future KV slots stay masked until overwritten. Batch-dependent numerical rounding may change greedy ties.

The worker provides health checks, model list and detail, tokenization, detokenization and text chat completions with JSON or SSE responses. It supports template reasoning options and automatic function calls. It does not execute tools. Image input, grammar-constrained decoding and raw completions are unsupported. A configured context limit is an allocation limit, not a long-context quality result.

## Reusing a document

Set `OKTIN_ZDR_MODE=standard` and `OKTIN_ALLOW_PREFIX_CACHE=1` on the worker to retain a prompt in memory across requests. The default, strict and ephemeral modes disable reuse. The worker takes the tenant from Edge's private IPC envelope. Requests without a tenant invalidate the cache unless `OKTIN_PREFIX_CACHE_SINGLE_TENANT=1` is set. Use that override only on a dedicated endpoint where all anonymous requests belong to one trust domain. A client-supplied user name or system message cannot select the cache.

One worker keeps at most three checkpoints for one token sequence. An exact repeat can reuse the final prediction. A changed question can resume at a retained chunk boundary if every token through that point matches. Switching tenants, draft features, attention modes or chunk sizes forces a miss. The RAM cache is lost on restart. The opt-in [SSD endpoint cache](SSD_PREFIX.md) can restore compatible prefixes into a new process.

Inspect `usage.prompt_tokens_details.cached_tokens` in JSON or the final SSE usage chunk (`stream_options.include_usage=true`). The worker also reports hits to Edge. For speculative requests the completion details count accepted and rejected candidates presented to the target.

## Single-client HTTP benchmarks

The HTTP runs used CUDA 13.2 and PyTorch 2.14 on one Jetson AGX Thor GPU (SM110) with RadixArk/Qwen4-35B-A3B-NVFP4, greedy decoding and thinking disabled. Three 51-token prompts each requested 384 tokens of Python code. Decode rate is 383 divided by elapsed seconds from first content to the final stream event. TTFT and decode are separate medians. These short requests do not measure throughput under load or long-context performance.

| Engine | Tokens/s | TTFT (ms) | Code checks |
| --- | ---: | ---: | ---: |
| vLLM, DFlash2 K=7 | 93.92 | 123 | 245/400 |
| Oktin + Edge, off, initial | 33.72 | 238 | 361/400 |
| Oktin + Edge, DFlash2 K=7, initial | 45.75 | 237 | 225/400 |
| Oktin + Edge, DFlash2 K=7, BF16 MMA and proposal graphs | 53.33 | 236 | 261/400 |
| Oktin + Edge, DFlash2 up to K=7, shared activation tiles and adaptive verification | 67.36 | 203 | 266/400 |
| Oktin + Edge, same with packed E2M1 byte permutations | 69.72 | 185 | 266/400 |
| Oktin + Edge, grouped W4A32 experts, adaptive DFlash2 K≤7 | 72.71 | 185 | 266/400 |
| Oktin + Edge, grouped W4A32 and DFlash2 with INT8 screening and BF16 reranking | 76.31 | 181 | 266/400 |
| Oktin + Edge, same with interleaved BF16 attention input weights | 78.26 | 183 | 266/400 |
| Oktin + Edge, compact GDN replay and adjusted DFlash2 cutoff | 82.22 | 183 | 266/400 |
| Oktin + Edge, paired prefill routes and head-major sparse gather | 82.01 | 152 | 266/400 |

Run `smoke.py --bench-code` to exercise the same prompts. The first run includes first-use CUDA graph capture.

| Build | First run, tokens/s by prompt | Repeat, tokens/s by prompt |
| --- | --- | --- |
| Packed E2M1 | 54.32, 69.72, 69.88 | — |
| Grouped W4A32 | 56.08, 73.32, 72.71 | 63.13, 72.82, 72.71 |
| DFlash2 screening | 59.02, 76.80, 76.31 | 65.44, 75.92, 75.99 |
| Interleaved attention | 60.45, 78.26, 78.61 | 67.24, 78.33, 78.51 |
| Compact replay and adjusted cutoff | 62.28, 82.22, 82.52 | 71.11, 82.34, 84.20 |
| Paired prefill | 62.26, 82.01, 83.96 | 70.86, 82.10, 82.76 |

The last five optimizations retained all four generated code answers byte for byte. The final first-run median is 4.8% above the interleaved build and 12.7% below the earlier vLLM median. Paired prefill reduced first-token latency on this workload from 183 to 152 ms. Short graphs cover accepted prefix lengths 1 through 8. The verifier reads its decisions in one host transfer. The vocabulary projection at eight rows measured 4.17 ms with BF16 MMA and 6.94 ms with PyTorch in the cold-weight CUDA microbenchmark. Routed projections still use W4A32 math. The vLLM baseline uses W4A4 experts, several FP8 projections and adaptive verification.

The four code prompts each exercise 100 cases against a single generated function. The harness extracts the first Python block. Interval painting, dependency scheduling, escaped log parsing and rate limiting respectively scored 39/49/78/100 on the last build, 39/49/73/100 with the first MMA build, 7/100/78/40 initially and 22/100/23/100 with vLLM. The initial Oktin paint answer contained four blocks. Its last block scored 100 when examined separately. The later dependency scheduler ignored some prerequisites and counted unrelated nodes. The rate limiter now caches earlier decisions correctly. These scores are sensitive to formatting, the generated algorithm and small logit changes. They cannot establish a general quality ranking.

In a forced-prefix rate-limiter check the eighth token flipped between two and three newlines when verifying eight rows together. Changing only the 8192-wide hyper-connection down projection to the single-row computation restored the single-token decision. The new fixed-order down kernel removed that difference in this case. Both the Russian literal and the exact 4096-token retrieval check failed on the first MMA build.

### Verification cost and accuracy

Eight routes per token used to read the same activation repeatedly. At hidden size 2048, expert width 512 and top-k 8, eight warps now share a transposed tile of inputs. The down projection stages all eight expert descriptors and route coefficients before the ordered FP32 sum. In a rotating 128-expert microbenchmark, the median fell from 784 to 571 µs for eight rows and from 100 to 81 µs for one. The intermediate and output tensors matched the prior implementation bit for bit. On real weights the output relative L2 error against the FP32 reference was 2.7e-7.

The next change replaced per-nibble integer conversion with byte permutations, used native E4M3 conversion where available and unrolled the eight-route sum. In a separate run alternating the two builds on the same rotating bank, eight rows took 581 µs before and 515 µs after. One row took 82–84 µs before and 75 µs after. Intermediate and final FP32 results matched bit for bit at 1, 3, 5 and 8 rows. The synthetic suite checks all 65,536 four-nibble words with identity inputs. All four generated code answers were unchanged.

On SM_110 the worker caches a second BF16 layout for the 2048-wide attention input matrices. Each warp reads two contiguous half tiles of a 16-by-32 block. Large prefills continue to use the original row-major weights. The 12,352-by-2,048 projection at eight tokens took about 201 µs versus 252–260 µs previously. The full and truncated projections matched the row-major results bit for bit at widths 1–8. The extra layout increased startup allocation from 48.37 to 50.16 GiB on the 35B checkpoint with a 262,144-token context and DFlash2 enabled.

With BF16 router output, the eighth and ninth logits tied at 7,489 of 22,680 layer/token positions during prefill of the four code prompts. Computing the same dot products with FP32 output changed the set of selected experts at 4,535 positions. Sorting already rounded scores stably left all sets unchanged. In the FP32 router experiment the code checks fell to 164/400, including a rate limiter that rejected every repeat request. We kept BF16 logits with FP32 softmax and expert accumulation. Short router projections and query/key RMS reductions use a fixed eight-row shape on Thor. PLE and HC use the same normalization kernel.

A shape-dependent change in a single normalized KV element changed a later greedy decision on one fixed input. After stabilizing the RMS reduction, a teacher-forced check held 72 continuation tokens fixed on each of three code prompts. All vocabulary logits matched across widths 1, 3 and 8 at those 216 positions. This checks row consistency independently of code correctness. It does not imply equality for arbitrary prompts or with the vLLM precision path.

A separate profiling process with the experimental FP32 router timed the same three short requests with active lexical rows staged from host memory outside the timed regions. With all seven proposals the verifier took about 55 ms per round. Cutting the verification prefix when the product of selector probabilities drops below 0.15 reduced this to about 49 ms. The drafter used about 10 ms and state restoration about 1.5 ms. The three 384-token sequences matched the full-width run. The original 0.15 cutoff is a heuristic calibrated on Thor. It uses probabilities normalized over shortlisted candidates and never overrides a target decision.

In an isolated proposer experiment, screening and BF16 reranking reduced draft time from about 9.9 to 8.1 ms per round. Each of the three 384-token continuations matched its BF16-only counterpart. Before interleaving attention weights, the target took about 44 ms per verification step on the two faster requests, emitting about four tokens per step. Matching 93.92 tokens/s with four emitted tokens would require the entire step, including drafting and state updates, to take at most 42.6 ms.

### Compact GDN replay and verification length

An anchor is the last token chosen by the target. Every round consumes this token, even when the first proposal is wrong. The GPU stores the anchor state and a record per subsequent token with the normalized key, decay and value residual. Replaying a record repeats the same FP32 multiplication and fused multiply-add order. Two alternating slots prevent one block from overwriting keys another block still reads. The recurrent workspace on this model falls from 60 MiB to 9.9 MiB. In a CUDA graph microbenchmark of 30 layers with six inputs and four accepted, a forced rollback took 3.56 ms with snapshots and 1.37 ms with replay. This isolated ratio does not describe the whole decoder. The CUDA test covers all 36 nonempty prefixes at widths 1–8 and the next committed state for key dimensions 64, 128 and 256.

With 2,220 sampled anchors across 12 short prompts, mean target verification cost grew from 31.32 ms for one input to 47.03 ms for eight. We compared the accepted prefix per unit time for different cutoffs. With 2,048 hidden channels and 16 selector candidates on Thor the DFlash2 cutoff is now 0.25. Other shapes keep 0.15. Three paired 384-token continuations matched across these cutoffs. A block stops at the current dense KV length boundary to keep the attention reduction consistent with single-token decoding.

Separately, retaining FP32 output from the vocabulary projection changed 2 of 216 teacher-forced choices and raised the code score to 268/400. Exact matches on 48 separate short tasks fell from 19 to 18. The deployed head retains the previous output precision. Neither small set establishes a general quality change.

### Grouped expert experiments

A separate eight-row trace averaged 30.51 distinct experts among 64 routes. Replaying all 40 routed layers took 18.99 ms before grouping and 15.69 ms after. At the same 216 teacher-forced positions, all vocabulary logits matched the previous W4A32 build. In a separate interleaved benchmark, W4A16 took 336 µs versus 466 µs for the ungrouped W4A32 kernel on mixed routes. With one expert per route it was slower (664 versus 520 µs). These are kernel timings, independent of the HTTP results above.

With W4A16 throughout prefill and verification, the top token changed at 9 of 216 positions relative to W4A32. Code scores fell to 16/42/8/100 (166/400). Adding a second down projection for the BF16 rounding residual reduced the per-layer error but changed 12 of 216 decisions and scored 247/400. The residual experiment is excluded. On real checkpoint weights the shipped W4A16 kernel's relative output error was 1.46e-5 against its BF16 activation reference. The W4A32 kernel's error was 2.83e-7 against FP32. The two references measure different operations.

The experiments drew on the [Transformers router](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py), [Strata's Qwen4 drafting and tap notes](https://github.com/SafeGuardian/strata/blob/main/docs/QWEN4_35B.md), [TensorFold's same-precision Thor results](https://github.com/ashhart/TensorFold/issues/6281) and [TandemEngine's teacher-forced evaluation](https://github.com/TandemLLM/TandemEngine/blob/main/docs/qwen4-35b-a3b.md). Their workloads and precision choices differ.

### Research and implementation notes

- Jesse Clark, Li Wan and Wentao Lu, [TurboDecode: Ultra-Wide Speculative Decoding for Hybrid Recurrent Language Models](https://arxiv.org/abs/2612.43779), §3.1. We use the CompactGDN idea of recording the decay, normalized key and value residual after the projection. Our kernel commits the guaranteed anchor immediately, then replays accepted suffixes inside the next verification block. Two alternating buffers keep shared keys live across CTAs. All products and accumulators for state remain FP32.
- Ze-Wei Liou, Harris Nover, Amey Naik, Andrii Skliar, Igor Shovkun, Ido Shahaf and Tri Dao, [ReplaySSM: Cache SSM Inputs, Not State](https://arxiv.org/abs/2610.13778). This is the background for carrying small per-token data across rounds. We store the computed update factors so the replay skips the original dot product.
- Haiyu Wang, Sai Qian Zhang, Zechun Liu and Steven Li, [HybridSpec: Throughput-Aware Speculative Decoding for Hybrid GDN-MoE Models](https://arxiv.org/abs/2611.04055), §3, and Hongyu Li, Kuan Liu, Hong Huang, Huimin Lu, Yuan Chen and Xiaoyu Shen, [How Much Speedup Is Left for Speculative Decoding on MoE Models?](https://arxiv.org/abs/2612.47734). We compared prefix value with measured verification cost on this GPU. The Thor implementation uses a fixed confidence cutoff and the original greedy verifier. It omits two-stage routing and expert pruning.
- Kexin Chu, Yang Zhou and Wei Zhang, [MarginGate: Sparse Margin-Triggered Verification for Batch-Invariant LLM Inference](https://arxiv.org/abs/2605.30218). The distinction between numerical consistency and quality motivated checking near ties separately. We keep verification inside one attention length bucket and do not implement a margin gate.

### Long contexts

See [128K prefill, decode and retrieval](LONG_CONTEXT.md) for the single-client Thor measurements, the effect of pairing prefill routes, exactness checks for sparse gathering and research references. The report separates the earlier target-only baseline from the matched DFlash2 and cache runs with vLLM.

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
python3 tests/nvfp4_prefill.py --lib ./libnvfp4_moe.so "$CK"
python3 tests/nvfp4_moe.py --lib ./libnvfp4_moe.so "$CK" --bench --prefill 32
# Optional SM_110a path on Thor with CUDA 13.2+
nvcc -O3 -std=c++17 --use_fast_math -gencode=arch=compute_110a,code=sm_110a \
  -DOKTIN_TCGEN05 -DOKTIN_NVFP4_PREFILL_MMA -Xcompiler -fPIC --shared kernels/nvfp4_moe.cu -o libthor.so
python3 tests/nvfp4_moe.py --lib ./libthor.so --tcgen05 --suite --prefill 8
python3 tests/nvfp4_moe.py --lib ./libthor.so --tcgen05 "$CK" --bench --prefill 8
python3 tests/nvfp4_prefill.py --lib ./libthor.so "$CK"
nvcc -O3 -std=c++17 --use_fast_math -gencode=arch=compute_110a,code=sm_110a \
  -DOKTIN_THOR_GDN -Xcompiler -fPIC --shared kernels/qwen4_gdn.cu -o libqwen4_gdn.so
python3 tests/qwen4_gdn.py --lib ./libqwen4_gdn.so
python3 tests/qwen4_hc.py --lib ./libqwen4_hc.so --bench
python3 tests/qwen4_gemv.py --lib ./libqwen4_gemv.so --bench --checkpoint "$CK"
nvcc -O3 -std=c++17 --use_fast_math -arch=sm_110a -Xcompiler -fPIC --shared \
    kernels/qwen4_qsa.cu kernels/qwen4_index.cu -o libqwen4_qsa.so
python3 tests/qwen4_qsa.py --lib ./libqwen4_qsa.so --bench --large
python3 tests/qwen4_qsa.py --worker --lib ../../target/release/examples/libqwen4_native.so
cd ../../workers/qwen4
python3 -m unittest -q test_server test_speculative test_prefix test_bench_cases
# For the additional Thor checks set CK, Q4_ENCODER_SHA256 and OKTIN_NATIVE.
# Set OKTIN_DFLASH2_DIR to the draft checkpoint for the shared-head test.
python3 -m unittest -v test_numerics test_projections test_w4a4 test_screened
python3 bench_mixer.py --mode strict
python3 bench_mixer.py --mode panel
# Compare layer 0 across a 4096 vs 3968 + 128 split on the 128K fixture.
OKTIN_PREFILL_CHUNK=4096 OKTIN_Q4_MOE_TAIL=1 python3 bench_mixer.py --mode strict --first-layer
python3 test_chunk_delta.py --checkpoint --bench
python3 test_w4a4.py --gpu --bench
python3 test_layers.py  # add --bench for convolution and gate timings on Thor
python3 test_drafts.py
```

Export `CK` as the absolute snapshot directory and `Q4_ENCODER_SHA256` as the trusted digest. Run the draft check on a free GPU with the full checkpoint. It explicitly loads each tested drafter, skipping DFlash2 if the secondary snapshot is absent. It compares replayed and uncaptured DFlash2 proposals at all accepted lengths. Its fixed-length microbenchmarks exclude HTTP and report the matched target prefix, accepted candidates and emitted tokens per target step. Compare deployed services separately with identical prompts, sampling parameters, token limits and concurrency.
