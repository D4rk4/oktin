# Shared continuous batching primitives for optional workers

These modules provide a callback-driven model runner, an exclusive page allocator, direct grouped-query attention and segmented recurrent operations. The Rust workspace and its CPU/CUDA resident backends build independently. An external worker can import the runner and supply its own checkpoint loader, projections, sampler and transport. No specific model repository is required to build or test the shared code.

## Integration

Use Python 3.10 or later. The allocator uses only the standard library. The runner requires PyTorch. The BF16 attention and recurrent kernels require CUDA, PyTorch and Triton. The native recurrent extension is optional. Add this directory to the worker's Python module path or import the runner as `workers.continuous.batch_runner`.

1. Create a `BatchRunner(capacity, context, block, forward, clear, device=device)` on the single thread that owns the model. The runner supports up to 16 live slots. Set `graphs=False` for eager execution.
2. Allocate each layer's page store using `runner.pool.num_pages` and the configured block size. Allocate recurrent states for `capacity + runner.pool.padding` slots. Graph padding has private scratch pages and state.
3. For graph replay call `warmup()` on an idle model inside an inference context on a side stream. Decode graph widths are powers of two up to the ceiling of capacity. A width of 16 produces one 16-row call.
4. Send a list of new token sequences and an equally sized list of free slot numbers to `prefill`. The inputs are padded on the right. The model executes all rows together and produces the first token for every request. Choose prompt buckets upstream if lengths vary widely.
5. Call `decode(tokens, positions, slots)` once per generation step. Each position is the number of tokens already cached for that slot. It consumes the previous output token. The live slot order may change at each step. Admit new prompts between decode steps.
6. Call `release(slot)` on completion, cancellation or error before reassigning the slot. On a device error that prevents cleanup, discard the executor. The worker must enforce the prompt plus output limit and validate token IDs before submitting to the runner.

The callback `forward(ids, positions, slots, tables, lengths)` receives flattened sequence-major rows. The number of rows is B × T. The length vector is a CUDA int64 tensor of shape [B] in prefill and `None` in decode, where T is one. The callback returns one logits vector per sequence. Project only the final valid prompt row of each sequence. `prefill_logits` and `decode(..., logits=True)` expose scores for callers with independent sampling state.

`clear(slot, pages)` must reset all state for that slot and clear its physical KV pages in every layer before they return to the allocator. Calls share a single ordered stream. The low-level segmented kernels trust the runner's validated exclusive slot indices. They should never receive unchecked IDs from a client.

## Device execution

- `PagedGQA` consumes projected and rotated Q/K/V rows, logical positions, active slots, a 2D int32 page table and optional lengths. It writes directly into private pages. Prefill uses tiled causal attention. Decode uses split-K reduction over physical pages. There is no materialized dense history. Optional sigmoid gating happens after BF16 attention. Head dimensions are 64, 128 and 256, with one to eight query heads per KV head.
- `segmented.py` provides independent per-slot convolution histories, lexical history and gated delta recurrence. Padded rows do not advance state. The optional CUDA recurrence assigns the third grid dimension to the sequence and uses one launch for the group.
- Model-specific code supplies positions, vocabulary handling, input embeddings, model layers and state lifetime. A dedicated worker still needs its own client admission policy and IPC handling. See [the resident daemon guide](../../docs/CONTINUOUS_BATCHING.md) for the separate Rust entry point.

## Verification

Run the following in this directory. The native example targets Blackwell GB10. Select the corresponding architecture for other supported GPUs.

```bash
python3 -m unittest -v test_batch_slots test_batch_runner
nvcc -O3 -std=c++17 --use_fast_math -arch=sm_121 -Xcompiler -fPIC -shared batch_gdn.cu -o batch_gdn.so
python3 -m unittest -v test_paged_gqa test_segmented
```

The device tests compare direct page reads to a dense oracle on non-contiguous pages, check causal masks, replay with changed slot order, and compare the native and Triton recurrences to a reference. Host-only tests skip optional device checks when dependencies are absent.
