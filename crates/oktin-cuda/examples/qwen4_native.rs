//! One CUDA descriptor table per routed layer. The Python owner retains the
//! original PyTorch weights, block scales and any graphs that refer to them.

use oktin_cuda::nvfp4::{DecodeShape, Expert, Matrix, Shape, upload_experts};
use oktin_cuda::resident::DeviceBuf;
use std::ffi::c_void;
use std::ptr;

struct Table {
    hidden: i32,
    middle: i32,
    count: i32,
    device: DeviceBuf,
    tiled: bool,
}

fn valid_span<T>(base: *const T, count: usize, stride_bytes: usize) -> bool {
    !base.is_null()
        && base.is_aligned()
        && count
            .checked_mul(stride_bytes)
            .and_then(|bytes| base.addr().checked_add(bytes))
            .is_some()
}

unsafe fn descriptors(
    hidden: i32,
    middle: i32,
    count: i32,
    weights: *const u8,
    scales: *const u8,
    scale2: *const f32,
) -> Option<Vec<Expert>> {
    let shape = Shape::new(hidden as usize, middle as usize).ok()?;
    let count = count as usize;
    // Validate the expert count before reading the caller's scale array.
    DecodeShape::new(shape, count, 1, 1).ok()?;
    let w = shape.weight_bytes();
    let s = shape.scale_bytes();
    let projections = 3 * count;
    if !valid_span(weights, projections, w)
        || !valid_span(scales, projections, s)
        || !valid_span(scale2, projections, size_of::<f32>())
    {
        return None;
    }
    // SAFETY: count is bounded and the caller supplies [count, 3] host floats.
    let gains = unsafe { std::slice::from_raw_parts(scale2.cast::<[f32; 3]>(), count) };
    let matrix = |i, gain| {
        Matrix::new(
            shape,
            weights.wrapping_add(i * w),
            w,
            scales.wrapping_add(i * s),
            s,
            gain,
        )
        .ok()
    };
    let mut experts = Vec::with_capacity(count);
    for (i, &[gate, up, down]) in gains.iter().enumerate() {
        experts.push(Expert {
            gate: matrix(i * 3, gate)?,
            up: matrix(i * 3 + 1, up)?,
            down: matrix(i * 3 + 2, down)?,
        });
    }
    Some(experts)
}

/// Upload descriptors once, outside graph capture. Returns null on failure.
///
/// # Safety
/// Supply contiguous gate/up/down CUDA weights and block scales with
/// `hidden * middle / 2` and `hidden * middle / 16` bytes per matrix.
/// `scale2` points to `count * 3` host FP32 values read only during this call.
/// Keep both device tensors alive until after the last use of the table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_table(
    hidden: i32,
    middle: i32,
    count: i32,
    weights: *const u8,
    scales: *const u8,
    scale2: *const f32,
) -> *mut c_void {
    // SAFETY: The caller guarantees the spans documented above.
    unsafe { new_table(hidden, middle, count, weights, scales, scale2, false) }
}

/// Whether this library includes the architecture-specific Thor kernels.
#[unsafe(no_mangle)]
pub extern "C" fn oktin_q4_has_tcgen05() -> i32 {
    // SAFETY: Reads only a compile-time constant.
    unsafe { oktin_nvfp4_has_tcgen05() }
}

/// Upload a tiled table for W4A16. Returns null for unsupported builds and shapes.
///
/// # Safety
/// Same storage and lifetimes as `oktin_q4_table`. Both weights and scales
/// must be packed as [row / 64, column / 16, row % 64, bytes per group].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_table_tcgen05(
    hidden: i32,
    middle: i32,
    count: i32,
    weights: *const u8,
    scales: *const u8,
    scale2: *const f32,
) -> *mut c_void {
    if (hidden, middle) != (2048, 512) || oktin_q4_has_tcgen05() == 0 {
        return ptr::null_mut();
    }
    // SAFETY: Tiling changes the layout, not the storage size or lifetimes.
    unsafe { new_table(hidden, middle, count, weights, scales, scale2, true) }
}

unsafe fn new_table(
    hidden: i32,
    middle: i32,
    count: i32,
    weights: *const u8,
    scales: *const u8,
    scale2: *const f32,
    tiled: bool,
) -> *mut c_void {
    // SAFETY: The FFI caller supplies the host scale array as documented.
    let Some(experts) = (unsafe { descriptors(hidden, middle, count, weights, scales, scale2) })
    else {
        return ptr::null_mut();
    };
    let Ok(device) = upload_experts(&experts) else {
        return ptr::null_mut();
    };
    Box::into_raw(Box::new(Table {
        hidden,
        middle,
        count,
        device,
        tiled,
    }))
    .cast()
}

/// Release the descriptor allocation without freeing PyTorch storage.
///
/// # Safety
/// Pass null or exactly one live handle from `oktin_q4_table` after all
/// launches have completed and no captured graph can replay this table.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_drop(table: *mut c_void) {
    if !table.is_null() {
        // SAFETY: The caller transfers the unique handle back exactly once.
        unsafe { drop(Box::from_raw(table.cast::<Table>())) };
    }
}

unsafe extern "C" {
    fn oktin_qwen4_draft_scores(
        x: *const c_void,
        sx: *const f32,
        weights: *const c_void,
        sw: *const f32,
        out: *mut c_void,
        tokens: i32,
        rows: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_gemv(
        x: *const c_void,
        weights: *const c_void,
        out: *mut c_void,
        rows: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_gemm(
        x: *const c_void,
        weights: *const c_void,
        out: *mut c_void,
        tokens: i32,
        rows: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_logits(
        x: *const c_void,
        weights: *const c_void,
        out: *mut f32,
        tokens: i32,
        rows: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_screened(
        x: *const c_void,
        weights: *const c_void,
        active: *const u8,
        out: *mut c_void,
        tokens: i32,
        rows: i32,
        fp32: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_gemm_packed(
        x: *const c_void,
        weights: *const c_void,
        out: *mut c_void,
        tokens: i32,
        rows: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_nvfp4_moe_decode(
        table: *const c_void,
        count: i32,
        x: *const f32,
        ids: *const i32,
        weights: *const f32,
        scratch: *mut f32,
        out: *mut f32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        middle: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_nvfp4_moe_prefill(
        table: *const c_void,
        count: i32,
        x: *const f32,
        ids: *const i32,
        weights: *const f32,
        scratch: *mut f32,
        out: *mut f32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        middle: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_nvfp4_moe_prefill_bf16(
        table: *const c_void,
        count: i32,
        x: *const c_void,
        ids: *const i32,
        weights: *const f32,
        scratch: *mut f32,
        out: *mut f32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        middle: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_nvfp4_has_prefill() -> i32;
    fn oktin_qwen4_index(
        q: *const c_void,
        pool: *const c_void,
        scores: *mut f32,
        n: i32,
        m: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_index_topk(
        q: *const c_void,
        pool: *const c_void,
        complete: *const i64,
        scratch: *mut c_void,
        out: *mut i64,
        n: i32,
        m: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_qsa_fused(
        q: *const c_void,
        keys: *const c_void,
        values: *const c_void,
        rows: *const i64,
        valid: *const u8,
        out: *mut c_void,
        n: i32,
        context: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_qsa(
        q: *const c_void,
        keys: *const c_void,
        values: *const c_void,
        rows: *const i64,
        valid: *const u8,
        scores: *mut f32,
        prob: *mut c_void,
        out: *mut c_void,
        n: i32,
        context: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_nvfp4_moe_tcgen05(
        table: *const c_void,
        count: i32,
        x: *const f32,
        ids: *const i32,
        weights: *const f32,
        scratch: *mut f32,
        out: *mut f32,
        tokens: i32,
        topk: i32,
        hidden: i32,
        middle: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_nvfp4_has_tcgen05() -> i32;
    fn oktin_qwen4_hc_norm(
        x: *const c_void,
        gain: *const f32,
        out: *mut c_void,
        tokens: i32,
        count: i32,
        hidden: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_hc_mix(
        x: *const c_void,
        gate: *const c_void,
        out: *mut c_void,
        tokens: i32,
        count: i32,
        hidden: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_conv_silu(
        x: *const c_void,
        history: *const c_void,
        weights: *const c_void,
        out: *mut c_void,
        tokens: i32,
        stride: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_norm_gate(
        y: *const c_void,
        z: *const c_void,
        gain: *const c_void,
        out: *mut c_void,
        tokens: i32,
        stride: i32,
        eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_conv4(
        padded: *const c_void,
        weights: *const c_void,
        out: *mut f32,
        tokens: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_gdn(
        qkv: *const c_void,
        decay: *const f32,
        beta: *const f32,
        state: *mut f32,
        out: *mut c_void,
        tokens: i32,
        heads_k: i32,
        heads_v: i32,
        dim_k: i32,
        dim_v: i32,
        stream: *mut c_void,
    ) -> i32;
    fn oktin_qwen4_gdn_replay(
        qkv: *const c_void,
        decay: *const f32,
        beta: *const f32,
        state: *mut f32,
        out: *mut c_void,
        tokens: i32,
        heads_k: i32,
        heads_v: i32,
        dim_k: i32,
        dim_v: i32,
        records: *mut f32,
        control: *const i32,
        stream: *mut c_void,
    ) -> i32;
}

/// Project one BF16 token on the caller's CUDA stream.
///
/// # Safety
/// Supply contiguous device buffers for x[hidden], weights[rows, hidden] and
/// a disjoint out[rows]. Keep all buffers live until the stream completes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_gemv(
    x: *const c_void,
    weights: *const c_void,
    out: *mut c_void,
    rows: i32,
    hidden: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device storage, shapes and stream lifetime.
    unsafe { oktin_qwen4_gemv(x, weights, out, rows, hidden, stream) }
}

/// Project a short block of BF16 verification or draft tokens on Thor.
///
/// # Safety
/// Supply contiguous device buffers for x[tokens, hidden], weights[rows, hidden]
/// and a disjoint out[tokens, rows]. Keep them live until the stream completes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_gemm(
    x: *const c_void,
    weights: *const c_void,
    out: *mut c_void,
    tokens: i32,
    rows: i32,
    hidden: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device storage, shapes and stream lifetime.
    unsafe { oktin_qwen4_gemm(x, weights, out, tokens, rows, hidden, stream) }
}

/// Project the target vocabulary without rounding scores to BF16.
///
/// # Safety
/// As for `oktin_q4_gemm`, with a disjoint FP32 output [tokens, rows].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_logits(
    x: *const c_void,
    weights: *const c_void,
    out: *mut f32,
    tokens: i32,
    rows: i32,
    hidden: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device storage, shapes and stream lifetime.
    unsafe { oktin_qwen4_logits(x, weights, out, tokens, rows, hidden, stream) }
}

/// Project the target rows selected for greedy decoding, filling others with -inf.
///
/// # Safety
/// Supply BF16 x[tokens, 2048] and weights[rows, 2048], one device byte per
/// 16-row tile and disjoint out[tokens, rows] (BF16 for fp32=0, FP32 for 1).
/// Keep all buffers live until the stream completes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_screened(
    x: *const c_void,
    weights: *const c_void,
    active: *const u8,
    out: *mut c_void,
    tokens: i32,
    rows: i32,
    fp32: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The FFI caller guarantees disjoint device buffers and stream lifetime.
    unsafe { oktin_qwen4_screened(x, weights, active, out, tokens, rows, fp32, stream) }
}

/// Project a short block using interleaved BF16 attention weights.
///
/// # Safety
/// Same requirements as `oktin_q4_gemm` with weights stored contiguously as
/// [rows / 16, hidden / 32, 16, 32]. The row and column tiles must be complete.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_gemm_packed(
    x: *const c_void,
    weights: *const c_void,
    out: *mut c_void,
    tokens: i32,
    rows: i32,
    hidden: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device storage, shapes and stream lifetime.
    unsafe { oktin_qwen4_gemm_packed(x, weights, out, tokens, rows, hidden, stream) }
}

/// Estimate vocabulary scores using symmetric INT8 rows.
///
/// # Safety
/// Supply separate contiguous device buffers for x [tokens, 2048], weights
/// [rows, 2048] (both 16-byte aligned INT8), their FP32 per-row scales and
/// BF16 output [tokens, rows]. Keep them live until the stream completes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_draft_scores(
    x: *const c_void,
    sx: *const f32,
    weights: *const c_void,
    sw: *const f32,
    out: *mut c_void,
    tokens: i32,
    rows: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: Device shapes, storage and stream lifetime are the caller's contract.
    unsafe { oktin_qwen4_draft_scores(x, sx, weights, sw, out, tokens, rows, stream) }
}

/// Enqueue routed experts on the caller's CUDA stream and return the CUDA status.
///
/// # Safety
/// Use a live table and contiguous device arrays on the same device.
/// x/out are [tokens, hidden], ids/weights [tokens, topk], and scratch
/// [tokens, topk, middle]. For a tiled table use topk=8, distinct x and out,
/// and append 64 * 2048 floats to scratch for the per-route down projection.
/// Keep all buffers live without conflicting accesses until
/// the stream finishes, even if a later kernel fails to launch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_moe(
    table: *const c_void,
    x: *const f32,
    ids: *const i32,
    weights: *const f32,
    scratch: *mut f32,
    out: *mut f32,
    tokens: i32,
    topk: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller keeps this handle live throughout the launch.
    let Some(t) = (unsafe { table.cast::<Table>().as_ref() }) else {
        return 1; // cudaErrorInvalidValue
    };
    let launch = if t.tiled {
        oktin_nvfp4_moe_tcgen05
    } else {
        oktin_nvfp4_moe_decode
    };
    // SAFETY: The kernel checks launch bounds and pointer alignment. Device
    // storage and the stream are supplied under the FFI contract above.
    unsafe {
        launch(
            t.device.as_ptr(),
            t.count,
            x,
            ids,
            weights,
            scratch,
            out,
            tokens,
            topk,
            t.hidden,
            t.middle,
            stream,
        )
    }
}

/// Whether this bridge includes grouped SM_110a prefill.
#[unsafe(no_mangle)]
pub extern "C" fn oktin_q4_has_prefill() -> i32 {
    // SAFETY: Build capability query without device or pointer arguments.
    unsafe { oktin_nvfp4_has_prefill() }
}

impl Table {
    fn supports_prefill(&self, tokens: i32, topk: i32) -> bool {
        !self.tiled
            && self.hidden == 2048
            && self.middle == 512
            && topk == 8
            && self.count <= 256
            && (512..=4096).contains(&tokens)
    }
}

/// Prefill 512–4096 tokens with row-major 2048/512 experts on Thor.
///
/// # Safety
/// Same lifetime and device obligations as `oktin_q4_moe`. Provide eight
/// routes per token and scratch for tokens * 8 * (512 + 2048) floats.
/// Keep the output separate from all inputs and scratch.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_prefill(
    table: *const c_void,
    x: *const f32,
    ids: *const i32,
    weights: *const f32,
    scratch: *mut f32,
    out: *mut f32,
    tokens: i32,
    topk: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: As above the caller retains ownership of a live table.
    let Some(t) = (unsafe { table.cast::<Table>().as_ref() }) else {
        return 1;
    };
    if !t.supports_prefill(tokens, topk) {
        return 1;
    }
    // SAFETY: Shapes checked above. Storage and lifetime are the caller's contract.
    unsafe {
        oktin_nvfp4_moe_prefill(
            t.device.as_ptr(),
            t.count,
            x,
            ids,
            weights,
            scratch,
            out,
            tokens,
            topk,
            t.hidden,
            t.middle,
            stream,
        )
    }
}

/// Prefill from BF16 without staging a widened copy of the input.
///
/// # Safety
/// As for `oktin_q4_prefill`, except x points to a 16-byte aligned, contiguous
/// BF16 [tokens,2048] array. Scratch and output are still FP32.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_prefill_bf16(
    table: *const c_void,
    x: *const c_void,
    ids: *const i32,
    weights: *const f32,
    scratch: *mut f32,
    out: *mut f32,
    tokens: i32,
    topk: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: As above the caller retains ownership of a live table.
    let Some(t) = (unsafe { table.cast::<Table>().as_ref() }) else {
        return 1;
    };
    if !t.supports_prefill(tokens, topk) {
        return 1;
    }
    // SAFETY: Shapes checked above. Storage and lifetime are the caller's contract.
    unsafe {
        oktin_nvfp4_moe_prefill_bf16(
            t.device.as_ptr(),
            t.count,
            x,
            ids,
            weights,
            scratch,
            out,
            tokens,
            topk,
            t.hidden,
            t.middle,
            stream,
        )
    }
}

/// Score every compressed block with all four index heads.
///
/// # Safety
/// Supply contiguous BF16 q[n,4,128], pool[m,128] and disjoint FP32 scores[n,m]
/// on the same device, alive until stream completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_index(
    q: *const c_void,
    pool: *const c_void,
    scores: *mut f32,
    n: i32,
    m: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: Device shapes, storage and stream lifetime are the caller's contract.
    unsafe { oktin_qwen4_index(q, pool, scores, n, m, stream) }
}

/// Select exactly 512 compressed groups per query, with the causal mask.
///
/// # Safety
/// Supply contiguous BF16 q[n,4,128] and pool[m,128], i64 complete[n] and
/// output[n,512]. Scratch may be null for m <= 4096. Otherwise supply
/// n * ceil(m/4096) * 512 aligned 8-byte pairs. Keep disjoint device buffers
/// live on the same device until stream completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_index_topk(
    q: *const c_void,
    pool: *const c_void,
    complete: *const i64,
    scratch: *mut c_void,
    out: *mut i64,
    n: i32,
    m: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller owns all device spans through the final merge.
    unsafe { oktin_qwen4_index_topk(q, pool, complete, scratch, out, n, m, stream) }
}

/// Compute QK, softmax and PV without global score or probability buffers.
///
/// # Safety
/// Supply contiguous BF16 q/output[n,16,256], K/V[context,2,256],
/// i64 rows[n,2051] and u8 valid[n,2051]. Keep disjoint device buffers
/// live on the same device until stream completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_qsa_fused(
    q: *const c_void,
    keys: *const c_void,
    values: *const c_void,
    rows: *const i64,
    valid: *const u8,
    out: *mut c_void,
    n: i32,
    context: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device storage, extents and stream lifetime.
    unsafe { oktin_qwen4_qsa_fused(q, keys, values, rows, valid, out, n, context, stream) }
}

/// Compute indexed Qwen4 attention using the caller's selected rows.
///
/// # Safety
/// Supply contiguous device storage on one stream. Q and output are BF16
/// [n,16,256], K/V BF16 [context,2,256], rows and validity [n,2051].
/// Scratch scores (FP32) and probabilities (BF16) each have n*16*2051
/// elements. Disjoint writable buffers must stay live until completion.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_qsa(
    q: *const c_void,
    keys: *const c_void,
    values: *const c_void,
    rows: *const i64,
    valid: *const u8,
    scores: *mut f32,
    prob: *mut c_void,
    out: *mut c_void,
    n: i32,
    context: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The FFI caller owns the buffers and guarantees their extents.
    unsafe {
        oktin_qwen4_qsa(
            q, keys, values, rows, valid, scores, prob, out, n, context, stream,
        )
    }
}

/// Convolve a strided QKV projection and apply SiLU on the current stream.
///
/// # Safety
/// Keep BF16 x [tokens,8192] with row stride in elements, history [3,8192],
/// weights [4,8192] and disjoint output [tokens,8192] live on the same device.
/// The caller commits history after the kernel on the same stream.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_conv_silu(
    x: *const c_void,
    history: *const c_void,
    weights: *const c_void,
    out: *mut c_void,
    tokens: i32,
    stride: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device extents and stream lifetime.
    unsafe { oktin_qwen4_conv_silu(x, history, weights, out, tokens, stride, stream) }
}

/// Apply RMS normalization, gain and a sigmoid gate to GDN outputs.
///
/// # Safety
/// Keep BF16 y and disjoint out [tokens,32,128], z [tokens,4096] with
/// row stride in elements, and gain [128] live on the same device until done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_norm_gate(
    y: *const c_void,
    z: *const c_void,
    gain: *const c_void,
    out: *mut c_void,
    tokens: i32,
    stride: i32,
    eps: f32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device extents and stream lifetime.
    unsafe { oktin_qwen4_norm_gate(y, z, gain, out, tokens, stride, eps, stream) }
}

/// Compute the four-tap causal depthwise convolution before GDN activation.
///
/// # Safety
/// Keep BF16 padded input [tokens+3,8192], BF16 weights [4,8192] and
/// disjoint FP32 output [tokens,8192] alive on the same device until done.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_conv4(
    padded: *const c_void,
    weights: *const c_void,
    out: *mut f32,
    tokens: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device extents and stream lifetime.
    unsafe { oktin_qwen4_conv4(padded, weights, out, tokens, stream) }
}

/// Enqueue batch-one Gated DeltaNet on the caller's CUDA stream.
///
/// # Safety
/// Provide contiguous BF16 qkv [tokens, 2*heads_k*dim_k + heads_v*dim_v]
/// and out [tokens, heads_v, dim_v], FP32 decay/beta [tokens, heads_v] and
/// mutable state [heads_v, dim_v, dim_k]. Keep these device buffers alive
/// without conflicting accesses until the stream completes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_gdn(
    qkv: *const c_void,
    decay: *const f32,
    beta: *const f32,
    state: *mut f32,
    out: *mut c_void,
    tokens: i32,
    heads_k: i32,
    heads_v: i32,
    dim_k: i32,
    dim_v: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: Arguments and stream are forwarded without conversion.
    unsafe {
        oktin_qwen4_gdn(
            qkv, decay, beta, state, out, tokens, heads_k, heads_v, dim_k, dim_v, stream,
        )
    }
}

/// Verify one to eight inputs with deferred updates of the accepted suffix.
///
/// # Safety
/// Same device buffers as `oktin_q4_gdn`, with disjoint FP32 records
/// [2, 7, heads_v + heads_k * dim_k + heads_v * dim_v] owned by this layer.
/// Keep the two device control integers [write slot, prior accepted count]
/// and records live across replays. Start with count zero. Alternate slots
/// after all layers, with count no larger than the previous block length.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_gdn_replay(
    qkv: *const c_void,
    decay: *const f32,
    beta: *const f32,
    state: *mut f32,
    out: *mut c_void,
    tokens: i32,
    heads_k: i32,
    heads_v: i32,
    dim_k: i32,
    dim_v: i32,
    records: *mut f32,
    control: *const i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: Arguments and stream are forwarded without conversion.
    unsafe {
        oktin_qwen4_gdn_replay(
            qkv, decay, beta, state, out, tokens, heads_k, heads_v, dim_k, dim_v, records, control,
            stream,
        )
    }
}

/// Normalize the hidden channels on the caller's CUDA stream.
///
/// # Safety
/// Supply contiguous BF16 input and output [tokens, count, hidden] and FP32
/// gain [count, hidden] on the stream's device. Keep them live without
/// conflicting accesses until the stream completes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_hc_norm(
    x: *const c_void,
    gain: *const f32,
    out: *mut c_void,
    tokens: i32,
    count: i32,
    hidden: i32,
    eps: f32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device memory and stream validity.
    unsafe { oktin_qwen4_hc_norm(x, gain, out, tokens, count, hidden, eps, stream) }
}

/// Mix the hidden channels on the caller's CUDA stream.
///
/// # Safety
/// Supply contiguous BF16 x and gate [tokens, count, hidden] and output
/// [tokens, hidden] on the stream's device. Keep them live without
/// conflicting accesses until the stream completes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_hc_mix(
    x: *const c_void,
    gate: *const c_void,
    out: *mut c_void,
    tokens: i32,
    count: i32,
    hidden: i32,
    stream: *mut c_void,
) -> i32 {
    // SAFETY: The caller guarantees device memory and stream validity.
    unsafe { oktin_qwen4_hc_mix(x, gate, out, tokens, count, hidden, stream) }
}

/// Return the number of proposed tokens or -1 for invalid buffer metadata.
///
/// # Safety
/// Supply separate host arrays of `len` accepted IDs and `capacity` writable IDs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn oktin_q4_ngram(
    history: *const u32,
    len: usize,
    out: *mut u32,
    capacity: usize,
) -> i32 {
    if !(1..=4096).contains(&len)
        || !(1..=8).contains(&capacity)
        || !valid_span(history, len, size_of::<u32>())
        || !valid_span(out, capacity, size_of::<u32>())
    {
        return -1;
    }
    // SAFETY: The FFI caller supplies the bounded, readable host history.
    let ids = unsafe { std::slice::from_raw_parts(history, len) };
    let mut draft = Vec::with_capacity(capacity);
    oktin_protocol::propose_ngram_draft(ids, 5, 2, capacity, &mut draft);
    let n = draft.len().min(capacity);
    // SAFETY: The caller provides space for at least n output IDs.
    unsafe { ptr::copy_nonoverlapping(draft.as_ptr(), out, n) };
    n as i32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ngram_uses_the_most_recent_suffix_and_respects_output_capacity() {
        let ids = [1, 2, 9, 9, 9, 1, 2, 7, 8, 1, 2];
        let mut out = [0; 8];
        // SAFETY: Invalid sizes and null pointers are rejected before access.
        unsafe {
            assert_eq!(
                oktin_q4_ngram(ids.as_ptr(), ids.len(), out.as_mut_ptr(), 1),
                1
            );
            assert_eq!(&out[..2], &[7, 0]);
            assert_eq!(
                oktin_q4_ngram(ids.as_ptr(), ids.len(), out.as_mut_ptr(), 8),
                2
            );
            assert_eq!(&out[..2], &[7, 8]);
            assert_eq!(oktin_q4_ngram(ids.as_ptr(), 2, out.as_mut_ptr(), 8), 0);
            assert_eq!(oktin_q4_ngram(ids.as_ptr(), 4097, out.as_mut_ptr(), 8), -1);
            assert_eq!(oktin_q4_ngram(ids.as_ptr(), 2, out.as_mut_ptr(), 9), -1);
            assert_eq!(oktin_q4_ngram(ptr::null(), 2, out.as_mut_ptr(), 8), -1);
            assert_eq!(oktin_q4_ngram(ids.as_ptr(), 2, ptr::null_mut(), 8), -1);
        }
    }

    #[test]
    fn contiguous_gate_up_down_descriptors_match_the_cuda_layout() {
        let w = [0u64; 6 * 16];
        let s = [0u8; 6 * 16];
        let gains = [0.5, 1., 2., 3., 4., 5.];
        // SAFETY: Host spans match two experts. Device addresses are never read here.
        let table =
            unsafe { descriptors(16, 16, 2, w.as_ptr().cast(), s.as_ptr(), gains.as_ptr()) }
                .unwrap();
        assert_eq!(table.len(), 2);
        for (i, m) in table
            .iter()
            .flat_map(|e| [&e.gate, &e.up, &e.down])
            .enumerate()
        {
            // SAFETY: Check the fields as consumed by the 64-bit C kernel.
            let p = std::ptr::from_ref(m).cast::<u8>();
            unsafe {
                assert_eq!(
                    p.cast::<*const u8>().read(),
                    w.as_ptr().cast::<u8>().add(i * 128)
                );
                assert_eq!(p.add(8).cast::<*const u8>().read(), s.as_ptr().add(i * 16));
                assert_eq!(p.add(16).cast::<f32>().read(), gains[i]);
            }
        }
    }

    #[test]
    fn invalid_metadata_is_rejected_before_upload() {
        let base = std::ptr::dangling::<u64>().cast::<u8>();
        let gains = [1.0; 6];
        let invalid = [1., 1., 1., 1., 1., f32::NAN];
        // SAFETY: The invalid counts must be rejected before constructing a host slice.
        for (h, n, w, s, g) in [
            (17, 2, base, base, gains.as_ptr()),
            (16, -1, base, base, gains.as_ptr()),
            (16, 4097, base, base, gains.as_ptr()),
            (16, 2, base.wrapping_add(1), base, gains.as_ptr()),
            (16, 2, base, std::ptr::null(), gains.as_ptr()),
            (16, 2, base, base, std::ptr::null()),
            (16, 2, base, base, invalid.as_ptr()),
            (
                16,
                2,
                base,
                std::ptr::without_provenance(usize::MAX),
                gains.as_ptr(),
            ),
        ] {
            assert!(unsafe { descriptors(h, 16, n, w, s, g) }.is_none());
        }
    }
}
