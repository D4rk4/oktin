//! Portable Apple Silicon Unified Memory (UMA) alignment, working-set budget,
//! swap-pressure tracking, single-command-buffer decode scheduling, and ZDR zeroization.
//!
//! Compiled on all targets so host unit tests verify every invariant without requiring
//! physical Apple Silicon hardware.

use std::sync::atomic::{Ordering, compiler_fence};

/// Apple Silicon VM page size (16 KiB) required by `newBufferWithBytesNoCopy:`.
pub const APPLE_UMA_PAGE_SIZE: usize = 16_384;

/// Maximum fraction of `recommendedMaxWorkingSetSize` reserved for weights + KV
/// to leave headroom for macOS window server / wired-memory OOM killer.
pub const WIRED_LIMIT_FRACTION: f64 = 0.75;

/// Hardware capability snapshot reported by `MTLDevice`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MetalDeviceCaps {
    pub recommended_working_set_bytes: u64,
    pub max_buffer_length: u64,
    pub simd_width: u32,
    pub has_unified_memory: bool,
    pub supports_buffer_barrier: bool,
    pub used_metallib: bool,
}

impl MetalDeviceCaps {
    /// Returns the safe wired-memory ceiling (`0.75 * recommendedMaxWorkingSetSize`).
    pub fn wired_limit_bytes(&self) -> u64 {
        wired_limit_from_working_set(self.recommended_working_set_bytes)
    }
}

/// Strategy selected for binding a host weight slice into Metal memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UmaBufferMode {
    /// Zero-copy `newBufferWithBytesNoCopy:` on `16 KiB`-aligned UMA memory.
    ZeroCopyNoCopy,
    /// Fallback copy into an `MTLBuffer` when pointer is unaligned or non-UMA.
    CopiedFallback,
}

/// Outcome of planning a Metal weight binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UmaBindingPlan {
    pub ptr_addr: usize,
    pub byte_len: usize,
    pub aligned_len: usize,
    pub mode: UmaBufferMode,
    pub reason: &'static str,
}

/// Rounds `len` up to the next multiple of `APPLE_UMA_PAGE_SIZE` (returns `None` on overflow).
pub fn align_up_uma_page(len: usize) -> Option<usize> {
    let rem = len % APPLE_UMA_PAGE_SIZE;
    if rem == 0 {
        Some(len)
    } else {
        len.checked_add(APPLE_UMA_PAGE_SIZE - rem)
    }
}

/// Determines whether a host pointer/length slice can be mapped zero-copy via
/// `newBufferWithBytesNoCopy:` on Apple Silicon UMA or must fall back to a copy.
pub fn plan_uma_binding(ptr: *const u8, len: usize, has_unified_memory: bool) -> UmaBindingPlan {
    let ptr_addr = ptr as usize;
    let aligned_len = align_up_uma_page(len).unwrap_or(0);
    if len == 0 || ptr.is_null() {
        return UmaBindingPlan {
            ptr_addr,
            byte_len: len,
            aligned_len: 0,
            mode: UmaBufferMode::CopiedFallback,
            reason: "empty_or_null_buffer",
        };
    }
    if !has_unified_memory {
        return UmaBindingPlan {
            ptr_addr,
            byte_len: len,
            aligned_len,
            mode: UmaBufferMode::CopiedFallback,
            reason: "non_unified_memory_device",
        };
    }
    if !ptr_addr.is_multiple_of(APPLE_UMA_PAGE_SIZE) {
        return UmaBindingPlan {
            ptr_addr,
            byte_len: len,
            aligned_len,
            mode: UmaBufferMode::CopiedFallback,
            reason: "pointer_not_16kib_aligned",
        };
    }
    if aligned_len == 0 {
        return UmaBindingPlan {
            ptr_addr,
            byte_len: len,
            aligned_len: 0,
            mode: UmaBufferMode::CopiedFallback,
            reason: "aligned_length_overflow",
        };
    }
    UmaBindingPlan {
        ptr_addr,
        byte_len: len,
        aligned_len,
        mode: UmaBufferMode::ZeroCopyNoCopy,
        reason: "uma_16kib_zero_copy",
    }
}

/// Computes `floor(0.75 * recommended_working_set_bytes)` without floating-point overflow.
pub fn wired_limit_from_working_set(recommended_working_set_bytes: u64) -> u64 {
    // 3/4 in integer math avoids precision drift for very large values.
    (recommended_working_set_bytes / 4)
        .saturating_mul(3)
        .saturating_add(((recommended_working_set_bytes % 4) * 3) / 4)
}

/// Swap-pressure classification derived from swap-usage deltas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SwapPressure {
    /// No meaningful swap growth since the last sample.
    Nominal,
    /// Moderate swap growth (>= 64 MiB): warn and avoid growing KV.
    Elevated,
    /// Heavy swap growth (>= 256 MiB): trigger trim / reject new allocations.
    Critical,
}

const SWAP_ELEVATED_DELTA_BYTES: u64 = 64 * 1024 * 1024;
const SWAP_CRITICAL_DELTA_BYTES: u64 = 256 * 1024 * 1024;

/// Tracks macOS `recommendedMaxWorkingSetSize` / `wired_limit` and swap pressure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UmaMemoryBudget {
    pub recommended_working_set_bytes: u64,
    pub wired_cap_bytes: u64,
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub last_swap_delta_bytes: u64,
}

impl UmaMemoryBudget {
    pub fn new(recommended_working_set_bytes: u64) -> Self {
        Self {
            recommended_working_set_bytes,
            wired_cap_bytes: wired_limit_from_working_set(recommended_working_set_bytes),
            weights_bytes: 0,
            kv_bytes: 0,
            last_swap_delta_bytes: 0,
        }
    }

    pub fn used_bytes(&self) -> u64 {
        self.weights_bytes.saturating_add(self.kv_bytes)
    }

    /// Returns `true` when `weights + kv + additional <= wired_cap_bytes`.
    /// When `wired_cap_bytes == 0` (unknown/non-macOS host), the check permits
    /// allocation so host fallback tests continue to function.
    pub fn can_fit(&self, additional_bytes: u64) -> bool {
        if self.wired_cap_bytes == 0 {
            return true;
        }
        self.used_bytes().saturating_add(additional_bytes) <= self.wired_cap_bytes
    }

    /// Validates a prospective `(weights_bytes, kv_bytes)` footprint against the wired limit.
    pub fn check_footprint(&self, weights_bytes: u64, kv_bytes: u64) -> Result<(), (u64, u64)> {
        if self.wired_cap_bytes == 0 {
            return Ok(());
        }
        let requested = weights_bytes.saturating_add(kv_bytes);
        if requested > self.wired_cap_bytes {
            Err((requested, self.wired_cap_bytes))
        } else {
            Ok(())
        }
    }

    /// Updates swap delta telemetry and returns the pressure level.
    pub fn record_swap_delta(
        &mut self,
        prev_swap_bytes: u64,
        curr_swap_bytes: u64,
    ) -> SwapPressure {
        let delta = curr_swap_bytes.saturating_sub(prev_swap_bytes);
        self.last_swap_delta_bytes = delta;
        if delta >= SWAP_CRITICAL_DELTA_BYTES {
            SwapPressure::Critical
        } else if delta >= SWAP_ELEVATED_DELTA_BYTES {
            SwapPressure::Elevated
        } else {
            SwapPressure::Nominal
        }
    }
}

/// Kernel op kinds encoded into a single `MTLCommandBuffer` per decode token.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidentPassOp {
    EmbedLookup,
    RmsNorm,
    Q4GemvQ,
    Q4GemvK,
    Q4GemvV,
    RopeApply,
    KvAppend,
    FaVecDecode,
    Q4GemvO,
    ResidualAddRmsNorm,
    Q4GemvGate,
    Q4GemvUp,
    SwiGluFused,
    Q4GemvDown,
    ResidualAdd,
    FinalRmsNorm,
    Q4GemvLmHead,
    ArgmaxStage1,
    ArgmaxStage2,
}

impl ResidentPassOp {
    /// Corresponding MSL kernel function name in `backends/metal/q4_gemv.metal`.
    pub fn msl_kernel_name(self) -> &'static str {
        match self {
            Self::EmbedLookup => "embed_lookup_f32",
            Self::RmsNorm | Self::FinalRmsNorm => "rmsnorm_f32",
            Self::Q4GemvQ
            | Self::Q4GemvK
            | Self::Q4GemvV
            | Self::Q4GemvO
            | Self::Q4GemvGate
            | Self::Q4GemvUp
            | Self::Q4GemvDown
            | Self::Q4GemvLmHead => "q4_g64_gemv",
            Self::RopeApply => "rope_apply_f32",
            Self::KvAppend => "kv_append_f32",
            Self::FaVecDecode => "fa_vec_decode_f32",
            Self::ResidualAddRmsNorm => "residual_add_rmsnorm_f32",
            Self::SwiGluFused => "swiglu_silu_mul_f32",
            Self::ResidualAdd => "add_inplace_f32",
            Self::ArgmaxStage1 => "argmax_stage1_f32",
            Self::ArgmaxStage2 => "argmax_stage2_f32",
        }
    }
}

/// One dispatched step inside the single-command-buffer compute encoder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentPassStep {
    pub op: ResidentPassOp,
    pub layer_idx: Option<usize>,
    /// True when a buffer memory barrier (`MTLBarrierScopeBuffers`) must precede this op.
    pub barrier_before: bool,
}

/// Ordered schedule of ops for a single decode token executed in 1 `MTLCommandBuffer`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SingleCommandBufferPlan {
    pub num_layers: usize,
    pub steps: Vec<ResidentPassStep>,
    pub command_buffer_count: usize,
}

/// Builds the single-`MTLCommandBuffer` dispatch schedule for `num_layers` transformer layers.
pub fn build_single_cmd_decode_plan(
    num_layers: usize,
    supports_buffer_barrier: bool,
) -> SingleCommandBufferPlan {
    let mut steps = Vec::with_capacity(4 + num_layers * 14);
    let push = |out: &mut Vec<ResidentPassStep>,
                op: ResidentPassOp,
                layer_idx: Option<usize>,
                dependent: bool| {
        out.push(ResidentPassStep {
            op,
            layer_idx,
            barrier_before: supports_buffer_barrier && dependent,
        });
    };

    push(&mut steps, ResidentPassOp::EmbedLookup, None, false);
    for li in 0..num_layers {
        push(&mut steps, ResidentPassOp::RmsNorm, Some(li), true);
        push(&mut steps, ResidentPassOp::Q4GemvQ, Some(li), true);
        push(&mut steps, ResidentPassOp::Q4GemvK, Some(li), false);
        push(&mut steps, ResidentPassOp::Q4GemvV, Some(li), false);
        push(&mut steps, ResidentPassOp::RopeApply, Some(li), true);
        push(&mut steps, ResidentPassOp::KvAppend, Some(li), true);
        push(&mut steps, ResidentPassOp::FaVecDecode, Some(li), true);
        push(&mut steps, ResidentPassOp::Q4GemvO, Some(li), true);
        push(
            &mut steps,
            ResidentPassOp::ResidualAddRmsNorm,
            Some(li),
            true,
        );
        push(&mut steps, ResidentPassOp::Q4GemvGate, Some(li), true);
        push(&mut steps, ResidentPassOp::Q4GemvUp, Some(li), false);
        push(&mut steps, ResidentPassOp::SwiGluFused, Some(li), true);
        push(&mut steps, ResidentPassOp::Q4GemvDown, Some(li), true);
        push(&mut steps, ResidentPassOp::ResidualAdd, Some(li), true);
    }
    push(&mut steps, ResidentPassOp::FinalRmsNorm, None, true);
    push(&mut steps, ResidentPassOp::Q4GemvLmHead, None, true);
    push(&mut steps, ResidentPassOp::ArgmaxStage1, None, true);
    push(&mut steps, ResidentPassOp::ArgmaxStage2, None, true);

    SingleCommandBufferPlan {
        num_layers,
        steps,
        command_buffer_count: 1,
    }
}

/// Volatile zeroization of an `f32` buffer for `ZdrMode::Strict` request cleanup.
pub fn zeroize_f32_slice(buf: &mut [f32]) {
    let ptr = buf.as_mut_ptr();
    for i in 0..buf.len() {
        // SAFETY: `i < buf.len()` and `buf` is uniquely borrowed.
        unsafe {
            std::ptr::write_volatile(ptr.add(i), 0.0f32);
        }
    }
    compiler_fence(Ordering::SeqCst);
}
