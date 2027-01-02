//! Optional Apple Silicon Metal GPU backend (Unified Memory) for Oktin.
//!
//! Compile on macOS with `--features metal`. Zero extra crates are added to `Cargo.lock`;
//! the Objective-C bridge compiles directly against `-framework Metal -framework Foundation`.

use std::fmt;

pub mod uma;

pub use uma::{
    APPLE_UMA_PAGE_SIZE, MetalDeviceCaps, ResidentPassOp, ResidentPassStep,
    SingleCommandBufferPlan, SwapPressure, UmaBindingPlan, UmaBufferMode, UmaMemoryBudget,
    WIRED_LIMIT_FRACTION, build_single_cmd_decode_plan, plan_uma_binding,
    wired_limit_from_working_set, zeroize_f32_slice,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetalError {
    NotCompiledWithMetal,
    UnsupportedPlatform,
    NoDeviceFound,
    KernelError(i32),
    WiredLimitExceeded { requested: u64, cap: u64 },
}

impl fmt::Display for MetalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotCompiledWithMetal => {
                write!(
                    f,
                    "Oktin was built without '--features metal'. Rebuild on macOS with: cargo build --release -p oktin-daemon --features metal"
                )
            }
            Self::UnsupportedPlatform => {
                write!(f, "Apple Metal backend is only available on macOS")
            }
            Self::NoDeviceFound => write!(f, "no Apple Metal GPU device detected"),
            Self::KernelError(rc) => write!(f, "Metal runtime/kernel error code {rc}"),
            Self::WiredLimitExceeded { requested, cap } => write!(
                f,
                "Metal allocation {requested} B exceeds wired working-set cap {cap} B"
            ),
        }
    }
}

impl std::error::Error for MetalError {}

pub fn is_compiled() -> bool {
    cfg!(all(feature = "metal", target_os = "macos"))
}

#[cfg(all(feature = "metal", target_os = "macos"))]
mod ffi {
    use std::ffi::{c_char, c_void};

    #[repr(C)]
    #[derive(Default)]
    pub struct RawDeviceCaps {
        pub recommended_working_set_bytes: u64,
        pub max_buffer_length: u64,
        pub simd_width: u32,
        pub has_unified_memory: u32,
        pub supports_buffer_barrier: u32,
        pub used_metallib: u32,
    }

    #[repr(C)]
    pub struct RawLayerBuffers {
        pub attn_norm: *const c_void,
        pub q_w: *const c_void,
        pub q_s: *const c_void,
        pub k_w: *const c_void,
        pub k_s: *const c_void,
        pub v_w: *const c_void,
        pub v_s: *const c_void,
        pub o_w: *const c_void,
        pub o_s: *const c_void,
        pub ffn_norm: *const c_void,
        pub gate_w: *const c_void,
        pub gate_s: *const c_void,
        pub up_w: *const c_void,
        pub up_s: *const c_void,
        pub down_w: *const c_void,
        pub down_s: *const c_void,
        pub k_cache: *mut c_void,
        pub v_cache: *mut c_void,
    }

    unsafe extern "C" {
        pub fn oktin_metal_init_with_metallib(
            metallib_path: *const c_char,
            msl_source: *const c_char,
        ) -> i32;
        pub fn oktin_metal_available() -> i32;
        pub fn oktin_metal_recommended_working_set_bytes() -> u64;
        pub fn oktin_metal_has_unified_memory() -> i32;
        pub fn oktin_metal_get_device_caps(out_caps: *mut RawDeviceCaps) -> i32;
        pub fn oktin_metal_wrap_nocopy(
            ptr: *mut c_void,
            byte_len: usize,
            out_zero_copy: *mut i32,
        ) -> *mut c_void;
        pub fn oktin_metal_zeroize_buffer(handle: *mut c_void, byte_len: usize);
        pub fn oktin_metal_buffer_release(handle: *mut c_void);
        pub fn oktin_metal_argmax_2pass_f32(
            logits: *const f32,
            vocab_size: u32,
            out_token_id: *mut u32,
        ) -> i32;
        pub fn oktin_metal_q4_g64_gemm_prefill(
            weight_q4: *const u8,
            scales: *const f32,
            x_batch: *const f32,
            out_batch: *mut f32,
            batch_m: u32,
            out_dim: u32,
            in_dim: u32,
        ) -> i32;
        #[allow(clippy::too_many_arguments)]
        pub fn oktin_metal_dispatch_decode_token(
            embed_table_buf: *const c_void,
            final_norm_buf: *const c_void,
            lm_head_w_buf: *const c_void,
            lm_head_s_buf: *const c_void,
            layers: *const RawLayerBuffers,
            num_layers: u32,
            token_id: u32,
            vocab_size: u32,
            hidden_dim: u32,
            ffn_dim: u32,
            num_heads: u32,
            num_kv_heads: u32,
            head_dim: u32,
            pos: u32,
            rms_eps: f32,
            rope_theta: f32,
            out_token_id: *mut u32,
        ) -> i32;
        pub fn oktin_metal_q4_g64_gemv(
            weight_q4: *const u8,
            scales: *const f32,
            x: *const f32,
            out_y: *mut f32,
            out_dim: u32,
            in_dim: u32,
        ) -> i32;
        pub fn oktin_metal_rmsnorm_f32(
            x: *const f32,
            w: *const f32,
            out_y: *mut f32,
            hidden: u32,
            eps: f32,
        ) -> i32;
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub const MSL_SOURCE: &str = concat!(include_str!("../../../backends/metal/q4_gemv.metal"), "\0");

/// Initializes Metal using an optional precompiled `.metallib`, falling back to
/// runtime `newLibraryWithSource:` compilation when absent or incompatible.
pub fn init_with_metallib(metallib_path: Option<&str>) -> Result<(), MetalError> {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        let c_path = metallib_path.and_then(|p| std::ffi::CString::new(p).ok());
        let path_ptr = c_path.as_ref().map_or(std::ptr::null(), |p| p.as_ptr());
        let rc = unsafe {
            ffi::oktin_metal_init_with_metallib(
                path_ptr,
                MSL_SOURCE.as_ptr() as *const std::ffi::c_char,
            )
        };
        if rc != 0 {
            return Err(MetalError::KernelError(rc));
        }
        Ok(())
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        let _ = metallib_path;
        Err(if cfg!(target_os = "macos") {
            MetalError::NotCompiledWithMetal
        } else {
            MetalError::UnsupportedPlatform
        })
    }
}

pub fn init() -> Result<(), MetalError> {
    init_with_metallib(None)
}

pub fn available() -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        unsafe { ffi::oktin_metal_available() != 0 }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        false
    }
}

pub fn recommended_working_set_bytes() -> u64 {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        unsafe { ffi::oktin_metal_recommended_working_set_bytes() }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        0
    }
}

pub fn has_unified_memory() -> bool {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        unsafe { ffi::oktin_metal_has_unified_memory() != 0 }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        false
    }
}

pub fn device_caps() -> MetalDeviceCaps {
    #[cfg(all(feature = "metal", target_os = "macos"))]
    {
        let mut raw = ffi::RawDeviceCaps::default();
        let rc = unsafe { ffi::oktin_metal_get_device_caps(&mut raw) };
        if rc != 0 {
            return MetalDeviceCaps::default();
        }
        MetalDeviceCaps {
            recommended_working_set_bytes: raw.recommended_working_set_bytes,
            max_buffer_length: raw.max_buffer_length,
            simd_width: raw.simd_width,
            has_unified_memory: raw.has_unified_memory != 0,
            supports_buffer_barrier: raw.supports_buffer_barrier != 0,
            used_metallib: raw.used_metallib != 0,
        }
    }
    #[cfg(not(all(feature = "metal", target_os = "macos")))]
    {
        MetalDeviceCaps::default()
    }
}

/// Owned Metal buffer handle with optional zero-copy UMA backing and ZDR zeroization.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalBufferHandle {
    ptr: *mut std::ffi::c_void,
    pub byte_len: usize,
    pub zero_copy: bool,
    zeroize_on_drop: bool,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
unsafe impl Send for MetalBufferHandle {}
#[cfg(all(feature = "metal", target_os = "macos"))]
unsafe impl Sync for MetalBufferHandle {}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl MetalBufferHandle {
    /// Wraps a host byte slice into Metal, using `newBufferWithBytesNoCopy:` on
    /// `16 KiB`-aligned UMA memory and falling back to a copy otherwise.
    pub fn wrap_host_slice(bytes: &[u8], zeroize_on_drop: bool) -> Result<Self, MetalError> {
        init()?;
        let _plan = plan_uma_binding(bytes.as_ptr(), bytes.len(), has_unified_memory());
        let mut zc: i32 = 0;
        let ptr = unsafe {
            ffi::oktin_metal_wrap_nocopy(
                bytes.as_ptr() as *mut std::ffi::c_void,
                bytes.len(),
                &mut zc,
            )
        };
        if ptr.is_null() {
            return Err(MetalError::KernelError(-5));
        }
        Ok(Self {
            ptr,
            byte_len: bytes.len(),
            zero_copy: zc != 0,
            zeroize_on_drop,
        })
    }

    pub fn as_raw(&self) -> *const std::ffi::c_void {
        self.ptr
    }

    pub fn as_raw_mut(&mut self) -> *mut std::ffi::c_void {
        self.ptr
    }

    pub fn zeroize(&mut self) {
        if !self.ptr.is_null() && self.byte_len > 0 {
            unsafe { ffi::oktin_metal_zeroize_buffer(self.ptr, self.byte_len) };
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl Drop for MetalBufferHandle {
    fn drop(&mut self) {
        if self.zeroize_on_drop {
            self.zeroize();
        }
        if !self.ptr.is_null() {
            unsafe { ffi::oktin_metal_buffer_release(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn argmax_2pass_f32(logits: &[f32]) -> Result<u32, MetalError> {
    init()?;
    let mut out_tok: u32 = 0;
    let rc = unsafe {
        ffi::oktin_metal_argmax_2pass_f32(logits.as_ptr(), logits.len() as u32, &mut out_tok)
    };
    if rc != 0 {
        return Err(MetalError::KernelError(rc));
    }
    Ok(out_tok)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn q4_g64_gemm_prefill(
    packed: &[u8],
    scales: &[f32],
    x_batch: &[f32],
    batch_m: usize,
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, MetalError> {
    init()?;
    let mut out = vec![0.0f32; batch_m * out_dim];
    let rc = unsafe {
        ffi::oktin_metal_q4_g64_gemm_prefill(
            packed.as_ptr(),
            scales.as_ptr(),
            x_batch.as_ptr(),
            out.as_mut_ptr(),
            batch_m as u32,
            out_dim as u32,
            in_dim as u32,
        )
    };
    if rc != 0 {
        return Err(MetalError::KernelError(rc));
    }
    Ok(out)
}

/// Per-layer resident `MTLBuffer` handles for single-command-buffer decode dispatch.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalResidentLayerBuffers<'a> {
    pub attn_norm: &'a MetalBufferHandle,
    pub q_w: &'a MetalBufferHandle,
    pub q_s: &'a MetalBufferHandle,
    pub k_w: &'a MetalBufferHandle,
    pub k_s: &'a MetalBufferHandle,
    pub v_w: &'a MetalBufferHandle,
    pub v_s: &'a MetalBufferHandle,
    pub o_w: &'a MetalBufferHandle,
    pub o_s: &'a MetalBufferHandle,
    pub ffn_norm: &'a MetalBufferHandle,
    pub gate_w: &'a MetalBufferHandle,
    pub gate_s: &'a MetalBufferHandle,
    pub up_w: &'a MetalBufferHandle,
    pub up_s: &'a MetalBufferHandle,
    pub down_w: &'a MetalBufferHandle,
    pub down_s: &'a MetalBufferHandle,
    pub k_cache: &'a mut MetalBufferHandle,
    pub v_cache: &'a mut MetalBufferHandle,
}

/// Parameters for a single-`MTLCommandBuffer` resident decode token pass.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct ResidentDecodeParams {
    pub token_id: u32,
    pub vocab_size: u32,
    pub hidden_dim: u32,
    pub ffn_dim: u32,
    pub num_heads: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub pos: u32,
    pub rms_eps: f32,
    pub rope_theta: f32,
}

/// Dispatches an entire resident decode token across all layers in ONE `MTLCommandBuffer`,
/// returning the greedy argmax token ID and zeroizing transient activation scratch buffers.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn dispatch_decode_token(
    embed_table: &MetalBufferHandle,
    final_norm: &MetalBufferHandle,
    lm_head_w: &MetalBufferHandle,
    lm_head_s: &MetalBufferHandle,
    layers: &mut [MetalResidentLayerBuffers<'_>],
    params: &ResidentDecodeParams,
) -> Result<u32, MetalError> {
    init()?;
    let raw_layers: Vec<ffi::RawLayerBuffers> = layers
        .iter_mut()
        .map(|l| ffi::RawLayerBuffers {
            attn_norm: l.attn_norm.as_raw(),
            q_w: l.q_w.as_raw(),
            q_s: l.q_s.as_raw(),
            k_w: l.k_w.as_raw(),
            k_s: l.k_s.as_raw(),
            v_w: l.v_w.as_raw(),
            v_s: l.v_s.as_raw(),
            o_w: l.o_w.as_raw(),
            o_s: l.o_s.as_raw(),
            ffn_norm: l.ffn_norm.as_raw(),
            gate_w: l.gate_w.as_raw(),
            gate_s: l.gate_s.as_raw(),
            up_w: l.up_w.as_raw(),
            up_s: l.up_s.as_raw(),
            down_w: l.down_w.as_raw(),
            down_s: l.down_s.as_raw(),
            k_cache: l.k_cache.as_raw_mut(),
            v_cache: l.v_cache.as_raw_mut(),
        })
        .collect();
    let mut out_tok: u32 = 0;
    let rc = unsafe {
        ffi::oktin_metal_dispatch_decode_token(
            embed_table.as_raw(),
            final_norm.as_raw(),
            lm_head_w.as_raw(),
            lm_head_s.as_raw(),
            raw_layers.as_ptr(),
            raw_layers.len() as u32,
            params.token_id,
            params.vocab_size,
            params.hidden_dim,
            params.ffn_dim,
            params.num_heads,
            params.num_kv_heads,
            params.head_dim,
            params.pos,
            params.rms_eps,
            params.rope_theta,
            &mut out_tok,
        )
    };
    if rc != 0 {
        return Err(MetalError::KernelError(rc));
    }
    Ok(out_tok)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn q4_g64_gemv(
    packed: &[u8],
    scales: &[f32],
    x: &[f32],
    out_dim: usize,
    in_dim: usize,
) -> Result<Vec<f32>, MetalError> {
    init()?;
    let mut out = vec![0.0f32; out_dim];
    let rc = unsafe {
        ffi::oktin_metal_q4_g64_gemv(
            packed.as_ptr(),
            scales.as_ptr(),
            x.as_ptr(),
            out.as_mut_ptr(),
            out_dim as u32,
            in_dim as u32,
        )
    };
    if rc != 0 {
        return Err(MetalError::KernelError(rc));
    }
    Ok(out)
}

#[cfg(all(feature = "metal", target_os = "macos"))]
pub fn rmsnorm_f32(x: &[f32], w: &[f32], eps: f32) -> Result<Vec<f32>, MetalError> {
    init()?;
    let n = x.len().min(w.len());
    let mut out = vec![0.0f32; n];
    let rc = unsafe {
        ffi::oktin_metal_rmsnorm_f32(x.as_ptr(), w.as_ptr(), out.as_mut_ptr(), n as u32, eps)
    };
    if rc != 0 {
        return Err(MetalError::KernelError(rc));
    }
    Ok(out)
}

/// Resident Q4_G64 weight wrapper for Apple Silicon Unified Memory decode.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalResidentWeight {
    packed: Vec<u8>,
    scales: Vec<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl MetalResidentWeight {
    pub fn upload(packed: Vec<u8>, scales: Vec<f32>, out_dim: usize, in_dim: usize) -> Self {
        Self {
            packed,
            scales,
            out_dim,
            in_dim,
        }
    }

    pub fn gemv(&self, x: &[f32]) -> Result<Vec<f32>, MetalError> {
        q4_g64_gemv(&self.packed, &self.scales, x, self.out_dim, self.in_dim)
    }

    /// Reports whether the packed weight slice satisfies `16 KiB` UMA zero-copy alignment.
    pub fn uma_binding_plan(&self) -> UmaBindingPlan {
        plan_uma_binding(
            self.packed.as_ptr(),
            self.packed.len(),
            has_unified_memory(),
        )
    }
}

/// Full transformer layer weights on Apple Silicon Unified Memory.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalTransformerLayer {
    pub attn_norm: Vec<f32>,
    pub q_w: MetalResidentWeight,
    pub k_w: MetalResidentWeight,
    pub v_w: MetalResidentWeight,
    pub o_w: MetalResidentWeight,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub gate_w: MetalResidentWeight,
    pub up_w: MetalResidentWeight,
    pub down_w: MetalResidentWeight,
}

/// Full autoregressive transformer decoder on Apple Metal implementing `ComputeBackend`.
#[cfg(all(feature = "metal", target_os = "macos"))]
pub struct MetalTransformerModel {
    pub embed_table: Vec<Vec<f32>>,
    pub layers: Vec<MetalTransformerLayer>,
    pub final_norm: Vec<f32>,
    pub lm_head: MetalResidentWeight,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub k_caches: Vec<Vec<f32>>,
    pub v_caches: Vec<Vec<f32>>,
    pub seq_pos: usize,
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl MetalTransformerModel {
    fn kv_geometry(&self) -> Result<oktin_backend::host_kv::KvGeometry, String> {
        oktin_backend::host_kv::KvGeometry::new(
            self.layers.len(),
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
        )
    }

    /// Returns the single-`MTLCommandBuffer` dispatch plan for one decode token.
    pub fn decode_plan(&self) -> SingleCommandBufferPlan {
        let caps = device_caps();
        build_single_cmd_decode_plan(self.layers.len(), caps.supports_buffer_barrier)
    }

    /// Returns the current UMA working-set memory budget snapshot.
    pub fn memory_budget(&self) -> UmaMemoryBudget {
        let mut budget = UmaMemoryBudget::new(recommended_working_set_bytes());
        budget.weights_bytes = self
            .layers
            .iter()
            .flat_map(|l| {
                [
                    &l.q_w, &l.k_w, &l.v_w, &l.o_w, &l.gate_w, &l.up_w, &l.down_w,
                ]
            })
            .chain(std::iter::once(&self.lm_head))
            .map(|w| (w.packed.len() + w.scales.len() * 4) as u64)
            .sum();
        budget.kv_bytes = self
            .k_caches
            .iter()
            .chain(self.v_caches.iter())
            .map(|v| (v.len() * 4) as u64)
            .sum();
        budget
    }

    /// Zeroizes all mutable KV cache slices for `ZdrMode::Strict` request teardown.
    pub fn zeroize_kv_caches(&mut self) {
        for buf in self.k_caches.iter_mut().chain(self.v_caches.iter_mut()) {
            zeroize_f32_slice(buf);
        }
        self.seq_pos = 0;
    }

    pub fn forward_token(&mut self, token_id: u32, pos: usize) -> Result<Vec<f32>, MetalError> {
        let mut h = self
            .embed_table
            .get(token_id as usize)
            .cloned()
            .ok_or(MetalError::KernelError(-1))?;
        let kv_dim = self.num_kv_heads * self.head_dim;
        let seq_len = pos + 1;
        if self.k_caches.len() != self.layers.len() {
            self.k_caches = vec![Vec::new(); self.layers.len()];
            self.v_caches = vec![Vec::new(); self.layers.len()];
        }
        for (li, layer) in self.layers.iter().enumerate() {
            let normed = rmsnorm_f32(&h, &layer.attn_norm, self.rms_eps)?;
            let mut q = layer.q_w.gemv(&normed)?;
            let mut k = layer.k_w.gemv(&normed)?;
            let v = layer.v_w.gemv(&normed)?;
            if let Some(qn) = &layer.q_norm {
                for head in q.chunks_exact_mut(self.head_dim) {
                    let normed_h = rmsnorm_f32(head, qn, self.rms_eps)?;
                    head.copy_from_slice(&normed_h);
                }
            }
            if let Some(kn) = &layer.k_norm {
                for head in k.chunks_exact_mut(self.head_dim) {
                    let normed_h = rmsnorm_f32(head, kn, self.rms_eps)?;
                    head.copy_from_slice(&normed_h);
                }
            }
            oktin_backend::math::rope_apply(
                &mut q,
                self.num_heads,
                self.head_dim,
                pos,
                self.rope_theta,
            );
            oktin_backend::math::rope_apply(
                &mut k,
                self.num_kv_heads,
                self.head_dim,
                pos,
                self.rope_theta,
            );

            let needed = seq_len * kv_dim;
            if self.k_caches[li].len() < needed {
                self.k_caches[li].resize(needed, 0.0);
                self.v_caches[li].resize(needed, 0.0);
            }
            self.k_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&k);
            self.v_caches[li][pos * kv_dim..pos * kv_dim + kv_dim].copy_from_slice(&v);

            let attn = oktin_backend::math::gqa_attention(
                &q,
                &self.k_caches[li],
                &self.v_caches[li],
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                seq_len,
            );
            let o_out = layer.o_w.gemv(&attn)?;
            for (dst, d) in h.iter_mut().zip(o_out.iter()) {
                *dst += *d;
            }

            let ffn_in = rmsnorm_f32(&h, &layer.ffn_norm, self.rms_eps)?;
            let gate = layer.gate_w.gemv(&ffn_in)?;
            let up = layer.up_w.gemv(&ffn_in)?;
            let swi = oktin_backend::math::swiglu_mul(&gate, &up);
            let down = layer.down_w.gemv(&swi)?;
            for (dst, d) in h.iter_mut().zip(down.iter()) {
                *dst += *d;
            }
        }
        let final_h = rmsnorm_f32(&h, &self.final_norm, self.rms_eps)?;
        self.seq_pos = seq_len;
        self.lm_head.gemv(&final_h)
    }
}

#[cfg(all(feature = "metal", target_os = "macos"))]
impl oktin_backend::ComputeBackend for MetalTransformerModel {
    fn backend_name(&self) -> &'static str {
        "metal"
    }

    fn traits(&self) -> oktin_backend::BackendTraits {
        oktin_backend::BackendTraits {
            supports_paged_kv: false,
            supports_resident_decode: true,
            supports_graphs: false,
            preferred_kv_layout: "seq_major",
        }
    }

    fn kv_transfer(&mut self) -> Option<&mut dyn oktin_backend::KvTransfer> {
        Some(self)
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        let mut last = Vec::new();
        for &tok in tokens {
            let pos = self.seq_pos;
            last = self
                .forward_token(tok, pos)
                .map_err(|e| oktin_protocol::EngineError::new("metal", e.to_string()))?;
        }
        Ok(last)
    }

    fn decode_step(
        &mut self,
        token_id: u32,
        pos: usize,
    ) -> Result<Vec<f32>, oktin_protocol::EngineError> {
        self.forward_token(token_id, pos)
            .map_err(|e| oktin_protocol::EngineError::new("metal", e.to_string()))
    }

    fn kv_alloc(&mut self, seq_len: usize) -> Result<usize, oktin_protocol::EngineError> {
        let kv_dim = self.num_kv_heads * self.head_dim;
        let elems = seq_len * kv_dim;
        let kv_bytes = self.layers.len() * elems * 8;
        let budget = self.memory_budget();
        if let Err((requested, cap)) = budget.check_footprint(budget.weights_bytes, kv_bytes as u64)
        {
            return Err(oktin_protocol::EngineError::new(
                "metal",
                MetalError::WiredLimitExceeded { requested, cap }.to_string(),
            ));
        }
        self.k_caches = vec![vec![0.0; elems]; self.layers.len()];
        self.v_caches = vec![vec![0.0; elems]; self.layers.len()];
        Ok(kv_bytes)
    }

    fn trim(&mut self) -> usize {
        let freed: usize = self
            .k_caches
            .iter()
            .chain(self.v_caches.iter())
            .map(|v| v.capacity() * 4)
            .sum();
        self.zeroize_kv_caches();
        self.k_caches.clear();
        self.v_caches.clear();
        freed
    }

    fn stats(&self) -> oktin_backend::BackendStats {
        let active_kv_bytes: u64 = self
            .k_caches
            .iter()
            .chain(self.v_caches.iter())
            .map(|v| (v.len() * 4) as u64)
            .sum();
        let weights_bytes: u64 = self
            .layers
            .iter()
            .flat_map(|l| {
                [
                    &l.q_w, &l.k_w, &l.v_w, &l.o_w, &l.gate_w, &l.up_w, &l.down_w,
                ]
            })
            .chain(std::iter::once(&self.lm_head))
            .map(|w| (w.packed.len() + w.scales.len() * 4) as u64)
            .sum();
        oktin_backend::BackendStats {
            active_kv_bytes,
            weights_bytes,
            gpu_layers: self.layers.len(),
            cpu_layers: 0,
        }
    }
}

// Metal dispatches wait for completion before returning, and these are the
// host vectors read directly by attention, so there is no pending device copy.
#[cfg(all(feature = "metal", target_os = "macos"))]
impl oktin_backend::KvTransfer for MetalTransformerModel {
    fn kv_layout(&self) -> Result<String, String> {
        let norms: String = self
            .layers
            .iter()
            .map(|l| {
                format!(
                    "{}{}",
                    u8::from(l.q_norm.is_some()),
                    u8::from(l.k_norm.is_some())
                )
            })
            .collect();
        Ok(self.kv_geometry()?.layout(
            "metal",
            &format!(
                "rope={:08x}:eps={:08x}:qk_norm={norms}",
                self.rope_theta.to_bits(),
                self.rms_eps.to_bits()
            ),
        ))
    }

    fn kv_block_bytes(&self, block_size: usize) -> Result<usize, String> {
        self.kv_geometry()?.block_bytes(block_size)
    }

    fn export_kv(&mut self, block_size: usize, blocks: &[usize]) -> Result<Vec<u8>, String> {
        self.kv_geometry()?.export_host(
            block_size,
            blocks,
            self.seq_pos,
            &self.k_caches,
            &self.v_caches,
            None,
        )
    }

    fn import_kv(
        &mut self,
        block_size: usize,
        blocks: &[usize],
        bytes: &[u8],
    ) -> Result<(), String> {
        let (keys, values, position) = self
            .kv_geometry()?
            .import_host(block_size, blocks, bytes, None)?;
        self.k_caches = keys;
        self.v_caches = values;
        self.seq_pos = position;
        Ok(())
    }
}

/// Returns honest compile/runtime status for `--device metal` diagnostics.
pub fn backend_status_report() -> String {
    if !cfg!(target_os = "macos") {
        return "Metal: unavailable on this OS (macOS Apple Silicon only)".to_string();
    }
    if !is_compiled() {
        return "Metal: not compiled (rebuild with --features metal on macOS)".to_string();
    }
    if available() {
        format!(
            "Metal: compiled and available ({} MiB recommended working set)",
            recommended_working_set_bytes() / (1024 * 1024)
        )
    } else {
        "Metal: compiled, no Metal GPU device detected".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "metal", target_os = "macos"))]
    fn snapshot_model() -> MetalTransformerModel {
        fn identity(out_dim: usize) -> MetalResidentWeight {
            let mut packed = vec![0x88; out_dim * 32];
            for i in 0..out_dim.min(64) {
                let offset = i * 32 + i / 2;
                packed[offset] = if i % 2 == 0 { 0x89 } else { 0x98 };
            }
            MetalResidentWeight::upload(packed, vec![1.0; out_dim], out_dim, 64)
        }
        let embed_table = (0..4)
            .map(|i| {
                let mut v = vec![0.1; 64];
                v[i] = 1.0 + i as f32;
                v
            })
            .collect();
        let layer = MetalTransformerLayer {
            attn_norm: vec![1.0; 64],
            q_w: identity(64),
            k_w: identity(64),
            v_w: identity(64),
            o_w: identity(64),
            q_norm: None,
            k_norm: None,
            ffn_norm: vec![1.0; 64],
            gate_w: identity(64),
            up_w: identity(64),
            down_w: identity(64),
        };
        MetalTransformerModel {
            embed_table,
            layers: vec![layer],
            final_norm: vec![1.0; 64],
            lm_head: identity(4),
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 64,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            k_caches: vec![],
            v_caches: vec![],
            seq_pos: 0,
        }
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_snapshot_preserves_prefix_and_rejects_bad_input() {
        use oktin_backend::{ComputeBackend, KvTransfer};
        let mut source = snapshot_model();
        source.k_caches = vec![(0..128).map(|v| v as f32).collect()];
        source.v_caches = vec![(0..128).map(|v| -(v as f32)).collect()];
        source.seq_pos = 2;
        let bytes = source.export_kv(2, &[0]).unwrap();
        let mut target = snapshot_model();
        target
            .kv_transfer()
            .unwrap()
            .import_kv(2, &[0], &bytes)
            .unwrap();
        assert_eq!(target.seq_pos, 2);
        assert_eq!(target.k_caches, source.k_caches);
        assert_eq!(target.v_caches, source.v_caches);
        assert!(
            target
                .import_kv(2, &[0], &bytes[..bytes.len() - 1])
                .is_err()
        );
        assert_eq!(target.seq_pos, 2);
        assert_eq!(target.k_caches, source.k_caches);
        target.import_kv(2, &[], &[]).unwrap();
        assert_eq!(target.seq_pos, 0);
    }

    #[cfg(all(feature = "metal", target_os = "macos"))]
    #[test]
    fn metal_restored_prefix_continues_prefill_and_decode() {
        use oktin_backend::{ComputeBackend, KvTransfer};
        if !available() {
            return;
        }
        let mut uninterrupted = snapshot_model();
        uninterrupted.prefill(&[0, 1]).unwrap();
        let bytes = uninterrupted.export_kv(2, &[0]).unwrap();
        let expected = uninterrupted.prefill(&[2]).unwrap();
        let expected_decode = uninterrupted.decode_step(3, 3).unwrap();
        let mut restored = snapshot_model();
        restored.import_kv(2, &[0], &bytes).unwrap();
        let actual = restored.prefill(&[2]).unwrap();
        let actual_decode = restored.decode_step(3, 3).unwrap();
        assert_eq!(restored.seq_pos, 4);
        assert_eq!(expected.len(), actual.len());
        for (a, b) in expected
            .iter()
            .zip(&actual)
            .chain(expected_decode.iter().zip(&actual_decode))
        {
            assert!((a - b).abs() < 1e-5, "{a} != {b}");
        }
    }

    #[test]
    fn test_metal_feature_gate_honest_reporting() {
        if !is_compiled() {
            assert!(!available());
            assert!(init().is_err());
        }
        assert!(backend_status_report().contains("Metal"));
    }

    #[test]
    fn test_metal_18op_parity_oracle() {
        let reports = oktin_backend::parity::run_reference_18op_oracle();
        assert_eq!(reports.len(), 18);
        assert!(reports.iter().all(|r| r.passed));
    }

    #[test]
    fn test_metal_msl_kernel_symbol_parity() {
        let src = include_str!("../../../backends/metal/q4_gemv.metal");
        let required_kernels = [
            "q4_g64_gemv",
            "bf16_gemv",
            "rmsnorm_f32",
            "rope_apply_f32",
            "swiglu_silu_mul_f32",
            "add_inplace_f32",
            "gqa_attention_kv_f32",
            "embed_lookup_f32",
            "residual_add_rmsnorm_f32",
            "quantize_act_q8",
            "gemm_prefill_q4",
            "qkv_proj_fused_q4",
            "kv_append_f32",
            "attention_prefill_f32",
            "mla_absorb_kv_f32",
            "moe_route_gather_f32",
            "rep_penalty_f32",
            "argmax_sample_f32",
            "fa_vec_decode_f32",
            "argmax_stage1_f32",
            "argmax_stage2_f32",
        ];
        for sym in required_kernels {
            assert!(
                src.contains(sym),
                "missing MSL kernel '{sym}' in backends/metal/q4_gemv.metal"
            );
        }
    }

    #[test]
    fn test_uma_alignment_and_zero_copy_plan() {
        let aligned_ptr = (APPLE_UMA_PAGE_SIZE * 4) as *const u8;
        let plan = plan_uma_binding(aligned_ptr, 1234, true);
        assert_eq!(plan.mode, UmaBufferMode::ZeroCopyNoCopy);
        assert_eq!(plan.aligned_len, APPLE_UMA_PAGE_SIZE);
        assert_eq!(plan.reason, "uma_16kib_zero_copy");

        let unaligned_ptr = (APPLE_UMA_PAGE_SIZE * 4 + 64) as *const u8;
        let plan_u = plan_uma_binding(unaligned_ptr, 1234, true);
        assert_eq!(plan_u.mode, UmaBufferMode::CopiedFallback);
        assert_eq!(plan_u.reason, "pointer_not_16kib_aligned");

        let plan_non_uma = plan_uma_binding(aligned_ptr, 1234, false);
        assert_eq!(plan_non_uma.mode, UmaBufferMode::CopiedFallback);
        assert_eq!(plan_non_uma.reason, "non_unified_memory_device");

        let plan_empty = plan_uma_binding(aligned_ptr, 0, true);
        assert_eq!(plan_empty.mode, UmaBufferMode::CopiedFallback);
        assert_eq!(plan_empty.reason, "empty_or_null_buffer");
    }

    #[test]
    fn test_wired_limit_and_swap_pressure_budget() {
        let sixteen_gib = 16u64 * 1024 * 1024 * 1024;
        assert_eq!(
            wired_limit_from_working_set(sixteen_gib),
            12u64 * 1024 * 1024 * 1024
        );
        let mut budget = UmaMemoryBudget::new(sixteen_gib);
        budget.weights_bytes = 8u64 * 1024 * 1024 * 1024;
        budget.kv_bytes = 2u64 * 1024 * 1024 * 1024;
        assert!(budget.can_fit(1024));
        assert!(!budget.can_fit(3u64 * 1024 * 1024 * 1024));
        assert!(
            budget
                .check_footprint(budget.weights_bytes, 4u64 * 1024 * 1024 * 1024)
                .is_ok()
        );
        assert!(
            budget
                .check_footprint(budget.weights_bytes, 5u64 * 1024 * 1024 * 1024)
                .is_err()
        );

        assert_eq!(budget.record_swap_delta(0, 1024), SwapPressure::Nominal);
        assert_eq!(
            budget.record_swap_delta(0, 64 * 1024 * 1024),
            SwapPressure::Elevated
        );
        assert_eq!(
            budget.record_swap_delta(0, 256 * 1024 * 1024),
            SwapPressure::Critical
        );

        let unknown = UmaMemoryBudget::new(0);
        assert!(unknown.can_fit(u64::MAX / 2));
        assert!(unknown.check_footprint(1024, 1024).is_ok());
    }

    #[test]
    fn test_single_command_buffer_decode_plan_and_msl_symbols() {
        let src = include_str!("../../../backends/metal/q4_gemv.metal");
        let plan = build_single_cmd_decode_plan(4, true);
        assert_eq!(plan.command_buffer_count, 1);
        assert_eq!(plan.num_layers, 4);
        assert_eq!(plan.steps.first().unwrap().op, ResidentPassOp::EmbedLookup);
        assert!(!plan.steps.first().unwrap().barrier_before);
        assert_eq!(plan.steps.last().unwrap().op, ResidentPassOp::ArgmaxStage2);
        assert!(plan.steps.iter().any(|s| s.barrier_before));
        for step in &plan.steps {
            let name = step.op.msl_kernel_name();
            assert!(
                src.contains(name),
                "plan kernel '{name}' missing from q4_gemv.metal"
            );
        }

        let no_barrier = build_single_cmd_decode_plan(2, false);
        assert!(no_barrier.steps.iter().all(|s| !s.barrier_before));
    }

    #[test]
    fn test_zdr_zeroize_f32_slice() {
        let mut buf = vec![1.5f32, -2.25, 42.0, std::f32::consts::PI];
        zeroize_f32_slice(&mut buf);
        assert!(buf.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn test_non_macos_device_caps_and_metallib_fallback() {
        let caps = device_caps();
        if !is_compiled() {
            assert_eq!(caps, MetalDeviceCaps::default());
            assert!(!has_unified_memory());
            assert!(init_with_metallib(Some("/nonexistent.metallib")).is_err());
        }
    }
}
