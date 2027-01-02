#[cfg(feature = "cuda")]
use super::ffi::*;
#[cfg(feature = "cuda")]
use super::*;
#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
use std::sync::OnceLock;

#[cfg(feature = "cuda")]
impl ResidentCudaEngine {
    /// True batched GPU prefill: reads every layer's weights ONCE per chunk (up to `256`, or `512` on `sm_80+` when VRAM permits).
    pub(super) fn prefill_batch_gpu(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<u32, CudaError> {
        Ok(self
            .prefill_batch_gpu_cancellable(tokens, start_pos, &mut || false)?
            .unwrap_or(0))
    }

    /// Batched GPU prefill that checks `is_cancelled()` between chunks so long prompts abort
    /// cleanly on Ctrl+C / SSE disconnect without reallocating `PrefillScratch`.
    pub(super) fn prefill_batch_gpu_cancellable(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        is_cancelled: &mut dyn FnMut() -> bool,
    ) -> Result<Option<u32>, CudaError> {
        self.prefill_batch_gpu_inner(tokens, start_pos, is_cancelled, None, None)
    }

    /// Runs a full GPU/Hybrid forward pass and returns final-normed hidden states `[tokens.len(), hidden]`.
    pub fn forward_hidden_all(&mut self, tokens: &[u32]) -> Result<Vec<f32>, CudaError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if tokens.len() > self.cfg.max_seq {
            return Err(CudaError::KernelError(-1));
        }
        self.ensure_kv_allocated()?;
        self.clear_kv();
        let mut out_hidden = Vec::with_capacity(tokens.len().saturating_mul(self.cfg.hidden));
        let res =
            self.prefill_batch_gpu_inner(tokens, 0, &mut || false, Some(&mut out_hidden), None);
        oktin_protocol::zeroize_f32(&mut self.host_hidden_scratch);
        self.clear_kv();
        res?;
        Ok(out_hidden)
    }

    /// Computes a dense pooled embedding vector on GPU (or Hybrid GPU+CPU).
    pub fn embed(
        &mut self,
        tokens: &[u32],
        pooling: oktin_protocol::PoolingMode,
        normalize: bool,
    ) -> Result<Vec<f32>, CudaError> {
        if tokens.is_empty() {
            return Ok(vec![0.0f32; self.cfg.hidden]);
        }
        let mut hidden = self.forward_hidden_all(tokens)?;
        let seq_len = hidden.len() / self.cfg.hidden.max(1);
        if seq_len == 0 {
            oktin_protocol::zeroize_f32(&mut hidden);
            return Err(CudaError::KernelError(-1));
        }
        let pooled = oktin_backend::math::pool_hidden_states(
            &hidden,
            seq_len,
            self.cfg.hidden,
            pooling,
            normalize,
        );
        oktin_protocol::zeroize_f32(&mut hidden);
        Ok(pooled)
    }

    /// Computes sequence classification / reward / reranker logits using `score_head`.
    pub fn classify_or_score(&mut self, tokens: &[u32]) -> Result<Vec<f32>, CudaError> {
        let out_dim = match self.score_head.as_ref() {
            Some((_, d)) if *d > 0 => *d,
            _ => return Err(CudaError::KernelError(-2)),
        };
        let mut hidden = self.forward_hidden_all(tokens)?;
        let h = self.cfg.hidden;
        if hidden.len() < h {
            oktin_protocol::zeroize_f32(&mut hidden);
            return Err(CudaError::KernelError(-1));
        }
        let last_start = hidden.len() - h;
        let result = (|| -> Result<Vec<f32>, CudaError> {
            let last_bytes = unsafe {
                std::slice::from_raw_parts(hidden[last_start..].as_ptr() as *const u8, h * 4)
            };
            let d_out = DeviceBuf::alloc(out_dim * 4)?;
            let mut scores = vec![0.0f32; out_dim];
            let chk = |rc: i32| {
                if rc == 0 {
                    Ok(())
                } else {
                    Err(CudaError::KernelError(rc))
                }
            };
            let run_res = unsafe {
                chk(oktin_cuda_memcpy_h2d_async(
                    self.d_normed.as_ptr(),
                    last_bytes.as_ptr() as *const c_void,
                    h * 4,
                    self.decode_stream,
                ))
                .and_then(|()| {
                    let Some((ref score_w, _)) = self.score_head else {
                        return Err(CudaError::KernelError(-2));
                    };
                    chk(score_w.gemv(
                        self.d_normed.as_f32_ptr(),
                        d_out.as_f32_ptr(),
                        out_dim as i32,
                        h as i32,
                    ))
                })
                .and_then(|()| {
                    chk(oktin_cuda_memcpy_d2h_async(
                        scores.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr(),
                        out_dim * 4,
                        self.decode_stream,
                    ))
                })
            };
            // Always synchronize before `d_out` drops so async kernels never hit freed VRAM.
            let sync_rc = unsafe { oktin_cuda_stream_sync(self.decode_stream) };
            run_res?;
            chk(sync_rc)?;
            Ok(scores)
        })();
        oktin_protocol::zeroize_f32(&mut hidden);
        result
    }

    /// (new captures, replays) for multimodal decoder prefill only.
    pub fn visual_graph_stats(&self) -> (usize, usize) {
        (self.visual_graphs.captures, self.visual_graphs.hits)
    }

    /// Optional gate/up scale layout for dense visual prefill. The original
    /// weights stay usable for short suffixes and single-token decoding.
    pub fn prepare_visual_ffn(&mut self) -> Result<bool, CudaError> {
        if !self.ffn_scales.is_empty() {
            return Ok(true);
        }
        let (n, k) = (self.cfg.inter_dim, self.cfg.hidden);
        if n == 0
            || k == 0
            || n > 65535 * 64
            || k > 16384
            || !n.is_multiple_of(64)
            || !k.is_multiple_of(64)
            || self.cpu_layer_count() != 0
            || unsafe { oktin_fused_ffn_supported() } == 0
        {
            return Ok(false);
        }
        let bytes = n * (k / 64) * 4;
        let need = bytes
            .saturating_mul(self.layers.len())
            .saturating_add(2 << 30)
            .saturating_add(super::buffers::prefill_scratch_bytes(&self.cfg, 1152));
        if super::cuda_current_device_free_vram_bytes().unwrap_or(0) < need as u64 {
            return Ok(false);
        }
        let mut packed = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let (Some((_, gs)), Some((_, us))) = (layer.gate_w.q4_ptrs(), layer.up_w.q4_ptrs())
            else {
                return Ok(false);
            };
            if ![&layer.down_w, &layer.up_w, &layer.gate_w]
                .into_iter()
                .all(|w| {
                    matches!(w,
                DeviceWeight::Q4{data,scales} if data.bytes()==n*k/2 && scales.bytes()==bytes/2)
                })
            {
                return Ok(false);
            }
            let buf = DeviceBuf::alloc(bytes)?;
            // SAFETY: layer K and N are multiples of 64. One 16-bit scale
            // per group in each of two matrices, packed into a separate plane.
            let rc = unsafe {
                oktin_pack_ffn_scales(gs, us, buf.as_ptr(), n as i32, k as i32, self.decode_stream)
            };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
            packed.push(buf);
        }
        let rc = unsafe { oktin_cuda_stream_sync(self.decode_stream) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        self.visual_graphs.clear();
        self.ffn_scales = packed;
        Ok(true)
    }

    /// Qwen3-VL image plane followed by three DeepStack planes, all FP32.
    pub fn prefill_qwen3_vl(
        &mut self,
        tokens: &[u32],
        image_start: usize,
        gh: usize,
        gw: usize,
        planes: &DeviceBuf,
        reuse_image_prefix: bool,
    ) -> Result<u32, CudaError> {
        if self.cfg.head_dim != 128
            || self.cfg.hidden == 0
            || self.cfg.hidden > 16384
            || self.kv_quant != oktin_protocol::KvMode::Bf16
            || self.cpu_layer_count() != 0
            || tokens.len() >= self.cfg.max_seq
            || gh == 0
            || gw == 0
            || gh > 512
            || gw > 512
            || gh * gw > 4096
            || image_start > tokens.len()
            || image_start + gh * gw >= tokens.len()
            || planes.bytes() < 4 * gh * gw * self.cfg.hidden * 4
        {
            return Err(CudaError::KernelError(-1));
        }
        // A cache hit is valid only for identical frame bytes and prefix IDs.
        // Never skip the visual pass after a KV trim.
        let skip = if reuse_image_prefix && self.k_caches.len() == self.layers.len() {
            image_start + gh * gw
        } else {
            0
        };
        self.ensure_kv_allocated()?;
        self.clear_kv();
        self.prefill_batch_gpu_inner(
            &tokens[skip..],
            skip,
            &mut || false,
            None,
            Some((image_start, gh, gw, planes)),
        )?
        .ok_or(CudaError::KernelError(-1))
    }

    fn prefill_batch_gpu_inner(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        is_cancelled: &mut dyn FnMut() -> bool,
        mut hidden_sink: Option<&mut Vec<f32>>,
        image: Option<(usize, usize, usize, &DeviceBuf)>,
    ) -> Result<Option<u32>, CudaError> {
        const PREFILL_CHUNK: usize = 256;
        let (img_start, gh, gw) = image.map_or((0, 0, 0), |(a, b, c, _)| (a, b, c));
        let chk = |rc: i32| {
            if rc == 0 {
                Ok(())
            } else {
                Err(CudaError::KernelError(rc))
            }
        };
        if self.decode_stream.is_null() {
            unsafe {
                chk(oktin_cuda_stream_create(&mut self.decode_stream))?;
            }
        }
        unsafe {
            oktin_cuda_set_active_stream(self.decode_stream);
        }
        let cfg = &self.cfg;
        let scale = 1.0f32 / (cfg.head_dim as f32).sqrt();
        let total = tokens.len().min(cfg.max_seq.saturating_sub(start_pos));
        if total == 0 {
            return Ok(Some(0));
        }
        let is_sm75_plus = super::cuda_sm_version()
            .map(|(maj, min)| maj * 10 + min >= 75)
            .unwrap_or(false);
        let is_sm80_plus = super::cuda_sm_version()
            .map(|(maj, _)| maj >= 8)
            .unwrap_or(false);
        static PREFILL_CHUNK_ENV: OnceLock<Option<usize>> = OnceLock::new();
        let env_chunk = *PREFILL_CHUNK_ENV.get_or_init(|| {
            std::env::var("OKTIN_PREFILL_CHUNK")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&v| v > 0)
                .map(|v| v.clamp(8, 1024))
        });
        let max_prefill_chunk = if let Some(forced) = env_chunk {
            forced
        } else if is_sm80_plus {
            // Restrict chunk=512 to mid/high-end sm_80+ GPUs (>=40 SMs and >=12 GiB VRAM)
            // so compact laptop/entry GPUs (e.g. RTX 3050 16 SMs / 4 GiB, 2 MB L2) keep
            // the 256-token scratch footprint and avoid unnecessary thermal bursts.
            const MIN_SM_FOR_CHUNK_512: i32 = 40;
            const MIN_VRAM_FOR_CHUNK_512: usize = 12 * 1024 * 1024 * 1024;
            let sm_count = unsafe { oktin_cuda_sm_count() };
            let need_512 =
                super::buffers::prefill_scratch_bytes(cfg, 512).saturating_add(256 * 1024 * 1024);
            let mut cur_dev: i32 = 0;
            let mut free_b: usize = 0;
            let mut total_b: usize = 0;
            // Require >= 4 GiB free VRAM headroom above the 512-token scratch buffer
            // so BF16 models on 16-24 GiB GPUs (e.g. L4 Qwen3-8B BF16) keep chunk=256
            // instead of spiking peak VRAM, while Q4 keeps chunk=512.
            const MIN_FREE_HEADROOM_FOR_512: usize = 4 * 1024 * 1024 * 1024;
            let queried = sm_count >= MIN_SM_FOR_CHUNK_512
                && unsafe {
                    oktin_cuda_get_device(&mut cur_dev) == 0
                        && oktin_cuda_mem_info_device(cur_dev, &mut free_b, &mut total_b) == 0
                }
                && total_b >= MIN_VRAM_FOR_CHUNK_512;
            // Keep at least 2 GiB available for other GPU clients. A cached
            // suffix needs no additional work buffers.
            let visual_rows = total.min(1152).next_multiple_of(64);
            if queried
                && image.is_some()
                && start_pos == 0
                && total >= 512
                && free_b
                    >= super::buffers::prefill_scratch_bytes(cfg, visual_rows)
                        .saturating_add(2 << 30)
            {
                visual_rows
            } else if queried && free_b >= need_512.saturating_add(MIN_FREE_HEADROOM_FOR_512) {
                512usize
            } else {
                PREFILL_CHUNK
            }
        } else {
            PREFILL_CHUNK
        };
        let desired_m = resolve_prefill_chunk(
            self.governor_prefill_chunk,
            max_prefill_chunk,
            total,
            is_sm75_plus,
        );
        if desired_m == 0 {
            return Ok(Some(0));
        }
        let current_m = self.prefill_scratch.as_ref().map_or(0, |s| s.max_m);
        if current_m < desired_m {
            // Release the smaller scratch buffer first so old and new allocations
            // never coexist in VRAM on tight-memory GPUs.
            self.visual_graphs.clear();
            self.prefill_scratch = None;
            match PrefillScratch::alloc(cfg, desired_m) {
                Ok(s) => self.prefill_scratch = Some(s),
                Err(first_err) => {
                    // Graceful low-VRAM fallback: step down through smaller chunk sizes.
                    let mut last_err = first_err;
                    for &fallback_m in &[256usize, 128, 64, 32, 8] {
                        if fallback_m < desired_m {
                            match PrefillScratch::alloc(cfg, fallback_m) {
                                Ok(s) => {
                                    self.prefill_scratch = Some(s);
                                    break;
                                }
                                Err(e) => last_err = e,
                            }
                        }
                    }
                    if self.prefill_scratch.is_none() {
                        return Err(last_err);
                    }
                }
            }
        }
        let sc = self
            .prefill_scratch
            .as_ref()
            .ok_or(CudaError::KernelError(-1))?;
        let alloc_m = sc.max_m;
        let b_tokens = &sc.b_tokens;
        let b_hidden = &sc.b_hidden;
        let b_normed = &sc.b_normed;
        let b_q = &sc.b_q;
        let b_k = &sc.b_k;
        let b_v = &sc.b_v;
        let b_attn = &sc.b_attn;
        let b_proj = &sc.b_proj;
        let b_gate = &sc.b_gate;
        let b_up = &sc.b_up;
        let b_x_pairs = &sc.b_x_pairs;
        let b_x_scales = &sc.b_x_scales;
        let b_x_bias = &sc.b_x_bias;
        let can_dp4a_hidden = cfg.hidden.is_multiple_of(64);
        let can_dp4a_q = cfg.q_dim.is_multiple_of(64);
        let can_dp4a_inter = cfg.inter_dim.is_multiple_of(64);
        let w4a16_device_ok = is_sm80_plus && crate::mini_blas::q4_w4a16_is_available();

        if alloc_m == 0 {
            return Ok(Some(0));
        }
        let yield_ms = self.governor_yield_ms;
        let mut offset = 0usize;
        while offset < total {
            if is_cancelled() {
                return Ok(None);
            }
            let live_yield_us = self
                .live_hints
                .as_deref()
                .map_or(yield_ms.saturating_mul(1000), |h| h.yield_us());
            if offset > 0 && live_yield_us > 0 {
                if live_yield_us <= 200 {
                    std::thread::yield_now();
                } else {
                    std::thread::sleep(std::time::Duration::from_micros(live_yield_us));
                }
            }
            let live_gov_chunk = self
                .live_hints
                .as_deref()
                .map_or(self.governor_prefill_chunk, |h| h.prefill_chunk());
            let live_chunk_size =
                resolve_prefill_chunk(live_gov_chunk, alloc_m, total, is_sm75_plus);
            let m = if image.is_some() {
                super::visual_batch_len(total - offset, live_chunk_size)
            } else {
                (total - offset).min(live_chunk_size)
            };
            let cur_pos = start_pos + offset;
            let chunk = &tokens[offset..offset + m];
            let use_w4a16 = w4a16_device_ok && m >= 64;

            unsafe {
                chk(oktin_cuda_memcpy_h2d_async(
                    b_tokens.as_ptr(),
                    chunk.as_ptr() as *const c_void,
                    m * 4,
                    self.decode_stream,
                ))?;
            }
            // Only stage the live token IDs. Never capture the caller's host
            // pointer, the last-token sampling path or a cancellable text pass.
            let graph_key = image
                .filter(|_| self.use_cuda_graph && self.capture_visual)
                .map(|(_, _, _, planes)| {
                    VisualGraphKey::new(cur_pos, m, img_start, gh, gw, planes.as_ptr() as usize)
                });
            let launch = self.visual_graphs.begin(graph_key, self.decode_stream)?;
            if !matches!(launch, visual_graph::Launch::Replayed) {
                unsafe {
                    match self.embed_w {
                        DeviceWeight::Bf16(ref b) => chk(oktin_embed_lookup_bf16_batch(
                            b.as_ptr(),
                            b_tokens.as_ptr() as *const u32,
                            m as i32,
                            cfg.vocab as i32,
                            cfg.hidden as i32,
                            b_hidden.as_f32_ptr(),
                        ))?,
                        DeviceWeight::Q4 {
                            ref data,
                            ref scales,
                        } => chk(oktin_embed_lookup_q4_batch(
                            data.as_ptr() as *const u8,
                            scales.as_ptr() as *const c_void,
                            b_tokens.as_ptr() as *const u32,
                            m as i32,
                            cfg.vocab as i32,
                            cfg.hidden as i32,
                            b_hidden.as_f32_ptr(),
                        ))?,
                    }
                    for (i, layer) in self.layers.iter().enumerate() {
                        if i > 0 && is_cancelled() {
                            let _ = oktin_cuda_synchronize();
                            return Ok(None);
                        }
                        if let Some((_, _, _, planes)) = image
                            && i < 4
                        {
                            let lo = cur_pos.max(img_start);
                            let hi = (cur_pos + m).min(img_start + gh * gw);
                            if hi > lo {
                                chk(oktin_visual_merge(
                                    b_hidden.as_f32_ptr().add((lo - cur_pos) * cfg.hidden),
                                    planes
                                        .as_f32_ptr()
                                        .add((i * gh * gw + lo - img_start) * cfg.hidden),
                                    ((hi - lo) * cfg.hidden) as i32,
                                    i as i32,
                                ))?;
                            }
                        }
                        let prev_proj = if i == 0 {
                            std::ptr::null()
                        } else {
                            b_proj.as_f32_ptr() as *const f32
                        };
                        chk(oktin_residual_add_rmsnorm(
                            b_hidden.as_f32_ptr(),
                            prev_proj,
                            layer.in_norm.as_ptr(),
                            b_normed.as_f32_ptr(),
                            m as i32,
                            cfg.hidden as i32,
                            cfg.rms_eps,
                        ))?;
                        if use_w4a16 && can_dp4a_hidden {
                            chk(layer.q_w.gemm_batch_w4a16_on_stream(
                                b_normed.as_f32_ptr(),
                                b_q.as_f32_ptr(),
                                m as i32,
                                cfg.q_dim as i32,
                                cfg.hidden as i32,
                                self.decode_stream,
                            ))?;
                            chk(layer.k_w.gemm_batch_w4a16_on_stream(
                                b_normed.as_f32_ptr(),
                                b_k.as_f32_ptr(),
                                m as i32,
                                cfg.kv_dim as i32,
                                cfg.hidden as i32,
                                self.decode_stream,
                            ))?;
                            chk(layer.v_w.gemm_batch_w4a16_on_stream(
                                b_normed.as_f32_ptr(),
                                b_v.as_f32_ptr(),
                                m as i32,
                                cfg.kv_dim as i32,
                                cfg.hidden as i32,
                                self.decode_stream,
                            ))?;
                        } else {
                            if can_dp4a_hidden
                                && (layer.q_w.q4_ptrs().is_some()
                                    || layer.k_w.q4_ptrs().is_some()
                                    || layer.v_w.q4_ptrs().is_some())
                            {
                                chk(oktin_quantize_q8_g64_batch(
                                    b_normed.as_f32_ptr(),
                                    b_x_pairs.as_ptr(),
                                    b_x_scales.as_f32_ptr(),
                                    b_x_bias.as_f32_ptr(),
                                    m as i32,
                                    cfg.hidden as i32,
                                ))?;
                            }
                            chk(layer.q_w.gemm_batch_dp4a_on_stream(
                                GemmBatchDp4aArgs {
                                    d_x: b_normed.as_f32_ptr(),
                                    d_x_pairs: b_x_pairs.as_ptr(),
                                    d_x_scales: b_x_scales.as_f32_ptr(),
                                    d_x_bias: b_x_bias.as_f32_ptr(),
                                    d_out: b_q.as_f32_ptr(),
                                    batch_m: m as i32,
                                    out_dim: cfg.q_dim as i32,
                                    in_dim: cfg.hidden as i32,
                                },
                                self.decode_stream,
                            ))?;
                            chk(layer.k_w.gemm_batch_dp4a_on_stream(
                                GemmBatchDp4aArgs {
                                    d_x: b_normed.as_f32_ptr(),
                                    d_x_pairs: b_x_pairs.as_ptr(),
                                    d_x_scales: b_x_scales.as_f32_ptr(),
                                    d_x_bias: b_x_bias.as_f32_ptr(),
                                    d_out: b_k.as_f32_ptr(),
                                    batch_m: m as i32,
                                    out_dim: cfg.kv_dim as i32,
                                    in_dim: cfg.hidden as i32,
                                },
                                self.decode_stream,
                            ))?;
                            chk(layer.v_w.gemm_batch_dp4a_on_stream(
                                GemmBatchDp4aArgs {
                                    d_x: b_normed.as_f32_ptr(),
                                    d_x_pairs: b_x_pairs.as_ptr(),
                                    d_x_scales: b_x_scales.as_f32_ptr(),
                                    d_x_bias: b_x_bias.as_f32_ptr(),
                                    d_out: b_v.as_f32_ptr(),
                                    batch_m: m as i32,
                                    out_dim: cfg.kv_dim as i32,
                                    in_dim: cfg.hidden as i32,
                                },
                                self.decode_stream,
                            ))?;
                        }
                        if let Some(ref b) = layer.q_b {
                            chk(oktin_add_bf16_bias_batch(
                                b_q.as_f32_ptr(),
                                b.as_ptr(),
                                m as i32,
                                cfg.q_dim as i32,
                            ))?;
                        }
                        if let Some(ref b) = layer.k_b {
                            chk(oktin_add_bf16_bias_batch(
                                b_k.as_f32_ptr(),
                                b.as_ptr(),
                                m as i32,
                                cfg.kv_dim as i32,
                            ))?;
                        }
                        if let Some(ref b) = layer.v_b {
                            chk(oktin_add_bf16_bias_batch(
                                b_v.as_f32_ptr(),
                                b.as_ptr(),
                                m as i32,
                                cfg.kv_dim as i32,
                            ))?;
                        }
                        let q_norm_ptr = layer
                            .q_norm
                            .as_ref()
                            .map_or(std::ptr::null(), |n| n.as_ptr() as *const c_void);
                        let k_norm_ptr = layer
                            .k_norm
                            .as_ref()
                            .map_or(std::ptr::null(), |n| n.as_ptr() as *const c_void);
                        match self.kv_quant {
                            oktin_protocol::KvMode::K8V4
                            | oktin_protocol::KvMode::Turbo
                            | oktin_protocol::KvMode::Affine4 => {
                                chk(oktin_rope_kv_append_k8v4_batch(
                                    b_q.as_f32_ptr(),
                                    b_k.as_f32_ptr(),
                                    b_v.as_f32_ptr(),
                                    self.k_caches[i].as_ptr() as *mut i8,
                                    self.v_caches[i].as_ptr() as *mut u8,
                                    self.k_scales[i].as_f32_ptr(),
                                    self.v_scales[i].as_f32_ptr(),
                                    self.d_inv_freq.as_f32_ptr(),
                                    m as i32,
                                    cur_pos as i32,
                                    cfg.num_heads as i32,
                                    cfg.num_kv_heads as i32,
                                    cfg.head_dim as i32,
                                    cfg.rotary_dim as i32,
                                    q_norm_ptr,
                                    k_norm_ptr,
                                    cfg.rms_eps,
                                ))?;
                                chk(oktin_gqa_attention_kv_k8v4_batch(
                                    b_q.as_f32_ptr(),
                                    self.k_caches[i].as_ptr() as *const i8,
                                    self.v_caches[i].as_ptr() as *const u8,
                                    self.k_scales[i].as_f32_ptr() as *const f32,
                                    self.v_scales[i].as_f32_ptr() as *const f32,
                                    b_attn.as_f32_ptr(),
                                    m as i32,
                                    cur_pos as i32,
                                    cfg.num_heads as i32,
                                    cfg.num_kv_heads as i32,
                                    cfg.head_dim as i32,
                                    scale,
                                ))?;
                            }
                            oktin_protocol::KvMode::Q8 | oktin_protocol::KvMode::Affine8 => {
                                chk(oktin_rope_kv_append_q8_batch(
                                    b_q.as_f32_ptr(),
                                    b_k.as_f32_ptr(),
                                    b_v.as_f32_ptr(),
                                    self.k_caches[i].as_ptr() as *mut i8,
                                    self.v_caches[i].as_ptr() as *mut i8,
                                    self.k_scales[i].as_f32_ptr(),
                                    self.v_scales[i].as_f32_ptr(),
                                    self.d_inv_freq.as_f32_ptr(),
                                    m as i32,
                                    cur_pos as i32,
                                    cfg.num_heads as i32,
                                    cfg.num_kv_heads as i32,
                                    cfg.head_dim as i32,
                                    cfg.rotary_dim as i32,
                                    q_norm_ptr,
                                    k_norm_ptr,
                                    cfg.rms_eps,
                                ))?;
                                chk(oktin_gqa_attention_kv_q8_batch(
                                    b_q.as_f32_ptr(),
                                    self.k_caches[i].as_ptr() as *const i8,
                                    self.v_caches[i].as_ptr() as *const i8,
                                    self.k_scales[i].as_f32_ptr() as *const f32,
                                    self.v_scales[i].as_f32_ptr() as *const f32,
                                    b_attn.as_f32_ptr(),
                                    m as i32,
                                    cur_pos as i32,
                                    cfg.num_heads as i32,
                                    cfg.num_kv_heads as i32,
                                    cfg.head_dim as i32,
                                    scale,
                                ))?;
                            }
                            oktin_protocol::KvMode::Bf16 => {
                                chk(oktin_rope_kv_append_batch(
                                    b_q.as_f32_ptr(),
                                    b_k.as_f32_ptr(),
                                    b_v.as_f32_ptr(),
                                    self.k_caches[i].as_ptr(),
                                    self.v_caches[i].as_ptr(),
                                    self.d_inv_freq.as_f32_ptr(),
                                    m as i32,
                                    cur_pos as i32,
                                    cfg.num_heads as i32,
                                    cfg.num_kv_heads as i32,
                                    cfg.head_dim as i32,
                                    cfg.rotary_dim as i32,
                                    q_norm_ptr,
                                    k_norm_ptr,
                                    cfg.rms_eps,
                                    img_start as i32,
                                    gh as i32,
                                    gw as i32,
                                ))?;
                                if cur_pos + m >= 128 && cfg.head_dim <= 256 {
                                    chk(oktin_gqa_attention_kv_bf16_flash_batch(
                                        b_q.as_f32_ptr(),
                                        self.k_caches[i].as_ptr(),
                                        self.v_caches[i].as_ptr(),
                                        b_attn.as_f32_ptr(),
                                        m as i32,
                                        cur_pos as i32,
                                        cfg.num_heads as i32,
                                        cfg.num_kv_heads as i32,
                                        cfg.head_dim as i32,
                                        scale,
                                    ))?;
                                } else {
                                    chk(oktin_gqa_attention_kv_bf16_batch(
                                        b_q.as_f32_ptr(),
                                        self.k_caches[i].as_ptr(),
                                        self.v_caches[i].as_ptr(),
                                        b_attn.as_f32_ptr(),
                                        m as i32,
                                        cur_pos as i32,
                                        cfg.num_heads as i32,
                                        cfg.num_kv_heads as i32,
                                        cfg.head_dim as i32,
                                        scale,
                                    ))?;
                                }
                            }
                        }
                        if use_w4a16 && can_dp4a_q {
                            chk(layer.o_w.gemm_batch_w4a16_on_stream(
                                b_attn.as_f32_ptr(),
                                b_proj.as_f32_ptr(),
                                m as i32,
                                cfg.hidden as i32,
                                cfg.q_dim as i32,
                                self.decode_stream,
                            ))?;
                        } else {
                            if can_dp4a_q && layer.o_w.q4_ptrs().is_some() {
                                chk(oktin_quantize_q8_g64_batch(
                                    b_attn.as_f32_ptr(),
                                    b_x_pairs.as_ptr(),
                                    b_x_scales.as_f32_ptr(),
                                    b_x_bias.as_f32_ptr(),
                                    m as i32,
                                    cfg.q_dim as i32,
                                ))?;
                            }
                            chk(layer.o_w.gemm_batch_dp4a_on_stream(
                                GemmBatchDp4aArgs {
                                    d_x: b_attn.as_f32_ptr(),
                                    d_x_pairs: b_x_pairs.as_ptr(),
                                    d_x_scales: b_x_scales.as_f32_ptr(),
                                    d_x_bias: b_x_bias.as_f32_ptr(),
                                    d_out: b_proj.as_f32_ptr(),
                                    batch_m: m as i32,
                                    out_dim: cfg.hidden as i32,
                                    in_dim: cfg.q_dim as i32,
                                },
                                self.decode_stream,
                            ))?;
                        }
                        chk(oktin_residual_add_rmsnorm(
                            b_hidden.as_f32_ptr(),
                            b_proj.as_f32_ptr(),
                            layer.post_norm.as_ptr(),
                            b_normed.as_f32_ptr(),
                            m as i32,
                            cfg.hidden as i32,
                            cfg.rms_eps,
                        ))?;
                        if image.is_some()
                            && m >= 128
                            && can_dp4a_hidden
                            && let Some(packed) = self.ffn_scales.get(i)
                            && let (Some((gate, _)), Some((up, _)), Some(_)) = (
                                layer.gate_w.q4_ptrs(),
                                layer.up_w.q4_ptrs(),
                                layer.down_w.q4_ptrs(),
                            )
                        {
                            chk(oktin_quantize_q8_g64_batch(
                                b_normed.as_f32_ptr(),
                                b_x_pairs.as_ptr(),
                                b_x_scales.as_f32_ptr(),
                                b_x_bias.as_f32_ptr(),
                                m as i32,
                                cfg.hidden as i32,
                            ))?;
                            // Never overwrite the input quantization while other CTAs
                            // are reading it. Reuse the two idle FP32 intermediate buffers.
                            let pairs = b_gate.as_ptr();
                            let scales = b_up.as_f32_ptr();
                            let bias = scales.add(m * (cfg.inter_dim / 64));
                            chk(oktin_fused_ffn_q4(
                                gate,
                                up,
                                packed.as_ptr(),
                                b_x_pairs.as_ptr(),
                                b_x_scales.as_f32_ptr(),
                                b_x_bias.as_f32_ptr(),
                                pairs,
                                scales,
                                bias,
                                m as i32,
                                cfg.inter_dim as i32,
                                cfg.hidden as i32,
                                self.decode_stream,
                            ))?;
                            chk(layer.down_w.gemm_batch_dp4a_on_stream(
                                GemmBatchDp4aArgs {
                                    d_x: b_gate.as_f32_ptr(),
                                    d_x_pairs: pairs,
                                    d_x_scales: scales,
                                    d_x_bias: bias,
                                    d_out: b_proj.as_f32_ptr(),
                                    batch_m: m as i32,
                                    out_dim: cfg.hidden as i32,
                                    in_dim: cfg.inter_dim as i32,
                                },
                                self.decode_stream,
                            ))?;
                        } else {
                            if use_w4a16 && can_dp4a_hidden {
                                chk(layer.gate_w.gemm_batch_w4a16_on_stream(
                                    b_normed.as_f32_ptr(),
                                    b_gate.as_f32_ptr(),
                                    m as i32,
                                    cfg.inter_dim as i32,
                                    cfg.hidden as i32,
                                    self.decode_stream,
                                ))?;
                                chk(layer.up_w.gemm_batch_w4a16_on_stream(
                                    b_normed.as_f32_ptr(),
                                    b_up.as_f32_ptr(),
                                    m as i32,
                                    cfg.inter_dim as i32,
                                    cfg.hidden as i32,
                                    self.decode_stream,
                                ))?;
                            } else {
                                if can_dp4a_hidden
                                    && (layer.gate_w.q4_ptrs().is_some()
                                        || layer.up_w.q4_ptrs().is_some())
                                {
                                    chk(oktin_quantize_q8_g64_batch(
                                        b_normed.as_f32_ptr(),
                                        b_x_pairs.as_ptr(),
                                        b_x_scales.as_f32_ptr(),
                                        b_x_bias.as_f32_ptr(),
                                        m as i32,
                                        cfg.hidden as i32,
                                    ))?;
                                }
                                chk(layer.gate_w.gemm_batch_dp4a_on_stream(
                                    GemmBatchDp4aArgs {
                                        d_x: b_normed.as_f32_ptr(),
                                        d_x_pairs: b_x_pairs.as_ptr(),
                                        d_x_scales: b_x_scales.as_f32_ptr(),
                                        d_x_bias: b_x_bias.as_f32_ptr(),
                                        d_out: b_gate.as_f32_ptr(),
                                        batch_m: m as i32,
                                        out_dim: cfg.inter_dim as i32,
                                        in_dim: cfg.hidden as i32,
                                    },
                                    self.decode_stream,
                                ))?;
                                chk(layer.up_w.gemm_batch_dp4a_on_stream(
                                    GemmBatchDp4aArgs {
                                        d_x: b_normed.as_f32_ptr(),
                                        d_x_pairs: b_x_pairs.as_ptr(),
                                        d_x_scales: b_x_scales.as_f32_ptr(),
                                        d_x_bias: b_x_bias.as_f32_ptr(),
                                        d_out: b_up.as_f32_ptr(),
                                        batch_m: m as i32,
                                        out_dim: cfg.inter_dim as i32,
                                        in_dim: cfg.hidden as i32,
                                    },
                                    self.decode_stream,
                                ))?;
                            }
                            if use_w4a16 && can_dp4a_inter {
                                chk(oktin_swiglu_silu_mul(
                                    b_gate.as_f32_ptr(),
                                    b_up.as_f32_ptr(),
                                    b_gate.as_f32_ptr(),
                                    (m * cfg.inter_dim) as i32,
                                ))?;
                                chk(layer.down_w.gemm_batch_w4a16_on_stream(
                                    b_gate.as_f32_ptr(),
                                    b_proj.as_f32_ptr(),
                                    m as i32,
                                    cfg.hidden as i32,
                                    cfg.inter_dim as i32,
                                    self.decode_stream,
                                ))?;
                            } else {
                                if can_dp4a_inter && layer.down_w.q4_ptrs().is_some() {
                                    chk(oktin_swiglu_silu_mul_quantize_q8_g64_batch(
                                        b_gate.as_f32_ptr(),
                                        b_up.as_f32_ptr(),
                                        b_x_pairs.as_ptr(),
                                        b_x_scales.as_f32_ptr(),
                                        b_x_bias.as_f32_ptr(),
                                        m as i32,
                                        cfg.inter_dim as i32,
                                    ))?;
                                } else {
                                    chk(oktin_swiglu_silu_mul(
                                        b_gate.as_f32_ptr(),
                                        b_up.as_f32_ptr(),
                                        b_gate.as_f32_ptr(),
                                        (m * cfg.inter_dim) as i32,
                                    ))?;
                                }
                                chk(layer.down_w.gemm_batch_dp4a_on_stream(
                                    GemmBatchDp4aArgs {
                                        d_x: b_gate.as_f32_ptr(),
                                        d_x_pairs: b_x_pairs.as_ptr(),
                                        d_x_scales: b_x_scales.as_f32_ptr(),
                                        d_x_bias: b_x_bias.as_f32_ptr(),
                                        d_out: b_proj.as_f32_ptr(),
                                        batch_m: m as i32,
                                        out_dim: cfg.hidden as i32,
                                        in_dim: cfg.inter_dim as i32,
                                    },
                                    self.decode_stream,
                                ))?;
                            }
                        }
                    }
                    if !self.layers.is_empty() {
                        chk(oktin_add_inplace_f32(
                            b_hidden.as_f32_ptr(),
                            b_proj.as_f32_ptr(),
                            (m * cfg.hidden) as i32,
                        ))?;
                    }
                }

                self.visual_graphs.finish(launch, self.decode_stream)?;
            }

            // Hybrid CPU overflow layers: process all `m` tokens in ONE batched pass.
            if let Some(overflow) = &mut self.cpu_overflow {
                let batch_elems = m * cfg.hidden;
                if self.host_hidden_scratch.len() < batch_elems {
                    self.host_hidden_scratch.resize(batch_elems, 0.0);
                }
                unsafe {
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.host_hidden_scratch.as_mut_ptr() as *mut c_void,
                        b_hidden.as_ptr(),
                        batch_elems * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                }
                overflow.forward_layers(&mut self.host_hidden_scratch[..batch_elems], cur_pos);
                if hidden_sink.is_some() || offset + m == total {
                    let (upload_off, upload_len) = if hidden_sink.is_some() {
                        (0, batch_elems)
                    } else {
                        ((m - 1) * cfg.hidden, cfg.hidden)
                    };
                    unsafe {
                        chk(oktin_cuda_memcpy_h2d_async(
                            b_hidden.as_f32_ptr().add(upload_off) as *mut c_void,
                            self.host_hidden_scratch[upload_off..upload_off + upload_len].as_ptr()
                                as *const c_void,
                            upload_len * 4,
                            self.decode_stream,
                        ))?;
                    }
                }
            }

            if let Some(sink) = hidden_sink.as_deref_mut() {
                let batch_elems = m * cfg.hidden;
                if self.host_hidden_scratch.len() < batch_elems {
                    self.host_hidden_scratch.resize(batch_elems, 0.0);
                }
                unsafe {
                    chk(oktin_residual_add_rmsnorm(
                        b_hidden.as_f32_ptr(),
                        std::ptr::null(),
                        self.final_norm_w.as_ptr(),
                        b_normed.as_f32_ptr(),
                        m as i32,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    chk(oktin_cuda_memcpy_d2h_async(
                        self.host_hidden_scratch.as_mut_ptr() as *mut c_void,
                        b_normed.as_ptr(),
                        batch_elems * 4,
                        self.decode_stream,
                    ))?;
                    chk(oktin_cuda_stream_sync(self.decode_stream))?;
                }
                sink.extend_from_slice(&self.host_hidden_scratch[..batch_elems]);
                offset += m;
                if offset == total {
                    return Ok(Some(0));
                }
                continue;
            }

            offset += m;
            if offset == total {
                // Compute logits for the final prompt token (row m - 1).
                let last_row = unsafe { b_hidden.as_f32_ptr().add((m - 1) * cfg.hidden) };
                let can_dp4a_hidden = cfg.hidden.is_multiple_of(64);
                let win = self.repetition_window.min(128);
                let mut recent_buf = [u32::MAX; 128];
                if self.repetition_penalty > 1.0 && win > 0 {
                    let mut idx = 0usize;
                    let total_ctx = self.cached_tokens.len() + total;
                    let skip = total_ctx.saturating_sub(win);
                    for (k, &tok) in self
                        .cached_tokens
                        .iter()
                        .chain(tokens[..total].iter())
                        .enumerate()
                    {
                        if k >= skip && idx < win && !recent_buf[..idx].contains(&tok) {
                            recent_buf[idx] = tok;
                            idx += 1;
                        }
                    }
                }
                let mut next_tok: u32 = 0;
                unsafe {
                    chk(oktin_residual_add_rmsnorm(
                        last_row,
                        std::ptr::null(),
                        self.final_norm_w.as_ptr(),
                        self.d_normed.as_f32_ptr(),
                        1,
                        cfg.hidden as i32,
                        cfg.rms_eps,
                    ))?;
                    let lm_weight = self.lm_head_w.as_ref().unwrap_or(&self.embed_w);
                    if can_dp4a_hidden {
                        if let Some((lw, ls)) = lm_weight.q4_ptrs() {
                            chk(oktin_quantize_q8_g64(
                                self.d_normed.as_f32_ptr(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                cfg.hidden as i32,
                            ))?;
                            chk(oktin_q4_gemv_dp4a(
                                lw,
                                ls,
                                std::ptr::null(),
                                self.d_x_pairs.as_ptr(),
                                self.d_x_scales.as_f32_ptr(),
                                self.d_x_bias.as_f32_ptr(),
                                self.d_logits.as_f32_ptr(),
                                cfg.vocab as i32,
                                cfg.hidden as i32,
                            ))?;
                        } else {
                            chk(lm_weight.gemv(
                                self.d_normed.as_f32_ptr(),
                                self.d_logits.as_f32_ptr(),
                                cfg.vocab as i32,
                                cfg.hidden as i32,
                            ))?;
                        }
                    } else {
                        chk(lm_weight.gemv(
                            self.d_normed.as_f32_ptr(),
                            self.d_logits.as_f32_ptr(),
                            cfg.vocab as i32,
                            cfg.hidden as i32,
                        ))?;
                    }
                    if self.repetition_penalty > 1.0 && win > 0 {
                        chk(oktin_cuda_memcpy_h2d_async(
                            self.d_recent_tokens.as_ptr(),
                            recent_buf.as_ptr() as *const c_void,
                            win * 4,
                            self.decode_stream,
                        ))?;
                        chk(oktin_apply_repetition_penalty(
                            self.d_logits.as_f32_ptr(),
                            cfg.vocab as i32,
                            self.d_recent_tokens.as_ptr() as *const u32,
                            win as i32,
                            self.repetition_penalty,
                        ))?;
                    }
                    if self.uses_gpu_gumbel_sampling() {
                        self.launch_gumbel_sample_d2h(&mut next_tok)?;
                    } else if self.sampling.temperature > 0.0 {
                        if self.host_logits_scratch.len() != cfg.vocab {
                            self.host_logits_scratch.resize(cfg.vocab, 0.0);
                        }
                        chk(oktin_cuda_memcpy_d2h_async(
                            self.host_logits_scratch.as_mut_ptr() as *mut c_void,
                            self.d_logits.as_ptr(),
                            cfg.vocab * 4,
                            self.decode_stream,
                        ))?;
                        chk(oktin_cuda_stream_sync(self.decode_stream))?;
                        next_tok = sample_logits(
                            &self.host_logits_scratch,
                            &self.sampling,
                            &mut self.rng_state,
                        );
                    } else {
                        chk(oktin_argmax_fast(
                            self.d_logits.as_f32_ptr(),
                            cfg.vocab as i32,
                            self.d_argmax_vals.as_f32_ptr(),
                            self.d_argmax_idxs.as_ptr() as *mut u32,
                            self.d_tok_out.as_ptr() as *mut u32,
                        ))?;
                        chk(oktin_cuda_memcpy_d2h_async(
                            &mut next_tok as *mut u32 as *mut c_void,
                            self.d_tok_out.as_ptr(),
                            4,
                            self.decode_stream,
                        ))?;
                        chk(oktin_cuda_stream_sync(self.decode_stream))?;
                    }
                }
                return Ok(Some(next_tok));
            }
        }
        Ok(None)
    }
}

pub(crate) fn resolve_prefill_chunk(
    gov: usize,
    alloc_m: usize,
    total: usize,
    is_sm75_plus: bool,
) -> usize {
    if alloc_m == 0 || total == 0 {
        return 0;
    }
    let default_chunk = total.min(alloc_m).max(1);
    if gov == 0 {
        return default_chunk;
    }
    let min_floor = 8.min(alloc_m);
    if gov < 64 {
        return gov.min(alloc_m).max(min_floor).min(total);
    }
    if is_sm75_plus {
        gov.max(128).min(alloc_m).min(total)
    } else {
        gov.min(alloc_m).max(min_floor).min(total)
    }
}

#[cfg(test)]
mod prefill_chunk_tests {
    use super::super::{
        DeviceBuf, oktin_cuda_memcpy_d2h, oktin_cuda_synchronize,
        oktin_gqa_attention_kv_bf16_batch, oktin_gqa_attention_kv_bf16_flash_batch,
        oktin_gqa_attention_kv_k8v4_batch, oktin_gqa_attention_kv_k8v4_splitk_g,
    };
    use super::resolve_prefill_chunk;
    use std::ffi::c_void;

    fn f32_to_bf16_bits(v: f32) -> u16 {
        let bits = v.to_bits();
        let rounding = ((bits >> 16) & 1) + 0x7fff;
        ((bits.wrapping_add(rounding)) >> 16) as u16
    }

    fn run_flash_parity_case(
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        batch_m: usize,
        start_pos: usize,
        unalign_k: bool,
        unalign_v: bool,
    ) {
        let max_seq = start_pos + batch_m;
        let q_len = batch_m * num_heads * head_dim;
        let kv_len = max_seq * num_kv_heads * head_dim;
        let extra_k = if unalign_k { 1usize } else { 0usize };
        let extra_v = if unalign_v { 1usize } else { 0usize };
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let h_q: Vec<f32> = (0..q_len)
            .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.02)
            .collect();
        let h_k: Vec<u16> = (0..kv_len + extra_k)
            .map(|i| f32_to_bf16_bits((((i * 29 + 7) % 97) as f32 - 48.0) * 0.02))
            .collect();
        let h_v: Vec<u16> = (0..kv_len + extra_v)
            .map(|i| f32_to_bf16_bits((((i * 19 + 11) % 89) as f32 - 44.0) * 0.02))
            .collect();

        let d_q = DeviceBuf::upload_bytes(unsafe {
            std::slice::from_raw_parts(h_q.as_ptr() as *const u8, h_q.len() * 4)
        })
        .unwrap();
        let d_k = DeviceBuf::upload_bytes(bytemuck_u16_as_bytes(&h_k)).unwrap();
        let d_v = DeviceBuf::upload_bytes(bytemuck_u16_as_bytes(&h_v)).unwrap();
        let d_ref = DeviceBuf::alloc(q_len * 4).unwrap();
        let d_out = DeviceBuf::alloc(q_len * 4).unwrap();

        let k_ptr = unsafe { (d_k.as_ptr() as *const u16).add(extra_k) as *const c_void };
        let v_ptr = unsafe { (d_v.as_ptr() as *const u16).add(extra_v) as *const c_void };
        assert_eq!(
            (k_ptr as usize) % 2,
            0,
            "k_ptr must satisfy 2-byte BF16 alignment"
        );
        assert_eq!(
            (v_ptr as usize) % 2,
            0,
            "v_ptr must satisfy 2-byte BF16 alignment"
        );
        if unalign_k {
            assert_ne!((k_ptr as usize) % 16, 0);
        } else {
            assert_eq!((k_ptr as usize) % 16, 0);
        }
        if unalign_v {
            assert_ne!((v_ptr as usize) % 16, 0);
        } else {
            assert_eq!((v_ptr as usize) % 16, 0);
        }

        unsafe {
            assert_eq!(
                oktin_gqa_attention_kv_bf16_batch(
                    d_q.as_f32_ptr(),
                    k_ptr,
                    v_ptr,
                    d_ref.as_f32_ptr(),
                    batch_m as i32,
                    start_pos as i32,
                    num_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    scale,
                ),
                0
            );
            assert_eq!(
                oktin_gqa_attention_kv_bf16_flash_batch(
                    d_q.as_f32_ptr(),
                    k_ptr,
                    v_ptr,
                    d_out.as_f32_ptr(),
                    batch_m as i32,
                    start_pos as i32,
                    num_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    scale,
                ),
                0
            );
        }

        let mut h_ref = vec![0.0f32; q_len];
        let mut h_out = vec![0.0f32; q_len];
        unsafe {
            assert_eq!(oktin_cuda_synchronize(), 0);
            assert_eq!(
                oktin_cuda_memcpy_d2h(h_ref.as_mut_ptr() as *mut c_void, d_ref.as_ptr(), q_len * 4,),
                0
            );
            assert_eq!(
                oktin_cuda_memcpy_d2h(h_out.as_mut_ptr() as *mut c_void, d_out.as_ptr(), q_len * 4,),
                0
            );
        }

        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut nr = 0.0f64;
        let mut no = 0.0f64;
        for (&r, &o) in h_ref.iter().zip(h_out.iter()) {
            assert!(
                r.is_finite(),
                "non-finite reference for hd={head_dim} m={batch_m} pos={start_pos}"
            );
            assert!(
                o.is_finite(),
                "non-finite output for hd={head_dim} m={batch_m} pos={start_pos}"
            );
            let d = (r - o).abs();
            if d > max_abs {
                max_abs = d;
            }
            dot += (r as f64) * (o as f64);
            nr += (r as f64) * (r as f64);
            no += (o as f64) * (o as f64);
        }
        let cos = if nr > 0.0 && no > 0.0 {
            dot / (nr.sqrt() * no.sqrt())
        } else {
            1.0
        };
        // BF16 HMMA Tensor Core path (sm_80+, head_dim == 128, batch_m >= 16) rounds Q & P to
        // BF16 before mma.m16n8k16 (typical max_abs ~8e-4, cos ~0.999999); keep 1e-4 for scalar FP32.
        let max_tol = if head_dim == 128 && batch_m >= 16 && !unalign_k && !unalign_v {
            2e-3
        } else {
            1e-4
        };
        assert!(
            max_abs <= max_tol && cos >= 0.99995,
            "parity failed hd={head_dim} m={batch_m} pos={start_pos} unalign_k={unalign_k} unalign_v={unalign_v}: max_abs={max_abs:.3e} cos={cos:.8}"
        );
    }

    fn bytemuck_u16_as_bytes(s: &[u16]) -> &[u8] {
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2) }
    }

    #[test]
    fn test_resolve_prefill_chunk_contract() {
        assert_eq!(resolve_prefill_chunk(0, 0, 128, true), 0);
        assert_eq!(resolve_prefill_chunk(64, 0, 128, true), 0);
        assert_eq!(resolve_prefill_chunk(64, 256, 0, true), 0);

        assert_eq!(resolve_prefill_chunk(0, 256, 100, false), 100);
        assert_eq!(resolve_prefill_chunk(0, 256, 512, true), 256);

        assert_eq!(resolve_prefill_chunk(32, 96, 16, true), 16);
        assert_eq!(resolve_prefill_chunk(32, 96, 256, true), 32);
        assert_eq!(resolve_prefill_chunk(32, 96, 256, false), 32);
        assert_eq!(resolve_prefill_chunk(48, 256, 256, true), 48);

        assert_eq!(resolve_prefill_chunk(64, 256, 256, false), 64);
        assert_eq!(resolve_prefill_chunk(64, 256, 256, true), 128);
        assert_eq!(resolve_prefill_chunk(64, 96, 256, true), 96);
        assert_eq!(resolve_prefill_chunk(64, 256, 80, true), 80);
        assert_eq!(resolve_prefill_chunk(192, 256, 256, true), 192);
        assert_eq!(resolve_prefill_chunk(128, 256, 256, false), 128);

        // Additional exact matrix cases (sm_75+ vs sm_50, floor 8, total clamp)
        assert_eq!(resolve_prefill_chunk(64, 128, 256, true), 128);
        assert_eq!(resolve_prefill_chunk(64, 128, 256, false), 64);
        assert_eq!(resolve_prefill_chunk(128, 256, 256, true), 128);
        assert_eq!(resolve_prefill_chunk(48, 256, 256, false), 48);
        assert_eq!(resolve_prefill_chunk(1, 256, 256, true), 8);
        assert_eq!(resolve_prefill_chunk(4, 256, 256, false), 8);
        assert_eq!(resolve_prefill_chunk(64, 128, 10, true), 10);

        // Tiny alloc_m < 8 exact clamped values
        assert_eq!(resolve_prefill_chunk(32, 4, 256, true), 4);
        assert_eq!(resolve_prefill_chunk(64, 4, 256, true), 4);
        assert_eq!(resolve_prefill_chunk(64, 4, 256, false), 4);
    }

    #[test]
    fn test_flash_batch_hd128_q4_parity_and_guards() {
        for &m in &[1usize, 3, 5, 65, 129] {
            run_flash_parity_case(4, 2, 128, m, 0, false, false);
            run_flash_parity_case(4, 2, 128, m, 17, false, false);
        }
        // Generic fallback head_dim != 128
        run_flash_parity_case(4, 2, 64, 5, 3, false, false);
        run_flash_parity_case(4, 2, 96, 3, 5, false, false);
        // Unaligned 2-byte-aligned (% 2 == 0 && % 16 != 0) parity on head_dim == 128:
        // both-unaligned, K-only unaligned, and V-only unaligned (verifies && uint4 guard).
        run_flash_parity_case(4, 2, 128, 7, 9, true, true);
        run_flash_parity_case(4, 2, 128, 5, 17, true, false);
        run_flash_parity_case(4, 2, 128, 5, 17, false, true);

        // Host wrapper canonical guard tests:
        // Step 1: batch_m == 0 short-circuits to 0 even with null pointers.
        unsafe {
            assert_eq!(
                oktin_gqa_attention_kv_bf16_flash_batch(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    0,
                    0,
                    4,
                    2,
                    128,
                    0.08838835,
                ),
                0,
                "batch_m == 0 must return 0 before pointer guards"
            );
        }

        // Steps 2-4: isolated integer validation with non-null sentinel pointers
        // and all other integer args fixed at valid baseline (4, 0, 4, 2, 128).
        let sq = 0x1000usize as *const f32;
        let sk = 0x1000usize as *const c_void;
        let sv = 0x1000usize as *const c_void;
        let so = 0x1000usize as *mut f32;
        let int_guard_cases = [
            (-1, 0, 4, 2, 128, "batch_m == -1"),
            (4, 0, 4, 2, 0, "head_dim == 0"),
            (4, 0, 4, 2, -1, "head_dim == -1"),
            (4, 0, 4, 2, 257, "head_dim == 257"),
            (4, 0, 0, 2, 128, "num_heads == 0"),
            (4, 0, -2, 2, 128, "num_heads == -2"),
            (4, 0, 4, 0, 128, "num_kv_heads == 0"),
            (4, 0, 4, -1, 128, "num_kv_heads == -1"),
            (4, 0, 3, 2, 128, "num_heads % num_kv_heads != 0"),
            (4, -1, 4, 2, 128, "start_pos == -1"),
        ];
        for (bm, sp, nh, nkv, hd, label) in int_guard_cases {
            let rc = unsafe {
                oktin_gqa_attention_kv_bf16_flash_batch(
                    sq, sk, sv, so, bm, sp, nh, nkv, hd, 0.08838835,
                )
            };
            assert_eq!(rc, -1, "expected -1 for integer guard case: {label}");
        }

        // Step 5: isolated null-pointer guards (1 null, 3 non-null sentinels) on valid integer baseline.
        let null_guard_cases = [
            (std::ptr::null(), sk, sv, so, "d_q == null"),
            (sq, std::ptr::null(), sv, so, "d_k_cache_bf16 == null"),
            (sq, sk, std::ptr::null(), so, "d_v_cache_bf16 == null"),
            (sq, sk, sv, std::ptr::null_mut(), "d_out == null"),
        ];
        for (pq, pk, pv, po, label) in null_guard_cases {
            let rc = unsafe {
                oktin_gqa_attention_kv_bf16_flash_batch(pq, pk, pv, po, 4, 0, 4, 2, 128, 0.08838835)
            };
            assert_eq!(rc, -1, "expected -1 for null-pointer guard case: {label}");
        }
    }

    fn k8v4_cosine_and_max(a: &[f32], b: &[f32], label: &str) -> (f32, f64) {
        let mut max_abs = 0.0f32;
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            assert!(x.is_finite(), "non-finite ref in {label}");
            assert!(y.is_finite(), "non-finite out in {label}");
            let d = (x - y).abs();
            if d > max_abs {
                max_abs = d;
            }
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        let cos = if na > 0.0 && nb > 0.0 {
            dot / (na.sqrt() * nb.sqrt())
        } else {
            1.0
        };
        (max_abs, cos)
    }

    fn run_k8v4_fa2_parity_case(
        num_heads: usize,
        num_kv_heads: usize,
        batch_m: usize,
        start_pos: usize,
        with_outliers: bool,
    ) {
        let head_dim = 128usize;
        let max_seq = start_pos + batch_m;
        let q_len = batch_m * num_heads * head_dim;
        let k_len = max_seq * num_kv_heads * head_dim;
        let v_len = max_seq * num_kv_heads * (head_dim / 2);
        let s_len = max_seq * num_kv_heads;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let gqa = num_heads / num_kv_heads;

        let mut h_q = vec![0.0f32; q_len];
        for (i, v) in h_q.iter_mut().enumerate() {
            let base = ((i.wrapping_mul(37).wrapping_add(11)) % 251) as f32 / 125.5 - 1.0;
            *v = if with_outliers && (i % 193 == 0) {
                base * 6.0
            } else {
                base * 0.8
            };
        }
        let mut h_k = vec![0i8; k_len];
        for (i, v) in h_k.iter_mut().enumerate() {
            *v = (((i.wrapping_mul(53).wrapping_add(7)) % 251) as i32 - 125) as i8;
        }
        let mut h_v = vec![0u8; v_len];
        for (i, v) in h_v.iter_mut().enumerate() {
            let lo = ((i.wrapping_mul(29).wrapping_add(3)) % 16) as u8;
            let hi = ((i.wrapping_mul(41).wrapping_add(9)) % 16) as u8;
            *v = lo | (hi << 4);
        }
        let mut h_ks = vec![0.0f32; s_len];
        let mut h_vs = vec![0.0f32; s_len];
        for i in 0..s_len {
            let ks = 0.015f32 + ((i % 13) as f32) * 0.004;
            let vs = if with_outliers && (i % 17 == 0) {
                2.5e-4f32
            } else {
                0.02f32 + ((i % 11) as f32) * 0.005
            };
            h_ks[i] = ks;
            h_vs[i] = vs;
        }

        // Exact FP32 CPU oracle
        let mut h_ref = vec![0.0f32; q_len];
        for m in 0..batch_m {
            let seq_len = start_pos + m + 1;
            for h in 0..num_heads {
                let kv_h = h / gqa;
                let q_off = (m * num_heads + h) * head_dim;
                let mut scores = vec![0.0f32; seq_len];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..seq_len {
                    let k_off = (t * num_kv_heads + kv_h) * head_dim;
                    let ks = h_ks[t * num_kv_heads + kv_h];
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += h_q[q_off + d] * (h_k[k_off + d] as f32);
                    }
                    let s = dot * ks * scale;
                    scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_w = 0.0f32;
                let mut acc = [0.0f32; 128];
                for t in 0..seq_len {
                    let w = (scores[t] - max_s).exp();
                    sum_w += w;
                    let v_off = (t * num_kv_heads + kv_h) * 64;
                    let wv = w * h_vs[t * num_kv_heads + kv_h];
                    for d in 0..64 {
                        let b = h_v[v_off + d];
                        acc[d] += wv * ((b & 0x0F) as f32 - 8.0);
                        acc[d + 64] += wv * ((b >> 4) as f32 - 8.0);
                    }
                }
                let inv = if sum_w > 0.0 { 1.0 / sum_w } else { 0.0 };
                for d in 0..head_dim {
                    h_ref[q_off + d] = acc[d] * inv;
                }
            }
        }

        let h_q_bytes = unsafe { std::slice::from_raw_parts(h_q.as_ptr() as *const u8, q_len * 4) };
        let h_k_bytes = unsafe { std::slice::from_raw_parts(h_k.as_ptr() as *const u8, k_len) };
        let h_ks_bytes =
            unsafe { std::slice::from_raw_parts(h_ks.as_ptr() as *const u8, s_len * 4) };
        let h_vs_bytes =
            unsafe { std::slice::from_raw_parts(h_vs.as_ptr() as *const u8, s_len * 4) };
        let d_q = DeviceBuf::upload_bytes(h_q_bytes).expect("upload d_q");
        let d_k = DeviceBuf::upload_bytes(h_k_bytes).expect("upload d_k");
        let d_v = DeviceBuf::upload_bytes(&h_v).expect("upload d_v");
        let d_ks = DeviceBuf::upload_bytes(h_ks_bytes).expect("upload d_ks");
        let d_vs = DeviceBuf::upload_bytes(h_vs_bytes).expect("upload d_vs");
        let d_out = DeviceBuf::alloc(q_len * 4).expect("alloc d_out");

        let rc = unsafe {
            oktin_gqa_attention_kv_k8v4_batch(
                d_q.as_ptr() as *const f32,
                d_k.as_ptr() as *const i8,
                d_v.as_ptr() as *const u8,
                d_ks.as_ptr() as *const f32,
                d_vs.as_ptr() as *const f32,
                d_out.as_f32_ptr(),
                batch_m as i32,
                start_pos as i32,
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                scale,
            )
        };
        assert_eq!(rc, 0, "oktin_gqa_attention_kv_k8v4_batch failed");
        unsafe {
            assert_eq!(oktin_cuda_synchronize(), 0);
        }
        let mut h_out = vec![0.0f32; q_len];
        unsafe {
            assert_eq!(
                oktin_cuda_memcpy_d2h(h_out.as_mut_ptr() as *mut c_void, d_out.as_ptr(), q_len * 4),
                0
            );
        }
        let label = format!("k8v4_fa2 gqa={gqa} m={batch_m} pos={start_pos} out={with_outliers}");
        let (max_abs, cos) = k8v4_cosine_and_max(&h_ref, &h_out, &label);
        assert!(
            cos >= 0.999,
            "parity failed {label}: max_abs={max_abs:.3e} cos={cos:.8}"
        );
    }

    #[test]
    fn test_hmma_fa2_bf16_gqa_matrix_parity() {
        for &gqa in &[1usize, 2, 4, 5, 7, 8] {
            let num_kv = 2usize;
            let num_h = num_kv * gqa;
            for &(m, pos) in &[(16usize, 0usize), (17, 33), (64, 0), (65, 33)] {
                run_flash_parity_case(num_h, num_kv, 128, m, pos, false, false);
            }
        }
        // Explicit non-power-of-2 GQA shapes (Qwen2.5-7B G=7 and Qwen3-14B G=5) with warp sharing.
        for &(num_h, num_kv) in &[(28usize, 4usize), (10usize, 2usize)] {
            for &(m, pos) in &[(65usize, 0usize), (97usize, 33usize)] {
                run_flash_parity_case(num_h, num_kv, 128, m, pos, false, false);
            }
        }
    }

    #[test]
    fn test_hmma_fa2_k8v4_gqa_and_outlier_parity() {
        for &gqa in &[1usize, 2, 4, 5, 7, 8] {
            let num_kv = 2usize;
            let num_h = num_kv * gqa;
            for &(m, pos) in &[(16usize, 0usize), (33, 35), (64, 0), (65, 35)] {
                run_k8v4_fa2_parity_case(num_h, num_kv, m, pos, true);
            }
        }
        // Explicit non-power-of-2 GQA shapes (G=7 and G=5) with warp sharing and K/V overlap.
        for &(num_h, num_kv) in &[(28usize, 4usize), (10usize, 2usize)] {
            for &(m, pos) in &[(65usize, 0usize), (97usize, 35usize)] {
                run_k8v4_fa2_parity_case(num_h, num_kv, m, pos, true);
            }
        }
    }

    #[test]
    fn test_splitk_gqa_hd128_parity() {
        let head_dim = 128usize;
        let num_kv_heads = 4usize;
        let split_k = 8usize; // num_kv_heads * split_k == 32 -> hits splitk_gqa kernel
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        for &gqa in &[2usize, 5, 7, 8] {
            let num_heads = num_kv_heads * gqa;
            for &seq_len in &[17usize, 257, 1025] {
                let q_len = num_heads * head_dim;
                let k_len = seq_len * num_kv_heads * head_dim;
                let v_len = seq_len * num_kv_heads * 64;
                let s_len = seq_len * num_kv_heads;

                let h_q: Vec<f32> = (0..q_len)
                    .map(|i| ((i.wrapping_mul(31).wrapping_add(5)) % 251) as f32 / 125.5 - 1.0)
                    .collect();
                let h_k: Vec<i8> = (0..k_len)
                    .map(|i| (((i.wrapping_mul(47).wrapping_add(13)) % 251) as i32 - 125) as i8)
                    .collect();
                let h_v: Vec<u8> = (0..v_len)
                    .map(|i| {
                        (((i.wrapping_mul(19).wrapping_add(3)) % 16) as u8)
                            | ((((i.wrapping_mul(29).wrapping_add(7)) % 16) as u8) << 4)
                    })
                    .collect();
                let h_ks: Vec<f32> = (0..s_len)
                    .map(|i| 0.01f32 + ((i % 9) as f32) * 0.005)
                    .collect();
                let h_vs: Vec<f32> = (0..s_len)
                    .map(|i| 0.02f32 + ((i % 7) as f32) * 0.006)
                    .collect();

                let mut h_ref = vec![0.0f32; q_len];
                for h in 0..num_heads {
                    let kv_h = h / gqa;
                    let q_off = h * head_dim;
                    let mut scores = vec![0.0f32; seq_len];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let k_off = (t * num_kv_heads + kv_h) * head_dim;
                        let ks = h_ks[t * num_kv_heads + kv_h];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += h_q[q_off + d] * (h_k[k_off + d] as f32);
                        }
                        let s = dot * ks * scale;
                        scores[t] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_w = 0.0f32;
                    let mut acc = [0.0f32; 128];
                    for t in 0..seq_len {
                        let w = (scores[t] - max_s).exp();
                        sum_w += w;
                        let v_off = (t * num_kv_heads + kv_h) * 64;
                        let wv = w * h_vs[t * num_kv_heads + kv_h];
                        for d in 0..64 {
                            let b = h_v[v_off + d];
                            acc[d] += wv * ((b & 0x0F) as f32 - 8.0);
                            acc[d + 64] += wv * ((b >> 4) as f32 - 8.0);
                        }
                    }
                    let inv = 1.0 / sum_w;
                    for d in 0..head_dim {
                        h_ref[q_off + d] = acc[d] * inv;
                    }
                }

                let params = [0i32, (seq_len - 1) as i32, seq_len as i32];
                let h_q_bytes =
                    unsafe { std::slice::from_raw_parts(h_q.as_ptr() as *const u8, q_len * 4) };
                let h_k_bytes =
                    unsafe { std::slice::from_raw_parts(h_k.as_ptr() as *const u8, k_len) };
                let h_ks_bytes =
                    unsafe { std::slice::from_raw_parts(h_ks.as_ptr() as *const u8, s_len * 4) };
                let h_vs_bytes =
                    unsafe { std::slice::from_raw_parts(h_vs.as_ptr() as *const u8, s_len * 4) };
                let h_params_bytes =
                    unsafe { std::slice::from_raw_parts(params.as_ptr() as *const u8, 12) };
                let d_q = DeviceBuf::upload_bytes(h_q_bytes).expect("upload d_q");
                let d_k = DeviceBuf::upload_bytes(h_k_bytes).expect("upload d_k");
                let d_v = DeviceBuf::upload_bytes(&h_v).expect("upload d_v");
                let d_ks = DeviceBuf::upload_bytes(h_ks_bytes).expect("upload d_ks");
                let d_vs = DeviceBuf::upload_bytes(h_vs_bytes).expect("upload d_vs");
                let d_params = DeviceBuf::upload_bytes(h_params_bytes).expect("upload params");
                let d_out = DeviceBuf::alloc(q_len * 4).expect("alloc d_out");
                let d_sa = DeviceBuf::alloc(num_heads * split_k * head_dim * 4).expect("alloc sa");
                let d_sm = DeviceBuf::alloc(num_heads * split_k * 4).expect("alloc sm");
                let d_sl = DeviceBuf::alloc(num_heads * split_k * 4).expect("alloc sl");

                let rc = unsafe {
                    oktin_gqa_attention_kv_k8v4_splitk_g(
                        d_q.as_ptr() as *const f32,
                        d_k.as_ptr() as *const i8,
                        d_v.as_ptr() as *const u8,
                        d_ks.as_ptr() as *const f32,
                        d_vs.as_ptr() as *const f32,
                        d_out.as_f32_ptr(),
                        d_sa.as_f32_ptr(),
                        d_sm.as_f32_ptr(),
                        d_sl.as_f32_ptr(),
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        d_params.as_ptr() as *const i32,
                        scale,
                        split_k as i32,
                    )
                };
                assert_eq!(rc, 0, "splitk_g failed");
                unsafe {
                    assert_eq!(oktin_cuda_synchronize(), 0);
                }
                let mut h_out = vec![0.0f32; q_len];
                unsafe {
                    assert_eq!(
                        oktin_cuda_memcpy_d2h(
                            h_out.as_mut_ptr() as *mut c_void,
                            d_out.as_ptr(),
                            q_len * 4
                        ),
                        0
                    );
                }
                let label = format!("splitk_gqa gqa={gqa} seq={seq_len}");
                let (max_abs, cos) = k8v4_cosine_and_max(&h_ref, &h_out, &label);
                assert!(
                    max_abs <= 1e-4 && cos >= 0.99999,
                    "parity failed {label}: max_abs={max_abs:.3e} cos={cos:.8}"
                );
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn test_mini_blas_w4a16_mma_parity() {
        let bf16_to_f32 = |bits: u16| -> f32 { f32::from_bits((bits as u32) << 16) };
        let make_data = |len: usize, mut seed: u64| -> Vec<f32> {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = ((seed as u32) as f32) / (u32::MAX as f32);
                v.push((u - 0.5) * 0.5);
            }
            v
        };

        let avail = crate::mini_blas::q4_w4a16_is_available();
        let cases: &[(usize, usize, usize)] = &[
            (64, 128, 64),
            (128, 128, 256),
            (129, 1024, 256),
            (256, 1024, 2048),
            (512, 3584, 256),
            (64, 3584, 2048),
        ];

        if !avail {
            // Verify clean unsupported return code on pre-Ampere (sm_50/sm_75) or when disabled.
            let (m, n, k) = cases[0];
            let d_w = DeviceBuf::alloc(n * (k / 2)).expect("alloc d_w");
            let d_s = DeviceBuf::alloc(n * (k / 64) * 2).expect("alloc d_s");
            let d_x = DeviceBuf::alloc(m * k * 4).expect("alloc d_x");
            let d_out = DeviceBuf::alloc(m * n * 4).expect("alloc d_out");
            let rc = unsafe {
                crate::mini_blas::q4_w4a16_prefill_device(crate::mini_blas::Q4W4a16PrefillArgs {
                    d_weight_q4: d_w.as_ptr() as *const u8,
                    d_scales_bf16: d_s.as_ptr(),
                    d_x: d_x.as_f32_ptr(),
                    d_out: d_out.as_f32_ptr(),
                    m,
                    n,
                    k,
                    stream: std::ptr::null_mut(),
                })
            };
            assert_ne!(rc, 0, "W4A16 prefill must report unsupported on non-sm_80+");
            return;
        }

        for &(m, n, k) in cases {
            let groups_k = k / 64;
            let mut w_q4 = vec![0u8; n * (k / 2)];
            let mut w_scales = vec![0u16; n * groups_k];
            let mut seed = ((m as u64) << 32) ^ ((n as u64) << 16) ^ (k as u64) ^ 0xA5A5_5A5A;
            for r in 0..n {
                for g in 0..groups_k {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    let sc = 0.01 + (((seed & 0xFF) as f32) / 255.0) * 0.08;
                    w_scales[r * groups_k + g] = f32_to_bf16_bits(sc);
                    for j in 0..32 {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        let q0 = (seed & 0x0F) as u8;
                        let q1 = ((seed >> 4) & 0x0F) as u8;
                        w_q4[r * (k / 2) + g * 32 + j] = q0 | (q1 << 4);
                    }
                }
            }
            let h_x = make_data(m * k, seed ^ 0x1234_5678_9ABC_DEF0);

            let d_w = DeviceBuf::upload_bytes(&w_q4).expect("upload w_q4");
            let d_s = DeviceBuf::upload_bytes(bytemuck_u16_as_bytes(&w_scales)).expect("upload s");
            let d_x = DeviceBuf::upload_bytes(unsafe {
                std::slice::from_raw_parts(h_x.as_ptr() as *const u8, h_x.len() * 4)
            })
            .expect("upload x");
            let d_out = DeviceBuf::alloc(m * n * 4).expect("alloc out");

            let rc = unsafe {
                crate::mini_blas::q4_w4a16_prefill_device(crate::mini_blas::Q4W4a16PrefillArgs {
                    d_weight_q4: d_w.as_ptr() as *const u8,
                    d_scales_bf16: d_s.as_ptr(),
                    d_x: d_x.as_f32_ptr(),
                    d_out: d_out.as_f32_ptr(),
                    m,
                    n,
                    k,
                    stream: std::ptr::null_mut(),
                })
            };
            assert_eq!(rc, 0, "W4A16 launch failed for M={m} N={n} K={k}");
            let mut h_out = vec![0.0f32; m * n];
            unsafe {
                assert_eq!(oktin_cuda_synchronize(), 0);
                assert_eq!(
                    oktin_cuda_memcpy_d2h(
                        h_out.as_mut_ptr() as *mut c_void,
                        d_out.as_ptr(),
                        m * n * 4,
                    ),
                    0
                );
            }

            // Sample boundary + strided rows to keep exact FP32 reference fast across 512x3584x2048.
            let mut check_rows: Vec<usize> = vec![0, 1, 15, 16, 31, 32, 63, m - 1];
            if m > 64 {
                check_rows.push(64);
                check_rows.push(m / 2);
            }
            check_rows.sort_unstable();
            check_rows.dedup();
            check_rows.retain(|&r| r < m);

            let mut dot = 0.0f64;
            let mut nr = 0.0f64;
            let mut no = 0.0f64;
            let mut max_abs = 0.0f64;
            let mut max_ref = 0.0f64;
            for &row in &check_rows {
                let x_row = &h_x[row * k..(row + 1) * k];
                for col in 0..n {
                    let mut sum = 0.0f64;
                    let w_row = &w_q4[col * (k / 2)..(col + 1) * (k / 2)];
                    let s_row = &w_scales[col * groups_k..(col + 1) * groups_k];
                    for (g, &s_bits) in s_row.iter().enumerate().take(groups_k) {
                        let sc = bf16_to_f32(s_bits) as f64;
                        let mut gsum = 0.0f64;
                        let x_off = g * 64;
                        let w_off = g * 32;
                        for j in 0..32 {
                            let b = w_row[w_off + j];
                            let w0 = ((b & 0x0F) as i32 - 8) as f64;
                            let w1 = ((b >> 4) as i32 - 8) as f64;
                            gsum += (x_row[x_off + 2 * j] as f64) * w0
                                + (x_row[x_off + 2 * j + 1] as f64) * w1;
                        }
                        sum += gsum * sc;
                    }
                    let got = h_out[row * n + col] as f64;
                    assert!(got.is_finite(), "non-finite W4A16 output at ({row}, {col})");
                    dot += sum * got;
                    nr += sum * sum;
                    no += got * got;
                    let abs_err = (sum - got).abs();
                    if abs_err > max_abs {
                        max_abs = abs_err;
                    }
                    if sum.abs() > max_ref {
                        max_ref = sum.abs();
                    }
                }
            }
            let cos = dot / (nr.sqrt() * no.sqrt() + 1e-18);
            let rel_to_peak = max_abs / max_ref.max(1e-6);
            assert!(
                cos >= 0.99999 && rel_to_peak <= 2.5e-2,
                "W4A16 parity failed for M={m} N={n} K={k}: cos={cos:.8} max_abs={max_abs:.4e} rel_to_peak={rel_to_peak:.4e}"
            );
        }
    }
}
