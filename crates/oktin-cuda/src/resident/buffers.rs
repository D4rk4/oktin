#[cfg(feature = "cuda")]
use super::ffi::*;
#[cfg(feature = "cuda")]
use crate::CudaError;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

/// RAII GPU VRAM allocation tied to its originating CUDA device. Automatically calls `cudaFree` on drop.
#[cfg(feature = "cuda")]
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
    device_id: i32,
}

#[cfg(feature = "cuda")]
unsafe impl Send for DeviceBuf {}
#[cfg(feature = "cuda")]
unsafe impl Sync for DeviceBuf {}

#[cfg(feature = "cuda")]
impl DeviceBuf {
    pub fn alloc(bytes: usize) -> Result<Self, CudaError> {
        let mut dev: i32 = 0;
        let _ = unsafe { oktin_cuda_get_device(&mut dev) };
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { oktin_cuda_malloc(&mut ptr, bytes.max(4)) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(Self {
            ptr,
            bytes,
            device_id: dev,
        })
    }

    pub fn alloc_on(device_id: i32, bytes: usize) -> Result<Self, CudaError> {
        let mut prev: i32 = 0;
        let _ = unsafe { oktin_cuda_get_device(&mut prev) };
        if prev != device_id {
            let rc = unsafe { oktin_cuda_set_device(device_id) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { oktin_cuda_malloc(&mut ptr, bytes.max(4)) };
        if prev != device_id {
            let _ = unsafe { oktin_cuda_set_device(prev) };
        }
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(Self {
            ptr,
            bytes,
            device_id,
        })
    }

    pub fn upload_bytes(data: &[u8]) -> Result<Self, CudaError> {
        let buf = Self::alloc(data.len())?;
        let rc =
            unsafe { oktin_cuda_memcpy_h2d(buf.ptr, data.as_ptr() as *const c_void, data.len()) };
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(buf)
    }

    pub fn upload_bytes_on(device_id: i32, data: &[u8]) -> Result<Self, CudaError> {
        let mut prev: i32 = 0;
        let _ = unsafe { oktin_cuda_get_device(&mut prev) };
        if prev != device_id {
            let rc = unsafe { oktin_cuda_set_device(device_id) };
            if rc != 0 {
                return Err(CudaError::KernelError(rc));
            }
        }
        let res = Self::upload_bytes(data);
        if prev != device_id {
            let _ = unsafe { oktin_cuda_set_device(prev) };
        }
        res
    }

    pub fn device_id(&self) -> i32 {
        self.device_id
    }

    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn as_f32_ptr(&self) -> *mut f32 {
        self.ptr as *mut f32
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

#[cfg(feature = "cuda")]
impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let mut prev: i32 = 0;
                let _ = oktin_cuda_get_device(&mut prev);
                if prev != self.device_id {
                    let _ = oktin_cuda_set_device(self.device_id);
                }
                let _ = oktin_cuda_free(self.ptr);
                if prev != self.device_id {
                    let _ = oktin_cuda_set_device(prev);
                }
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

pub use oktin_quant::quant::f32_to_bf16_bits;

/// Computes how many paged KV cache blocks fit in GPU VRAM after warmup activation profiling.
///
/// Accounts for:
/// - `used = total_vram_bytes.saturating_sub(free_vram_bytes)`
/// - `peak_overhead = peak_activation_bytes.saturating_sub(current_activation_bytes)`
/// - `target = (total_vram_bytes as f64 * clamped_ratio) as u64`, where `util_ratio` is clamped
///   to `(0.0, 0.98]` (non-finite or non-positive values return `0`).
/// - `available = target.saturating_sub(used.saturating_add(peak_overhead))`
/// - Returns `(available / bytes_per_block) as usize`, or `0` safely if `bytes_per_block == 0`.
pub fn compute_dynamic_kv_block_capacity(
    total_vram_bytes: u64,
    free_vram_bytes: u64,
    peak_activation_bytes: u64,
    current_activation_bytes: u64,
    bytes_per_block: u64,
    util_ratio: f64,
) -> usize {
    if bytes_per_block == 0 || !util_ratio.is_finite() || util_ratio <= 0.0 {
        return 0;
    }
    let ratio = util_ratio.clamp(f64::MIN_POSITIVE, 0.98);
    let used = total_vram_bytes.saturating_sub(free_vram_bytes);
    let peak_overhead = peak_activation_bytes.saturating_sub(current_activation_bytes);
    let target = ((total_vram_bytes as f64) * ratio) as u64;
    let available = target.saturating_sub(used.saturating_add(peak_overhead));
    (available / bytes_per_block) as usize
}

#[cfg(test)]
mod dynamic_kv_sizing_tests {
    use super::compute_dynamic_kv_block_capacity;

    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: u64 = 1024 * 1024;

    #[test]
    fn test_4gb_8gb_24gb_capacities() {
        let block = 4 * MIB;

        // 4 GB card: 2.5 GiB weights loaded (1.5 GiB free), 256 MiB peak overhead, 0.90 util.
        // target = 3.6 GiB, used+peak = 2.75 GiB -> 0.85 GiB available = 217 blocks.
        let cap_4g = compute_dynamic_kv_block_capacity(
            4 * GIB,
            (1.5 * GIB as f64) as u64,
            512 * MIB,
            256 * MIB,
            block,
            0.90,
        );
        let expected_4g = (((4 * GIB) as f64 * 0.90) as u64 - (2560 * MIB + 256 * MIB)) / block;
        assert_eq!(cap_4g, expected_4g as usize);

        // 8 GB card: 4.5 GiB used (3.5 GiB free), 512 MiB peak overhead, 0.90 util.
        let cap_8g = compute_dynamic_kv_block_capacity(
            8 * GIB,
            (3.5 * GIB as f64) as u64,
            768 * MIB,
            256 * MIB,
            block,
            0.90,
        );
        let expected_8g = (((8 * GIB) as f64 * 0.90) as u64 - (4608 * MIB + 512 * MIB)) / block;
        assert_eq!(cap_8g, expected_8g as usize);

        // 24 GB card: 16 GiB used (8 GiB free), 1 GiB peak overhead, 0.92 util.
        let cap_24g =
            compute_dynamic_kv_block_capacity(24 * GIB, 8 * GIB, 2 * GIB, GIB, block, 0.92);
        let expected_24g = (((24 * GIB) as f64 * 0.92) as u64 - (16 * GIB + GIB)) / block;
        assert_eq!(cap_24g, expected_24g as usize);
        assert!(cap_24g > cap_8g && cap_8g > cap_4g);
    }

    #[test]
    fn test_tight_vram_and_zero_block_size() {
        // Used + peak overhead exceeds target -> 0 blocks.
        assert_eq!(
            compute_dynamic_kv_block_capacity(4 * GIB, 256 * MIB, 512 * MIB, 0, 4 * MIB, 0.90),
            0
        );
        // Zero bytes_per_block -> 0 safely (no divide by zero).
        assert_eq!(
            compute_dynamic_kv_block_capacity(8 * GIB, 4 * GIB, 0, 0, 0, 0.90),
            0
        );
        // Available smaller than one block -> 0.
        assert_eq!(
            compute_dynamic_kv_block_capacity(GIB, 256 * MIB, 0, 0, 512 * MIB, 0.90),
            0
        );
    }

    #[test]
    fn test_util_ratio_clamping_and_saturation() {
        let block = MIB;
        let at_max = compute_dynamic_kv_block_capacity(4 * GIB, 4 * GIB, 0, 0, block, 0.98);
        let above_max = compute_dynamic_kv_block_capacity(4 * GIB, 4 * GIB, 0, 0, block, 1.50);
        assert_eq!(above_max, at_max, "util_ratio > 0.98 must clamp to 0.98");

        assert_eq!(
            compute_dynamic_kv_block_capacity(4 * GIB, 4 * GIB, 0, 0, block, 0.0),
            0
        );
        assert_eq!(
            compute_dynamic_kv_block_capacity(4 * GIB, 4 * GIB, 0, 0, block, -0.5),
            0
        );
        assert_eq!(
            compute_dynamic_kv_block_capacity(4 * GIB, 4 * GIB, 0, 0, block, f64::NAN),
            0
        );
        assert_eq!(
            compute_dynamic_kv_block_capacity(4 * GIB, 4 * GIB, 0, 0, block, f64::INFINITY),
            0
        );

        // Peak < current saturates overhead to 0; free > total saturates used to 0.
        let saturated =
            compute_dynamic_kv_block_capacity(4 * GIB, 5 * GIB, 128 * MIB, 512 * MIB, block, 0.50);
        let expected = ((4 * GIB) as f64 * 0.50) as u64 / block;
        assert_eq!(saturated, expected as usize);
    }
}

/// Chunk size per pinned host staging slot for double-buffered async H2D uploads (16 MiB x 2 = 32 MiB).
#[cfg(feature = "cuda")]
pub const PINNED_UPLOAD_CHUNK_BYTES: usize = 16 * 1024 * 1024;

/// Double-buffered pinned host uploader (`2 x 16 MiB`) with per-slot `cudaEvent_t` synchronization.
///
/// Overlaps CPU memcpy/quantization into slot `(i ^ 1)` with PCIe DMA from slot `i` on a dedicated
/// upload stream, while bounding pinned host memory to 32 MiB and keeping source slices (`mmap` or
/// staging buffers) safe to advise `MADV_DONTNEED` immediately after `upload_bytes` returns.
#[cfg(feature = "cuda")]
pub struct PinnedH2DUploader {
    device_id: i32,
    stream: *mut c_void,
    slots: [*mut c_void; 2],
    events: [*mut c_void; 2],
    in_flight: [bool; 2],
    next_slot: usize,
    chunk_bytes: usize,
}

#[cfg(feature = "cuda")]
impl PinnedH2DUploader {
    pub fn new() -> Result<Self, CudaError> {
        Self::with_chunk_bytes(PINNED_UPLOAD_CHUNK_BYTES)
    }

    pub fn with_chunk_bytes(chunk_bytes: usize) -> Result<Self, CudaError> {
        let chunk_bytes = chunk_bytes.max(64 * 1024);
        let mut device_id: i32 = 0;
        let rc_dev = unsafe { oktin_cuda_get_device(&mut device_id) };
        if rc_dev != 0 {
            return Err(CudaError::KernelError(rc_dev));
        }
        let mut stream: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { oktin_cuda_stream_create_detached(&mut stream) };
        if rc != 0 || stream.is_null() {
            return Err(CudaError::KernelError(rc));
        }

        let mut slots = [std::ptr::null_mut(); 2];
        let mut events = [std::ptr::null_mut(); 2];
        for i in 0..2 {
            let rc_h = unsafe { oktin_cuda_malloc_host(&mut slots[i], chunk_bytes) };
            let rc_e = if rc_h == 0 {
                unsafe { oktin_cuda_event_create(&mut events[i]) }
            } else {
                rc_h
            };
            if rc_h != 0 || rc_e != 0 || slots[i].is_null() || events[i].is_null() {
                for j in 0..=i {
                    if !events[j].is_null() {
                        unsafe {
                            let _ = oktin_cuda_event_destroy(events[j]);
                        }
                    }
                    if !slots[j].is_null() {
                        unsafe {
                            let _ = oktin_cuda_free_host(slots[j]);
                        }
                    }
                }
                unsafe {
                    let _ = oktin_cuda_stream_destroy(stream);
                }
                return Err(CudaError::KernelError(if rc_h != 0 { rc_h } else { rc_e }));
            }
        }

        Ok(Self {
            device_id,
            stream,
            slots,
            events,
            in_flight: [false, false],
            next_slot: 0,
            chunk_bytes,
        })
    }

    /// Switches to `self.device_id` if needed and returns an RAII guard that restores the caller's
    /// previous CUDA device on drop (including during unwinding).
    #[inline]
    fn push_device(&self) -> Result<DeviceGuard, CudaError> {
        let mut cur: i32 = 0;
        let rc_get = unsafe { oktin_cuda_get_device(&mut cur) };
        if rc_get != 0 {
            return Err(CudaError::KernelError(rc_get));
        }
        if cur != self.device_id {
            let rc_set = unsafe { oktin_cuda_set_device(self.device_id) };
            if rc_set != 0 {
                return Err(CudaError::KernelError(rc_set));
            }
            Ok(DeviceGuard(Some(cur)))
        } else {
            Ok(DeviceGuard(None))
        }
    }

    /// Allocates a `DeviceBuf` and streams `data` into VRAM via double-buffered pinned host slots.
    /// Once this method returns, all bytes of `data` have been copied into pinned staging slots
    /// (so the caller may immediately call `advise_dont_need` or reuse `data`). Call [`Self::sync`]
    /// before launching compute kernels that read the returned buffer on another stream.
    ///
    /// On any error mid-transfer, synchronizes `self.stream` before dropping `buf` so no in-flight
    /// async DMA can write into freed device memory.
    pub fn upload_bytes(&mut self, data: &[u8]) -> Result<DeviceBuf, CudaError> {
        let _dev = self.push_device()?;
        let buf = DeviceBuf::alloc(data.len())?;
        if data.is_empty() {
            return Ok(buf);
        }
        let dst_base = buf.as_ptr() as *mut u8;
        let mut offset = 0usize;
        while offset < data.len() {
            let len = (data.len() - offset).min(self.chunk_bytes);
            let slot = self.next_slot;
            self.next_slot ^= 1;

            if self.in_flight[slot] {
                let rc = unsafe { oktin_cuda_event_sync(self.events[slot]) };
                self.in_flight[slot] = false;
                if rc != 0 {
                    let _ = self.sync();
                    return Err(CudaError::KernelError(rc));
                }
            }

            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().add(offset),
                    self.slots[slot] as *mut u8,
                    len,
                );
                let rc_cp = oktin_cuda_memcpy_h2d_async(
                    dst_base.add(offset) as *mut c_void,
                    self.slots[slot] as *const c_void,
                    len,
                    self.stream,
                );
                if rc_cp != 0 {
                    let _ = self.sync();
                    return Err(CudaError::KernelError(rc_cp));
                }
                let rc_ev = oktin_cuda_event_record(self.events[slot], self.stream);
                if rc_ev != 0 {
                    // Sync stream so the just-queued async DMA completes before slot reuse or drop.
                    let _ = self.sync();
                    return Err(CudaError::KernelError(rc_ev));
                }
            }
            self.in_flight[slot] = true;
            offset += len;
        }
        Ok(buf)
    }

    pub fn upload_bf16(&mut self, raw: &[u8]) -> Result<DeviceWeight, CudaError> {
        Ok(DeviceWeight::Bf16(self.upload_bytes(raw)?))
    }

    pub fn upload_q4_raw(
        &mut self,
        packed: &[u8],
        scales_bf16: &[u8],
    ) -> Result<DeviceWeight, CudaError> {
        let data = self.upload_bytes(packed)?;
        let scales = match self.upload_bytes(scales_bf16) {
            Ok(s) => s,
            Err(e) => {
                // Ensure `data`'s in-flight async DMA finishes before `data` drops (`cudaFree`).
                let _ = self.sync();
                return Err(e);
            }
        };
        Ok(DeviceWeight::Q4 { data, scales })
    }

    /// Waits for all queued pinned H2D transfers to finish on the upload stream.
    pub fn sync(&mut self) -> Result<(), CudaError> {
        let _dev = self.push_device()?;
        let rc = unsafe { oktin_cuda_stream_sync(self.stream) };
        self.in_flight = [false, false];
        if rc != 0 {
            return Err(CudaError::KernelError(rc));
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
struct DeviceGuard(Option<i32>);

#[cfg(feature = "cuda")]
impl Drop for DeviceGuard {
    fn drop(&mut self) {
        if let Some(d) = self.0 {
            unsafe {
                let _ = oktin_cuda_set_device(d);
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl Drop for PinnedH2DUploader {
    fn drop(&mut self) {
        let _dev = self.push_device().ok();
        unsafe {
            if !self.stream.is_null() {
                let _ = oktin_cuda_stream_sync(self.stream);
            }
            for i in 0..2 {
                if !self.events[i].is_null() {
                    let _ = oktin_cuda_event_destroy(self.events[i]);
                    self.events[i] = std::ptr::null_mut();
                }
                if !self.slots[i].is_null() {
                    let _ = oktin_cuda_free_host(self.slots[i]);
                    self.slots[i] = std::ptr::null_mut();
                }
            }
            if !self.stream.is_null() {
                let _ = oktin_cuda_stream_destroy(self.stream);
                self.stream = std::ptr::null_mut();
            }
        }
    }
}

/// Symmetric group-wise Q4 (group_size = 64) quantizer for BF16 weight bytes `[out_dim, in_dim]`.
/// Returns `(packed_u8, scales_f32)` with scales pre-rounded to BF16 (round-to-nearest-even) so
/// quantized nibbles match the exact effective scale stored on GPU.
#[cfg(feature = "cuda")]
pub fn quantize_bf16_to_q4_g64(
    raw_bf16: &[u8],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<u8>, Vec<f32>) {
    if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(64) {
        return (Vec::new(), Vec::new());
    }
    let Some(required) = out_dim.checked_mul(in_dim).and_then(|v| v.checked_mul(2)) else {
        return (Vec::new(), Vec::new());
    };
    if raw_bf16.len() < required {
        return (Vec::new(), Vec::new());
    }
    let groups_per_row = in_dim / 64;
    let packed_per_row = in_dim / 2;
    let mut packed = vec![0u8; out_dim * packed_per_row];
    let mut scales = vec![0.0f32; out_dim * groups_per_row];

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    use rayon::prelude::*;
    packed
        .par_chunks_mut(packed_per_row)
        .zip(scales.par_chunks_mut(groups_per_row))
        .enumerate()
        .for_each(|(row, (row_packed, row_scales))| {
            let row_bytes = &raw_bf16[row * in_dim * 2..(row + 1) * in_dim * 2];
            for g in 0..groups_per_row {
                let group_in = &row_bytes[g * 128..(g + 1) * 128];
                let group_out = &mut row_packed[g * 32..(g + 1) * 32];
                let (_, eff_scale) =
                    oktin_quant::quant::quantize_group64_bf16scale(group_in, group_out, use_avx2);
                row_scales[g] = eff_scale;
            }
        });
    (packed, scales)
}

/// Reusable host staging buffers for streaming SafeTensors -> Q4_G64 -> VRAM uploads.
/// Eliminates 3–4 transient heap allocations per tensor on cold start.
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct Q4UploadStaging {
    pub packed: Vec<u8>,
    pub scales_bf16: Vec<u8>,
    pub bf16_scratch: Vec<u8>,
}

/// Quantizes BF16 `[out_dim, in_dim]` bytes directly into reusable `(packed, scales_bf16)` buffers,
/// skipping the intermediate `Vec<f32>` scales allocation.
#[cfg(feature = "cuda")]
pub fn quantize_bf16_to_q4_g64_into(
    raw_bf16: &[u8],
    out_dim: usize,
    in_dim: usize,
    staging: &mut Q4UploadStaging,
) -> bool {
    if !in_dim.is_multiple_of(64) {
        return false;
    }
    let Some(expected_bytes) = out_dim.checked_mul(in_dim).and_then(|v| v.checked_mul(2)) else {
        return false;
    };
    if raw_bf16.len() != expected_bytes {
        return false;
    }
    if out_dim == 0 || in_dim == 0 {
        staging.packed.clear();
        staging.scales_bf16.clear();
        return true;
    }
    let groups_per_row = in_dim / 64;
    let packed_per_row = in_dim / 2;
    let scales_bytes_per_row = groups_per_row * 2;
    staging.packed.resize(out_dim * packed_per_row, 0);
    staging
        .scales_bf16
        .resize(out_dim * scales_bytes_per_row, 0);

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = std::arch::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx2 = false;

    use rayon::prelude::*;
    staging
        .packed
        .par_chunks_mut(packed_per_row)
        .zip(staging.scales_bf16.par_chunks_mut(scales_bytes_per_row))
        .enumerate()
        .for_each(|(row, (row_packed, row_scales))| {
            let row_bytes = &raw_bf16[row * in_dim * 2..(row + 1) * in_dim * 2];
            for g in 0..groups_per_row {
                let group_in = &row_bytes[g * 128..(g + 1) * 128];
                let group_out = &mut row_packed[g * 32..(g + 1) * 32];
                let (scale_bf16, _) =
                    oktin_quant::quant::quantize_group64_bf16scale(group_in, group_out, use_avx2);
                row_scales[g * 2..g * 2 + 2].copy_from_slice(&scale_bf16.to_le_bytes());
            }
        });
    true
}

#[cfg(feature = "cuda")]
pub enum DeviceWeight {
    Bf16(DeviceBuf),
    Q4 { data: DeviceBuf, scales: DeviceBuf },
}

/// Arguments for [`DeviceWeight::gemm_batch_dp4a`].
#[cfg(feature = "cuda")]
pub struct GemmBatchDp4aArgs {
    pub d_x: *const f32,
    pub d_x_pairs: *const c_void,
    pub d_x_scales: *const f32,
    pub d_x_bias: *const f32,
    pub d_out: *mut f32,
    pub batch_m: i32,
    pub out_dim: i32,
    pub in_dim: i32,
}

#[cfg(feature = "cuda")]
impl DeviceWeight {
    pub fn upload_bf16(raw: &[u8]) -> Result<Self, CudaError> {
        Ok(Self::Bf16(DeviceBuf::upload_bytes(raw)?))
    }

    pub fn upload_q4_raw(packed: &[u8], scales_bf16: &[u8]) -> Result<Self, CudaError> {
        Ok(Self::Q4 {
            data: DeviceBuf::upload_bytes(packed)?,
            scales: DeviceBuf::upload_bytes(scales_bf16)?,
        })
    }

    pub fn quantize_bf16_to_q4_g64_packed(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<(Vec<u8>, Vec<u8>)> {
        if !in_dim.is_multiple_of(64) || raw.len() != out_dim * in_dim * 2 {
            return None;
        }
        let (packed, scales) = quantize_bf16_to_q4_g64(raw, out_dim, in_dim);
        let mut scales_bf16 = Vec::with_capacity(scales.len() * 2);
        for s in scales {
            let bits = f32_to_bf16_bits(s);
            scales_bf16.extend_from_slice(&bits.to_le_bytes());
        }
        Some((packed, scales_bf16))
    }

    pub fn upload_q4_from_bf16(
        raw: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Self, CudaError> {
        if let Some((packed, scales_bf16)) =
            Self::quantize_bf16_to_q4_g64_packed(raw, out_dim, in_dim)
        {
            Self::upload_q4_raw(&packed, &scales_bf16)
        } else {
            Self::upload_bf16(raw)
        }
    }

    pub fn bytes(&self) -> usize {
        match self {
            Self::Bf16(b) => b.bytes(),
            Self::Q4 { data, scales } => data.bytes() + scales.bytes(),
        }
    }

    /// Launches the BF16 or Q4_G64 GEMV kernel into `d_out`.
    ///
    /// # Safety
    /// `d_x` must be 16-byte aligned (for `float4` vector loads) and point to at least `in_dim`
    /// valid device `f32` elements; `d_out` must point to at least `out_dim` writable device
    /// `f32` elements. For `Q4` weights, `in_dim` must be a multiple of 64.
    #[inline]
    pub unsafe fn gemv(&self, d_x: *const f32, d_out: *mut f32, out_dim: i32, in_dim: i32) -> i32 {
        unsafe {
            match self {
                Self::Bf16(b) => oktin_bf16_gemv_fast(b.as_ptr(), d_x, d_out, out_dim, in_dim),
                Self::Q4 { data, scales } => oktin_q4_gemv_fast(
                    data.as_ptr() as *const u8,
                    scales.as_ptr() as *const c_void,
                    d_x,
                    d_out,
                    out_dim,
                    in_dim,
                ),
            }
        }
    }

    /// Launches the batched BF16 or Q4_G64 prefill GEMM kernel into `d_out`.
    /// # Safety
    /// For `Q4` weights with `in_dim % 64 == 0`, `d_x_pairs`, `d_x_scales`, and `d_x_bias` must
    /// hold the `oktin_quantize_q8_g64_batch` output for `d_x`.
    #[inline]
    pub unsafe fn gemm_batch_dp4a(&self, args: GemmBatchDp4aArgs) -> i32 {
        let GemmBatchDp4aArgs {
            d_x,
            d_x_pairs,
            d_x_scales,
            d_x_bias,
            d_out,
            batch_m,
            out_dim,
            in_dim,
        } = args;
        unsafe {
            match self {
                Self::Bf16(b) => {
                    if batch_m >= 16 && out_dim > 0 && in_dim > 0 {
                        // SAFETY: Caller guarantees `d_x` holds at least `batch_m * in_dim` valid f32
                        // elements, `d_out` holds at least `batch_m * out_dim` writable f32 elements,
                        // and `b` holds the BF16 weight matrix `[out_dim, in_dim]`.
                        // Route M >= 16 directly through `select_regime` -> `PrefillTiled` (WMMA Tensor Core)
                        // so short prompts (e.g. M=30 on A100/L4) avoid falling back to GEMV.
                        crate::mini_blas::bf16_gemm_device(
                            b.as_ptr(),
                            d_x,
                            d_out,
                            batch_m as usize,
                            out_dim as usize,
                            in_dim as usize,
                        )
                    } else {
                        oktin_bf16_gemv_matmul(b.as_ptr(), d_x, d_out, batch_m, out_dim, in_dim)
                    }
                }
                Self::Q4 { data, scales } => {
                    if in_dim > 0 && (in_dim % 64) == 0 {
                        oktin_q4_gemm_dp4a_prefill(
                            data.as_ptr() as *const u8,
                            scales.as_ptr() as *const c_void,
                            d_x_pairs,
                            d_x_scales,
                            d_x_bias,
                            d_out,
                            batch_m,
                            out_dim,
                            in_dim,
                        )
                    } else {
                        oktin_q4_gemm_prefill(
                            data.as_ptr() as *const u8,
                            scales.as_ptr() as *const c_void,
                            d_x,
                            d_out,
                            batch_m,
                            out_dim,
                            in_dim,
                        )
                    }
                }
            }
        }
    }

    /// Stream-explicit variant of [`Self::gemm_batch_dp4a`] that dispatches the SMEM-tiled
    /// INT8 `__dp4a` prefill kernel on `stream` for `Q4` weights when `batch_m >= 32` and
    /// `in_dim % 64 == 0` (benchmarked 1.86x–4.80x faster on RTX 3050).
    ///
    /// # Safety
    /// Same safety requirements as [`Self::gemm_batch_dp4a`]. Additionally, `stream` must be
    /// the active CUDA stream for preceding/subsequent kernels so launches stay ordered.
    #[inline]
    pub unsafe fn gemm_batch_dp4a_on_stream(
        &self,
        args: GemmBatchDp4aArgs,
        stream: *mut c_void,
    ) -> i32 {
        if args.batch_m > 64
            && args.out_dim > 0
            && args.in_dim > 0
            && let Self::Bf16(b) = self
        {
            // SAFETY: Caller satisfies all `gemm_batch_dp4a` preconditions and `stream` matches
            // surrounding launches on `self.decode_stream` (avoids implicit stream-0 sync).
            return unsafe {
                crate::mini_blas::bf16_gemm_device_on_stream(
                    b.as_ptr(),
                    args.d_x,
                    args.d_out,
                    args.batch_m as usize,
                    args.out_dim as usize,
                    args.in_dim as usize,
                    stream,
                )
            };
        }
        if args.batch_m >= 32
            && args.out_dim > 0
            && args.in_dim > 0
            && (args.in_dim % 64) == 0
            && let Self::Q4 { data, scales } = self
        {
            // SAFETY: Caller guarantees `args` pointers match `[out_dim, in_dim/2]`,
            // `[out_dim, in_dim/64]`, `[batch_m, in_dim/8]`, `[batch_m, in_dim/64]`, and
            // `[batch_m, out_dim]` with `in_dim % 64 == 0`, and `stream` is the active stream.
            return unsafe {
                crate::mini_blas::q4_dp4a_prefill_device(crate::mini_blas::Q4Dp4aPrefillArgs {
                    d_weight_q4: data.as_ptr() as *const u8,
                    d_scales_bf16: scales.as_ptr() as *const c_void,
                    d_x_pairs: args.d_x_pairs,
                    d_x_scales: args.d_x_scales,
                    d_x_bias: args.d_x_bias,
                    d_out: args.d_out,
                    m: args.batch_m as usize,
                    n: args.out_dim as usize,
                    k: args.in_dim as usize,
                    stream,
                })
            };
        }
        // SAFETY: Caller satisfies all `gemm_batch_dp4a` preconditions.
        unsafe { self.gemm_batch_dp4a(args) }
    }

    /// Launches the Ampere+ single-kernel W4A16 BF16 Tensor Core prefill GEMM directly on
    /// FP32 activations (skipping runtime Q8 activation quantization) for `Q4` weights when
    /// `batch_m >= 64` and `in_dim % 64 == 0`, or the matching BF16 prefill GEMM for `Bf16`
    /// weights.
    ///
    /// # Safety
    /// Caller must ensure `d_x` (`[batch_m, in_dim]`) and `d_out` (`[batch_m, out_dim]`) are
    /// valid 16-byte-aligned device buffers, `stream` is the active CUDA stream, and
    /// `crate::mini_blas::q4_w4a16_is_available()` was verified true for `Q4` weights.
    #[inline]
    pub unsafe fn gemm_batch_w4a16_on_stream(
        &self,
        d_x: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32 {
        // SAFETY: Caller satisfies all `gemm_batch_w4a16_min_m_on_stream` preconditions.
        unsafe {
            self.gemm_batch_w4a16_min_m_on_stream(d_x, d_out, batch_m, out_dim, in_dim, 64, stream)
        }
    }

    /// Speculative-verification variant of [`Self::gemm_batch_w4a16_on_stream`] that routes
    /// small verification batches (`batch_m >= 2`, e.g. `K+1 = 2..=9`) through the Ampere+
    /// W4A16 BF16 Tensor Core kernel directly on FP32 activations, skipping runtime Q8
    /// activation quantization and reusing the single Phase 3 W4A16 kernel without binary bloat.
    ///
    /// # Safety
    /// Same safety requirements as [`Self::gemm_batch_w4a16_on_stream`]. Additionally, `stream`
    /// must match the thread-local active CUDA stream (`oktin_cuda_set_active_stream`) so
    /// `Bf16` (`batch_m <= 64`) and non-W4A16 fallbacks stay ordered on the same stream.
    #[inline]
    pub unsafe fn gemm_batch_w4a16_speculative_on_stream(
        &self,
        d_x: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
        stream: *mut c_void,
    ) -> i32 {
        // SAFETY: Caller satisfies all `gemm_batch_w4a16_min_m_on_stream` preconditions.
        unsafe {
            self.gemm_batch_w4a16_min_m_on_stream(d_x, d_out, batch_m, out_dim, in_dim, 2, stream)
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn gemm_batch_w4a16_min_m_on_stream(
        &self,
        d_x: *const f32,
        d_out: *mut f32,
        batch_m: i32,
        out_dim: i32,
        in_dim: i32,
        min_m: i32,
        stream: *mut c_void,
    ) -> i32 {
        if batch_m <= 0 || out_dim <= 0 || in_dim <= 0 {
            return 0;
        }
        match self {
            Self::Bf16(b) => {
                if batch_m > 64 {
                    // SAFETY: Caller guarantees valid device buffers and active `stream`.
                    unsafe {
                        crate::mini_blas::bf16_gemm_device_on_stream(
                            b.as_ptr(),
                            d_x,
                            d_out,
                            batch_m as usize,
                            out_dim as usize,
                            in_dim as usize,
                            stream,
                        )
                    }
                } else {
                    // SAFETY: Caller guarantees valid device buffers for `batch_m`, `out_dim`, `in_dim`.
                    unsafe {
                        oktin_bf16_gemv_matmul(b.as_ptr(), d_x, d_out, batch_m, out_dim, in_dim)
                    }
                }
            }
            Self::Q4 { data, scales } => {
                if batch_m >= min_m && (in_dim % 64) == 0 {
                    // SAFETY: Caller guarantees 16B-aligned buffers, `in_dim % 64 == 0`, and W4A16 support.
                    unsafe {
                        crate::mini_blas::q4_w4a16_prefill_device(
                            crate::mini_blas::Q4W4a16PrefillArgs {
                                d_weight_q4: data.as_ptr() as *const u8,
                                d_scales_bf16: scales.as_ptr() as *const c_void,
                                d_x,
                                d_out,
                                m: batch_m as usize,
                                n: out_dim as usize,
                                k: in_dim as usize,
                                stream,
                            },
                        )
                    }
                } else {
                    // SAFETY: Caller guarantees valid Q4 weight, scale, input, and output device buffers.
                    unsafe {
                        oktin_q4_gemm_prefill(
                            data.as_ptr() as *const u8,
                            scales.as_ptr() as *const c_void,
                            d_x,
                            d_out,
                            batch_m,
                            out_dim,
                            in_dim,
                        )
                    }
                }
            }
        }
    }

    #[inline]
    pub fn q4_ptrs(&self) -> Option<(*const u8, *const c_void)> {
        match self {
            Self::Q4 { data, scales } => {
                Some((data.as_ptr() as *const u8, scales.as_ptr() as *const c_void))
            }
            Self::Bf16(_) => None,
        }
    }
}

#[cfg(feature = "cuda")]
pub struct ResidentLayerWeights {
    pub in_norm: DeviceBuf,
    pub q_w: DeviceWeight,
    pub q_b: Option<DeviceBuf>,
    pub q_norm: Option<DeviceBuf>,
    pub k_w: DeviceWeight,
    pub k_b: Option<DeviceBuf>,
    pub k_norm: Option<DeviceBuf>,
    pub v_w: DeviceWeight,
    pub v_b: Option<DeviceBuf>,
    pub o_w: DeviceWeight,
    pub post_norm: DeviceBuf,
    pub gate_w: DeviceWeight,
    pub up_w: DeviceWeight,
    pub down_w: DeviceWeight,
}

#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct ResidentConfig {
    pub hidden: usize,
    pub q_dim: usize,
    pub kv_dim: usize,
    pub inter_dim: usize,
    pub vocab: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rotary_dim: usize,
    pub rms_eps: f32,
    pub rope_theta: f32,
    pub max_seq: usize,
}

/// Sampling configuration and logit sampler re-exported from `oktin_backend::math`
/// (zero dependency on `oktin-core`).
#[cfg(feature = "cuda")]
pub use oktin_backend::math::{SamplingConfig, sample_logits};

/// Returns free VRAM in bytes on the currently active CUDA device.
#[cfg(feature = "cuda")]
pub fn cuda_current_device_free_vram_bytes() -> Option<u64> {
    let mut dev: i32 = 0;
    let mut free_b: usize = 0;
    let mut total_b: usize = 0;
    if unsafe {
        oktin_cuda_get_device(&mut dev) == 0
            && oktin_cuda_mem_info_device(dev, &mut free_b, &mut total_b) == 0
    } {
        Some(free_b as u64)
    } else {
        None
    }
}

/// Reusable GPU BF16 -> Q4_G64 quantizer (`sm_60+`) backed by `oktin_quantize_bf16_to_q4_g64_ieee`.
/// Reuses a single grow-only BF16 staging buffer and synchronizes before returning so the
/// next layer's H2D upload can never overwrite live input.
#[cfg(feature = "cuda")]
#[derive(Default)]
pub struct GpuQ4Quantizer {
    d_in_bf16: Option<DeviceBuf>,
}

#[cfg(feature = "cuda")]
impl GpuQ4Quantizer {
    pub fn new() -> Self {
        Self { d_in_bf16: None }
    }

    /// Releases the reusable BF16 staging buffer immediately (e.g., after large
    /// `embed_tokens`/`lm_head` tensors or when falling back to CPU quantization).
    pub fn clear_staging(&mut self) {
        self.d_in_bf16 = None;
    }

    pub fn quantize_bf16_to_device_weight(
        &mut self,
        bf16_bytes: &[u8],
        out_dim: usize,
        in_dim: usize,
        d2h_for_cache: Option<&mut Q4UploadStaging>,
    ) -> Result<DeviceWeight, CudaError> {
        if out_dim == 0 || in_dim == 0 || !in_dim.is_multiple_of(64) {
            return Err(CudaError::KernelError(-1));
        }
        let expected_bytes = out_dim
            .checked_mul(in_dim)
            .and_then(|v| v.checked_mul(2))
            .ok_or(CudaError::KernelError(-1))?;
        if bf16_bytes.len() != expected_bytes {
            return Err(CudaError::KernelError(-1));
        }
        let total_groups = out_dim
            .checked_mul(in_dim / 64)
            .ok_or(CudaError::KernelError(-1))?;
        let q4_bytes = total_groups
            .checked_mul(32)
            .ok_or(CudaError::KernelError(-1))?;
        let scale_bytes = total_groups
            .checked_mul(2)
            .ok_or(CudaError::KernelError(-1))?;

        let mut cur_dev: i32 = 0;
        let rc_dev = unsafe { oktin_cuda_get_device(&mut cur_dev) };
        if rc_dev != 0 {
            return Err(CudaError::KernelError(rc_dev));
        }
        let need_realloc = self
            .d_in_bf16
            .as_ref()
            .is_none_or(|b| b.bytes() < expected_bytes || b.device_id() != cur_dev);
        if need_realloc {
            self.d_in_bf16 = None; // free old staging before allocating larger/new-device one
            self.d_in_bf16 = Some(DeviceBuf::alloc(expected_bytes)?);
        }
        let d_in = self.d_in_bf16.as_ref().ok_or(CudaError::KernelError(-1))?;
        let rc_h2d = unsafe {
            oktin_cuda_memcpy_h2d(
                d_in.as_ptr(),
                bf16_bytes.as_ptr() as *const c_void,
                expected_bytes,
            )
        };
        if rc_h2d != 0 {
            return Err(CudaError::KernelError(rc_h2d));
        }

        let d_q4 = DeviceBuf::alloc(q4_bytes)?;
        let d_scales = DeviceBuf::alloc(scale_bytes)?;
        let rc_k = unsafe {
            oktin_quantize_bf16_to_q4_g64_ieee(
                d_in.as_ptr() as *const c_void,
                d_q4.as_ptr() as *mut u8,
                d_scales.as_ptr(),
                total_groups,
            )
        };
        if rc_k != 0 {
            return Err(CudaError::KernelError(rc_k));
        }
        // Sync only stream 0 (where h2d + quantize ran) so PinnedH2DUploader's detached
        // non-blocking stream is never stalled.
        let rc_sync = unsafe { oktin_cuda_stream_sync(std::ptr::null_mut()) };
        if rc_sync != 0 {
            return Err(CudaError::KernelError(rc_sync));
        }

        if let Some(st) = d2h_for_cache {
            st.packed.resize(q4_bytes, 0);
            st.scales_bf16.resize(scale_bytes, 0);
            let rc1 = unsafe {
                oktin_cuda_memcpy_d2h(
                    st.packed.as_mut_ptr() as *mut c_void,
                    d_q4.as_ptr(),
                    q4_bytes,
                )
            };
            if rc1 != 0 {
                return Err(CudaError::KernelError(rc1));
            }
            let rc2 = unsafe {
                oktin_cuda_memcpy_d2h(
                    st.scales_bf16.as_mut_ptr() as *mut c_void,
                    d_scales.as_ptr(),
                    scale_bytes,
                )
            };
            if rc2 != 0 {
                return Err(CudaError::KernelError(rc2));
            }
        }

        Ok(DeviceWeight::Q4 {
            data: d_q4,
            scales: d_scales,
        })
    }
}

/// Returns exact device scratchpad bytes required for `PrefillScratch::alloc(cfg, chunk)`.
#[cfg(feature = "cuda")]
pub fn prefill_scratch_bytes(cfg: &ResidentConfig, chunk: usize) -> usize {
    if chunk == 0 {
        return 0;
    }
    let max_dim = cfg.hidden.max(cfg.q_dim).max(cfg.inter_dim);
    let max_pairs = chunk.saturating_mul(max_dim.div_ceil(8));
    let max_groups = chunk.saturating_mul(max_dim.div_ceil(64));
    let alloc_sz = |n: usize| n.max(4);
    alloc_sz(chunk.saturating_mul(4))
        .saturating_add(alloc_sz(chunk.saturating_mul(cfg.hidden).saturating_mul(4)))
        .saturating_add(alloc_sz(chunk.saturating_mul(cfg.hidden).saturating_mul(4)))
        .saturating_add(alloc_sz(chunk.saturating_mul(cfg.q_dim).saturating_mul(4)))
        .saturating_add(alloc_sz(chunk.saturating_mul(cfg.kv_dim).saturating_mul(4)))
        .saturating_add(alloc_sz(chunk.saturating_mul(cfg.kv_dim).saturating_mul(4)))
        .saturating_add(alloc_sz(chunk.saturating_mul(cfg.q_dim).saturating_mul(4)))
        .saturating_add(alloc_sz(chunk.saturating_mul(cfg.hidden).saturating_mul(4)))
        .saturating_add(alloc_sz(
            chunk.saturating_mul(cfg.inter_dim).saturating_mul(4),
        ))
        .saturating_add(alloc_sz(
            chunk.saturating_mul(cfg.inter_dim).saturating_mul(4),
        ))
        .saturating_add(alloc_sz(max_pairs.saturating_mul(8)))
        .saturating_add(alloc_sz(max_groups.saturating_mul(4)))
        .saturating_add(alloc_sz(max_groups.saturating_mul(4)))
}

#[cfg(feature = "cuda")]
pub(super) struct PrefillScratch {
    pub(super) max_m: usize,
    pub(super) b_tokens: DeviceBuf,
    pub(super) b_hidden: DeviceBuf,
    pub(super) b_normed: DeviceBuf,
    pub(super) b_q: DeviceBuf,
    pub(super) b_k: DeviceBuf,
    pub(super) b_v: DeviceBuf,
    pub(super) b_attn: DeviceBuf,
    pub(super) b_proj: DeviceBuf,
    pub(super) b_gate: DeviceBuf,
    pub(super) b_up: DeviceBuf,
    pub(super) b_x_pairs: DeviceBuf,
    pub(super) b_x_scales: DeviceBuf,
    pub(super) b_x_bias: DeviceBuf,
}

#[cfg(feature = "cuda")]
impl PrefillScratch {
    pub(super) fn alloc(cfg: &ResidentConfig, max_m: usize) -> Result<Self, CudaError> {
        let max_dim = cfg.hidden.max(cfg.q_dim).max(cfg.inter_dim);
        let max_pairs = max_m * max_dim.div_ceil(8);
        let max_groups = max_m * max_dim.div_ceil(64);
        Ok(Self {
            max_m,
            b_tokens: DeviceBuf::alloc(max_m * 4)?,
            b_hidden: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_normed: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_q: DeviceBuf::alloc(max_m * cfg.q_dim * 4)?,
            b_k: DeviceBuf::alloc(max_m * cfg.kv_dim * 4)?,
            b_v: DeviceBuf::alloc(max_m * cfg.kv_dim * 4)?,
            b_attn: DeviceBuf::alloc(max_m * cfg.q_dim * 4)?,
            b_proj: DeviceBuf::alloc(max_m * cfg.hidden * 4)?,
            b_gate: DeviceBuf::alloc(max_m * cfg.inter_dim * 4)?,
            b_up: DeviceBuf::alloc(max_m * cfg.inter_dim * 4)?,
            b_x_pairs: DeviceBuf::alloc(max_pairs * 8)?,
            b_x_scales: DeviceBuf::alloc(max_groups * 4)?,
            b_x_bias: DeviceBuf::alloc(max_groups * 4)?,
        })
    }
}

#[cfg(all(test, feature = "cuda"))]
mod pr3a_pinned_upload_tests {
    use super::*;

    #[test]
    fn test_pinned_h2d_uploader_multi_chunk_wraparound() {
        let stream_before = unsafe { oktin_cuda_get_active_stream() };
        let mut uploader =
            PinnedH2DUploader::with_chunk_bytes(64 * 1024).expect("PinnedH2DUploader init");
        assert_eq!(
            unsafe { oktin_cuda_get_active_stream() },
            stream_before,
            "PinnedH2DUploader must not clobber active decode stream"
        );
        // Empty upload
        let empty = uploader.upload_bytes(&[]).expect("empty upload");
        assert_eq!(empty.bytes(), 0);

        // Multi-chunk upload exceeding 2x chunk_bytes (forces >= 4 slot wraps)
        let n_f32 = (64 * 1024 * 5) / 4 + 17;
        let expected: Vec<f32> = (0..n_f32)
            .map(|i| ((i % 251) as f32) * 0.125 - 10.0)
            .collect();
        let raw = unsafe {
            std::slice::from_raw_parts(expected.as_ptr() as *const u8, expected.len() * 4)
        };
        let d_buf = uploader.upload_bytes(raw).expect("multi-chunk upload");
        uploader.sync().expect("sync after upload");

        let mut got = vec![0.0f32; n_f32];
        let rc = unsafe {
            oktin_cuda_memcpy_d2h(
                got.as_mut_ptr() as *mut c_void,
                d_buf.as_ptr(),
                got.len() * 4,
            )
        };
        assert_eq!(rc, 0, "oktin_cuda_memcpy_d2h failed with {rc}");
        assert_eq!(got, expected);
        drop(uploader);
        assert_eq!(
            unsafe { oktin_cuda_get_active_stream() },
            stream_before,
            "PinnedH2DUploader::drop must not clobber active decode stream"
        );
    }

    #[test]
    fn test_pr_c_gpu_q4_quantize_bit_exact_vs_cpu() {
        let sm = super::super::cuda_sm_version()
            .map(|(maj, min)| maj * 10 + min)
            .unwrap_or(0);
        let out_dim = 8usize;
        let in_dim = 128usize; // 16 groups of 64
        let mut bf16_u16 = Vec::with_capacity(out_dim * in_dim);
        for g in 0..(out_dim * (in_dim / 64)) {
            for j in 0..64 {
                let v: f32 = match (g, j) {
                    (0, _) => 0.0,                         // all-zero group
                    (1, 0) => f32::NAN,                    // NaN sanitize
                    (1, 1) => f32::INFINITY,               // +Inf sanitize
                    (1, 2) => f32::NEG_INFINITY,           // -Inf sanitize
                    (1, k) => ((k as f32) - 32.0) * 0.125, // normal + ties
                    (2, k) => {
                        if k % 2 == 0 {
                            0.5
                        } else {
                            -0.5
                        }
                    } // exact x.5 ties
                    (3, k) => ((k as f32) - 31.5) * 1.0e-3, // small values
                    (4, k) => {
                        // BF16 subnormal-only group (0x0001..0x0040 / negative subnormals)
                        let raw: u16 = if k % 2 == 0 {
                            (k as u16) + 1
                        } else {
                            0x8000u16 | ((k as u16) + 1)
                        };
                        bf16_u16.push(raw);
                        continue;
                    }
                    _ => (((g * 73 + j * 37) % 251) as f32 - 125.0) * 0.03,
                };
                bf16_u16.push(super::super::f32_to_bf16_bits(v));
            }
        }
        let bf16_bytes: Vec<u8> = bf16_u16.iter().flat_map(|x| x.to_le_bytes()).collect();

        let mut cpu_st = Q4UploadStaging::default();
        assert!(super::super::quantize_bf16_to_q4_g64_into(
            &bf16_bytes,
            out_dim,
            in_dim,
            &mut cpu_st
        ));

        let mut gpu_q = GpuQ4Quantizer::new();
        let mut gpu_st = Q4UploadStaging::default();
        let res =
            gpu_q.quantize_bf16_to_device_weight(&bf16_bytes, out_dim, in_dim, Some(&mut gpu_st));
        if sm < 60 {
            assert!(
                res.is_err(),
                "sm_{sm} (< 60) must reject GPU quantizer with NotSupported"
            );
            return;
        }
        res.expect("GPU Q4 quantize should succeed on sm_60+");
        assert_eq!(
            gpu_st.scales_bf16, cpu_st.scales_bf16,
            "BF16 scales mismatch"
        );
        assert_eq!(gpu_st.packed, cpu_st.packed, "packed Q4 nibbles mismatch");
    }
}
