//! Native non-GGUF symmetric group-wise 4-bit quantization (`Q4_G64`, group size = 64).
//!
//! Packing layout (matches `crates/oktin-cuda/kernels/oktin_kernels.cu`):
//! - 2 signed 4-bit weights `q in [-8, 7]` per byte, stored unsigned `u = q + 8`:
//!   `byte = (u0 & 0x0F) | ((u1 & 0x0F) << 4)`.
//! - 1 `f32` scale per group of 64 weights (`scale = max_abs / 7.0`).
//! - Effective size: `0.5625 bytes/weight` (3.55x smaller than BF16).

pub const Q4_GROUP_SIZE: usize = 64;

#[derive(Debug, Clone)]
pub struct Q4Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    /// Row-major `[out_dim, in_dim / 2]` when `tiled_4row == false`, or 4-row interleaved
    /// tiles `[tile_t, group_g, row_0..3 (32 B each)]` followed by row-major tail rows
    /// (`out_dim % 4`) when `tiled_4row == true`.
    pub packed: Vec<u8>,
    /// Row-major `[out_dim, in_dim / 64]` when `tiled_4row == false`, or 4-row interleaved
    /// tiles `[tile_t, group_g, row_0..3 (4 f32s)]` followed by row-major tail rows when
    /// `tiled_4row == true`.
    pub scales: Vec<f32>,
    /// When `true`, full 4-row tiles (`0..(out_dim & !3)`) are stored in `[tile_t, group_g, row_0..3]`
    /// contiguous layout so AVX2/VNNI 4-row kernels stream 1 sequential weight buffer and 1 scale buffer.
    pub tiled_4row: bool,
    /// When `true`, full 16-row tiles (`0..(out_dim & !15)`) are stored in `[tile_t, group_g, row_0..15]`
    /// contiguous layout (512 B = 8 cache lines per K-group) for AVX-512 VNNI `vpdpbusd`.
    pub tiled_16row: bool,
}

#[inline]
fn bf16_bytes_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
}

/// IEEE-754 round-to-nearest-even conversion from `f32` to `bfloat16` bits.
#[inline]
pub fn f32_to_bf16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp = (bits >> 23) & 0xFF;
    if exp == 0xFF {
        return if (bits & 0x007F_FFFF) != 0 {
            ((bits >> 16) as u16) | 0x0040
        } else {
            (bits >> 16) as u16
        };
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) >> 16) as u16
}

#[inline]
fn quantize_group64_scalar_core<const BF16_SCALE: bool>(
    group_bf16: &[u8],
    out_packed: &mut [u8],
) -> (u16, f32) {
    debug_assert_eq!(group_bf16.len(), 128);
    debug_assert_eq!(out_packed.len(), 32);
    let mut max_abs = 0.0f32;
    for k in 0..Q4_GROUP_SIZE {
        let b = k * 2;
        let vf = bf16_bytes_to_f32(group_bf16[b], group_bf16[b + 1]);
        let v = if vf.is_finite() { vf.abs() } else { 0.0 };
        if v > max_abs {
            max_abs = v;
        }
    }
    let raw_scale = if max_abs > 0.0 {
        (max_abs / 7.0).max(1e-30)
    } else {
        1.0
    };
    let (scale_bf16, eff_scale) = if BF16_SCALE {
        let bf = f32_to_bf16_bits(raw_scale);
        (bf, f32::from_bits((bf as u32) << 16).max(1e-30))
    } else {
        (0u16, raw_scale)
    };
    let inv_scale = 1.0 / eff_scale;

    for (pair, dst) in out_packed.iter_mut().enumerate().take(Q4_GROUP_SIZE / 2) {
        let b0 = pair * 4;
        let b1 = pair * 4 + 2;
        let v0_raw = bf16_bytes_to_f32(group_bf16[b0], group_bf16[b0 + 1]);
        let v1_raw = bf16_bytes_to_f32(group_bf16[b1], group_bf16[b1 + 1]);
        let v0 = if v0_raw.is_finite() { v0_raw } else { 0.0 };
        let v1 = if v1_raw.is_finite() { v1_raw } else { 0.0 };
        let q0 = (v0 * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
        let q1 = (v1 * inv_scale).round().clamp(-8.0, 7.0) as i32 + 8;
        *dst = ((q0 as u8) & 0x0F) | (((q1 as u8) & 0x0F) << 4);
    }
    (scale_bf16, eff_scale)
}

#[inline]
fn quantize_group64_scalar(group_bf16: &[u8], out_packed: &mut [u8]) -> f32 {
    quantize_group64_scalar_core::<false>(group_bf16, out_packed).1
}

/// AVX2 implementation of `Q4_G64` 64-weight group quantization with bit-exact
/// round-half-away-from-zero parity against `quantize_group64_scalar_core`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_group64_avx2_core<const BF16_SCALE: bool>(
    group_bf16: &[u8],
    out_packed: &mut [u8],
) -> (u16, f32) {
    use std::arch::x86_64::*;
    debug_assert_eq!(group_bf16.len(), 128);
    debug_assert_eq!(out_packed.len(), 32);

    let sign_bit = _mm256_set1_ps(-0.0);
    let abs_mask = _mm256_set1_epi32(0x7FFF_FFFF);
    let exp_inf = _mm256_set1_epi32(0x7F80_0000);
    let mut vals = [_mm256_setzero_ps(); 8];
    let mut vmax = _mm256_setzero_ps();

    let src_ptr = group_bf16.as_ptr();
    for (i, slot) in vals.iter_mut().enumerate() {
        // SAFETY: group_bf16 has 128 bytes; i * 16 + 16 <= 128.
        let raw = unsafe { _mm_loadu_si128(src_ptr.add(i * 16) as *const __m128i) };
        let bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
        let abs_bits = _mm256_and_si256(bits, abs_mask);
        let finite_mask = _mm256_cmpgt_epi32(exp_inf, abs_bits);
        let vf = _mm256_and_ps(_mm256_castsi256_ps(bits), _mm256_castsi256_ps(finite_mask));
        *slot = vf;
        let av = _mm256_andnot_ps(sign_bit, vf);
        vmax = _mm256_max_ps(vmax, av);
    }

    // Horizontal max across 8 lanes of vmax
    let hi128 = _mm256_extractf128_ps(vmax, 1);
    let lo128 = _mm256_castps256_ps128(vmax);
    let m4 = _mm_max_ps(lo128, hi128);
    let m2 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
    let m1 = _mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 0x01));
    let max_abs = _mm_cvtss_f32(m1);

    let raw_scale = if max_abs > 0.0 {
        (max_abs / 7.0).max(1e-30)
    } else {
        1.0
    };
    let (scale_bf16, eff_scale) = if BF16_SCALE {
        let bf = f32_to_bf16_bits(raw_scale);
        (bf, f32::from_bits((bf as u32) << 16).max(1e-30))
    } else {
        (0u16, raw_scale)
    };
    let inv_scale_v = _mm256_set1_ps(1.0 / eff_scale);
    let lo_clamp = _mm256_set1_ps(-8.0);
    let hi_clamp = _mm256_set1_ps(7.0);
    // 0.5 - 2^-25: matches Rust f32::round() (round-half-away-from-zero) for all values in [-8.0, 7.0].
    let half_down = _mm256_set1_ps(f32::from_bits(0x3EFF_FFFF));
    let bias8 = _mm256_set1_epi32(8);
    let nibble_mul = _mm_set1_epi16(0x1001);

    let dst_ptr = out_packed.as_mut_ptr();
    for chunk in 0..4 {
        let a_scaled = _mm256_mul_ps(vals[chunk * 2], inv_scale_v);
        let a_clamped = _mm256_min_ps(_mm256_max_ps(a_scaled, lo_clamp), hi_clamp);
        let a_round_off = _mm256_or_ps(_mm256_and_ps(a_clamped, sign_bit), half_down);
        let qa = _mm256_add_epi32(
            _mm256_cvttps_epi32(_mm256_add_ps(a_clamped, a_round_off)),
            bias8,
        );

        let b_scaled = _mm256_mul_ps(vals[chunk * 2 + 1], inv_scale_v);
        let b_clamped = _mm256_min_ps(_mm256_max_ps(b_scaled, lo_clamp), hi_clamp);
        let b_round_off = _mm256_or_ps(_mm256_and_ps(b_clamped, sign_bit), half_down);
        let qb = _mm256_add_epi32(
            _mm256_cvttps_epi32(_mm256_add_ps(b_clamped, b_round_off)),
            bias8,
        );

        let p16 = _mm256_packus_epi32(qa, qb);
        let p16_ord = _mm256_permute4x64_epi64(p16, 0xD8);
        let u8_16 = _mm_packus_epi16(
            _mm256_castsi256_si128(p16_ord),
            _mm256_extracti128_si256(p16_ord, 1),
        );
        let nib16 = _mm_maddubs_epi16(u8_16, nibble_mul);
        let packed8 = _mm_packus_epi16(nib16, nib16);
        // SAFETY: out_packed has 32 bytes; chunk * 8 + 8 <= 32.
        unsafe { _mm_storel_epi64(dst_ptr.add(chunk * 8) as *mut __m128i, packed8) };
    }

    (scale_bf16, eff_scale)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_group64_avx2(group_bf16: &[u8], out_packed: &mut [u8]) -> f32 {
    unsafe { quantize_group64_avx2_core::<false>(group_bf16, out_packed).1 }
}

/// Quantizes one 64-weight BF16 group (`128` bytes -> `32` packed nibble bytes) using BF16-rounded
/// scale (round-to-nearest-even), returning `(scale_bf16_bits, eff_scale_f32)`.
#[inline]
pub fn quantize_group64_bf16scale(
    group_bf16: &[u8],
    out_packed: &mut [u8],
    use_avx2: bool,
) -> (u16, f32) {
    assert_eq!(group_bf16.len(), 128);
    assert_eq!(out_packed.len(), 32);
    #[cfg(target_arch = "x86_64")]
    if use_avx2 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: AVX2 is runtime-verified above; slice lengths are 128 and 32.
        return unsafe { quantize_group64_avx2_core::<true>(group_bf16, out_packed) };
    }
    let _ = use_avx2;
    quantize_group64_scalar_core::<true>(group_bf16, out_packed)
}

type TilePairFn<'a> = &'a (dyn Fn(usize, &mut [u8], &mut [f32]) + Sync);

/// Shared Rayon parallel chunk driver for `(packed, scales)` pairs so `from_bf16_bytes`,
/// `from_raw_bf16_scales_tiled4`, and `repack_4row_tiles` share one monomorphization.
fn par_for_each_tile_pair(
    packed: &mut [u8],
    scales: &mut [f32],
    packed_chunk: usize,
    scales_chunk: usize,
    f: TilePairFn<'_>,
) {
    use rayon::prelude::*;
    packed
        .par_chunks_mut(packed_chunk)
        .zip(scales.par_chunks_mut(scales_chunk))
        .enumerate()
        .for_each(|(idx, (cp, cs))| f(idx, cp, cs));
}

impl Q4Matrix {
    /// Quantizes a row-major BF16 weight matrix `[out_dim, in_dim]` into `Q4_G64`.
    pub fn from_bf16_bytes(raw_bf16: &[u8], out_dim: usize, in_dim: usize) -> Option<Self> {
        if !in_dim.is_multiple_of(Q4_GROUP_SIZE) {
            return None;
        }
        let required_bytes = out_dim.checked_mul(in_dim)?.checked_mul(2)?;
        if raw_bf16.len() < required_bytes {
            return None;
        }
        let groups_per_row = in_dim / Q4_GROUP_SIZE;
        let packed_per_row = in_dim / 2;
        if out_dim == 0 || in_dim == 0 {
            return Some(Self {
                out_dim,
                in_dim,
                packed: Vec::new(),
                scales: Vec::new(),
                tiled_4row: false,
                tiled_16row: false,
            });
        }
        let mut packed = vec![0u8; out_dim.checked_mul(packed_per_row)?];
        let mut scales = vec![0.0f32; out_dim.checked_mul(groups_per_row)?];

        #[cfg(target_arch = "x86_64")]
        let use_avx2 = std::arch::is_x86_feature_detected!("avx2");

        let quantize_rows = |start_row: usize, rows_packed: &mut [u8], rows_scales: &mut [f32]| {
            let n_rows = rows_scales.len() / groups_per_row;
            for r in 0..n_rows {
                let row = start_row + r;
                let row_bytes = &raw_bf16[row * in_dim * 2..(row + 1) * in_dim * 2];
                let row_packed = &mut rows_packed[r * packed_per_row..(r + 1) * packed_per_row];
                let row_scales = &mut rows_scales[r * groups_per_row..(r + 1) * groups_per_row];
                for g in 0..groups_per_row {
                    let group_in = &row_bytes[g * 128..(g + 1) * 128];
                    let group_out = &mut row_packed[g * 32..(g + 1) * 32];
                    #[cfg(target_arch = "x86_64")]
                    let scale = if use_avx2 {
                        // SAFETY: AVX2 is runtime-verified above; slice lengths are exactly 128 and 32.
                        unsafe { quantize_group64_avx2(group_in, group_out) }
                    } else {
                        quantize_group64_scalar(group_in, group_out)
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let scale = quantize_group64_scalar(group_in, group_out);
                    row_scales[g] = scale;
                }
            }
        };

        // Avoid Rayon dispatch overhead on tiny matrices and align parallel chunks to >= 64B of
        // f32 scales (16 floats) to prevent false sharing across narrow rows.
        const MIN_PAR_ELEMS: usize = 32 * 1024;
        if out_dim.saturating_mul(in_dim) < MIN_PAR_ELEMS || out_dim < 32 {
            quantize_rows(0, &mut packed, &mut scales);
        } else {
            let rows_per_chunk = 16usize.div_ceil(groups_per_row).max(1);
            par_for_each_tile_pair(
                &mut packed,
                &mut scales,
                packed_per_row * rows_per_chunk,
                groups_per_row * rows_per_chunk,
                &|chunk_idx, chunk_packed, chunk_scales| {
                    quantize_rows(chunk_idx * rows_per_chunk, chunk_packed, chunk_scales);
                },
            );
        }

        Some(Self {
            out_dim,
            in_dim,
            packed,
            scales,
            tiled_4row: false,
            tiled_16row: false,
        })
    }

    /// Reconstructs a `Q4Matrix` directly from cached `Q4_G64` packed bytes and BF16 scale bytes.
    pub fn from_raw_bf16_scales(
        packed: &[u8],
        scales_bf16: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Self> {
        if !in_dim.is_multiple_of(Q4_GROUP_SIZE) {
            return None;
        }
        let expected_packed = out_dim.checked_mul(in_dim / 2)?;
        let expected_groups = out_dim.checked_mul(in_dim / Q4_GROUP_SIZE)?;
        if packed.len() != expected_packed || scales_bf16.len() != expected_groups.checked_mul(2)? {
            return None;
        }
        let mut scales = Vec::with_capacity(expected_groups);
        for chunk in scales_bf16.as_chunks::<2>().0 {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            scales.push(f32::from_bits((bits as u32) << 16));
        }
        Some(Self {
            out_dim,
            in_dim,
            packed: packed.to_vec(),
            scales,
            tiled_4row: false,
            tiled_16row: false,
        })
    }

    /// Reconstructs a 4-row interleaved `Q4Matrix` directly from row-major `.oktin` cache bytes
    /// in a single pass (zero extra full-matrix copy, 100% compatible with existing `.oktin` files).
    pub fn from_raw_bf16_scales_tiled4(
        packed: &[u8],
        scales_bf16: &[u8],
        out_dim: usize,
        in_dim: usize,
    ) -> Option<Self> {
        if !in_dim.is_multiple_of(Q4_GROUP_SIZE) {
            return None;
        }
        let ppr = in_dim / 2;
        let gpr = in_dim / Q4_GROUP_SIZE;
        let expected_packed = out_dim.checked_mul(ppr)?;
        let expected_groups = out_dim.checked_mul(gpr)?;
        if packed.len() != expected_packed || scales_bf16.len() != expected_groups.checked_mul(2)? {
            return None;
        }
        if out_dim == 0 || in_dim == 0 {
            return Some(Self {
                out_dim,
                in_dim,
                packed: Vec::new(),
                scales: Vec::new(),
                tiled_4row: true,
                tiled_16row: false,
            });
        }
        let full_tiles = out_dim / 4;
        let full_rows = full_tiles * 4;
        let mut out_packed = vec![0u8; expected_packed];
        let mut out_scales = vec![0.0f32; expected_groups];

        let tile_p_bytes = 4 * ppr;
        let tile_s_elems = 4 * gpr;
        let fill_tile = |t: usize, dst_p: &mut [u8], dst_s: &mut [f32]| {
            let r0 = t * 4;
            for g in 0..gpr {
                let dp = g * 128;
                let ds = g * 4;
                for k in 0..4 {
                    let row = r0 + k;
                    let src_p = row * ppr + g * 32;
                    dst_p[dp + k * 32..dp + (k + 1) * 32]
                        .copy_from_slice(&packed[src_p..src_p + 32]);
                    let sb = (row * gpr + g) * 2;
                    let bits = u16::from_le_bytes([scales_bf16[sb], scales_bf16[sb + 1]]);
                    dst_s[ds + k] = f32::from_bits((bits as u32) << 16);
                }
            }
        };

        const MIN_PAR_ELEMS: usize = 32 * 1024;
        if full_tiles > 0 {
            let tiled_p = &mut out_packed[..full_tiles * tile_p_bytes];
            let tiled_s = &mut out_scales[..full_tiles * tile_s_elems];
            if out_dim.saturating_mul(in_dim) < MIN_PAR_ELEMS || full_tiles < 8 {
                for t in 0..full_tiles {
                    fill_tile(
                        t,
                        &mut tiled_p[t * tile_p_bytes..(t + 1) * tile_p_bytes],
                        &mut tiled_s[t * tile_s_elems..(t + 1) * tile_s_elems],
                    );
                }
            } else {
                par_for_each_tile_pair(tiled_p, tiled_s, tile_p_bytes, tile_s_elems, &fill_tile);
            }
        }

        // Tail rows (0..3) stay row-major at the end of the buffers.
        if full_rows < out_dim {
            out_packed[full_rows * ppr..].copy_from_slice(&packed[full_rows * ppr..]);
            for (dst, chunk) in out_scales[full_rows * gpr..]
                .iter_mut()
                .zip(scales_bf16[full_rows * gpr * 2..].as_chunks::<2>().0)
            {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                *dst = f32::from_bits((bits as u32) << 16);
            }
        }

        Some(Self {
            out_dim,
            in_dim,
            packed: out_packed,
            scales: out_scales,
            tiled_4row: true,
            tiled_16row: false,
        })
    }

    /// Repacks full 4-row tiles (`0..(out_dim & !3)`) in-place into `[tile_t, group_g, row_0..3]`
    /// contiguous layout with O(in_dim) per-thread scratch (zero extra matrix allocation).
    pub fn repack_4row_tiles(&mut self) {
        if self.tiled_4row {
            return;
        }
        let full_tiles = self.out_dim / 4;
        if full_tiles == 0 || self.in_dim == 0 {
            self.tiled_4row = true;
            return;
        }
        let ppr = self.in_dim / 2;
        let gpr = self.in_dim / Q4_GROUP_SIZE;
        let tile_p_bytes = 4 * ppr;
        let tile_s_elems = 4 * gpr;

        let repack_tile =
            |tp: &mut [u8], ts: &mut [f32], scratch_p: &mut [u8], scratch_s: &mut [f32]| {
                for g in 0..gpr {
                    let dp = g * 128;
                    let ds = g * 4;
                    for k in 0..4 {
                        let sp = k * ppr + g * 32;
                        scratch_p[dp + k * 32..dp + (k + 1) * 32].copy_from_slice(&tp[sp..sp + 32]);
                        scratch_s[ds + k] = ts[k * gpr + g];
                    }
                }
                tp.copy_from_slice(scratch_p);
                ts.copy_from_slice(scratch_s);
            };

        const MIN_PAR_ELEMS: usize = 32 * 1024;
        let tiled_p = &mut self.packed[..full_tiles * tile_p_bytes];
        let tiled_s = &mut self.scales[..full_tiles * tile_s_elems];
        if self.out_dim.saturating_mul(self.in_dim) < MIN_PAR_ELEMS || full_tiles < 8 {
            let mut scratch_p = vec![0u8; tile_p_bytes];
            let mut scratch_s = vec![0.0f32; tile_s_elems];
            for t in 0..full_tiles {
                repack_tile(
                    &mut tiled_p[t * tile_p_bytes..(t + 1) * tile_p_bytes],
                    &mut tiled_s[t * tile_s_elems..(t + 1) * tile_s_elems],
                    &mut scratch_p,
                    &mut scratch_s,
                );
            }
        } else {
            // Process chunks of 8 tiles per Rayon task so scratch is amortized across 8 tiles
            // while reusing the single `par_for_each_tile_pair` monomorphization.
            let chunk_tiles = 8usize;
            let chunk_p = chunk_tiles * tile_p_bytes;
            let chunk_s = chunk_tiles * tile_s_elems;
            par_for_each_tile_pair(tiled_p, tiled_s, chunk_p, chunk_s, &|_ci, cp, cs| {
                let mut scratch_p = vec![0u8; tile_p_bytes];
                let mut scratch_s = vec![0.0f32; tile_s_elems];
                let n = cp.len() / tile_p_bytes;
                for t in 0..n {
                    repack_tile(
                        &mut cp[t * tile_p_bytes..(t + 1) * tile_p_bytes],
                        &mut cs[t * tile_s_elems..(t + 1) * tile_s_elems],
                        &mut scratch_p,
                        &mut scratch_s,
                    );
                }
            });
        }
        self.tiled_4row = true;
    }

    /// Repacks full 16-row tiles (`0..(out_dim & !15)`) in-place into `[tile_t, group_g, row_0..15]`
    /// contiguous layout (512 B per K-group) with `O(16 * in_dim)` per-thread scratch, aligned with
    /// `PackingLayout::Tiled16Row` for AVX-512 VNNI `vpdpbusd`.
    pub fn repack_16row_tiles(&mut self) {
        if self.tiled_16row {
            return;
        }
        if self.tiled_4row {
            return;
        }
        let full_tiles = self.out_dim / 16;
        if full_tiles == 0 || self.in_dim == 0 {
            self.tiled_16row = true;
            return;
        }
        let ppr = self.in_dim / 2;
        let gpr = self.in_dim / Q4_GROUP_SIZE;
        let tile_p_bytes = 16 * ppr;
        let tile_s_elems = 16 * gpr;

        let repack_tile =
            |tp: &mut [u8], ts: &mut [f32], scratch_p: &mut [u8], scratch_s: &mut [f32]| {
                for g in 0..gpr {
                    let dp = g * 512;
                    let ds = g * 16;
                    for k in 0..16 {
                        let sp = k * ppr + g * 32;
                        scratch_p[dp + k * 32..dp + (k + 1) * 32].copy_from_slice(&tp[sp..sp + 32]);
                        scratch_s[ds + k] = ts[k * gpr + g];
                    }
                }
                tp.copy_from_slice(scratch_p);
                ts.copy_from_slice(scratch_s);
            };

        const MIN_PAR_ELEMS: usize = 32 * 1024;
        let tiled_p = &mut self.packed[..full_tiles * tile_p_bytes];
        let tiled_s = &mut self.scales[..full_tiles * tile_s_elems];
        if self.out_dim.saturating_mul(self.in_dim) < MIN_PAR_ELEMS || full_tiles < 2 {
            let mut scratch_p = vec![0u8; tile_p_bytes];
            let mut scratch_s = vec![0.0f32; tile_s_elems];
            for t in 0..full_tiles {
                repack_tile(
                    &mut tiled_p[t * tile_p_bytes..(t + 1) * tile_p_bytes],
                    &mut tiled_s[t * tile_s_elems..(t + 1) * tile_s_elems],
                    &mut scratch_p,
                    &mut scratch_s,
                );
            }
        } else {
            par_for_each_tile_pair(
                tiled_p,
                tiled_s,
                tile_p_bytes,
                tile_s_elems,
                &|_ci, cp, cs| {
                    let mut scratch_p = vec![0u8; tile_p_bytes];
                    let mut scratch_s = vec![0.0f32; tile_s_elems];
                    repack_tile(cp, cs, &mut scratch_p, &mut scratch_s);
                },
            );
        }
        self.tiled_16row = true;
    }

    /// Returns `true` when row `r` is stored inside a 4-row interleaved tile (`[tile_t, group_g, row_0..3]`).
    #[inline]
    pub fn is_tiled_row(&self, r: usize) -> bool {
        self.tiled_4row && self.in_dim > 0 && r < (self.out_dim & !3)
    }

    /// Returns `true` when row `r` is stored inside a 16-row interleaved tile (`[tile_t, group_g, row_0..15]`).
    #[inline]
    pub fn is_tiled16_row(&self, r: usize) -> bool {
        self.tiled_16row && self.in_dim > 0 && r < (self.out_dim & !15)
    }

    /// Resolves `(packed_row_base, packed_group_stride, scale_row_base, scale_group_stride)` for row `r`.
    #[inline]
    pub fn row_layout_offsets(&self, r: usize) -> (usize, usize, usize, usize) {
        let ppr = self.in_dim / 2;
        let gpr = self.in_dim / Q4_GROUP_SIZE;
        if self.is_tiled16_row(r) {
            let tile = r >> 4;
            let lane = r & 15;
            (
                tile * (16 * ppr) + lane * 32,
                512,
                tile * (16 * gpr) + lane,
                16,
            )
        } else if self.is_tiled_row(r) {
            let tile = r >> 2;
            let lane = r & 3;
            (
                tile * (4 * ppr) + lane * 32,
                128,
                tile * (4 * gpr) + lane,
                4,
            )
        } else {
            (r * ppr, 32, r * gpr, 1)
        }
    }

    /// Computes a single row dot product in scalar/portable code, supporting both row-major and tiled layouts.
    #[inline]
    pub fn dot_row_scalar(&self, r: usize, x: &[f32]) -> f32 {
        let ppr = self.in_dim / 2;
        let gpr = self.in_dim / Q4_GROUP_SIZE;
        if !self.is_tiled_row(r) && !self.is_tiled16_row(r) {
            return dot_q4_g64_row(
                &self.packed[r * ppr..(r + 1) * ppr],
                &self.scales[r * gpr..(r + 1) * gpr],
                x,
            );
        }
        let (p_row, p_stride, s_row, s_stride) = self.row_layout_offsets(r);
        #[cfg(target_arch = "aarch64")]
        if x.len() >= gpr * Q4_GROUP_SIZE
            && self.packed.len() >= self.out_dim * ppr
            && self.scales.len() >= self.out_dim * gpr
            && std::arch::is_aarch64_feature_detected!("dotprod")
        {
            // SAFETY: NEON + dotprod runtime-verified; `row_layout_offsets` guarantees valid bounds.
            return unsafe {
                dot_q4_g64_row_dotprod_strided(
                    self.packed.as_ptr().add(p_row),
                    p_stride,
                    self.scales.as_ptr().add(s_row),
                    s_stride,
                    gpr,
                    x,
                )
            };
        }
        let mut total = 0.0f32;
        for g in 0..gpr {
            let scale = self.scales[s_row + g * s_stride];
            let p_base = p_row + g * p_stride;
            let x_base = g * Q4_GROUP_SIZE;
            let mut gsum = 0.0f32;
            for i in 0..32 {
                let b = self.packed[p_base + i];
                let q0 = (b & 0x0F) as i32 - 8;
                let q1 = ((b >> 4) & 0x0F) as i32 - 8;
                gsum += (q0 as f32) * x[x_base + 2 * i] + (q1 as f32) * x[x_base + 2 * i + 1];
            }
            total += gsum * scale;
        }
        total
    }

    /// Dequantizes row `r` into `out`, supporting row-major, 4-row tiled, and 16-row tiled layouts.
    #[inline]
    pub fn dequant_row_into(&self, r: usize, out: &mut Vec<f32>) {
        out.clear();
        out.reserve(self.in_dim);
        let gpr = self.in_dim / Q4_GROUP_SIZE;
        let (p_row, p_stride, s_row, s_stride) = self.row_layout_offsets(r);
        for g in 0..gpr {
            let s = self.scales[s_row + g * s_stride];
            let p_base = p_row + g * p_stride;
            for &b in &self.packed[p_base..p_base + 32] {
                out.push(((b & 0x0F) as i32 - 8) as f32 * s);
                out.push((((b >> 4) & 0x0F) as i32 - 8) as f32 * s);
            }
        }
    }

    /// Encodes `f32` group scales into row-major compact BF16 little-endian bytes for `.oktin` cache storage.
    pub fn scales_to_bf16_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.scales.len() * 2);
        let encode = |s: f32, dst: &mut Vec<u8>| {
            let bits = s.to_bits();
            let rounding = 0x7FFF + ((bits >> 16) & 1);
            let bf = (bits.wrapping_add(rounding) >> 16) as u16;
            dst.extend_from_slice(&bf.to_le_bytes());
        };
        if !self.tiled_4row && !self.tiled_16row {
            for &s in &self.scales {
                encode(s, &mut out);
            }
            return out;
        }
        let gpr = self.in_dim / Q4_GROUP_SIZE;
        for r in 0..self.out_dim {
            let (_, _, s_row, s_stride) = self.row_layout_offsets(r);
            for g in 0..gpr {
                encode(self.scales[s_row + g * s_stride], &mut out);
            }
        }
        out
    }

    /// Computes `out = self @ x` using scalar/auto-vectorized grouped dot product.
    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; self.out_dim];
        self.matvec_into(x, &mut out);
        out
    }

    pub fn matvec_into(&self, x: &[f32], out: &mut [f32]) {
        for (row, dst) in out.iter_mut().enumerate().take(self.out_dim) {
            *dst = self.dot_row_scalar(row, x);
        }
    }

    pub fn memory_bytes(&self) -> usize {
        self.packed.len() + self.scales.len() * std::mem::size_of::<f32>()
    }
}

/// Computes the dot product between one `Q4_G64` row and an `f32` activation vector.
#[inline]
pub fn dot_q4_g64_row(packed_row: &[u8], scales_row: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        if packed_row.len() >= scales_row.len() * 32 && x.len() >= scales_row.len() * Q4_GROUP_SIZE
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: NEON + dotprod runtime-verified and all slices bounds-checked above.
                return unsafe { dot_q4_g64_row_dotprod(packed_row, scales_row, x) };
            }
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: NEON is runtime-verified and all slices are bounds-checked above.
                return unsafe { dot_q4_g64_row_neon(packed_row, scales_row, x) };
            }
        }
    }
    let mut total = 0.0f32;
    for (g, &scale) in scales_row.iter().enumerate() {
        let p_base = g * 32;
        let x_base = g * Q4_GROUP_SIZE;
        let mut gsum = 0.0f32;
        for pair in 0..32 {
            let byte = packed_row[p_base + pair];
            let q0 = ((byte & 0x0F) as i32 - 8) as f32;
            let q1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
            gsum += q0 * x[x_base + pair * 2] + q1 * x[x_base + pair * 2 + 1];
        }
        total += gsum * scale;
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_g64_row_dotprod(packed_row: &[u8], scales_row: &[f32], x: &[f32]) -> f32 {
    // SAFETY: Caller guarantees `packed_row.len() >= scales_row.len() * 32` and
    // `x.len() >= scales_row.len() * Q4_GROUP_SIZE`.
    unsafe {
        dot_q4_g64_row_dotprod_strided(
            packed_row.as_ptr(),
            32,
            scales_row.as_ptr(),
            1,
            scales_row.len(),
            x,
        )
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,dotprod")]
unsafe fn dot_q4_g64_row_dotprod_strided(
    packed_ptr: *const u8,
    p_stride: usize,
    scales_ptr: *const f32,
    s_stride: usize,
    gpr: usize,
    x: &[f32],
) -> f32 {
    use std::arch::aarch64::{vaddvq_s32, vdotq_s32, vdupq_n_s32, vld1q_s8};

    let mut total = 0.0f32;
    let mut w_i8 = [0i8; Q4_GROUP_SIZE];
    let mut x_i8 = [0i8; Q4_GROUP_SIZE];
    for g in 0..gpr {
        let scale_w = unsafe { *scales_ptr.add(g * s_stride) };
        let pg = unsafe { packed_ptr.add(g * p_stride) };
        let x_base = g * Q4_GROUP_SIZE;
        let mut max_abs = 0.0f32;
        for i in 0..Q4_GROUP_SIZE {
            let a = unsafe { *x.get_unchecked(x_base + i) }.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        if max_abs == 0.0 {
            continue;
        }
        let scale_x = max_abs * (1.0 / 127.0);
        let inv_x = 127.0 / max_abs;
        for pair in 0..32 {
            let byte = unsafe { *pg.add(pair) };
            w_i8[pair * 2] = (byte & 0x0F) as i8 - 8;
            w_i8[pair * 2 + 1] = ((byte >> 4) & 0x0F) as i8 - 8;
            x_i8[pair * 2] = (unsafe { *x.get_unchecked(x_base + pair * 2) } * inv_x)
                .round()
                .clamp(-127.0, 127.0) as i8;
            x_i8[pair * 2 + 1] = (unsafe { *x.get_unchecked(x_base + pair * 2 + 1) } * inv_x)
                .round()
                .clamp(-127.0, 127.0) as i8;
        }
        let mut acc = vdupq_n_s32(0);
        for chunk in 0..4 {
            let off = chunk * 16;
            let (wv, xv) = unsafe {
                (
                    vld1q_s8(w_i8.as_ptr().add(off)),
                    vld1q_s8(x_i8.as_ptr().add(off)),
                )
            };
            acc = vdotq_s32(acc, wv, xv);
        }
        total += (vaddvq_s32(acc) as f32) * (scale_w * scale_x);
    }
    total
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn dot_q4_g64_row_neon(packed_row: &[u8], scales_row: &[f32], x: &[f32]) -> f32 {
    use std::arch::aarch64::{vaddvq_f32, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    let mut total = 0.0f32;
    let mut w_buf = [0.0f32; 4];
    for (g, &scale) in scales_row.iter().enumerate() {
        let p_base = g * 32;
        let x_base = g * Q4_GROUP_SIZE;
        let mut acc = vdupq_n_f32(0.0);
        for chunk in 0..16 {
            let (b0, b1) = unsafe {
                (
                    *packed_row.get_unchecked(p_base + chunk * 2),
                    *packed_row.get_unchecked(p_base + chunk * 2 + 1),
                )
            };
            w_buf[0] = ((b0 & 0x0F) as i32 - 8) as f32;
            w_buf[1] = (((b0 >> 4) & 0x0F) as i32 - 8) as f32;
            w_buf[2] = ((b1 & 0x0F) as i32 - 8) as f32;
            w_buf[3] = (((b1 >> 4) & 0x0F) as i32 - 8) as f32;
            let (wv, xv) = unsafe {
                (
                    vld1q_f32(w_buf.as_ptr()),
                    vld1q_f32(x.as_ptr().add(x_base + chunk * 4)),
                )
            };
            acc = vfmaq_f32(acc, wv, xv);
        }
        total += vaddvq_f32(acc) * scale;
    }
    total
}

/// BitNet-style 1.58-bit ternary (`I2_S`) matrix: 4 weights per byte (`0.25 bytes/weight`,
/// 8x smaller than BF16) with multiply-free add/sub inner loop.
///
/// 2-bit encoding per weight: `0b00 = 0`, `0b01 = +1`, `0b10 = -1`.
#[derive(Debug, Clone)]
pub struct I2SMatrix {
    pub out_dim: usize,
    pub in_dim: usize,
    /// `[out_dim, in_dim / 4]`
    pub packed: Vec<u8>,
    /// One `f32` absmean scale per row (`scale = mean(|W_row|)`).
    pub row_scales: Vec<f32>,
}

impl I2SMatrix {
    /// Quantizes row-major `f32` weights `[out_dim, in_dim]` into ternary `{-1, 0, +1}` (`I2_S`).
    pub fn from_f32(weights: &[f32], out_dim: usize, in_dim: usize) -> Option<Self> {
        if !in_dim.is_multiple_of(4) || weights.len() < out_dim * in_dim {
            return None;
        }
        let packed_per_row = in_dim / 4;
        let mut packed = vec![0u8; out_dim * packed_per_row];
        let mut row_scales = vec![0.0f32; out_dim];

        for row in 0..out_dim {
            let w_row = &weights[row * in_dim..(row + 1) * in_dim];
            let p_row = &mut packed[row * packed_per_row..(row + 1) * packed_per_row];
            let mean_abs = w_row.iter().map(|v| v.abs()).sum::<f32>() / (in_dim.max(1) as f32);
            let scale = if mean_abs > 1e-8 { mean_abs } else { 1.0 };
            row_scales[row] = scale;
            let thresh = 0.5 * scale;

            for blk in 0..packed_per_row {
                let mut byte = 0u8;
                for lane in 0..4 {
                    let v = w_row[blk * 4 + lane];
                    let code: u8 = if v > thresh {
                        1 // +1
                    } else if v < -thresh {
                        2 // -1
                    } else {
                        0 // 0
                    };
                    byte |= code << (lane * 2);
                }
                p_row[blk] = byte;
            }
        }
        Some(Self {
            out_dim,
            in_dim,
            packed,
            row_scales,
        })
    }

    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let ppr = self.in_dim / 4;
        let mut out = vec![0.0f32; self.out_dim];
        for (r, dst) in out.iter_mut().enumerate() {
            *dst = dot_i2s_row(&self.packed[r * ppr..(r + 1) * ppr], self.row_scales[r], x);
        }
        out
    }

    pub fn memory_bytes(&self) -> usize {
        self.packed.len() + self.row_scales.len() * std::mem::size_of::<f32>()
    }
}

/// Multiply-free ternary dot product (add/sub only, scaled once per row).
#[inline]
pub fn dot_i2s_row(packed_row: &[u8], row_scale: f32, x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (blk, &byte) in packed_row.iter().enumerate() {
        let base = blk * 4;
        for lane in 0..4 {
            match (byte >> (lane * 2)) & 0b11 {
                1 => sum += x[base + lane],
                2 => sum -= x[base + lane],
                _ => {}
            }
        }
    }
    sum * row_scale
}

/// Optional symmetric group-32 4-bit quantization (`Q4_G32`) for higher accuracy on small models.
#[derive(Debug, Clone)]
pub struct Q4G32Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub data: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Q4G32Matrix {
    pub const GROUP: usize = 32;

    pub fn from_f32(weights: &[f32], out_dim: usize, in_dim: usize) -> Option<Self> {
        if !in_dim.is_multiple_of(Self::GROUP) || weights.len() != out_dim * in_dim {
            return None;
        }
        let groups = in_dim / Self::GROUP;
        let mut data = Vec::with_capacity(out_dim * (in_dim / 2));
        let mut scales = Vec::with_capacity(out_dim * groups);
        for r in 0..out_dim {
            let row = &weights[r * in_dim..(r + 1) * in_dim];
            for g in 0..groups {
                let grp = &row[g * Self::GROUP..(g + 1) * Self::GROUP];
                let max_abs = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = max_abs / 7.0;
                let inv = if max_abs > 0.0 { 7.0 / max_abs } else { 0.0 };
                scales.push(scale);
                for pair in grp.as_chunks::<2>().0 {
                    let q0 = ((pair[0] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    let q1 = ((pair[1] * inv).round().clamp(-8.0, 7.0) as i32 + 8) as u8;
                    data.push((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                }
            }
        }
        Some(Self {
            out_dim,
            in_dim,
            data,
            scales,
        })
    }

    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let groups = self.in_dim / Self::GROUP;
        let row_bytes = self.in_dim / 2;
        (0..self.out_dim)
            .map(|r| {
                let wb = &self.data[r * row_bytes..(r + 1) * row_bytes];
                let sc = &self.scales[r * groups..(r + 1) * groups];
                let mut total = 0.0f32;
                for (g, &s) in sc.iter().enumerate() {
                    let gb = &wb[g * 16..(g + 1) * 16];
                    let gx = &x[g * Self::GROUP..(g + 1) * Self::GROUP];
                    let mut acc = 0.0f32;
                    for (i, &byte) in gb.iter().enumerate() {
                        let w0 = ((byte & 0x0F) as i32 - 8) as f32;
                        let w1 = (((byte >> 4) & 0x0F) as i32 - 8) as f32;
                        acc += w0 * gx[i * 2] + w1 * gx[i * 2 + 1];
                    }
                    total += acc * s;
                }
                total
            })
            .collect()
    }

    pub fn memory_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }
}

/// Optional symmetric group-32 8-bit quantization (`Q8_0`) for near-lossless CPU/mixed-precision use.
#[derive(Debug, Clone)]
pub struct Q8Matrix {
    pub out_dim: usize,
    pub in_dim: usize,
    pub data: Vec<i8>,
    pub scales: Vec<f32>,
}

impl Q8Matrix {
    pub const GROUP: usize = 32;

    pub fn from_f32(weights: &[f32], out_dim: usize, in_dim: usize) -> Option<Self> {
        if !in_dim.is_multiple_of(Self::GROUP) || weights.len() != out_dim * in_dim {
            return None;
        }
        let groups = in_dim / Self::GROUP;
        let mut data = Vec::with_capacity(out_dim * in_dim);
        let mut scales = Vec::with_capacity(out_dim * groups);
        for r in 0..out_dim {
            let row = &weights[r * in_dim..(r + 1) * in_dim];
            for g in 0..groups {
                let grp = &row[g * Self::GROUP..(g + 1) * Self::GROUP];
                let max_abs = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                let scale = max_abs / 127.0;
                let inv = if max_abs > 0.0 { 127.0 / max_abs } else { 0.0 };
                scales.push(scale);
                for &v in grp {
                    data.push((v * inv).round().clamp(-127.0, 127.0) as i8);
                }
            }
        }
        Some(Self {
            out_dim,
            in_dim,
            data,
            scales,
        })
    }

    pub fn matvec(&self, x: &[f32]) -> Vec<f32> {
        let groups = self.in_dim / Self::GROUP;
        (0..self.out_dim)
            .map(|r| {
                let wr = &self.data[r * self.in_dim..(r + 1) * self.in_dim];
                let sc = &self.scales[r * groups..(r + 1) * groups];
                let mut total = 0.0f32;
                for (g, &s) in sc.iter().enumerate() {
                    let gw = &wr[g * Self::GROUP..(g + 1) * Self::GROUP];
                    let gx = &x[g * Self::GROUP..(g + 1) * Self::GROUP];
                    let mut acc = 0.0f32;
                    for (&w, &xv) in gw.iter().zip(gx.iter()) {
                        acc += (w as f32) * xv;
                    }
                    total += acc * s;
                }
                total
            })
            .collect()
    }

    pub fn memory_bytes(&self) -> usize {
        self.data.len() + self.scales.len() * 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_i2s_ternary_add_sub_matvec() {
        // Exact ternary weights {-1, 0, +1} should reconstruct identically
        let out_dim = 2;
        let in_dim = 8;
        let weights = vec![
            1.0, -1.0, 0.0, 1.0, -1.0, 0.0, 1.0, 1.0, // row 0
            -1.0, 0.0, 1.0, -1.0, 1.0, 1.0, 0.0, -1.0, // row 1
        ];
        let x = vec![0.5, 1.0, 2.0, 0.25, -0.5, 3.0, 1.5, -1.0];
        let m = I2SMatrix::from_f32(&weights, out_dim, in_dim).expect("i2s");
        assert!(m.memory_bytes() < weights.len() * 4 / 2);
        let y = m.matvec(&x);
        // Row 0 dot = 0.5 - 1.0 + 0 + 0.25 - (-0.5) + 0 + 1.5 + (-1.0) = 0.75 (scaled by mean_abs=0.75)
        assert!((y[0] - 0.75 * 0.75).abs() < 1e-4);
        assert!((y[1] - (-0.5 + 2.0 - 0.25 - 0.5 + 3.0 + 1.0) * 0.75).abs() < 1e-4);
    }

    #[test]
    fn test_q4_g64_roundtrip_and_matvec_accuracy() {
        let out_dim = 4;
        let in_dim = 128; // 2 groups per row
        let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
        let mut ref_f32 = Vec::with_capacity(out_dim * in_dim);

        for r in 0..out_dim {
            for c in 0..in_dim {
                let val = (((r * 31 + c * 17) % 100) as f32 - 50.0) * 0.02;
                let bf16 = (val.to_bits() >> 16) as u16;
                raw_bf16.extend_from_slice(&bf16.to_le_bytes());
                ref_f32.push(f32::from_bits((bf16 as u32) << 16));
            }
        }

        let q4 = Q4Matrix::from_bf16_bytes(&raw_bf16, out_dim, in_dim).expect("quantize q4");
        assert!(q4.memory_bytes() < raw_bf16.len() / 3);

        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.03).sin()).collect();
        let out_q4 = q4.matvec(&x);

        for r in 0..out_dim {
            let expected: f32 = ref_f32[r * in_dim..(r + 1) * in_dim]
                .iter()
                .zip(x.iter())
                .map(|(w, v)| w * v)
                .sum();
            let diff = (out_q4[r] - expected).abs();
            assert!(
                diff < 0.25,
                "row {r}: q4={} expected={expected} diff={diff}",
                out_q4[r]
            );
        }
    }

    #[test]
    fn test_q4_g32_and_q8_0_roundtrip_accuracy() {
        let out_dim = 2;
        let in_dim = 128;
        let weights: Vec<f32> = (0..out_dim * in_dim)
            .map(|i| (((i * 29 + 7) % 100) as f32 - 50.0) * 0.02)
            .collect();
        let x: Vec<f32> = (0..in_dim).map(|i| ((i as f32) * 0.05).cos()).collect();

        let q4_32 = Q4G32Matrix::from_f32(&weights, out_dim, in_dim).expect("q4_g32");
        let q8 = Q8Matrix::from_f32(&weights, out_dim, in_dim).expect("q8_0");
        assert!(q4_32.memory_bytes() < q8.memory_bytes());

        let y4 = q4_32.matvec(&x);
        let y8 = q8.matvec(&x);
        for r in 0..out_dim {
            let expected: f32 = weights[r * in_dim..(r + 1) * in_dim]
                .iter()
                .zip(x.iter())
                .map(|(w, v)| w * v)
                .sum();
            assert!((y4[r] - expected).abs() < 0.25);
            assert!((y8[r] - expected).abs() < 0.05);
        }
    }

    #[test]
    fn test_q4_raw_bf16_scales_roundtrip() {
        let out_dim = 3;
        let in_dim = 128;
        let mut raw_bf16 = Vec::with_capacity(out_dim * in_dim * 2);
        for i in 0..(out_dim * in_dim) {
            let val = (((i * 19 + 3) % 100) as f32 - 50.0) * 0.03;
            let bf16 = (val.to_bits() >> 16) as u16;
            raw_bf16.extend_from_slice(&bf16.to_le_bytes());
        }
        let orig = Q4Matrix::from_bf16_bytes(&raw_bf16, out_dim, in_dim).expect("orig q4");
        let scales_bf16 = orig.scales_to_bf16_bytes();
        let restored = Q4Matrix::from_raw_bf16_scales(&orig.packed, &scales_bf16, out_dim, in_dim)
            .expect("restore q4");
        assert_eq!(restored.packed, orig.packed);
        assert_eq!(restored.scales.len(), orig.scales.len());
        for (a, b) in restored.scales.iter().zip(orig.scales.iter()) {
            assert!((a - b).abs() <= b.abs() * 0.01 + 1e-6);
        }
        // Reject mismatched lengths
        assert!(
            Q4Matrix::from_raw_bf16_scales(&orig.packed[..10], &scales_bf16, out_dim, in_dim)
                .is_none()
        );
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_quantize_group64_avx2_bit_exact_parity() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut test_groups: Vec<[u16; 64]> = Vec::new();
        // 1. All zeros and signed -0.0
        test_groups.push([0x0000u16; 64]);
        test_groups.push([0x8000u16; 64]);
        // 2. Non-finite (NaN, +Inf, -Inf) mixed with normal values
        let mut nonfinite = [0x3F80u16; 64]; // 1.0
        nonfinite[0] = 0x7F80; // +Inf
        nonfinite[1] = 0xFF80; // -Inf
        nonfinite[2] = 0x7FC0; // qNaN
        nonfinite[3] = 0xFFC1; // -qNaN
        nonfinite[4] = 0x8000; // -0.0
        nonfinite[5] = 0xBF80; // -1.0
        test_groups.push(nonfinite);
        // 3. Exact tie-breaking and half-step boundaries (scale = 1.0 via max_abs = 7.0)
        let mut ties = [0u16; 64];
        let special_f32: &[f32] = &[
            7.0,
            -7.0,
            0.5,
            -0.5,
            1.5,
            -1.5,
            2.5,
            -2.5,
            3.5,
            -3.5,
            4.5,
            -4.5,
            5.5,
            -5.5,
            6.5,
            -6.5,
            0.49999997,
            -0.49999997,
            0.49609375,
            -0.49609375,
            0.50390625,
            -0.50390625,
            6.96875,
            -6.96875,
            -0.0,
            0.0,
            1e-30,
            -1e-30,
        ];
        for (i, &val) in special_f32.iter().enumerate() {
            ties[i] = (val.to_bits() >> 16) as u16;
        }
        test_groups.push(ties);
        // 3b. All-subnormal groups (0x0001..=0x0080) where un-clamped 1/scale would be +inf
        let mut sub_lo = [0u16; 64];
        sub_lo[0] = 0x0001;
        sub_lo[1] = 0x8001;
        sub_lo[2] = 0x007F;
        sub_lo[3] = 0x0080;
        test_groups.push(sub_lo);
        test_groups.push([0x0001u16; 64]);
        test_groups.push([0x0080u16; 64]);
        // 4. Deterministic pseudo-random groups across scales including subnormals & extreme magnitudes
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..256 {
            let mut g = [0u16; 64];
            for slot in &mut g {
                seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                *slot = (seed >> 48) as u16;
            }
            test_groups.push(g);
        }

        for (idx, group_u16) in test_groups.iter().enumerate() {
            let mut raw = [0u8; 128];
            for (i, &bits) in group_u16.iter().enumerate() {
                raw[i * 2..i * 2 + 2].copy_from_slice(&bits.to_le_bytes());
            }
            let mut out_scalar = [0u8; 32];
            let mut out_avx2 = [0u8; 32];
            let s_scalar = quantize_group64_scalar(&raw, &mut out_scalar);
            let s_avx2 = unsafe { quantize_group64_avx2(&raw, &mut out_avx2) };
            assert_eq!(
                s_scalar.to_bits(),
                s_avx2.to_bits(),
                "scale mismatch on group {idx}: scalar={s_scalar} avx2={s_avx2}"
            );
            assert_eq!(
                out_scalar, out_avx2,
                "packed nibble mismatch on group {idx}"
            );
            let mut out_bf_s = [0u8; 32];
            let mut out_bf_a = [0u8; 32];
            let (bf_s, ef_s) = quantize_group64_scalar_core::<true>(&raw, &mut out_bf_s);
            let (bf_a, ef_a) = unsafe { quantize_group64_avx2_core::<true>(&raw, &mut out_bf_a) };
            assert_eq!(bf_s, bf_a, "bf16 scale mismatch on group {idx}");
            assert_eq!(
                ef_s.to_bits(),
                ef_a.to_bits(),
                "bf16 eff_scale mismatch on group {idx}"
            );
            assert_eq!(
                out_bf_s, out_bf_a,
                "bf16 packed nibble mismatch on group {idx}"
            );
        }
    }

    #[test]
    fn test_q4_from_bf16_bytes_edge_dims() {
        // in_dim == 0 and out_dim == 0 must not panic in rayon::par_chunks_mut(0)
        let empty_in = Q4Matrix::from_bf16_bytes(&[], 4, 0).expect("in_dim=0");
        assert_eq!(empty_in.out_dim, 4);
        assert_eq!(empty_in.in_dim, 0);
        assert!(empty_in.packed.is_empty());
        assert!(empty_in.scales.is_empty());

        let empty_out = Q4Matrix::from_bf16_bytes(&[], 0, 64).expect("out_dim=0");
        assert_eq!(empty_out.out_dim, 0);
        assert_eq!(empty_out.in_dim, 64);
        assert!(empty_out.packed.is_empty());
        assert!(empty_out.scales.is_empty());

        // Overflowing dimensions must return None cleanly instead of wrapping/panicking
        assert!(Q4Matrix::from_bf16_bytes(&[], usize::MAX, 64).is_none());
        assert!(Q4Matrix::from_bf16_bytes(&[], 64, usize::MAX - 63).is_none());
    }

    #[test]
    fn test_q4_repack_4row_tiles_and_cache_loader_parity() {
        for &(out_dim, in_dim) in &[(1, 64), (3, 128), (4, 64), (7, 128), (64, 256), (67, 256)] {
            let mut raw = Vec::with_capacity(out_dim * in_dim * 2);
            for r in 0..out_dim {
                for c in 0..in_dim {
                    let v = (((r * 37 + c * 13) % 97) as f32 - 48.0) * 0.03;
                    raw.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 29 + 7) % 53) as f32 - 26.0) * 0.05)
                .collect();

            let orig = Q4Matrix::from_bf16_bytes(&raw, out_dim, in_dim).expect("orig");
            let orig_out = orig.matvec(&x);

            // In-place repack must preserve matvec, dequant_row_into, and scales_to_bf16_bytes.
            let mut tiled = orig.clone();
            tiled.repack_4row_tiles();
            assert!(tiled.tiled_4row);
            let tiled_out = tiled.matvec(&x);
            let full_tiled_rows = out_dim & !3;
            for r in 0..out_dim {
                let mut d_orig = Vec::new();
                let mut d_tiled = Vec::new();
                orig.dequant_row_into(r, &mut d_orig);
                tiled.dequant_row_into(r, &mut d_tiled);
                assert_eq!(d_orig, d_tiled, "dequant_row_into mismatch row {r}");
                assert!(
                    (orig_out[r] - tiled_out[r]).abs() <= 1e-4,
                    "repack mismatch at ({out_dim}x{in_dim}) row {r}: {} vs {}",
                    orig_out[r],
                    tiled_out[r]
                );
                #[cfg(not(target_arch = "aarch64"))]
                {
                    assert!(
                        (orig_out[r] - tiled_out[r]).abs() <= 1e-6,
                        "repack exact mismatch at ({out_dim}x{in_dim}) row {r}: {} vs {}",
                        orig_out[r],
                        tiled_out[r]
                    );
                    if r < full_tiled_rows {
                        let fp32_ref: f32 =
                            d_orig.iter().zip(x.iter()).map(|(&w, &xv)| w * xv).sum();
                        assert!(
                            (tiled_out[r] - fp32_ref).abs() <= 1e-4,
                            "repack fp32 mismatch at ({out_dim}x{in_dim}) row {r}: {} vs {fp32_ref}",
                            tiled_out[r]
                        );
                    }
                }
            }
            assert_eq!(orig.scales_to_bf16_bytes(), tiled.scales_to_bf16_bytes());

            // Single-pass cache loader must match row-major cache reconstruction identically.
            let scales_bf16 = orig.scales_to_bf16_bytes();
            let restored_rm =
                Q4Matrix::from_raw_bf16_scales(&orig.packed, &scales_bf16, out_dim, in_dim)
                    .expect("restored_rm");
            let restored_t4 =
                Q4Matrix::from_raw_bf16_scales_tiled4(&orig.packed, &scales_bf16, out_dim, in_dim)
                    .expect("restored_t4");
            assert!(restored_t4.tiled_4row);
            assert_eq!(
                restored_rm.scales_to_bf16_bytes(),
                restored_t4.scales_to_bf16_bytes()
            );
            let restored_rm_out = restored_rm.matvec(&x);
            let restored_t4_out = restored_t4.matvec(&x);
            for r in 0..out_dim {
                let mut d_rm = Vec::new();
                let mut d_t4 = Vec::new();
                restored_rm.dequant_row_into(r, &mut d_rm);
                restored_t4.dequant_row_into(r, &mut d_t4);
                assert_eq!(d_rm, d_t4, "restored dequant mismatch row {r}");
                assert!(
                    (restored_rm_out[r] - restored_t4_out[r]).abs() <= 1e-4,
                    "restored mismatch at ({out_dim}x{in_dim}) row {r}: {} vs {}",
                    restored_rm_out[r],
                    restored_t4_out[r]
                );
                #[cfg(not(target_arch = "aarch64"))]
                if r < full_tiled_rows {
                    let fp32_ref: f32 = d_rm.iter().zip(x.iter()).map(|(&w, &xv)| w * xv).sum();
                    assert!(
                        (restored_t4_out[r] - fp32_ref).abs() <= 1e-4,
                        "restored_t4 fp32 mismatch at ({out_dim}x{in_dim}) row {r}: {} vs {fp32_ref}",
                        restored_t4_out[r]
                    );
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            assert_eq!(restored_rm_out, restored_t4_out);
            let _ = full_tiled_rows;
        }
    }

    #[test]
    fn test_q4_repack_16row_tiles_parity_and_tails() {
        for &(out_dim, in_dim) in &[
            (1, 64),
            (15, 128),
            (16, 64),
            (17, 128),
            (31, 128),
            (32, 256),
            (127, 256),
        ] {
            let mut raw = Vec::with_capacity(out_dim * in_dim * 2);
            for r in 0..out_dim {
                for c in 0..in_dim {
                    let v = (((r * 41 + c * 17) % 97) as f32 - 48.0) * 0.03;
                    raw.extend_from_slice(&f32_to_bf16_bits(v).to_le_bytes());
                }
            }
            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i * 23 + 11) % 53) as f32 - 26.0) * 0.05)
                .collect();

            let orig = Q4Matrix::from_bf16_bytes(&raw, out_dim, in_dim).expect("orig");
            let orig_out = orig.matvec(&x);

            let mut tiled16 = orig.clone();
            tiled16.repack_16row_tiles();
            assert!(tiled16.tiled_16row);
            assert!(!tiled16.tiled_4row);
            let t16_out = tiled16.matvec(&x);
            for r in 0..out_dim {
                let mut d_orig = Vec::new();
                let mut d_t16 = Vec::new();
                orig.dequant_row_into(r, &mut d_orig);
                tiled16.dequant_row_into(r, &mut d_t16);
                assert_eq!(d_orig, d_t16, "16-row dequant mismatch row {r}");
                assert!(
                    (orig_out[r] - t16_out[r]).abs() <= 1e-4,
                    "16-row matvec mismatch ({out_dim}x{in_dim}) row {r}: {} vs {}",
                    orig_out[r],
                    t16_out[r]
                );
            }
            assert_eq!(orig.scales_to_bf16_bytes(), tiled16.scales_to_bf16_bytes());
        }
    }
}
