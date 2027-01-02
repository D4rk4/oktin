//! CPU reference implementation of paged BF16 KV attention.
//!
//! Physical pages are allocated on first use and addressed through each row's
//! sequence block table. Projections and feed-forward layers stay packed; only
//! the attention traversal follows the separate causal histories.

use super::*;
use oktin_backend::PagedBatch;
use std::sync::atomic::{Ordering, compiler_fence};

/// Wipe transient activation buffers, including unused retained capacity, in strict mode.
pub(super) struct SensitiveF32 {
    values: Vec<f32>,
    strict: bool,
}

impl SensitiveF32 {
    pub(super) fn new(values: Vec<f32>, strict: bool) -> Self {
        Self { values, strict }
    }
}

impl std::ops::Deref for SensitiveF32 {
    type Target = Vec<f32>;
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}
impl std::ops::DerefMut for SensitiveF32 {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.values
    }
}
impl Drop for SensitiveF32 {
    fn drop(&mut self) {
        if self.strict {
            zeroize_vec_f32(&mut self.values);
        }
    }
}

pub(super) struct SensitiveInputs {
    values: Vec<PreparedInput>,
    strict: bool,
}
impl SensitiveInputs {
    pub(super) fn new(values: Vec<PreparedInput>, strict: bool) -> Self {
        Self { values, strict }
    }
}
impl std::ops::Deref for SensitiveInputs {
    type Target = [PreparedInput];
    fn deref(&self) -> &Self::Target {
        &self.values
    }
}
impl Drop for SensitiveInputs {
    fn drop(&mut self) {
        if self.strict {
            for input in &mut self.values {
                zeroize_vec_f32(&mut input.x);
                input.prep.zeroize_and_clear();
            }
        }
    }
}

struct CpuKvPage {
    k: Vec<u16>,
    v: Vec<u16>,
    initialized: Vec<bool>,
    #[cfg(feature = "sparse-attn")]
    quest_bounds: Option<oktin_kv::paged::QuestPageBounds>,
}

impl CpuKvPage {
    fn new(block_size: usize, kv_dim: usize) -> Result<Self, String> {
        let count = block_size
            .checked_mul(kv_dim)
            .ok_or("KV page size overflow")?;
        let allocate = || -> Result<Vec<u16>, String> {
            let mut data = Vec::new();
            data.try_reserve_exact(count)
                .map_err(|_| "KV page allocation failed")?;
            data.resize(count, 0);
            Ok(data)
        };
        let mut initialized = Vec::new();
        initialized
            .try_reserve_exact(block_size)
            .map_err(|_| "KV page allocation failed")?;
        initialized.resize(block_size, false);
        Ok(Self {
            k: allocate()?,
            v: allocate()?,
            initialized,
            #[cfg(feature = "sparse-attn")]
            quest_bounds: None,
        })
    }

    fn bytes(&self) -> usize {
        (self.k.capacity() + self.v.capacity()) * std::mem::size_of::<u16>()
    }

    #[cfg(feature = "sparse-attn")]
    fn seal_quest_bounds(&mut self, kv_dim: usize, is_rotated: bool) {
        if self.initialized.iter().all(|&v| v) {
            self.quest_bounds = oktin_kv::paged::QuestPageBounds::from_bf16_page(
                &self.k,
                self.initialized.len(),
                kv_dim,
                is_rotated,
            )
            .ok();
        }
    }
}

// A released page can contain another request's activations. Explicit volatile
// writes make clearing effective even when the allocator immediately reuses it.
impl Drop for CpuKvPage {
    fn drop(&mut self) {
        for item in self.k.iter_mut().chain(&mut self.v) {
            // SAFETY: each item is a valid, uniquely borrowed initialized u16.
            unsafe { std::ptr::write_volatile(item, 0) };
        }
        compiler_fence(Ordering::SeqCst);
    }
}

struct OnlineAttention {
    max_score: f32,
    sum_exp: f32,
}

impl OnlineAttention {
    fn new() -> Self {
        Self {
            max_score: f32::NEG_INFINITY,
            sum_exp: 0.0,
        }
    }

    fn update(&mut self, score: f32, value: &[u16], out: &mut [f32]) {
        if !score.is_finite() {
            return;
        }
        if score > self.max_score {
            let corr = if self.max_score.is_finite() {
                (self.max_score - score).exp()
            } else {
                0.0
            };
            self.sum_exp = self.sum_exp * corr + 1.0;
            bf16_axpy_scalar(out, corr, 1.0, value);
            self.max_score = score;
        } else {
            let weight = (score - self.max_score).exp();
            self.sum_exp += weight;
            bf16_axpy_scalar(out, 1.0, weight, value);
        }
    }

    fn finish(&self, out: &mut [f32]) {
        let inv = 1.0 / self.sum_exp.max(1e-12);
        for value in out {
            *value *= inv;
        }
    }
}

struct PagedAttention<'a> {
    pages: &'a [Option<Box<CpuKvPage>>],
    batch: &'a PagedBatch,
    cfg: &'a CpuModelConfig,
    q: &'a [f32],
    scale: f32,
    softcap_value: f32,
    #[cfg(feature = "sparse-attn")]
    quest_budget: Option<usize>,
}

impl PagedAttention<'_> {
    fn page(
        &self,
        page_id: usize,
        count: usize,
        kv_head: usize,
        qh: &[f32],
        out: &mut [f32],
        state: &mut OnlineAttention,
    ) -> Result<(), String> {
        let page = self
            .pages
            .get(page_id)
            .and_then(Option::as_deref)
            .ok_or_else(|| format!("missing KV page {page_id}"))?;
        let hd = self.cfg.head_dim;
        for offset in 0..count {
            if !page.initialized[offset] {
                return Err(format!("uninitialized KV slot in page {page_id}"));
            }
            let base = offset * self.cfg.kv_dim + kv_head * hd;
            let key = &page.k[base..base + hd];
            let value = &page.v[base..base + hd];
            let mut score = bf16_dot_scalar(qh, key) * self.scale;
            if self.softcap_value > 0.0 {
                score = softcap(score, self.softcap_value);
            }
            state.update(score, value, out);
        }
        Ok(())
    }

    fn head(&self, idx: usize, out: &mut [f32]) -> Result<(), String> {
        let hd = self.cfg.head_dim;
        let row = idx / self.cfg.num_heads;
        let head = idx % self.cfg.num_heads;
        let kv_head = head * self.cfg.num_kv_heads / self.cfg.num_heads;
        let qh = &self.q[row * self.cfg.q_dim + head * hd..row * self.cfg.q_dim + (head + 1) * hd];
        let table = &self.batch.block_tables[self.batch.seq_indices[row]];
        let pos = self.batch.positions[row];
        let last_page = pos / self.batch.block_size;
        let active_pages = &table[..=last_page];
        let mut state = OnlineAttention::new();
        #[cfg(feature = "sparse-attn")]
        if let Some(budget) = self.quest_budget
            && active_pages.len() > budget
        {
            let bounds: Vec<Option<&oktin_kv::paged::QuestPageBounds>> = active_pages
                .iter()
                .enumerate()
                .map(|(logical_page, &page_id)| {
                    if logical_page == last_page {
                        None
                    } else {
                        self.pages
                            .get(page_id)
                            .and_then(Option::as_deref)
                            .and_then(|p| p.quest_bounds.as_ref())
                    }
                })
                .collect();
            for logical_page in
                oktin_kv::paged::select_quest_pages(&bounds, qh, kv_head, hd, budget, 1)
            {
                let page_id = active_pages[logical_page];
                let count =
                    (pos + 1 - logical_page * self.batch.block_size).min(self.batch.block_size);
                self.page(page_id, count, kv_head, qh, out, &mut state)?;
            }
            state.finish(out);
            return Ok(());
        }
        for (logical_page, &page_id) in active_pages.iter().enumerate() {
            let count = (pos + 1 - logical_page * self.batch.block_size).min(self.batch.block_size);
            self.page(page_id, count, kv_head, qh, out, &mut state)?;
        }
        state.finish(out);
        Ok(())
    }
}

#[derive(Default)]
pub(super) struct CpuPagedLayer {
    pages: Vec<Option<Box<CpuKvPage>>>,
    live_bytes: usize,
    #[cfg(feature = "sparse-attn")]
    quest_budget: Option<usize>,
    #[cfg(feature = "sparse-attn")]
    is_rotated: bool,
}

impl CpuPagedLayer {
    pub(super) fn clear(&mut self) {
        self.pages.clear();
        self.live_bytes = 0;
    }

    fn remove(&mut self, id: usize) {
        if let Some(page) = self.pages.get_mut(id).and_then(Option::take) {
            self.live_bytes -= page.bytes();
        }
    }

    fn page_mut(&mut self, id: usize, block: usize, dim: usize) -> Result<&mut CpuKvPage, String> {
        if id >= self.pages.len() {
            let size = id + 1;
            self.pages
                .try_reserve(size - self.pages.len())
                .map_err(|_| "KV page table allocation failed")?;
            self.pages.resize_with(size, || None);
        }
        let entry = &mut self.pages[id];
        if entry.is_none() {
            let page = CpuKvPage::new(block, dim)?;
            self.live_bytes += page.bytes();
            *entry = Some(Box::new(page));
        }
        Ok(entry.as_deref_mut().unwrap())
    }

    pub(super) fn check_append(&self, batch: &PagedBatch) -> Result<(), String> {
        for row in 0..batch.tokens.len() {
            let slot = batch.slot(row);
            if self
                .pages
                .get(slot / batch.block_size)
                .and_then(Option::as_deref)
                .is_some_and(|page| page.initialized[slot % batch.block_size])
            {
                return Err("KV slot already initialized".into());
            }
        }
        Ok(())
    }

    pub(super) fn rollback(&mut self, batch: &PagedBatch, kv_dim: usize) {
        for row in 0..batch.tokens.len() {
            let slot = batch.slot(row);
            let page_id = slot / batch.block_size;
            if let Some(page) = self.pages.get_mut(page_id).and_then(Option::as_deref_mut) {
                let offset = slot % batch.block_size;
                page.initialized[offset] = false;
                for value in page.k[offset * kv_dim..(offset + 1) * kv_dim]
                    .iter_mut()
                    .chain(&mut page.v[offset * kv_dim..(offset + 1) * kv_dim])
                {
                    // SAFETY: each value is a uniquely borrowed initialized u16.
                    unsafe { std::ptr::write_volatile(value, 0) };
                }
                compiler_fence(Ordering::SeqCst);
                if !page.initialized.iter().any(|&value| value) {
                    self.remove(page_id);
                }
            }
        }
    }

    fn append(
        &mut self,
        batch: &PagedBatch,
        kv_dim: usize,
        k: &[f32],
        v: &[f32],
    ) -> Result<(), String> {
        #[cfg(feature = "sparse-attn")]
        let is_rotated = self.is_rotated;
        for row in 0..batch.tokens.len() {
            let slot = batch.slot(row);
            let page_id = slot / batch.block_size;
            let page = self.page_mut(page_id, batch.block_size, kv_dim)?;
            let offset = slot % batch.block_size;
            let dst = offset * kv_dim;
            let src = row * kv_dim;
            for i in 0..kv_dim {
                page.k[dst + i] = f32_to_bf16_bits(k[src + i]);
                page.v[dst + i] = f32_to_bf16_bits(v[src + i]);
            }
            page.initialized[offset] = true;
            #[cfg(feature = "sparse-attn")]
            if offset + 1 == batch.block_size {
                page.seal_quest_bounds(kv_dim, is_rotated);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn append_and_attend(
        &mut self,
        batch: &PagedBatch,
        cfg: &CpuModelConfig,
        k: &[f32],
        v: &[f32],
        q: &[f32],
        attn: &mut [f32],
        scale: f32,
        softcap_value: f32,
    ) -> Result<(), String> {
        self.append(batch, cfg.kv_dim, k, v)?;
        let attention = PagedAttention {
            pages: &self.pages,
            batch,
            cfg,
            q,
            scale,
            softcap_value,
            #[cfg(feature = "sparse-attn")]
            quest_budget: self.quest_budget,
        };
        run_in_cpu_pool(|| {
            attn.par_chunks_mut(cfg.head_dim)
                .enumerate()
                .try_for_each(|(idx, out)| attention.head(idx, out))
        })
    }
}

pub(super) struct CpuPagedCache {
    pub(super) block_size: usize,
    pub(super) num_blocks: usize,
    pub(super) layers: Vec<CpuPagedLayer>,
}

impl CpuPagedCache {
    pub(super) fn new(block_size: usize, num_blocks: usize, num_layers: usize) -> Self {
        Self {
            block_size,
            num_blocks,
            layers: (0..num_layers).map(|_| CpuPagedLayer::default()).collect(),
        }
    }

    pub(super) fn clear_pages(&mut self, blocks: &[usize]) -> Result<(), String> {
        if blocks.iter().any(|&block| block >= self.num_blocks) {
            return Err("KV page out of range".into());
        }
        for layer in &mut self.layers {
            for block in blocks {
                layer.remove(*block);
            }
        }
        Ok(())
    }

    /// Serialize in logical-block, layer, K/V, token order. Only complete pages are reusable.
    pub(super) fn export_blocks(&self, blocks: &[usize], out: &mut Vec<u8>) -> Result<(), String> {
        for &id in blocks {
            for layer in &self.layers {
                let page = layer
                    .pages
                    .get(id)
                    .and_then(Option::as_deref)
                    .ok_or("KV page is not initialized")?;
                if page.initialized.len() != self.block_size || !page.initialized.iter().all(|&v| v)
                {
                    return Err("KV page is not fully initialized".into());
                }
                for value in page.k.iter().chain(&page.v) {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        Ok(())
    }

    /// Allocate every replacement first so malformed input or allocation failure cannot
    /// overwrite an unrelated live sequence or partially replace the requested pages.
    pub(super) fn import_blocks(
        &mut self,
        blocks: &[usize],
        kv_dim: usize,
        bytes: &[u8],
    ) -> Result<(), String> {
        let (chunks, remainder) = bytes.as_chunks::<2>();
        let mut input = chunks.iter();
        let mut pages = Vec::new();
        pages
            .try_reserve_exact(
                blocks
                    .len()
                    .checked_mul(self.layers.len())
                    .ok_or("KV size overflow")?,
            )
            .map_err(|_| "KV page allocation failed")?;
        for &id in blocks {
            for layer_idx in 0..self.layers.len() {
                let mut page = CpuKvPage::new(self.block_size, kv_dim)?;
                for value in page.k.iter_mut().chain(&mut page.v) {
                    let raw = input.next().ok_or("invalid KV snapshot size")?;
                    *value = u16::from_le_bytes([raw[0], raw[1]]);
                }
                page.initialized.fill(true);
                #[cfg(feature = "sparse-attn")]
                page.seal_quest_bounds(kv_dim, self.layers[layer_idx].is_rotated);
                pages.push((id, layer_idx, Box::new(page)));
            }
        }
        if !remainder.is_empty() || input.next().is_some() {
            return Err("invalid KV snapshot size".into());
        }
        if let Some(&max_id) = blocks.iter().max() {
            for layer in &mut self.layers {
                if max_id >= layer.pages.len() {
                    layer
                        .pages
                        .try_reserve(max_id + 1 - layer.pages.len())
                        .map_err(|_| "KV page table allocation failed")?;
                }
            }
        }
        for (id, layer_idx, page) in pages {
            let layer = &mut self.layers[layer_idx];
            if id >= layer.pages.len() {
                layer.pages.resize_with(id + 1, || None);
            }
            layer.remove(id);
            layer.live_bytes += page.bytes();
            layer.pages[id] = Some(page);
        }
        Ok(())
    }

    pub(super) fn bytes(&self) -> usize {
        self.layers.iter().map(|layer| layer.live_bytes).sum()
    }
}

#[cfg(all(test, feature = "sparse-attn"))]
mod tests {
    use super::*;

    fn test_cfg(head_dim: usize) -> CpuModelConfig {
        CpuModelConfig {
            hidden: head_dim,
            q_dim: head_dim,
            kv_dim: head_dim,
            inter_dim: head_dim,
            vocab: 16,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim,
            rotary_dim: head_dim,
            rms_eps: 1e-5,
            rope_theta: 10000.0,
            max_seq: 64,
            rmsnorm_unit_offset: false,
            scale_embeddings: false,
            use_gelu_tanh: false,
            query_pre_attn_scalar: None,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            is_moe: false,
            is_causal: true,
            is_encoder_post_ln: false,
            rope_scaling: RopeScaling::None,
        }
    }

    #[test]
    fn cpu_paged_quest_sealing_cr12_and_pruning() {
        let cfg = test_cfg(2);
        let batch = PagedBatch {
            block_size: 2,
            tokens: vec![1, 2, 3, 4, 5],
            positions: vec![0, 1, 2, 3, 4],
            seq_indices: vec![0, 0, 0, 0, 0],
            logits_rows: vec![4],
            block_tables: vec![vec![0, 1, 2]],
        };
        let k = vec![
            -5.0, -5.0, -5.0, -5.0, // page 0 (sink)
            10.0, 10.0, 10.0, 10.0, // page 1 (sealed high-score)
            0.0, 0.0, // page 2 (active partial)
        ];
        let v = vec![
            1.0, 0.0, 1.0, 0.0, // page 0
            0.0, 1.0, 0.0, 1.0, // page 1
            0.5, 0.5, // page 2
        ];

        // CR-12: rotated layer must never populate quest_bounds.
        let mut rotated = CpuPagedLayer {
            is_rotated: true,
            ..Default::default()
        };
        rotated.append(&batch, cfg.kv_dim, &k, &v).unwrap();
        assert!(rotated.pages[0].as_deref().unwrap().quest_bounds.is_none());
        assert!(rotated.pages[1].as_deref().unwrap().quest_bounds.is_none());

        // Unrotated layer seals full pages (0 and 1) and leaves partial page (2) unsealed.
        let mut dense = CpuPagedLayer::default();
        dense.append(&batch, cfg.kv_dim, &k, &v).unwrap();
        assert!(dense.pages[0].as_deref().unwrap().quest_bounds.is_some());
        assert!(dense.pages[1].as_deref().unwrap().quest_bounds.is_some());
        assert!(dense.pages[2].as_deref().unwrap().quest_bounds.is_none());

        // Full-budget Quest matches dense attention identically.
        let decode_batch = PagedBatch {
            block_size: 2,
            tokens: vec![6],
            positions: vec![5],
            seq_indices: vec![0],
            logits_rows: vec![0],
            block_tables: vec![vec![0, 1, 2]],
        };
        let q = vec![1.0, 1.0];
        let k_new = vec![0.0, 0.0];
        let v_new = vec![0.5, 0.5];
        let mut out_dense = vec![0.0; 2];
        dense
            .append_and_attend(
                &decode_batch,
                &cfg,
                &k_new,
                &v_new,
                &q,
                &mut out_dense,
                1.0,
                0.0,
            )
            .unwrap();

        let mut sparse = CpuPagedLayer {
            quest_budget: Some(3),
            ..Default::default()
        };
        sparse.append(&batch, cfg.kv_dim, &k, &v).unwrap();
        let mut out_sparse = vec![0.0; 2];
        sparse
            .append_and_attend(
                &decode_batch,
                &cfg,
                &k_new,
                &v_new,
                &q,
                &mut out_sparse,
                1.0,
                0.0,
            )
            .unwrap();
        assert_eq!(out_dense, out_sparse);

        // Restricted budget (2 = sink page 0 + active page 2) still produces finite output.
        let mut pruned = CpuPagedLayer {
            quest_budget: Some(2),
            ..Default::default()
        };
        pruned.append(&batch, cfg.kv_dim, &k, &v).unwrap();
        let mut out_pruned = vec![0.0; 2];
        pruned
            .append_and_attend(
                &decode_batch,
                &cfg,
                &k_new,
                &v_new,
                &q,
                &mut out_pruned,
                1.0,
                0.0,
            )
            .unwrap();
        assert!(out_pruned.iter().all(|x| x.is_finite()));
        assert!(
            out_pruned[0] > out_pruned[1],
            "sink page 0 should dominate over pruned page 1"
        );
    }
}
