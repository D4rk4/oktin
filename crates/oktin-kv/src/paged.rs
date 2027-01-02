//! Paged block-table KV cache allocator inspired by vLLM's PagedAttention.
//!
//! Manages a fixed pool of physical KV blocks with FIFO free-list allocation,
//! reference counting for shared prefix blocks, slot-mapping generation for
//! prefill/decode kernels, and optional strict zero-data-retention accounting.

const FREE_SENTINEL: u32 = u32::MAX;

#[derive(Debug, Clone, Copy)]
struct FreeNode {
    prev: u32,
    next: u32,
    in_free: bool,
}

/// Zero-`unsafe`, arena-backed FIFO free-block queue with strict O(1) `pop_front` and `push_back`.
pub struct FreeBlockQueue {
    nodes: Vec<FreeNode>,
    head: u32,
    tail: u32,
    len: usize,
}

impl FreeBlockQueue {
    /// Creates a queue containing all block indices `0..capacity` in ascending FIFO order.
    pub fn new(capacity: usize) -> Self {
        let cap = u32::try_from(capacity).unwrap_or(u32::MAX - 1) as usize;
        let mut nodes = Vec::with_capacity(cap);
        for i in 0..cap {
            let prev = if i == 0 {
                FREE_SENTINEL
            } else {
                (i - 1) as u32
            };
            let next = if i + 1 == cap {
                FREE_SENTINEL
            } else {
                (i + 1) as u32
            };
            nodes.push(FreeNode {
                prev,
                next,
                in_free: true,
            });
        }
        let (head, tail) = if cap == 0 {
            (FREE_SENTINEL, FREE_SENTINEL)
        } else {
            (0, (cap - 1) as u32)
        };
        Self {
            nodes,
            head,
            tail,
            len: cap,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Removes and returns the oldest free block index in O(1).
    pub fn pop_front(&mut self) -> Option<usize> {
        if self.head == FREE_SENTINEL {
            return None;
        }
        let idx = self.head as usize;
        let next = self.nodes[idx].next;
        self.nodes[idx].prev = FREE_SENTINEL;
        self.nodes[idx].next = FREE_SENTINEL;
        self.nodes[idx].in_free = false;
        self.head = next;
        if next == FREE_SENTINEL {
            self.tail = FREE_SENTINEL;
        } else {
            self.nodes[next as usize].prev = FREE_SENTINEL;
        }
        self.len -= 1;
        Some(idx)
    }

    /// Appends a block index to the back of the free queue in O(1).
    /// Returns `false` if out of bounds or already queued.
    pub fn push_back(&mut self, id: usize) -> bool {
        let Some(node) = self.nodes.get(id) else {
            return false;
        };
        if node.in_free {
            return false;
        }
        let id_u32 = id as u32;
        let old_tail = self.tail;
        self.nodes[id].prev = old_tail;
        self.nodes[id].next = FREE_SENTINEL;
        self.nodes[id].in_free = true;
        if old_tail == FREE_SENTINEL {
            self.head = id_u32;
        } else {
            self.nodes[old_tail as usize].next = id_u32;
        }
        self.tail = id_u32;
        self.len += 1;
        true
    }
}

/// Metadata for a single physical KV cache block.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedBlock {
    pub block_id: usize,
    pub ref_count: usize,
    pub num_tokens: usize,
}

/// Logical-to-physical block mapping for a single sequence.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedBlockTable {
    pub block_ids: Vec<usize>,
    pub total_tokens: usize,
}

/// Snapshot of allocator capacity and lifetime accounting counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PagedKvStats {
    pub total_blocks: usize,
    pub free_blocks: usize,
    pub used_blocks: usize,
    pub block_size: usize,
    pub total_allocations: u64,
    pub total_deallocations: u64,
    pub zeroized_blocks: u64,
}

/// Fixed-pool paged KV block allocator with refcounting and ZDR accounting.
pub struct PagedKvAllocator {
    blocks: Vec<PagedBlock>,
    free_list: FreeBlockQueue,
    block_size: usize,
    total_allocations: u64,
    total_deallocations: u64,
    zeroized_blocks: u64,
}

impl PagedKvAllocator {
    /// Creates a new allocator with `num_blocks` physical blocks of `block_size` tokens each.
    ///
    /// `block_size` is clamped to at least `1`.
    pub fn new(num_blocks: usize, block_size: usize) -> Self {
        let block_size = block_size.max(1);
        let blocks = (0..num_blocks)
            .map(|block_id| PagedBlock {
                block_id,
                ref_count: 0,
                num_tokens: 0,
            })
            .collect();
        let free_list = FreeBlockQueue::new(num_blocks);
        Self {
            blocks,
            free_list,
            block_size,
            total_allocations: 0,
            total_deallocations: 0,
            zeroized_blocks: 0,
        }
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    pub fn free_count(&self) -> usize {
        self.free_list.len()
    }

    /// Returns `true` if the allocator currently has enough free blocks for `num_tokens`.
    pub fn can_allocate(&self, num_tokens: usize) -> bool {
        let blocks_needed = num_tokens.div_ceil(self.block_size);
        self.free_list.len() >= blocks_needed
    }

    /// Allocates physical blocks for a sequence of `num_tokens` tokens.
    ///
    /// Returns `Err` without mutating allocator state if there are insufficient free blocks.
    pub fn allocate_seq(&mut self, num_tokens: usize) -> Result<PagedBlockTable, &'static str> {
        let blocks_needed = num_tokens.div_ceil(self.block_size);
        if self.free_list.len() < blocks_needed {
            return Err("insufficient free KV blocks");
        }

        let mut block_ids = Vec::with_capacity(blocks_needed);
        for i in 0..blocks_needed {
            let block_id = self
                .free_list
                .pop_front()
                .ok_or("insufficient free KV blocks")?;
            let remaining = num_tokens.saturating_sub(i * self.block_size);
            let block_tokens = remaining.min(self.block_size);
            let block = &mut self.blocks[block_id];
            block.ref_count = 1;
            block.num_tokens = block_tokens;
            self.total_allocations = self.total_allocations.saturating_add(1);
            block_ids.push(block_id);
        }

        Ok(PagedBlockTable {
            block_ids,
            total_tokens: num_tokens,
        })
    }

    /// Returns `true` if appending one more token to `table` will succeed.
    pub fn can_append(&self, table: &PagedBlockTable) -> bool {
        let target_blocks = table
            .total_tokens
            .saturating_add(1)
            .div_ceil(self.block_size);
        if target_blocks > table.block_ids.len() {
            self.free_list.len() >= target_blocks - table.block_ids.len()
        } else {
            true
        }
    }

    /// Appends one token slot to `table`, allocating a new block when crossing a `block_size`
    /// boundary. Returns the physical slot index `block_id * block_size + offset`.
    pub fn append_token(&mut self, table: &mut PagedBlockTable) -> Result<usize, &'static str> {
        let token_idx = table.total_tokens;
        let block_idx = token_idx / self.block_size;
        let offset = token_idx % self.block_size;

        let block_id = if let Some(&existing_id) = table.block_ids.get(block_idx) {
            if existing_id >= self.blocks.len() || self.blocks[existing_id].ref_count == 0 {
                return Err("invalid or unallocated block_id in table");
            }
            existing_id
        } else {
            let new_id = self
                .free_list
                .pop_front()
                .ok_or("insufficient free KV blocks")?;
            let block = &mut self.blocks[new_id];
            block.ref_count = 1;
            block.num_tokens = 0;
            self.total_allocations = self.total_allocations.saturating_add(1);
            table.block_ids.push(new_id);
            new_id
        };

        self.blocks[block_id].num_tokens = offset + 1;
        table.total_tokens = token_idx.saturating_add(1);
        Ok(block_id * self.block_size + offset)
    }

    /// Computes physical KV slot indices for a prefill range `[start_pos, start_pos + num_tokens)`.
    ///
    /// Any logical position beyond `table.block_ids` maps to `-1`.
    pub fn slot_mapping_for_prefill(
        &self,
        table: &PagedBlockTable,
        start_pos: usize,
        num_tokens: usize,
    ) -> Vec<i32> {
        let mut slots = Vec::with_capacity(num_tokens);
        for i in 0..num_tokens {
            let pos = start_pos.saturating_add(i);
            let block_idx = pos / self.block_size;
            let offset = pos % self.block_size;
            let slot = table
                .block_ids
                .get(block_idx)
                .filter(|&&id| id < self.blocks.len())
                .and_then(|&id| {
                    id.checked_mul(self.block_size)
                        .and_then(|base| base.checked_add(offset))
                        .and_then(|s| i32::try_from(s).ok())
                })
                .unwrap_or(-1);
            slots.push(slot);
        }
        slots
    }

    /// Returns the physical KV slot index for the most recently stored decode token,
    /// or `None` if `table` is empty or unmapped.
    pub fn slot_mapping_for_decode(&self, table: &PagedBlockTable) -> Option<i32> {
        if table.total_tokens == 0 {
            return None;
        }
        let last_pos = table.total_tokens - 1;
        let block_idx = last_pos / self.block_size;
        let offset = last_pos % self.block_size;
        let &block_id = table.block_ids.get(block_idx)?;
        if block_id >= self.blocks.len() {
            return None;
        }
        let slot = block_id.checked_mul(self.block_size)?.checked_add(offset)?;
        i32::try_from(slot).ok()
    }

    /// Flattens multiple block tables into a row-major tensor padded with `-1` to the
    /// length of the longest table.
    pub fn padded_block_tables(tables: &[&PagedBlockTable]) -> Vec<i32> {
        let max_len = tables.iter().map(|t| t.block_ids.len()).max().unwrap_or(0);
        let mut out = Vec::with_capacity(tables.len() * max_len);
        for table in tables {
            for &block_id in &table.block_ids {
                out.push(i32::try_from(block_id).unwrap_or(-1));
            }
            let pad = max_len - table.block_ids.len();
            out.extend(std::iter::repeat_n(-1, pad));
        }
        out
    }

    /// Increments the reference count on an active block.
    ///
    /// Returns `false` if `block_id` is out of range or not currently allocated.
    pub fn retain_block(&mut self, block_id: usize) -> bool {
        let Some(block) = self.blocks.get_mut(block_id) else {
            return false;
        };
        if block.ref_count == 0 {
            return false;
        }
        block.ref_count = block.ref_count.saturating_add(1);
        true
    }

    /// Decrements the reference count on an active block.
    ///
    /// When the reference count reaches `0`, the block is cleared and returned to the
    /// free queue. If `strict_zdr` is `true`, `zeroized_blocks` is incremented.
    pub fn release_block(&mut self, block_id: usize, strict_zdr: bool) -> bool {
        let Some(block) = self.blocks.get_mut(block_id) else {
            return false;
        };
        if block.ref_count == 0 {
            return false;
        }
        block.ref_count -= 1;
        if block.ref_count == 0 {
            block.num_tokens = 0;
            self.free_list.push_back(block_id);
            self.total_deallocations = self.total_deallocations.saturating_add(1);
            if strict_zdr {
                self.zeroized_blocks = self.zeroized_blocks.saturating_add(1);
            }
        }
        true
    }

    /// Only the final owner may clear a physical page.
    pub fn is_exclusive(&self, id: usize) -> bool {
        self.blocks.get(id).is_some_and(|b| b.ref_count == 1)
    }

    /// Releases every block referenced by `table` and resets the table to empty.
    pub fn deallocate(&mut self, table: &mut PagedBlockTable, strict_zdr: bool) {
        let block_ids = std::mem::take(&mut table.block_ids);
        for block_id in block_ids {
            self.release_block(block_id, strict_zdr);
        }
        table.total_tokens = 0;
    }

    /// Returns a snapshot of allocator capacity and accounting statistics.
    pub fn stats(&self) -> PagedKvStats {
        let total_blocks = self.blocks.len();
        let free_blocks = self.free_list.len();
        PagedKvStats {
            total_blocks,
            free_blocks,
            used_blocks: total_blocks.saturating_sub(free_blocks),
            block_size: self.block_size,
            total_allocations: self.total_allocations,
            total_deallocations: self.total_deallocations,
            zeroized_blocks: self.zeroized_blocks,
        }
    }
}

/// Non-destructive `Quest` page bounds and sparse-attention policy (`PLAN-012`, `P-067`).
#[cfg(feature = "sparse-attn")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparseEvictionPolicy {
    /// Query-aware page pruning without permanently evicting any token; safe for radix sharing.
    NonDestructiveQuest,
    /// Destructive eviction (e.g. future H2O-style); derived radix nodes must be non-shareable (`CR-07`).
    EvictingNonShareable,
}

#[cfg(feature = "sparse-attn")]
impl SparseEvictionPolicy {
    /// Enforces `CR-07`: only non-destructive sparse policies may share derived radix prefix nodes.
    #[inline]
    pub const fn allows_radix_prefix_sharing(self) -> bool {
        matches!(self, Self::NonDestructiveQuest)
    }
}

/// Per-page coordinate-wise key bounds `(k_min, k_max)` stored in IEEE-754 FP16 (`P-067`).
///
/// Values are rounded conservatively outward (`k_min` toward `-∞`, `k_max` toward `+∞`) so
/// the exact upper-bound inequality `dot(q, k_t) <= U(q, P)` holds for every key in the page.
#[cfg(feature = "sparse-attn")]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuestPageBounds {
    pub k_min_fp16: Vec<u16>,
    pub k_max_fp16: Vec<u16>,
}

#[cfg(feature = "sparse-attn")]
impl QuestPageBounds {
    /// Computes conservative FP16 coordinate-wise bounds for a sealed page of `num_tokens` keys
    /// laid out row-major as `[num_tokens, kv_dim]`.
    ///
    /// Enforces **`CR-12`**: unconditionally returns `Err` when `is_rotated` is `true`, because
    /// orthogonal Hadamard/`TurboQuant` rotation destroys raw coordinate min/max tightness.
    pub fn from_page(
        keys: &[f32],
        num_tokens: usize,
        kv_dim: usize,
        is_rotated: bool,
    ) -> Result<Self, &'static str> {
        if is_rotated {
            return Err("Quest bounds disabled on rotated TurboQuant KV pages (CR-12)");
        }
        if num_tokens == 0 || kv_dim == 0 {
            return Err("Quest page bounds require non-empty page and kv_dim");
        }
        let needed = num_tokens
            .checked_mul(kv_dim)
            .ok_or("Quest page size overflow")?;
        if keys.len() < needed {
            return Err("Quest key slice shorter than num_tokens * kv_dim");
        }
        let mut mins = vec![f32::INFINITY; kv_dim];
        let mut maxs = vec![f32::NEG_INFINITY; kv_dim];
        for t in 0..num_tokens {
            let row = &keys[t * kv_dim..(t + 1) * kv_dim];
            for d in 0..kv_dim {
                let v = row[d];
                if v < mins[d] {
                    mins[d] = v;
                }
                if v > maxs[d] {
                    maxs[d] = v;
                }
            }
        }
        let k_min_fp16 = mins.into_iter().map(f32_to_fp16_floor).collect();
        let k_max_fp16 = maxs.into_iter().map(f32_to_fp16_ceil).collect();
        Ok(Self {
            k_min_fp16,
            k_max_fp16,
        })
    }

    /// Computes conservative FP16 coordinate-wise bounds from a BF16 page laid out as
    /// `[num_tokens, kv_dim]`, enforcing the `CR-12` `!is_rotated` guard.
    pub fn from_bf16_page(
        keys_bf16: &[u16],
        num_tokens: usize,
        kv_dim: usize,
        is_rotated: bool,
    ) -> Result<Self, &'static str> {
        if is_rotated {
            return Err("Quest bounds disabled on rotated TurboQuant KV pages (CR-12)");
        }
        if num_tokens == 0 || kv_dim == 0 {
            return Err("Quest page bounds require non-empty page and kv_dim");
        }
        let needed = num_tokens
            .checked_mul(kv_dim)
            .ok_or("Quest page size overflow")?;
        if keys_bf16.len() < needed {
            return Err("Quest BF16 key slice shorter than num_tokens * kv_dim");
        }
        let mut mins = vec![f32::INFINITY; kv_dim];
        let mut maxs = vec![f32::NEG_INFINITY; kv_dim];
        for t in 0..num_tokens {
            let row = &keys_bf16[t * kv_dim..(t + 1) * kv_dim];
            for d in 0..kv_dim {
                let v = f32::from_bits((row[d] as u32) << 16);
                if v < mins[d] {
                    mins[d] = v;
                }
                if v > maxs[d] {
                    maxs[d] = v;
                }
            }
        }
        let k_min_fp16 = mins.into_iter().map(f32_to_fp16_floor).collect();
        let k_max_fp16 = maxs.into_iter().map(f32_to_fp16_ceil).collect();
        Ok(Self {
            k_min_fp16,
            k_max_fp16,
        })
    }

    /// Evaluates the exact `Quest` upper-bound score for query head `query` against `kv_head`:
    /// `U(q, P) = sum_d max(q_d * k_min_d, q_d * k_max_d)`.
    #[inline]
    pub fn upper_bound_score(&self, query: &[f32], kv_head: usize, head_dim: usize) -> f32 {
        let base = kv_head * head_dim;
        let mins = &self.k_min_fp16[base..base + head_dim];
        let maxs = &self.k_max_fp16[base..base + head_dim];
        let mut sum = 0.0f32;
        for d in 0..head_dim {
            let q = query[d];
            let lo = q * fp16_bits_to_f32(mins[d]);
            let hi = q * fp16_bits_to_f32(maxs[d]);
            sum += lo.max(hi);
        }
        sum
    }

    /// Metadata footprint in bytes (`2 * kv_dim * sizeof(u16)`).
    #[inline]
    pub fn metadata_bytes(&self) -> usize {
        (self.k_min_fp16.len() + self.k_max_fp16.len()) * std::mem::size_of::<u16>()
    }

    /// Ratio of K-only Quest bound bytes to dense K+V block bytes.
    /// For `block_size = 128` BF16 K+V (`2 * 2 = 4 B/elem`): `4 / (128 * 4) = 0.78%`.
    #[inline]
    pub fn overhead_ratio(kv_dim: usize, block_size: usize, elem_bytes: usize) -> f64 {
        let meta = (2 * kv_dim * std::mem::size_of::<u16>()) as f64;
        let block = (2 * block_size * kv_dim * elem_bytes) as f64;
        if block == 0.0 { 0.0 } else { meta / block }
    }
}

/// Selects logical page indices to attend for `Quest` sparse decode (`P-067`).
///
/// Always retains the first `sink_pages` (attention sinks) and any page whose bounds are `None`
/// (unsealed/active), then selects the highest-scoring sealed pages up to `budget`.
#[cfg(feature = "sparse-attn")]
pub fn select_quest_pages(
    page_bounds: &[Option<&QuestPageBounds>],
    query: &[f32],
    kv_head: usize,
    head_dim: usize,
    budget: usize,
    sink_pages: usize,
) -> Vec<usize> {
    let total = page_bounds.len();
    if total == 0 {
        return Vec::new();
    }
    let sink_count = sink_pages.min(total);
    let mut selected = Vec::with_capacity(budget.max(sink_count).min(total));
    let mut scored = Vec::new();

    for (idx, bound_opt) in page_bounds.iter().enumerate() {
        if idx < sink_count {
            selected.push(idx);
        } else if let Some(bounds) = bound_opt {
            scored.push((idx, bounds.upper_bound_score(query, kv_head, head_dim)));
        } else {
            selected.push(idx);
        }
    }

    if selected.len() < budget {
        let remaining = budget - selected.len();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (idx, _) in scored.into_iter().take(remaining) {
            selected.push(idx);
        }
    }
    selected.sort_unstable();
    selected
}

#[cfg(feature = "sparse-attn")]
fn f32_to_fp16_nearest(val: f32) -> u16 {
    if val.is_nan() {
        return 0x7E00;
    }
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        return sign | 0x7C00;
    }
    let unb = exp - 127 + 15;
    if unb >= 0x1F {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - unb) as u32;
        let rounded = (m + (1u32 << (shift - 1))) >> shift;
        return sign | (rounded as u16);
    }
    let half_mant = (mant + 0x0000_1000) >> 13;
    if half_mant >= 0x0400 {
        if unb + 1 >= 0x1F {
            return sign | 0x7C00;
        }
        return sign | (((unb + 1) as u16) << 10);
    }
    sign | ((unb as u16) << 10) | (half_mant as u16)
}

#[cfg(feature = "sparse-attn")]
#[inline]
fn fp16_next_down(bits: u16) -> u16 {
    if bits == 0xFC00 || (bits & 0x7FFF) > 0x7C00 {
        return bits;
    }
    if bits == 0x0000 || bits == 0x8000 {
        return 0x8001;
    }
    if (bits & 0x8000) == 0 {
        bits - 1
    } else {
        bits + 1
    }
}

#[cfg(feature = "sparse-attn")]
#[inline]
fn fp16_next_up(bits: u16) -> u16 {
    if bits == 0x7C00 || (bits & 0x7FFF) > 0x7C00 {
        return bits;
    }
    if bits == 0x0000 || bits == 0x8000 {
        return 0x0001;
    }
    if (bits & 0x8000) == 0 {
        bits + 1
    } else {
        bits - 1
    }
}

#[cfg(feature = "sparse-attn")]
#[inline]
fn f32_to_fp16_floor(val: f32) -> u16 {
    let mut b = f32_to_fp16_nearest(val);
    if val.is_finite() && fp16_bits_to_f32(b) > val {
        b = fp16_next_down(b);
    }
    b
}

#[cfg(feature = "sparse-attn")]
#[inline]
fn f32_to_fp16_ceil(val: f32) -> u16 {
    let mut b = f32_to_fp16_nearest(val);
    if val.is_finite() && fp16_bits_to_f32(b) < val {
        b = fp16_next_up(b);
    }
    b
}

#[cfg(feature = "sparse-attn")]
fn fp16_bits_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f_exp | (m << 13));
    }
    if exp == 0x1F {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = (exp + 112) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamps_block_size_to_at_least_one() {
        let alloc = PagedKvAllocator::new(4, 0);
        assert_eq!(alloc.block_size(), 1);
        assert_eq!(alloc.num_blocks(), 4);
        assert_eq!(alloc.free_count(), 4);
    }

    #[test]
    fn allocate_and_deallocate_roundtrip() {
        let mut alloc = PagedKvAllocator::new(4, 4);
        assert!(alloc.can_allocate(9));

        let mut table = alloc.allocate_seq(9).unwrap();
        assert_eq!(table.block_ids, vec![0, 1, 2]);
        assert_eq!(table.total_tokens, 9);
        assert_eq!(alloc.free_count(), 1);
        assert_eq!(alloc.blocks[0].num_tokens, 4);
        assert_eq!(alloc.blocks[1].num_tokens, 4);
        assert_eq!(alloc.blocks[2].num_tokens, 1);

        let stats = alloc.stats();
        assert_eq!(stats.total_blocks, 4);
        assert_eq!(stats.used_blocks, 3);
        assert_eq!(stats.free_blocks, 1);
        assert_eq!(stats.total_allocations, 3);
        assert_eq!(stats.total_deallocations, 0);
        assert_eq!(stats.zeroized_blocks, 0);

        alloc.deallocate(&mut table, false);
        assert!(table.block_ids.is_empty());
        assert_eq!(table.total_tokens, 0);
        assert_eq!(alloc.free_count(), 4);

        let stats = alloc.stats();
        assert_eq!(stats.used_blocks, 0);
        assert_eq!(stats.free_blocks, 4);
        assert_eq!(stats.total_deallocations, 3);
        assert_eq!(stats.zeroized_blocks, 0);
    }

    #[test]
    fn append_token_across_block_boundaries_and_slots() {
        let mut alloc = PagedKvAllocator::new(3, 2);
        let mut table = alloc.allocate_seq(0).unwrap();

        assert!(alloc.can_append(&table));
        assert_eq!(alloc.append_token(&mut table).unwrap(), 0); // block 0, offset 0
        assert_eq!(alloc.blocks[0].num_tokens, 1);
        assert_eq!(table.total_tokens, 1);

        assert!(alloc.can_append(&table));
        assert_eq!(alloc.append_token(&mut table).unwrap(), 1); // block 0, offset 1
        assert_eq!(alloc.blocks[0].num_tokens, 2);
        assert_eq!(alloc.free_count(), 2);

        // Crosses into block 1
        assert!(alloc.can_append(&table));
        assert_eq!(alloc.append_token(&mut table).unwrap(), 2); // block 1, offset 0
        assert_eq!(table.block_ids, vec![0, 1]);
        assert_eq!(alloc.blocks[1].num_tokens, 1);
        assert_eq!(alloc.free_count(), 1);

        assert_eq!(alloc.append_token(&mut table).unwrap(), 3); // block 1, offset 1
        assert_eq!(alloc.append_token(&mut table).unwrap(), 4); // block 2, offset 0
        assert_eq!(alloc.append_token(&mut table).unwrap(), 5); // block 2, offset 1
        assert_eq!(alloc.free_count(), 0);
        assert!(!alloc.can_append(&table));
        assert!(alloc.append_token(&mut table).is_err());
        assert_eq!(table.total_tokens, 6);
        assert_eq!(table.block_ids, vec![0, 1, 2]);
    }

    #[test]
    fn oom_backpressure_does_not_leak_blocks() {
        let mut alloc = PagedKvAllocator::new(3, 4);
        assert!(alloc.can_allocate(12));
        assert!(!alloc.can_allocate(13));

        let err = alloc.allocate_seq(13).unwrap_err();
        assert!(!err.is_empty());
        assert_eq!(alloc.free_count(), 3);
        assert_eq!(alloc.stats().total_allocations, 0);

        let mut ok = alloc.allocate_seq(8).unwrap();
        assert_eq!(alloc.free_count(), 1);
        assert!(alloc.allocate_seq(5).is_err());
        assert_eq!(alloc.free_count(), 1);
        assert_eq!(alloc.stats().total_allocations, 2);

        alloc.deallocate(&mut ok, false);
        assert_eq!(alloc.free_count(), 3);
    }

    #[test]
    fn shared_block_refcounting_and_zdr() {
        let mut alloc = PagedKvAllocator::new(2, 4);
        assert!(!alloc.retain_block(0));
        assert!(!alloc.release_block(0, true));
        assert!(!alloc.retain_block(99));
        assert!(!alloc.release_block(99, true));

        let mut seq_a = alloc.allocate_seq(4).unwrap();
        let shared = seq_a.block_ids[0];
        assert_eq!(shared, 0);
        assert_eq!(alloc.blocks[shared].ref_count, 1);

        assert!(alloc.retain_block(shared));
        assert_eq!(alloc.blocks[shared].ref_count, 2);

        let mut seq_b = PagedBlockTable {
            block_ids: vec![shared],
            total_tokens: 4,
        };

        // Releasing seq_a decrements refcount to 1; block stays allocated and un-zeroized.
        alloc.deallocate(&mut seq_a, true);
        assert_eq!(alloc.blocks[shared].ref_count, 1);
        assert_eq!(alloc.free_count(), 1);
        assert_eq!(alloc.stats().zeroized_blocks, 0);

        // Releasing seq_b drops refcount to 0; block returns to queue and increments zeroized_blocks.
        alloc.deallocate(&mut seq_b, true);
        assert_eq!(alloc.blocks[shared].ref_count, 0);
        assert_eq!(alloc.blocks[shared].num_tokens, 0);
        assert_eq!(alloc.free_count(), 2);
        assert_eq!(alloc.stats().total_deallocations, 1);
        assert_eq!(alloc.stats().zeroized_blocks, 1);
    }

    #[test]
    fn prefill_and_decode_slot_mappings() {
        let mut alloc = PagedKvAllocator::new(4, 3);
        let empty = alloc.allocate_seq(0).unwrap();
        assert_eq!(alloc.slot_mapping_for_decode(&empty), None);
        assert_eq!(
            alloc.slot_mapping_for_prefill(&empty, 0, 0),
            Vec::<i32>::new()
        );

        let _dummy = alloc.allocate_seq(3).unwrap(); // consumes block 0
        let table = alloc.allocate_seq(5).unwrap(); // consumes blocks 1, 2
        assert_eq!(table.block_ids, vec![1, 2]);

        assert_eq!(
            alloc.slot_mapping_for_prefill(&table, 0, 5),
            vec![3, 4, 5, 6, 7]
        );
        assert_eq!(alloc.slot_mapping_for_prefill(&table, 2, 3), vec![5, 6, 7]);
        assert_eq!(alloc.slot_mapping_for_prefill(&table, 5, 2), vec![8, -1]);
        assert_eq!(alloc.slot_mapping_for_decode(&table), Some(7));
    }

    #[test]
    fn padded_block_tables_uses_minus_one_sentinel() {
        let t1 = PagedBlockTable {
            block_ids: vec![0, 3, 5],
            total_tokens: 10,
        };
        let t2 = PagedBlockTable {
            block_ids: vec![1],
            total_tokens: 2,
        };
        let t3 = PagedBlockTable {
            block_ids: vec![],
            total_tokens: 0,
        };

        assert_eq!(
            PagedKvAllocator::padded_block_tables(&[&t1, &t2, &t3]),
            vec![0, 3, 5, 1, -1, -1, -1, -1, -1]
        );
        assert_eq!(
            PagedKvAllocator::padded_block_tables(&[]),
            Vec::<i32>::new()
        );
    }

    #[test]
    fn zero_token_sequence_allocates_no_blocks() {
        let mut alloc = PagedKvAllocator::new(0, 4);
        assert!(alloc.can_allocate(0));
        let mut table = alloc.allocate_seq(0).unwrap();
        assert!(table.block_ids.is_empty());
        assert_eq!(table.total_tokens, 0);
        assert_eq!(alloc.stats().total_allocations, 0);
        assert!(!alloc.can_append(&table));

        alloc.deallocate(&mut table, true);
        assert_eq!(alloc.stats().total_deallocations, 0);
        assert_eq!(alloc.stats().zeroized_blocks, 0);
    }

    #[test]
    fn strict_zdr_accounting_tracks_only_zdr_frees() {
        let mut alloc = PagedKvAllocator::new(4, 2);
        let mut t1 = alloc.allocate_seq(4).unwrap(); // 2 blocks
        let mut t2 = alloc.allocate_seq(4).unwrap(); // 2 blocks

        alloc.deallocate(&mut t1, false);
        assert_eq!(alloc.stats().total_deallocations, 2);
        assert_eq!(alloc.stats().zeroized_blocks, 0);

        alloc.deallocate(&mut t2, true);
        assert_eq!(alloc.stats().total_deallocations, 4);
        assert_eq!(alloc.stats().zeroized_blocks, 2);
    }

    #[test]
    fn append_token_rejects_invalid_or_freed_block_id() {
        let mut alloc = PagedKvAllocator::new(2, 4);
        let mut bad_oob = PagedBlockTable {
            block_ids: vec![99],
            total_tokens: 0,
        };
        assert!(alloc.append_token(&mut bad_oob).is_err());

        let mut bad_freed = PagedBlockTable {
            block_ids: vec![0],
            total_tokens: 0,
        };
        assert!(alloc.append_token(&mut bad_freed).is_err());
    }

    #[test]
    fn free_block_queue_fifo_invariants_and_stress() {
        let mut q = FreeBlockQueue::new(16);
        assert_eq!(q.len(), 16);
        assert!(!q.push_back(0)); // already free
        assert!(!q.push_back(99)); // out of bounds

        // Deterministic xorshift stress verifying exact set conservation and O(1) ops.
        let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut held = Vec::new();
        for _ in 0..1_000 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            if state & 1 == 0 {
                if let Some(id) = q.pop_front() {
                    assert!(!held.contains(&id));
                    held.push(id);
                } else {
                    assert_eq!(held.len(), 16);
                }
            } else if !held.is_empty() {
                let idx = (state as usize) % held.len();
                let id = held.swap_remove(idx);
                assert!(q.push_back(id));
                assert!(!q.push_back(id));
            }
            assert_eq!(q.len() + held.len(), 16);
        }
        for id in held {
            assert!(q.push_back(id));
        }
        assert_eq!(q.len(), 16);
        assert!(!q.is_empty());
        for _ in 0..16 {
            assert!(q.pop_front().is_some());
        }
        assert!(q.is_empty());
        assert_eq!(q.pop_front(), None);
    }

    #[cfg(feature = "sparse-attn")]
    #[test]
    fn quest_upper_bound_theorem_and_cr12_guard() {
        // CR-12: rotated TurboQuant pages must be rejected.
        let dummy_k = vec![0.25f32; 4 * 8];
        assert!(QuestPageBounds::from_page(&dummy_k, 4, 8, true).is_err());
        let dummy_bf16 = vec![0x3F80u16; 4 * 8];
        assert!(QuestPageBounds::from_bf16_page(&dummy_bf16, 4, 8, true).is_err());

        // Randomized upper-bound theorem check: dot(q, k_t) <= U(q, P) for all keys & queries.
        let mut seed: u64 = 0x517C_C1B7_2722_0A95;
        let mut next_f32 = || -> f32 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            ((seed as i32) as f32) / (i32::MAX as f32) * 3.5
        };

        let kv_heads = 2;
        let head_dim = 16;
        let kv_dim = kv_heads * head_dim;
        let block_size = 32;
        let mut keys = Vec::with_capacity(block_size * kv_dim);
        for _ in 0..block_size * kv_dim {
            keys.push(next_f32());
        }
        let bounds = QuestPageBounds::from_page(&keys, block_size, kv_dim, false).unwrap();
        for _ in 0..16 {
            let q: Vec<f32> = (0..head_dim).map(|_| next_f32()).collect();
            for h in 0..kv_heads {
                let ub = bounds.upper_bound_score(&q, h, head_dim);
                for t in 0..block_size {
                    let base = t * kv_dim + h * head_dim;
                    let dot: f32 = q
                        .iter()
                        .zip(&keys[base..base + head_dim])
                        .map(|(&a, &b)| a * b)
                        .sum();
                    assert!(
                        dot <= ub + 1e-4,
                        "upper-bound violated: dot={dot} > ub={ub} (head={h}, t={t})"
                    );
                }
            }
        }

        // Exact metadata overhead check (< 2% at block_size=128 BF16 K+V).
        let ratio = QuestPageBounds::overhead_ratio(kv_dim, 128, 2);
        assert!(ratio < 0.02, "expected < 2% overhead, got {ratio}");
        assert_eq!(bounds.metadata_bytes(), 2 * kv_dim * 2);

        // CR-07: non-destructive Quest allows prefix sharing; evicting policy forbids it.
        assert!(SparseEvictionPolicy::NonDestructiveQuest.allows_radix_prefix_sharing());
        assert!(!SparseEvictionPolicy::EvictingNonShareable.allows_radix_prefix_sharing());
    }

    #[cfg(feature = "sparse-attn")]
    #[test]
    fn quest_select_pages_keeps_sinks_active_and_top_scored() {
        let low = QuestPageBounds::from_page(&[-1.0, -1.0], 1, 2, false).unwrap();
        let mid = QuestPageBounds::from_page(&[1.0, 1.0], 1, 2, false).unwrap();
        let high = QuestPageBounds::from_page(&[4.0, 4.0], 1, 2, false).unwrap();
        let sink = QuestPageBounds::from_page(&[-5.0, -5.0], 1, 2, false).unwrap();
        // Page 0: sink, Page 1: low, Page 2: high, Page 3: mid, Page 4: active (None)
        let list = [Some(&sink), Some(&low), Some(&high), Some(&mid), None];
        let selected = select_quest_pages(&list, &[1.0, 1.0], 0, 2, 3, 1);
        assert_eq!(selected, vec![0, 2, 4]);
    }
}
