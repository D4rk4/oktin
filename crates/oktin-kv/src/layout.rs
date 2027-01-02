//! Declarative 5D KV-cache layout and cross-layer shared-KV topology descriptors (TDP-004).

/// Standard 5D paged KV-cache layout descriptor `[num_blocks, kv_heads, block_size, head_dim, kv]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheLayout5D {
    pub num_blocks: usize,
    pub kv_heads: usize,
    pub block_size: usize,
    pub head_dim: usize,
    /// `2` for separate K+V planes, `1` for absorbed/latent caches (MLA).
    pub kv_stride: usize,
}

impl KvCacheLayout5D {
    /// Total element count across the 5D layout using checked arithmetic.
    pub fn total_elements(&self) -> Option<usize> {
        self.num_blocks
            .checked_mul(self.kv_heads)?
            .checked_mul(self.block_size)?
            .checked_mul(self.head_dim)?
            .checked_mul(self.kv_stride)
    }

    /// Total bytes for a given element byte width (`elem_bytes`, e.g., `2` for BF16).
    pub fn total_bytes(&self, elem_bytes: usize) -> Option<usize> {
        self.total_elements()?.checked_mul(elem_bytes)
    }

    /// Forward CuTe-style row-major coordinate map for
    /// `(block, kv_head, token_in_block, dim, kv_plane)` (P-105).
    #[cfg(any(test, feature = "sparse-attn"))]
    pub fn offset_of(
        &self,
        block: usize,
        kv_head: usize,
        token: usize,
        dim: usize,
        kv_plane: usize,
    ) -> Option<usize> {
        if block >= self.num_blocks
            || kv_head >= self.kv_heads
            || token >= self.block_size
            || dim >= self.head_dim
            || kv_plane >= self.kv_stride
        {
            return None;
        }
        let idx = block
            .checked_mul(self.kv_heads)?
            .checked_add(kv_head)?
            .checked_mul(self.block_size)?
            .checked_add(token)?
            .checked_mul(self.head_dim)?
            .checked_add(dim)?
            .checked_mul(self.kv_stride)?
            .checked_add(kv_plane)?;
        Some(idx)
    }

    /// Inverse coordinate map recovering `(block, kv_head, token_in_block, dim, kv_plane)`
    /// from a linear element offset (P-105 bijectivity check).
    #[cfg(any(test, feature = "sparse-attn"))]
    pub fn inverse_offset(&self, offset: usize) -> Option<(usize, usize, usize, usize, usize)> {
        let total = self.total_elements()?;
        if offset >= total
            || self.kv_stride == 0
            || self.head_dim == 0
            || self.block_size == 0
            || self.kv_heads == 0
        {
            return None;
        }
        let kv_plane = offset % self.kv_stride;
        let rem = offset / self.kv_stride;
        let dim = rem % self.head_dim;
        let rem = rem / self.head_dim;
        let token = rem % self.block_size;
        let rem = rem / self.block_size;
        let kv_head = rem % self.kv_heads;
        let block = rem / self.kv_heads;
        Some((block, kv_head, token, dim, kv_plane))
    }
}

/// Maps each logical decoder layer index to the owner layer holding its physical KV cache.
/// Supports both standard per-layer caches (`owner[i] == i`) and cross-layer KV sharing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KvCacheTopology {
    layer_to_owner: Vec<usize>,
}

impl KvCacheTopology {
    pub fn independent(num_layers: usize) -> Self {
        Self {
            layer_to_owner: (0..num_layers).collect(),
        }
    }

    pub fn from_owners(layer_to_owner: Vec<usize>) -> Result<Self, &'static str> {
        for &owner in &layer_to_owner {
            if owner >= layer_to_owner.len() {
                return Err("KV owner layer index out of bounds");
            }
            if layer_to_owner[owner] != owner {
                return Err("KV owner layer must own itself (no chained aliases)");
            }
        }
        Ok(Self { layer_to_owner })
    }

    pub fn owner_of(&self, layer: usize) -> Option<usize> {
        self.layer_to_owner.get(layer).copied()
    }

    pub fn physical_layer_count(&self) -> usize {
        self.layer_to_owner
            .iter()
            .enumerate()
            .filter(|&(i, &owner)| i == owner)
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_5d_and_shared_topology_validate_cleanly() {
        let layout = KvCacheLayout5D {
            num_blocks: 64,
            kv_heads: 8,
            block_size: 16,
            head_dim: 128,
            kv_stride: 2,
        };
        assert_eq!(layout.total_bytes(2), Some(64 * 8 * 16 * 128 * 2 * 2));

        let shared = KvCacheTopology::from_owners(vec![0, 0, 2, 2]).unwrap();
        assert_eq!(shared.owner_of(1), Some(0));
        assert_eq!(shared.physical_layer_count(), 2);
        assert!(KvCacheTopology::from_owners(vec![1, 2, 2]).is_err());
    }

    #[test]
    fn layout_5d_cute_bijectivity_and_non_overlap() {
        for kv_stride in [1usize, 2usize] {
            let layout = KvCacheLayout5D {
                num_blocks: 3,
                kv_heads: 2,
                block_size: 4,
                head_dim: 5,
                kv_stride,
            };
            let total = layout.total_elements().unwrap();
            let mut seen = vec![false; total];
            for b in 0..layout.num_blocks {
                for h in 0..layout.kv_heads {
                    for t in 0..layout.block_size {
                        for d in 0..layout.head_dim {
                            for p in 0..layout.kv_stride {
                                let off = layout.offset_of(b, h, t, d, p).unwrap();
                                assert!(off < total);
                                assert!(!seen[off], "duplicate offset {off}");
                                seen[off] = true;
                                assert_eq!(layout.inverse_offset(off), Some((b, h, t, d, p)));
                            }
                        }
                    }
                }
            }
            assert!(seen.iter().all(|&v| v));
            assert_eq!(layout.offset_of(layout.num_blocks, 0, 0, 0, 0), None);
            assert_eq!(layout.offset_of(0, 0, 0, 0, layout.kv_stride), None);
            assert_eq!(layout.inverse_offset(total), None);
        }
    }

    #[test]
    fn layout_5d_mla_stride_one_and_topology_ownership() {
        let mla = KvCacheLayout5D {
            num_blocks: 8,
            kv_heads: 1,
            block_size: 64,
            head_dim: 576,
            kv_stride: 1,
        };
        assert_eq!(mla.total_elements(), Some(8 * 64 * 576));
        assert_eq!(mla.offset_of(0, 0, 0, 0, 1), None);
        assert_eq!(mla.offset_of(7, 0, 63, 575, 0), Some(8 * 64 * 576 - 1));

        let indep = KvCacheTopology::independent(4);
        assert_eq!(indep.physical_layer_count(), 4);
        for i in 0..4 {
            assert_eq!(indep.owner_of(i), Some(i));
        }
        assert_eq!(indep.owner_of(4), None);
        assert!(KvCacheTopology::from_owners(vec![4]).is_err());
    }
}
