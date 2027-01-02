//! Device-only snapshots of an exact multimodal prefix. One buffer per slot
//! packs live state in layer order, omitting unused attention capacity.
use super::{Buf, FrameCache, Hybrid, KV, MAX_PREFIX, Mixer, Result, check, owl35_copy};
use oktin_cuda::resident::cuda_current_device_free_vram_bytes;

#[derive(Default)]
pub(super) struct PrefixCache {
    keys: FrameCache,
    snapshots: [Option<Buf>; FrameCache::SLOT_COUNT],
}

enum Direction {
    Save,
    Restore,
}

impl Hybrid {
    // Enumerate the same slices for sizing, saving and restoring. Each GDN
    // block needs both its FP32 recurrent matrix and three raw conv rows.
    fn regions(&self, tokens: usize) -> impl Iterator<Item = (&Buf, usize)> {
        self.layers
            .iter()
            .flat_map(move |layer| match &layer.mixer {
                Mixer::Gdn { history, state, .. } => {
                    [(history, history.bytes()), (state, state.bytes())]
                }
                Mixer::Attention { kc, vc, .. } => {
                    let bytes = tokens * KV * size_of::<u16>();
                    [(kc, bytes), (vc, bytes)]
                }
            })
    }

    fn transfer(&self, snapshot: &Buf, tokens: usize, direction: Direction) -> Result<()> {
        if !(1..=MAX_PREFIX).contains(&tokens) {
            return Err("invalid snapshot length".into());
        }
        let mut offset = 0;
        for (live, bytes) in self.regions(tokens) {
            if live.bytes() < bytes || bytes > snapshot.bytes() - offset {
                return Err("invalid hybrid snapshot layout".into());
            }
            // SAFETY: checked extents in distinct allocations on the same GPU.
            // Both the copy and the decoder use stream 0. No request can reuse
            // the slot until the worker has synchronously received its token.
            unsafe {
                let saved = snapshot.as_ptr().byte_add(offset);
                let (dst, src) = match direction {
                    Direction::Save => (saved, live.as_ptr()),
                    Direction::Restore => (live.as_ptr(), saved),
                };
                check(owl35_copy(dst, src, bytes))?;
            }
            offset += bytes;
        }
        Ok(())
    }
}

impl PrefixCache {
    pub(super) fn clear(&mut self) {
        self.keys.clear();
        self.snapshots = Default::default();
    }

    pub(super) fn select_scope(&mut self, user: &str, session: &str) {
        if self.keys.select_scope(user, session) {
            self.snapshots = Default::default();
        }
    }

    pub(super) fn lookup(
        &mut self,
        image: &[u8],
        prefix: &[u32],
        first: usize,
    ) -> Option<(usize, (usize, usize))> {
        let mut key = Vec::with_capacity(prefix.len() + 1);
        key.push(first as u32);
        key.extend_from_slice(prefix);
        self.keys.lookup(image, &key)
    }

    pub(super) fn restore(&self, slot: usize, decoder: &mut Hybrid, tokens: usize) -> Result<()> {
        let snapshot = self.snapshots[slot]
            .as_ref()
            .ok_or("missing hybrid snapshot")?;
        decoder.transfer(snapshot, tokens, Direction::Restore)?;
        decoder.span.pos = tokens as i32;
        Ok(())
    }

    pub(super) fn save(
        &mut self,
        image: Vec<u8>,
        prefix: &[u32],
        grid: (usize, usize),
        decoder: &Hybrid,
    ) -> Result<()> {
        let tokens = decoder.span.pos as usize;
        if tokens > MAX_PREFIX {
            return Ok(());
        }
        if tokens != prefix.len() || tokens < decoder.span.first as usize + grid.0 * grid.1 {
            return Err("invalid hybrid snapshot boundary".into());
        }
        let mut key = Vec::with_capacity(tokens + 1);
        key.push(decoder.span.first as u32);
        key.extend_from_slice(prefix);
        let slot = self.keys.insert(image, &key, grid);
        let entry = &mut self.snapshots[slot];
        let bytes = decoder.regions(tokens).map(|(_, size)| size).sum::<usize>();
        if entry.as_ref().is_none_or(|buf| buf.bytes() < bytes) {
            *entry = None;
            // The cache is optional. Leave room for the live decoder on small GPUs.
            if cuda_current_device_free_vram_bytes()
                .is_some_and(|free| free < bytes as u64 + (64 << 20))
            {
                self.clear();
                return Ok(());
            }
            *entry = Some(Buf::alloc(bytes)?);
        }
        decoder.transfer(
            entry.as_ref().ok_or("missing snapshot allocation")?,
            tokens,
            Direction::Save,
        )
    }
}
