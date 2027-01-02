// Both decoders use the same LRU keys. Only Qwen3-VL uses fixed BF16 slots
// at the tail of the live KV allocation.
const SLOTS: usize = 4;
const STRIDE: usize = 2304;
struct Entry {
    slot: usize,
    image: Vec<u8>,
    prefix: Vec<u32>,
    grid: (usize, usize),
}

#[derive(Default)]
pub struct FrameCache {
    entries: Vec<Entry>,
    scope: (String, String),
}
impl FrameCache {
    pub const SLOT_COUNT: usize = SLOTS;

    /// Return true when the owner must also discard external snapshots.
    pub fn select_scope(&mut self, user: &str, session: &str) -> bool {
        if self.scope.0 != user || self.scope.1 != session {
            self.clear();
            self.scope = (user.into(), session.into());
            return true;
        }
        false
    }
    pub fn clear(&mut self) {
        self.entries.clear()
    }
    pub fn fits(max_seq: usize, end: usize, prefix: usize) -> bool {
        prefix <= STRIDE
            && max_seq
                .checked_sub(SLOTS * STRIDE)
                .is_some_and(|base| end <= base)
    }
    pub fn offset(max_seq: usize, slot: usize) -> usize {
        assert!(slot < SLOTS && max_seq >= SLOTS * STRIDE);
        max_seq - (SLOTS - slot) * STRIDE
    }
    pub fn lookup(&mut self, image: &[u8], prefix: &[u32]) -> Option<(usize, (usize, usize))> {
        let i = self
            .entries
            .iter()
            .position(|e| e.prefix == prefix && e.image == image)?;
        let e = self.entries.remove(i);
        let hit = (e.slot, e.grid);
        self.entries.push(e);
        Some(hit)
    }
    pub fn insert(&mut self, image: Vec<u8>, prefix: &[u32], grid: (usize, usize)) -> usize {
        let slot = if self.entries.len() == SLOTS {
            self.entries.remove(0).slot
        } else {
            self.entries.len()
        };
        self.entries.push(Entry {
            slot,
            image,
            prefix: prefix.to_vec(),
            grid,
        });
        slot
    }
}
