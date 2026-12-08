//! The memory behind the native expert cache (#433).
//!
//! The cache is the card's largest consumer and its most elastic one:
//! every expert it holds also lives in host memory, so any of them can be
//! given up at the cost of streaming it again. A long prompt's working
//! set (several GB at 16k tokens) is wanted for a second or two, then
//! not at all. Rather than keep that memory free between prompts, the
//! cache fills the card and a prompt borrows from it: the prompt path
//! takes back whole segments, the cache's coldest, and they are refilled
//! once the prompt's buffers are gone. Strata's engine does the same
//! (its prompt path "borrows cache slots"), which is how it keeps a
//! ~24 GiB cache on a 32 GB card and still prefills 16k tokens.
//!
//! For that the memory comes in large segments rather than one
//! allocation per expert: per-expert allocations sit wherever the
//! allocator put them, and freeing a scattered half of them returns
//! nothing the prompt's large buffers can use. Each segment holds slots
//! of one size class (expert blobs differ in size between layers, by
//! quantisation type), so an evicted expert always leaves a slot the
//! next expert of its class fits.
//!
//! This module is the bookkeeping only: which segment holds which
//! expert, which slots are free, and in what order segments go back.
//! The device memory comes through [`SegmentMemory`].

use std::collections::BTreeMap;

use anyhow::{Result, bail};

/// The size of one segment. Small enough that a prompt borrows little
/// more than it needs, large enough that a 32 GB card has ~100 of them.
pub const SEGMENT_BYTES: usize = 256 << 20;

/// `(layer, expert)`.
pub type ExpertKey = (u32, u32);

/// Device memory for segments.
pub trait SegmentMemory {
    /// `bytes` of device memory, or an error when the device has none.
    fn alloc(&self, bytes: usize) -> Result<u64>;
    /// Frees what `alloc` returned (`bytes` long). Nothing may still read
    /// or write it.
    fn free(&self, address: u64, bytes: usize);
}

struct Segment {
    address: u64,
    class: usize,
    bytes: usize,
    /// The expert in each slot, if any.
    owner: Vec<Option<ExpertKey>>,
    /// Free slot indexes.
    free: Vec<u32>,
}

/// A slot taken from the arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotRef {
    pub segment: u64,
    pub index: u32,
    pub address: u64,
}

/// A segment the arena could give back, newest first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SegmentInfo {
    pub id: u64,
    pub class: usize,
    pub bytes: usize,
    /// The experts it holds.
    pub experts: Vec<ExpertKey>,
}

/// Segments of slots, one size class per segment.
pub struct Arena<M: SegmentMemory> {
    mem: M,
    /// Slot bytes of each class.
    class_bytes: Vec<usize>,
    /// By id; ids grow, so the last is the newest.
    segments: BTreeMap<u64, Segment>,
    next_id: u64,
    bytes: usize,
}

impl<M: SegmentMemory> Arena<M> {
    /// `class_bytes`: the slot size of each class. Each is rounded up to
    /// 256 bytes, which keeps every blob aligned as the kernels want.
    pub fn new(mem: M, class_bytes: &[usize]) -> Self {
        Self {
            mem,
            class_bytes: class_bytes.iter().map(|b| b.div_ceil(256) * 256).collect(),
            segments: BTreeMap::new(),
            next_id: 0,
            bytes: 0,
        }
    }

    /// Device bytes the arena holds.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Slots of `class`, free or not.
    pub fn slots(&self, class: usize) -> usize {
        self.segments
            .values()
            .filter(|s| s.class == class)
            .map(|s| s.owner.len())
            .sum()
    }

    /// A free slot of `class`, now owned by `key`.
    pub fn take(&mut self, class: usize, key: ExpertKey) -> Option<SlotRef> {
        let slot_bytes = *self.class_bytes.get(class)?;
        // The oldest segment first: lending gives back the newest, so
        // the experts that stay should gather in the oldest.
        let (&id, segment) = self
            .segments
            .iter_mut()
            .find(|(_, s)| s.class == class && !s.free.is_empty())?;
        let index = segment.free.pop()?;
        segment.owner[index as usize] = Some(key);
        Some(SlotRef {
            segment: id,
            index,
            address: segment.address + index as u64 * slot_bytes as u64,
        })
    }

    /// Returns a slot. A slot of a segment already given back is ignored.
    pub fn give_back(&mut self, segment: u64, index: u32) {
        if let Some(s) = self.segments.get_mut(&segment)
            && let Some(owner) = s.owner.get_mut(index as usize)
            && owner.take().is_some()
        {
            s.free.push(index);
        }
    }

    /// Adds a segment of `class` of at most `max_bytes` (and at most
    /// [`SEGMENT_BYTES`]). Returns its slot count, `0` when not even one
    /// slot fits in `max_bytes`.
    pub fn grow(&mut self, class: usize, max_bytes: usize) -> Result<usize> {
        let Some(&slot_bytes) = self.class_bytes.get(class) else {
            bail!("no expert size class {class}");
        };
        let slots = max_bytes.min(SEGMENT_BYTES) / slot_bytes;
        if slots == 0 {
            return Ok(0);
        }
        let bytes = slots * slot_bytes;
        let address = self.mem.alloc(bytes)?;
        let id = self.next_id;
        self.next_id += 1;
        self.segments.insert(
            id,
            Segment {
                address,
                class,
                bytes,
                owner: vec![None; slots],
                // Popped from the end: slot 0 first.
                free: (0..slots as u32).rev().collect(),
            },
        );
        self.bytes += bytes;
        Ok(slots)
    }

    /// The newest segment, the one [`Self::release`] should take next.
    pub fn newest(&self) -> Option<SegmentInfo> {
        let (&id, s) = self.segments.iter().next_back()?;
        Some(SegmentInfo {
            id,
            class: s.class,
            bytes: s.bytes,
            experts: s.owner.iter().flatten().copied().collect(),
        })
    }

    /// Frees segment `id`, whose slots must all have been given back.
    /// Returns its bytes.
    pub fn release(&mut self, id: u64) -> Result<usize> {
        let Some(s) = self.segments.get(&id) else {
            bail!("no expert cache segment {id}");
        };
        if s.free.len() != s.owner.len() {
            bail!(
                "expert cache segment {id} still has {} slots in use",
                s.owner.len() - s.free.len()
            );
        }
        let s = self.segments.remove(&id).expect("checked above");
        self.mem.free(s.address, s.bytes);
        self.bytes -= s.bytes;
        Ok(s.bytes)
    }

    /// The slot bytes of `class`.
    pub fn slot_bytes(&self, class: usize) -> usize {
        self.class_bytes[class]
    }
}

impl<M: SegmentMemory> Drop for Arena<M> {
    fn drop(&mut self) {
        for s in self.segments.values() {
            self.mem.free(s.address, s.bytes);
        }
    }
}

/// The size classes of a model's layers: `(class of each layer, slot
/// bytes of each class)`, classes in order of first appearance.
pub fn size_classes(blob_bytes: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut sizes: Vec<usize> = Vec::new();
    let class_of = blob_bytes
        .iter()
        .map(|b| match sizes.iter().position(|s| s == b) {
            Some(c) => c,
            None => {
                sizes.push(*b);
                sizes.len() - 1
            }
        })
        .collect();
    (class_of, sizes)
}

/// The order to fill a cache in without a routing profile: every
/// layer's experts in turn, so each layer starts with an even share and
/// decode's admissions move it towards what is used.
pub fn round_robin(layers: usize, experts: usize) -> Vec<(u16, u16)> {
    (0..experts)
        .flat_map(|e| (0..layers).map(move |l| (l as u16, e as u16)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// Hands out addresses from a counter and records what is live.
    #[derive(Clone, Default)]
    struct FakeMemory {
        live: Rc<RefCell<Vec<(u64, usize)>>>,
        next: Rc<RefCell<u64>>,
        limit: Option<usize>,
    }

    impl SegmentMemory for FakeMemory {
        fn alloc(&self, bytes: usize) -> Result<u64> {
            let used: usize = self.live.borrow().iter().map(|l| l.1).sum();
            if self.limit.is_some_and(|l| used + bytes > l) {
                bail!("out of memory");
            }
            let mut next = self.next.borrow_mut();
            let address = 0x1000_0000 + *next;
            *next += bytes as u64;
            self.live.borrow_mut().push((address, bytes));
            Ok(address)
        }

        fn free(&self, address: u64, _bytes: usize) {
            let mut live = self.live.borrow_mut();
            let before = live.len();
            live.retain(|l| l.0 != address);
            assert_eq!(live.len() + 1, before, "freed {address:#x} twice or never");
        }
    }

    const MIB: usize = 1 << 20;

    #[test]
    fn slots_are_one_class_and_aligned() {
        let mem = FakeMemory::default();
        let mut arena = Arena::new(mem.clone(), &[1000, 3 * MIB]);
        assert_eq!(arena.slot_bytes(0), 1024, "rounded up to 256");
        assert_eq!(arena.grow(1, 10 * MIB).unwrap(), 3);
        assert_eq!(arena.slots(1), 3);
        assert_eq!(arena.slots(0), 0);
        assert!(arena.take(0, (0, 0)).is_none(), "no segment of class 0");
        let a = arena.take(1, (2, 7)).unwrap();
        let b = arena.take(1, (2, 8)).unwrap();
        assert_eq!(b.address - a.address, 3 * MIB as u64);
        assert_eq!(arena.bytes(), 9 * MIB);
    }

    #[test]
    fn a_segment_never_exceeds_its_budget_or_the_segment_size() {
        let mut arena = Arena::new(FakeMemory::default(), &[3 * MIB]);
        assert_eq!(arena.grow(0, 2 * MIB).unwrap(), 0, "not one slot fits");
        assert_eq!(arena.bytes(), 0);
        let slots = arena.grow(0, usize::MAX).unwrap();
        assert_eq!(slots, SEGMENT_BYTES / (3 * MIB));
        assert!(arena.bytes() <= SEGMENT_BYTES);
    }

    #[test]
    fn a_full_class_has_no_slot_until_one_is_given_back() {
        let mut arena = Arena::new(FakeMemory::default(), &[4 * MIB]);
        arena.grow(0, 8 * MIB).unwrap();
        let a = arena.take(0, (0, 1)).unwrap();
        arena.take(0, (0, 2)).unwrap();
        assert!(arena.take(0, (0, 3)).is_none());
        arena.give_back(a.segment, a.index);
        let c = arena.take(0, (0, 3)).unwrap();
        assert_eq!(c.address, a.address, "the freed slot is reused");
    }

    #[test]
    fn lending_takes_the_newest_segment_and_names_its_experts() {
        let mem = FakeMemory::default();
        let mut arena = Arena::new(mem.clone(), &[4 * MIB]);
        arena.grow(0, 8 * MIB).unwrap();
        arena.grow(0, 8 * MIB).unwrap();
        // The oldest segment fills first.
        let first: Vec<SlotRef> = (0..3).map(|e| arena.take(0, (5, e)).unwrap()).collect();
        let newest = arena.newest().unwrap();
        assert_eq!(newest.experts, vec![(5, 2)]);
        assert_eq!(newest.bytes, 8 * MIB);
        // Its slot is still taken: it cannot go.
        assert!(arena.release(newest.id).is_err());
        assert_eq!(mem.live.borrow().len(), 2);
        arena.give_back(first[2].segment, first[2].index);
        assert_eq!(arena.release(newest.id).unwrap(), 8 * MIB);
        assert_eq!(mem.live.borrow().len(), 1, "its memory went back");
        assert_eq!(arena.bytes(), 8 * MIB);
        // A slot of the released segment, returned late, is ignored.
        arena.give_back(first[2].segment, first[2].index);
        assert_eq!(arena.newest().unwrap().experts, vec![(5, 0), (5, 1)]);
    }

    #[test]
    fn allocation_failure_is_reported_not_hidden() {
        let mem = FakeMemory {
            limit: Some(10 * MIB),
            ..Default::default()
        };
        let mut arena = Arena::new(mem, &[4 * MIB]);
        assert_eq!(arena.grow(0, 8 * MIB).unwrap(), 2);
        assert!(arena.grow(0, 8 * MIB).is_err());
        assert_eq!(arena.bytes(), 8 * MIB);
    }

    #[test]
    fn dropping_the_arena_frees_every_segment() {
        let mem = FakeMemory::default();
        {
            let mut arena = Arena::new(mem.clone(), &[4 * MIB, 2 * MIB]);
            arena.grow(0, 8 * MIB).unwrap();
            arena.grow(1, 8 * MIB).unwrap();
            assert_eq!(mem.live.borrow().len(), 2);
        }
        assert!(mem.live.borrow().is_empty());
    }

    #[test]
    fn classes_follow_first_appearance() {
        let (class_of, sizes) = size_classes(&[30, 20, 30, 40, 20]);
        assert_eq!(class_of, vec![0, 1, 0, 2, 1]);
        assert_eq!(sizes, vec![30, 20, 40]);
    }

    #[test]
    fn round_robin_gives_every_layer_its_turn() {
        assert_eq!(round_robin(2, 2), vec![(0, 0), (1, 0), (0, 1), (1, 1)]);
    }
}
