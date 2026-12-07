use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

pub const UNCAT_CAT: usize = 0;
pub const EBWT_CAT: usize = 1;
pub const CACHE_CAT: usize = 3;
pub const RESOLVE_CAT: usize = 4;
pub const GW_CAT: usize = RESOLVE_CAT;
pub const ALIGN_CAT: usize = 5;
pub const DP_CAT: usize = 6;
pub const MISC_CAT: usize = 9;
pub const DEBUG_CAT: usize = 10;

const CATEGORY_COUNT: usize = 256;

/// C++ `gMemTally`. Every worker updates it several times per read, so the
/// counters are atomics rather than fields behind one lock: with many threads
/// the lock was the busiest object in the aligner. Each counter still takes
/// exactly the values a lock would give it in some order of the same calls,
/// and one thread sees the same values as before.
struct MemoryTallyState {
    totals: [AtomicU64; CATEGORY_COUNT],
    total: AtomicU64,
    peaks: [AtomicU64; CATEGORY_COUNT],
    peak: AtomicU64,
}

static STATE: MemoryTallyState = MemoryTallyState {
    totals: [const { AtomicU64::new(0) }; CATEGORY_COUNT],
    total: AtomicU64::new(0),
    peaks: [const { AtomicU64::new(0) }; CATEGORY_COUNT],
    peak: AtomicU64::new(0),
};

/// Raises a peak to `value`. Peaks move rarely, and reading first leaves the
/// cache line shared between threads when there is nothing to write.
fn raise_peak(peak: &AtomicU64, value: u64) {
    if peak.load(Ordering::Relaxed) < value {
        peak.fetch_max(value, Ordering::Relaxed);
    }
}

pub fn add(category: usize, amount: u64) {
    let category_total = STATE.totals[category]
        .fetch_add(amount, Ordering::Relaxed)
        .wrapping_add(amount);
    let total = STATE
        .total
        .fetch_add(amount, Ordering::Relaxed)
        .wrapping_add(amount);
    raise_peak(&STATE.peaks[category], category_total);
    raise_peak(&STATE.peak, total);
}

pub fn delete(category: usize, amount: u64) {
    assert!(STATE.totals[category].fetch_sub(amount, Ordering::Relaxed) >= amount);
    assert!(STATE.total.fetch_sub(amount, Ordering::Relaxed) >= amount);
}

pub fn peaks() -> [u64; 9] {
    let peak = |category: usize| STATE.peaks[category].load(Ordering::Relaxed);
    [
        STATE.peak.load(Ordering::Relaxed),
        peak(UNCAT_CAT),
        peak(EBWT_CAT),
        peak(CACHE_CAT),
        peak(RESOLVE_CAT),
        peak(ALIGN_CAT),
        peak(DP_CAT),
        peak(MISC_CAT),
        peak(DEBUG_CAT),
    ]
}

#[derive(Debug)]
struct ChargeInner {
    category: usize,
    amount: u64,
}

impl Drop for ChargeInner {
    fn drop(&mut self) {
        delete(self.category, self.amount);
    }
}

#[derive(Debug, Clone)]
pub struct MemoryCharge(Arc<ChargeInner>);

impl MemoryCharge {
    pub fn new(category: usize, amount: u64) -> Self {
        add(category, amount);
        Self(Arc::new(ChargeInner { category, amount }))
    }

    pub fn amount(&self) -> u64 {
        self.0.amount
    }
}

impl PartialEq for MemoryCharge {
    fn eq(&self, other: &Self) -> bool {
        self.0.category == other.0.category && self.0.amount == other.0.amount
    }
}

impl Eq for MemoryCharge {}

#[derive(Debug, PartialEq, Eq)]
pub struct MemoryAllocation {
    category: usize,
    amount: u64,
}

impl Default for MemoryAllocation {
    fn default() -> Self {
        Self::new(UNCAT_CAT)
    }
}

impl Clone for MemoryAllocation {
    fn clone(&self) -> Self {
        Self::allocate(self.category, self.amount)
    }
}

impl MemoryAllocation {
    pub fn new(category: usize) -> Self {
        Self {
            category,
            amount: 0,
        }
    }

    pub fn allocate(category: usize, amount: u64) -> Self {
        if amount != 0 {
            add(category, amount);
        }
        Self { category, amount }
    }

    pub fn replace(&mut self, amount: u64) {
        if amount == self.amount {
            return;
        }

        // C++ EList/APtrWrap replacement allocates the new block before the
        // old block is released, so the transient overlap contributes to the
        // process and category peaks.
        if amount != 0 {
            add(self.category, amount);
        }
        if self.amount != 0 {
            delete(self.category, self.amount);
        }
        self.amount = amount;
    }

    pub fn replace_without_copy(&mut self, amount: u64) {
        if amount == self.amount {
            return;
        }

        // C++ EList::expandNoCopyExact releases the old array before it
        // allocates the replacement, so the old/new capacities do not
        // overlap in the process or category peaks.
        if self.amount != 0 {
            delete(self.category, self.amount);
        }
        if amount != 0 {
            add(self.category, amount);
        }
        self.amount = amount;
    }

    pub fn begin_copy_replacement(&mut self, amount: u64) -> u64 {
        assert_ne!(amount, self.amount);
        if amount != 0 {
            add(self.category, amount);
        }
        let old = self.amount;
        self.amount = amount;
        old
    }

    pub fn finish_copy_replacement(&self, old: u64) {
        if old != 0 {
            delete(self.category, old);
        }
    }

    pub fn amount(&self) -> u64 {
        self.amount
    }
}

/// Capacity selected by pristine `EList<T, S>::resize()` from a fresh list.
/// MemoryTally records this element count, not `size_of::<T>() * capacity`.
pub fn pristine_elist_capacity(initial: usize, requested: usize) -> u64 {
    if requested == 0 {
        return 0;
    }
    if requested <= initial {
        return initial as u64;
    }

    let mut capacity = initial.wrapping_mul(2).wrapping_add(1);
    while capacity < requested {
        capacity = capacity.wrapping_mul(2);
    }
    capacity as u64
}

/// Capacity selected by pristine `EList`/`EList_m128i::resize()` when a
/// retained container must grow from its current capacity.
pub fn pristine_expanded_capacity(current: u64, initial: usize, requested: usize) -> u64 {
    if requested == 0 || requested as u64 <= current {
        return current;
    }
    if current == 0 && initial != 0 {
        if requested <= initial {
            return initial as u64;
        }
        let mut capacity = initial.wrapping_mul(2).wrapping_add(1) as u64;
        while capacity < requested as u64 {
            capacity = capacity.wrapping_mul(2);
        }
        return capacity;
    }

    let mut capacity = current.wrapping_mul(2).wrapping_add(1);
    while capacity < requested as u64 {
        capacity = capacity.wrapping_mul(2);
    }
    capacity
}

impl Drop for MemoryAllocation {
    fn drop(&mut self) {
        if self.amount != 0 {
            delete(self.category, self.amount);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The counters at one moment, read without holding anything.
    struct Snapshot {
        totals: Vec<u64>,
        peaks: Vec<u64>,
    }

    fn snapshot() -> Snapshot {
        let read = |counters: &[AtomicU64]| -> Vec<u64> {
            counters
                .iter()
                .map(|counter| counter.load(Ordering::Relaxed))
                .collect()
        };
        Snapshot {
            totals: read(&STATE.totals),
            peaks: read(&STATE.peaks),
        }
    }

    #[test]
    fn add_delete_and_peak_semantics_match_pristine_memory_tally() {
        let category = 200;
        add(category, 7);
        add(category, 5);
        delete(category, 9);
        add(category, 4);
        let state = snapshot();
        assert_eq!(state.totals[category], 7);
        assert_eq!(state.peaks[category], 12);
        drop(state);
        delete(category, 7);
    }

    #[test]
    fn no_copy_replacement_deletes_before_adding_the_new_capacity() {
        let category = 203;
        let mut allocation = MemoryAllocation::allocate(category, 128);
        allocation.replace_without_copy(257);

        let tally = snapshot();
        assert_eq!(tally.totals[category], 257);
        assert_eq!(tally.peaks[category], 257);
        drop(tally);

        allocation.replace(514);
        let tally = snapshot();
        assert_eq!(tally.totals[category], 514);
        assert_eq!(tally.peaks[category], 771);
        drop(tally);
        drop(allocation);
        assert_eq!(snapshot().totals[category], 0);
    }

    #[test]
    fn staged_copy_replacement_keeps_old_capacity_until_copy_finishes() {
        let category = 204;
        let mut allocation = MemoryAllocation::allocate(category, 7);
        let old = allocation.begin_copy_replacement(19);
        assert_eq!(old, 7);
        assert_eq!(allocation.amount(), 19);
        {
            let tally = snapshot();
            assert_eq!(tally.totals[category], 26);
            assert_eq!(tally.peaks[category], 26);
        }
        allocation.finish_copy_replacement(old);
        assert_eq!(snapshot().totals[category], 19);
        drop(allocation);
        assert_eq!(snapshot().totals[category], 0);
    }

    #[test]
    fn cloned_charge_is_released_once_at_last_owner() {
        let category = 201;
        let charge = MemoryCharge::new(category, 19);
        let clone = charge.clone();
        drop(charge);
        assert_eq!(snapshot().totals[category], 19);
        drop(clone);
        assert_eq!(snapshot().totals[category], 0);
    }

    #[test]
    fn replacement_peak_includes_old_and_new_blocks() {
        let category = 202;
        let mut allocation = MemoryAllocation::allocate(category, 7);
        allocation.replace(19);
        assert_eq!(allocation.amount(), 19);

        let tally_state = snapshot();
        assert_eq!(tally_state.totals[category], 19);
        assert_eq!(tally_state.peaks[category], 26);
        drop(tally_state);

        drop(allocation);
        assert_eq!(snapshot().totals[category], 0);
    }

    #[test]
    fn pristine_elist_growth_uses_source_element_units() {
        assert_eq!(pristine_elist_capacity(16, 0), 0);
        assert_eq!(pristine_elist_capacity(16, 1), 16);
        assert_eq!(pristine_elist_capacity(16, 16), 16);
        assert_eq!(pristine_elist_capacity(16, 17), 33);
        assert_eq!(pristine_elist_capacity(16, 34), 66);
        assert_eq!(pristine_elist_capacity(128, 1_048_577), 1_052_672);
    }

    #[test]
    fn retained_elist_growth_matches_pristine_expand_copy() {
        assert_eq!(pristine_expanded_capacity(0, 128, 1), 128);
        assert_eq!(pristine_expanded_capacity(0, 128, 129), 257);
        assert_eq!(pristine_expanded_capacity(128, 128, 129), 257);
        assert_eq!(pristine_expanded_capacity(257, 128, 258), 515);
        assert_eq!(pristine_expanded_capacity(0, 0, 1), 1);
        assert_eq!(pristine_expanded_capacity(1, 0, 2), 3);
        assert_eq!(pristine_expanded_capacity(3, 0, 4), 7);
    }
}
