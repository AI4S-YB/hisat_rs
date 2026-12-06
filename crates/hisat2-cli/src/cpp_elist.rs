use crate::memory_tally::{MemoryAllocation, UNCAT_CAT, pristine_expanded_capacity};
use std::fmt;
use std::ops::{Deref, DerefMut, RangeBounds};

const DEFAULT_LOGICAL_CAPACITY: usize = 128;

/// Value-owned storage matching C++ `EList<T, 128>` allocation semantics.
pub struct CppEList128<T> {
    values: Vec<T>,
    logical_capacity: usize,
    allocated: bool,
    memory: MemoryAllocation,
}

impl<T> Default for CppEList128<T> {
    fn default() -> Self {
        Self {
            values: Vec::new(),
            logical_capacity: DEFAULT_LOGICAL_CAPACITY,
            allocated: false,
            memory: MemoryAllocation::new(UNCAT_CAT),
        }
    }
}

impl<T> CppEList128<T> {
    pub fn capacity(&self) -> usize {
        self.logical_capacity
    }

    pub fn null(&self) -> bool {
        !self.allocated
    }

    #[cfg(test)]
    pub(crate) fn memory_amount(&self) -> u64 {
        self.memory.amount()
    }

    pub fn clear(&mut self) {
        self.values.clear();
    }

    pub fn truncate(&mut self, len: usize) {
        self.values.truncate(len);
    }

    pub fn drain<R>(&mut self, range: R) -> std::vec::Drain<'_, T>
    where
        R: RangeBounds<usize>,
    {
        self.values.drain(range)
    }

    fn lazy_init(&mut self) {
        debug_assert!(!self.allocated);
        self.values = Vec::with_capacity(self.logical_capacity);
        self.memory.replace(
            u64::try_from(self.logical_capacity).expect("C++ EList<_,128> capacity overflow"),
        );
        self.allocated = true;
    }

    fn expand_copy(&mut self, requested: usize) {
        debug_assert!(self.allocated);
        if requested <= self.logical_capacity {
            return;
        }

        let next = pristine_expanded_capacity(
            u64::try_from(self.logical_capacity).expect("C++ EList<_,128> capacity overflow"),
            DEFAULT_LOGICAL_CAPACITY,
            requested,
        );
        let next = usize::try_from(next).expect("C++ EList<_,128> capacity overflow");
        let mut replacement = Vec::with_capacity(next);
        let old_capacity = self.memory.begin_copy_replacement(
            u64::try_from(next).expect("C++ EList<_,128> capacity overflow"),
        );
        replacement.append(&mut self.values);
        let old_values = std::mem::replace(&mut self.values, replacement);
        self.logical_capacity = next;
        drop(old_values);
        self.memory.finish_copy_replacement(old_capacity);
    }
}

impl<T: Clone> CppEList128<T> {
    pub fn assign_from_slice(&mut self, source: &[T]) {
        if source.is_empty() {
            self.values.clear();
            return;
        }

        if !self.allocated {
            self.lazy_init();
        }
        if source.len() > self.logical_capacity {
            let threshold = source.len().wrapping_add(1);
            let next = pristine_expanded_capacity(
                u64::try_from(self.logical_capacity).expect("C++ EList<_,128> capacity overflow"),
                DEFAULT_LOGICAL_CAPACITY,
                threshold,
            );
            let old_values = std::mem::take(&mut self.values);
            drop(old_values);
            self.memory.replace_without_copy(next);
            self.logical_capacity =
                usize::try_from(next).expect("C++ EList<_,128> capacity overflow");
            self.values = Vec::with_capacity(self.logical_capacity);
        }
        self.values.clear();
        self.values.extend_from_slice(source);
    }

    pub fn push_back(&mut self, value: T) {
        if !self.allocated {
            self.lazy_init();
        }
        if self.values.len() == self.logical_capacity {
            self.expand_copy(self.logical_capacity.wrapping_add(1));
        }
        self.values.push(value);
    }

    pub fn insert(&mut self, index: usize, value: T) {
        if !self.allocated {
            self.lazy_init();
        }
        if self.values.len() == self.logical_capacity {
            self.expand_copy(self.logical_capacity.wrapping_add(1));
        }
        self.values.insert(index, value);
    }

    pub fn push_back_slice(&mut self, source: &[T]) {
        if !self.allocated {
            self.lazy_init();
        }
        if source.is_empty() {
            return;
        }
        let requested = self.values.len().wrapping_add(source.len());
        if requested > self.logical_capacity {
            self.expand_copy(requested);
        }
        self.values.extend_from_slice(source);
    }

    pub fn to_vec(&self) -> Vec<T> {
        self.values.clone()
    }
}

impl<T: Clone> Clone for CppEList128<T> {
    fn clone(&self) -> Self {
        if !self.allocated {
            return Self {
                values: Vec::new(),
                logical_capacity: self.logical_capacity,
                allocated: false,
                memory: MemoryAllocation::new(UNCAT_CAT),
            };
        }

        let mut values = Vec::with_capacity(self.logical_capacity);
        values.extend_from_slice(&self.values);
        let memory = MemoryAllocation::allocate(
            UNCAT_CAT,
            u64::try_from(self.logical_capacity).expect("C++ EList<_,128> capacity overflow"),
        );
        Self {
            values,
            logical_capacity: self.logical_capacity,
            allocated: true,
            memory,
        }
    }
}

impl<T: PartialEq> PartialEq for CppEList128<T> {
    fn eq(&self, other: &Self) -> bool {
        self.values == other.values
    }
}

impl<T: PartialEq> PartialEq<Vec<T>> for CppEList128<T> {
    fn eq(&self, other: &Vec<T>) -> bool {
        self.values == *other
    }
}

impl<T: PartialEq> PartialEq<CppEList128<T>> for Vec<T> {
    fn eq(&self, other: &CppEList128<T>) -> bool {
        *self == other.values
    }
}

impl<T: Eq> Eq for CppEList128<T> {}

impl<T: fmt::Debug> fmt::Debug for CppEList128<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.values.fmt(formatter)
    }
}

impl<T> Deref for CppEList128<T> {
    type Target = [T];

    fn deref(&self) -> &Self::Target {
        &self.values
    }
}

impl<T> DerefMut for CppEList128<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.values
    }
}

impl<T> AsRef<[T]> for CppEList128<T> {
    fn as_ref(&self) -> &[T] {
        &self.values
    }
}

impl<'a, T> IntoIterator for &'a CppEList128<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut CppEList128<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter_mut()
    }
}

#[cfg(test)]
mod tests {
    use super::CppEList128;

    fn sequential_values(len: usize) -> Vec<u32> {
        (0..u32::try_from(len).unwrap()).collect()
    }

    #[test]
    fn empty_slice_push_lazily_allocates_the_default_storage() {
        let mut values = CppEList128::<u32>::default();

        values.push_back_slice(&[]);

        assert!(!values.null());
        assert_eq!(values.capacity(), 128);
        assert_eq!(values.memory_amount(), 128);
        assert!(values.is_empty());
    }

    #[test]
    fn push_back_uses_cpp_capacity_boundaries_and_preserves_order() {
        let mut values = CppEList128::<u32>::default();

        for value in 0..129 {
            values.push_back(value);
        }

        assert_eq!(values.as_ref(), sequential_values(129));
        assert_eq!(values.capacity(), 257);
        assert_eq!(values.memory_amount(), 257);
    }

    #[test]
    fn insert_uses_cpp_capacity_boundaries_and_preserves_order() {
        let mut values = CppEList128::<u32>::default();
        values.assign_from_slice(&sequential_values(128));

        values.insert(64, 999);

        let mut expected = sequential_values(128);
        expected.insert(64, 999);
        assert_eq!(values.as_ref(), expected);
        assert_eq!(values.capacity(), 257);
        assert_eq!(values.memory_amount(), 257);
    }

    #[test]
    fn push_back_slice_uses_cpp_capacity_boundaries_and_preserves_order() {
        let mut values = CppEList128::<u32>::default();
        values.assign_from_slice(&sequential_values(127));

        values.push_back_slice(&[127, 128]);

        assert_eq!(values.as_ref(), sequential_values(129));
        assert_eq!(values.capacity(), 257);
        assert_eq!(values.memory_amount(), 257);
    }

    #[test]
    fn assignment_uses_cpp_no_copy_growth_and_retains_warm_capacity() {
        let mut values = CppEList128::<u32>::default();

        values.assign_from_slice(&sequential_values(257));
        assert_eq!(values.capacity(), 514);
        assert_eq!(values.memory_amount(), 514);

        values.assign_from_slice(&sequential_values(1));
        assert_eq!(values.as_ref(), &[0]);
        assert_eq!(values.capacity(), 514);
        assert_eq!(values.memory_amount(), 514);

        values.assign_from_slice(&[]);
        assert!(values.is_empty());
        assert_eq!(values.capacity(), 514);
        assert_eq!(values.memory_amount(), 514);
    }
}
