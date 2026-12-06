//! Aligned storage corresponding to pristine C++ `EList_m128i`.
//!
//! Authority: HISAT2 commit `99583d7536b9ee017ac07de8834017a3bf99a2fe`,
//! `sse_util.h` (`EList_m128i`). This module only models storage, alignment,
//! active length, and resize behavior. DP paths migrate to it separately.

use std::fmt;
use std::mem::MaybeUninit;
use std::ptr;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__m128i, _mm_load_si128, _mm_store_si128};

/// One aligned C++ `__m128i` storage element.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SimdBlock {
    bytes: [u8; 16],
}

impl SimdBlock {
    pub const ZERO: Self = Self { bytes: [0; 16] };

    pub const fn from_u8(bytes: [u8; 16]) -> Self {
        Self { bytes }
    }

    pub fn from_i16(lanes: [i16; 8]) -> Self {
        let mut block = Self::ZERO;
        *block.as_i16_mut() = lanes;
        block
    }

    pub const fn as_u8(&self) -> &[u8; 16] {
        &self.bytes
    }

    pub fn as_u8_mut(&mut self) -> &mut [u8; 16] {
        &mut self.bytes
    }

    /// Native-endian 16-bit lane view of the same `__m128i` bytes.
    pub fn as_i16(&self) -> &[i16; 8] {
        // `SimdBlock` is 16-byte aligned, the byte array starts at offset
        // zero, and every 16-bit bit pattern is valid for `i16`.
        unsafe { &*self.bytes.as_ptr().cast::<[i16; 8]>() }
    }

    /// Mutable native-endian 16-bit lane view of the same storage.
    pub fn as_i16_mut(&mut self) -> &mut [i16; 8] {
        // The exclusive borrow of `self` covers the returned lane view.
        unsafe { &mut *self.bytes.as_mut_ptr().cast::<[i16; 8]>() }
    }
}

/// Worker-lifetime aligned backing corresponding to C++ `EList_m128i`.
///
/// The backing vector length is the logical C++ `sz_` (capacity), while
/// `active_len` is `cur_`. Blocks are deliberately stored as `MaybeUninit`:
/// neither `resize_copy` nor `resize_no_copy` initializes newly active space.
pub struct SimdStorage {
    blocks: Vec<MaybeUninit<SimdBlock>>,
    initialized: Vec<bool>,
    active_len: usize,
    lazy_initialized: bool,
}

impl Clone for SimdStorage {
    fn clone(&self) -> Self {
        let mut blocks = allocate_uninitialized(self.capacity());
        if self.capacity() > 0 {
            // Copying `MaybeUninit` storage is valid without observing the
            // bytes. The bitmap remains the authority for readable blocks.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.blocks.as_ptr(),
                    blocks.as_mut_ptr(),
                    self.capacity(),
                );
            }
        }
        Self {
            blocks,
            initialized: self.initialized.clone(),
            active_len: self.active_len,
            lazy_initialized: self.lazy_initialized,
        }
    }
}

impl fmt::Debug for SimdStorage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let initialized = (0..self.active_len)
            .filter(|&index| self.initialized[index])
            .count();
        formatter
            .debug_struct("SimdStorage")
            .field("active_len", &self.active_len)
            .field("capacity", &self.capacity())
            .field("initialized_active", &initialized)
            .finish()
    }
}

impl PartialEq for SimdStorage {
    fn eq(&self, other: &Self) -> bool {
        if self.active_len != other.active_len {
            return false;
        }
        for index in 0..self.active_len {
            match (self.get(index), other.get(index)) {
                (Some(left), Some(right)) if left == right => {}
                (None, None) => {}
                _ => return false,
            }
        }
        true
    }
}

impl Eq for SimdStorage {}

impl Default for SimdStorage {
    fn default() -> Self {
        Self::new()
    }
}

impl SimdStorage {
    pub const fn new() -> Self {
        Self {
            blocks: Vec::new(),
            initialized: Vec::new(),
            active_len: 0,
            lazy_initialized: false,
        }
    }

    pub const fn len(&self) -> usize {
        self.active_len
    }

    pub const fn is_empty(&self) -> bool {
        self.active_len == 0
    }

    /// Logical C++ `sz_`, independent of any allocator-private Vec slack.
    pub fn capacity(&self) -> usize {
        self.blocks.len()
    }

    /// Matches C++ `null()`: false after the first positive resize.
    pub const fn is_null(&self) -> bool {
        !self.lazy_initialized
    }

    pub fn as_ptr(&self) -> *const SimdBlock {
        if self.is_null() {
            ptr::null()
        } else {
            self.blocks.as_ptr().cast::<SimdBlock>()
        }
    }

    /// C++ `resize`: retain capacity and copy the active prefix on growth.
    pub fn resize_copy(&mut self, requested_len: usize) {
        self.lazy_init_for(requested_len);
        if requested_len <= self.active_len {
            self.active_len = requested_len;
            return;
        }
        if self.capacity() < requested_len {
            self.expand_copy(requested_len);
        }
        self.active_len = requested_len;
    }

    /// C++ `resizeNoCopy`: retain capacity, but discard the old allocation
    /// without copying when growth exceeds the high-water capacity.
    pub fn resize_no_copy(&mut self, requested_len: usize) {
        self.lazy_init_for(requested_len);
        if requested_len <= self.active_len {
            self.active_len = requested_len;
            return;
        }
        if self.capacity() < requested_len {
            self.expand_no_copy(requested_len);
        }
        self.active_len = requested_len;
    }

    /// C++ `clear`: make the list empty without changing its allocation.
    pub fn clear(&mut self) {
        self.active_len = 0;
    }

    /// C++ `zero`: initialize exactly the active range to zero.
    pub fn zero_active(&mut self) {
        for index in 0..self.active_len {
            self.blocks[index].write(SimdBlock::ZERO);
            self.initialized[index] = true;
        }
    }

    /// Read an active block only when it has been initialized.
    pub fn get(&self, index: usize) -> Option<&SimdBlock> {
        if index >= self.active_len || !self.initialized[index] {
            return None;
        }
        // The initialization bitmap is set only after a `SimdBlock` write.
        Some(unsafe { self.blocks[index].assume_init_ref() })
    }

    /// Mutably access an active block only when it has been initialized.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut SimdBlock> {
        if index >= self.active_len || !self.initialized[index] {
            return None;
        }
        // The initialization bitmap is set only after a `SimdBlock` write.
        Some(unsafe { self.blocks[index].assume_init_mut() })
    }

    pub fn get_u8(&self, index: usize) -> Option<&[u8; 16]> {
        self.get(index).map(SimdBlock::as_u8)
    }

    pub fn get_u8_mut(&mut self, index: usize) -> Option<&mut [u8; 16]> {
        self.get_mut(index).map(SimdBlock::as_u8_mut)
    }

    pub fn get_i16(&self, index: usize) -> Option<&[i16; 8]> {
        self.get(index).map(SimdBlock::as_i16)
    }

    pub fn get_i16_mut(&mut self, index: usize) -> Option<&mut [i16; 8]> {
        self.get_mut(index).map(SimdBlock::as_i16_mut)
    }

    pub fn active_u8(&self) -> Option<&[[u8; 16]]> {
        self.u8_range(0, self.active_len)
    }

    pub fn active_u8_mut(&mut self) -> Option<&mut [[u8; 16]]> {
        self.u8_range_mut(0, self.active_len)
    }

    pub fn active_i16(&self) -> Option<&[[i16; 8]]> {
        self.i16_range(0, self.active_len)
    }

    pub fn active_i16_mut(&mut self) -> Option<&mut [[i16; 8]]> {
        self.i16_range_mut(0, self.active_len)
    }

    pub fn u8_range(&self, start: usize, len: usize) -> Option<&[[u8; 16]]> {
        let end = start.checked_add(len)?;
        if end > self.active_len || self.initialized[start..end].contains(&false) {
            return None;
        }
        // Every block in the range is initialized. `SimdBlock` and `[u8; 16]`
        // have identical size and byte layout.
        Some(unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().add(start).cast(), len) })
    }

    pub fn u8_range_mut(&mut self, start: usize, len: usize) -> Option<&mut [[u8; 16]]> {
        let end = start.checked_add(len)?;
        if end > self.active_len || self.initialized[start..end].contains(&false) {
            return None;
        }
        // The mutable borrow covers the complete returned range.
        Some(unsafe {
            std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().add(start).cast(), len)
        })
    }

    pub fn i16_range(&self, start: usize, len: usize) -> Option<&[[i16; 8]]> {
        let end = start.checked_add(len)?;
        if end > self.active_len || self.initialized[start..end].contains(&false) {
            return None;
        }
        // Every 16-bit bit pattern is valid and each block is 16-byte aligned.
        Some(unsafe { std::slice::from_raw_parts(self.blocks.as_ptr().add(start).cast(), len) })
    }

    pub fn i16_range_mut(&mut self, start: usize, len: usize) -> Option<&mut [[i16; 8]]> {
        let end = start.checked_add(len)?;
        if end > self.active_len || self.initialized[start..end].contains(&false) {
            return None;
        }
        // The mutable borrow covers the complete returned range.
        Some(unsafe {
            std::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().add(start).cast(), len)
        })
    }

    /// Aligned C++ `EList_m128i::get` load for an initialized active block.
    #[cfg(target_arch = "x86_64")]
    pub fn load_m128i(&self, index: usize) -> Option<__m128i> {
        if index >= self.active_len || !self.initialized[index] {
            return None;
        }
        // `SimdBlock` and its `MaybeUninit` wrapper are 16-byte aligned and
        // exactly one `__m128i` wide. The bitmap proves the block is readable.
        Some(unsafe { _mm_load_si128(self.blocks.as_ptr().add(index).cast::<__m128i>()) })
    }

    /// Aligned C++ `EList_m128i::operator[]` store into one active block.
    #[cfg(target_arch = "x86_64")]
    pub fn store_m128i(&mut self, index: usize, value: __m128i) {
        assert!(index < self.active_len, "SIMD block index out of bounds");
        self.initialized[index] = false;
        // The active index points into 16-byte aligned `SimdBlock` storage.
        // Keep the bitmap false until the complete aligned store has finished.
        unsafe {
            _mm_store_si128(self.blocks.as_mut_ptr().add(index).cast::<__m128i>(), value);
        }
        self.initialized[index] = true;
    }

    /// Initialize or replace one active block.
    pub fn write(&mut self, index: usize, value: SimdBlock) -> &mut SimdBlock {
        assert!(index < self.active_len, "SIMD block index out of bounds");
        self.initialized[index] = true;
        self.blocks[index].write(value)
    }

    pub fn write_u8(&mut self, index: usize, bytes: [u8; 16]) -> &mut [u8; 16] {
        self.write(index, SimdBlock::from_u8(bytes)).as_u8_mut()
    }

    pub fn write_i16(&mut self, index: usize, lanes: [i16; 8]) -> &mut [i16; 8] {
        self.write(index, SimdBlock::from_i16(lanes)).as_i16_mut()
    }

    pub fn is_initialized(&self, index: usize) -> bool {
        index < self.active_len && self.initialized[index]
    }

    fn lazy_init_for(&mut self, requested_len: usize) {
        if requested_len > 0 && !self.lazy_initialized {
            // C++ starts with sz_=0 and lazyInit() allocates that logical
            // capacity before expandCopy/expandNoCopy applies the geometry.
            self.lazy_initialized = true;
        }
    }

    fn expand_copy(&mut self, requested_len: usize) {
        let new_capacity = geometric_capacity(self.capacity(), requested_len);
        let mut new_blocks = allocate_uninitialized(new_capacity);
        let mut new_initialized = vec![false; new_capacity];

        if self.active_len > 0 {
            // Raw-copying `MaybeUninit` is valid even for blocks that have not
            // been initialized. The bitmap controls all subsequent reads.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.blocks.as_ptr(),
                    new_blocks.as_mut_ptr(),
                    self.active_len,
                );
            }
            new_initialized[..self.active_len]
                .copy_from_slice(&self.initialized[..self.active_len]);
        }

        self.blocks = new_blocks;
        self.initialized = new_initialized;
    }

    fn expand_no_copy(&mut self, requested_len: usize) {
        let new_capacity = geometric_capacity(self.capacity(), requested_len);
        self.blocks = allocate_uninitialized(new_capacity);
        self.initialized = vec![false; new_capacity];
        // C++ free() resets cur_ before installing the new allocation.
        self.active_len = 0;
    }
}

fn allocate_uninitialized(capacity: usize) -> Vec<MaybeUninit<SimdBlock>> {
    let mut blocks = Vec::with_capacity(capacity);
    // `MaybeUninit<SimdBlock>` requires no initialization before its length
    // is exposed, and no element destructor can observe the uninitialized data.
    unsafe {
        blocks.set_len(capacity);
    }
    blocks
}

fn geometric_capacity(current: usize, requested: usize) -> usize {
    debug_assert!(requested > current);
    let mut next = current
        .checked_mul(2)
        .and_then(|value| value.checked_add(1))
        .expect("SIMD storage capacity overflow");
    while next < requested {
        next = next.checked_mul(2).expect("SIMD storage capacity overflow");
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[cfg(target_arch = "x86_64")]
    use core::arch::x86_64::_mm_set_epi16;

    #[test]
    fn simd_block_matches_m128i_layout_and_typed_views() {
        assert_eq!(size_of::<SimdBlock>(), 16);
        assert_eq!(align_of::<SimdBlock>(), 16);

        let lanes = [0x0102, -2, 3, -4, 5, -6, 7, i16::MIN];
        let mut block = SimdBlock::from_i16(lanes);
        assert_eq!(block.as_i16(), &lanes);
        block.as_u8_mut()[0] = 0x7f;
        assert_eq!(block.as_u8()[0], 0x7f);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn aligned_m128i_load_rejects_inactive_or_uninitialized_blocks() {
        let mut storage = SimdStorage::new();
        storage.resize_no_copy(2);

        assert_eq!((storage.as_ptr() as usize) & 0xf, 0);
        assert!(storage.load_m128i(0).is_none());
        assert!(storage.load_m128i(2).is_none());

        storage.store_m128i(1, unsafe { _mm_set_epi16(8, 7, 6, 5, 4, 3, 2, 1) });
        storage.resize_no_copy(1);
        assert!(storage.load_m128i(1).is_none());
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    #[should_panic(expected = "SIMD block index out of bounds")]
    fn aligned_m128i_store_rejects_inactive_blocks() {
        let mut storage = SimdStorage::new();
        storage.resize_no_copy(1);
        storage.store_m128i(1, unsafe { _mm_set_epi16(8, 7, 6, 5, 4, 3, 2, 1) });
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn aligned_m128i_store_is_readable_and_lane_bytes_are_exact() {
        let mut storage = SimdStorage::new();
        storage.resize_no_copy(1);
        let value =
            unsafe { _mm_set_epi16(0x7788, 0x5566, 0x3344, 0x1122, -2, 0x7f00, i16::MIN, 0x0102) };

        storage.store_m128i(0, value);

        assert!(storage.is_initialized(0));
        assert_eq!(
            storage.get_u8(0),
            Some(&[
                0x02, 0x01, 0x00, 0x80, 0x00, 0x7f, 0xfe, 0xff, 0x22, 0x11, 0x44, 0x33, 0x66, 0x55,
                0x88, 0x77,
            ])
        );

        let loaded = storage
            .load_m128i(0)
            .expect("aligned SIMD store initialized the active block");
        let mut round_trip = SimdBlock::ZERO;
        unsafe {
            _mm_store_si128(
                (&mut round_trip as *mut SimdBlock).cast::<__m128i>(),
                loaded,
            );
        }
        assert_eq!(round_trip.as_u8(), storage.get_u8(0).unwrap());
    }

    #[test]
    fn first_growth_uses_zero_capacity_cpp_geometry() {
        let mut storage = SimdStorage::new();
        assert!(storage.is_null());
        assert!(storage.as_ptr().is_null());
        assert_eq!(storage.capacity(), 0);

        storage.resize_copy(3);

        assert!(!storage.is_null());
        assert_eq!(storage.len(), 3);
        assert_eq!(storage.capacity(), 4);
        assert_eq!((storage.as_ptr() as usize) & 0xf, 0);
        assert!((0..storage.len()).all(|index| !storage.is_initialized(index)));
    }

    #[test]
    fn shrink_and_warm_growth_only_change_active_length() {
        let mut storage = SimdStorage::new();
        storage.resize_copy(5);
        assert_eq!(storage.capacity(), 8);
        storage.write_u8(4, [9; 16]);
        let pointer = storage.as_ptr();

        storage.resize_copy(2);
        assert_eq!(storage.len(), 2);
        assert_eq!(storage.capacity(), 8);
        assert_eq!(storage.as_ptr(), pointer);

        storage.resize_no_copy(5);
        assert_eq!(storage.len(), 5);
        assert_eq!(storage.capacity(), 8);
        assert_eq!(storage.as_ptr(), pointer);
        assert_eq!(storage.get(4).unwrap().as_u8(), &[9; 16]);
    }

    #[test]
    fn resize_copy_preserves_only_the_active_prefix() {
        let mut storage = SimdStorage::new();
        storage.resize_copy(4);
        storage.write_u8(0, [1; 16]);
        storage.write_u8(1, [2; 16]);
        storage.write_u8(3, [4; 16]);
        storage.resize_copy(2);
        let old_pointer = storage.as_ptr();

        storage.resize_copy(6);

        assert_ne!(storage.as_ptr(), old_pointer);
        assert_eq!(storage.capacity(), 9);
        assert_eq!(storage.get(0).unwrap().as_u8(), &[1; 16]);
        assert_eq!(storage.get(1).unwrap().as_u8(), &[2; 16]);
        assert!(!storage.is_initialized(2));
        assert!(!storage.is_initialized(3));
    }

    #[test]
    fn resize_no_copy_discards_old_allocation_on_expansion() {
        let mut storage = SimdStorage::new();
        storage.resize_no_copy(2);
        storage.write_i16(0, [7; 8]);
        storage.write_i16(1, [8; 8]);
        let old_pointer = storage.as_ptr();

        storage.resize_no_copy(3);

        assert_ne!(storage.as_ptr(), old_pointer);
        assert_eq!(storage.len(), 3);
        assert_eq!(storage.capacity(), 5);
        assert!((0..storage.len()).all(|index| storage.get(index).is_none()));
    }

    #[test]
    fn zero_initializes_exactly_the_active_range() {
        let mut storage = SimdStorage::new();
        storage.resize_copy(4);
        for index in 0..4 {
            storage.write_u8(index, [index as u8 + 1; 16]);
        }
        storage.resize_copy(2);

        storage.zero_active();

        assert_eq!(storage.get(0).unwrap(), &SimdBlock::ZERO);
        assert_eq!(storage.get(1).unwrap(), &SimdBlock::ZERO);
        storage.resize_copy(4);
        assert_eq!(storage.get(2).unwrap().as_u8(), &[3; 16]);
        assert_eq!(storage.get(3).unwrap().as_u8(), &[4; 16]);
    }
}
