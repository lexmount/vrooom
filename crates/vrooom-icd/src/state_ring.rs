// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Fixed storage for command-processor snapshots. The CP populates each
//! slot before releasing work to readers, and drains all users before reuse.

use std::cell::{Cell, UnsafeCell};
use std::mem::MaybeUninit;

/// Reserve space for every slot, but only construct descriptor tables for
/// slots the CP actually uses. No allocation is needed on first use or wrap.
pub(crate) struct StateRing<T, const N: usize> {
    // Keep flags together. Writing even one flag inside each snapshot
    // would touch nearly every large page at device creation.
    initialized: Box<[Cell<bool>]>,
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

impl<T: Default, const N: usize> StateRing<T, N> {
    pub(crate) fn new() -> Self {
        Self {
            initialized: (0..N).map(|_| Cell::new(false)).collect(),
            slots: (0..N)
                .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
                .collect(),
        }
    }

    /// # Safety
    /// Only the CP may initialize a slot. It must have exclusive access to
    /// the slot until it publishes the work that references the snapshot.
    #[inline]
    pub(crate) unsafe fn prepare(&self, slot: usize) -> &mut T {
        let storage = &mut *self.slots[slot].get();
        if !self.initialized[slot].get() {
            storage.write(T::default());
            self.initialized[slot].set(true);
        }
        storage.assume_init_mut()
    }

    /// # Safety
    /// The caller must have acquired the published work and must finish
    /// reading before the CP can recycle the slot.
    #[inline]
    pub(crate) unsafe fn read(&self, slot: usize) -> &T {
        debug_assert!(self.initialized[slot].get());
        (*self.slots[slot].get()).assume_init_ref()
    }
}

impl<T, const N: usize> Drop for StateRing<T, N> {
    fn drop(&mut self) {
        for (flag, slot) in self.initialized.iter().zip(self.slots.iter_mut()) {
            if flag.get() {
                // SAFETY: only fully constructed slots have their flags set.
                unsafe { slot.get_mut().assume_init_drop() };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn initializes_only_prepared_slots_and_drops_their_contents() {
        let ring = StateRing::<Option<Arc<u32>>, 4>::new();
        let value = Arc::new(42);
        // SAFETY: single CP, no outstanding readers when preparing a slot.
        unsafe {
            *ring.prepare(3) = Some(value.clone());
            assert_eq!(ring.read(3).as_deref(), Some(&42));
            assert!(ring.prepare(0).is_none());
            assert_eq!(ring.prepare(3).as_deref(), Some(&42));
        }
        assert!(!ring.initialized[1].get());
        assert!(!ring.initialized[2].get());
        assert_eq!(Arc::strong_count(&value), 2);
        drop(ring);
        assert_eq!(Arc::strong_count(&value), 1);
    }
}
