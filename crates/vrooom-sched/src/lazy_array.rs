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

//! Fixed-capacity storage for large, sparsely used device arenas.

use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::ops::Index;
use std::sync::Once;

/// Reserve all slots up front, but construct each value on first access.
/// Keep the initialization flags together. Even one write per slot would
/// fault in almost every backing page on systems with large pages.
pub struct LazyArray<T, const N: usize> {
    initialized: Box<[Once]>,
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
}

impl<T, const N: usize> LazyArray<T, N> {
    pub fn new() -> Self {
        Self {
            initialized: (0..N).map(|_| Once::new()).collect(),
            slots: (0..N)
                .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
                .collect(),
        }
    }
}

impl<T: Default, const N: usize> Index<usize> for LazyArray<T, N> {
    type Output = T;

    #[inline]
    fn index(&self, i: usize) -> &T {
        let slot = self.slots[i].get();
        self.initialized[i].call_once(|| {
            // SAFETY: only the winning initializer can access this slot until
            // call_once publishes it. A panic leaves the slot uninitialized.
            unsafe { (*slot).write(T::default()) };
        });
        // SAFETY: the value was published above and stays put until drop.
        unsafe { (*slot).assume_init_ref() }
    }
}

impl<T, const N: usize> Drop for LazyArray<T, N> {
    fn drop(&mut self) {
        if core::mem::needs_drop::<T>() {
            for (flag, slot) in self.initialized.iter().zip(self.slots.iter_mut()) {
                if flag.is_completed() {
                    // SAFETY: only completed slots own a value. Drop has exclusive access.
                    unsafe { slot.get_mut().assume_init_drop() };
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn initializes_only_used_slots_and_drops_their_contents() {
        let array = LazyArray::<Arc<u32>, 4>::new();
        let value = Arc::clone(&array[3]);
        assert!(Arc::ptr_eq(&array[3], &value));
        assert!(!Arc::ptr_eq(&array[0], &value));
        assert!(!array.initialized[1].is_completed());
        assert!(!array.initialized[2].is_completed());
        assert_eq!(Arc::strong_count(&value), 2);
        drop(array);
        assert_eq!(Arc::strong_count(&value), 1);
    }
}
