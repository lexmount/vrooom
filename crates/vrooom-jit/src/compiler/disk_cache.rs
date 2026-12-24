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

//! Linux backing store for Cranelift's relocatable compiled stencils.
//!
//! Cache entries are executable input. Trust only the current user's private
//! cache. The digest detects collisions and torn writes, not a hostile owner.

use crate::jit_arena::{dump_asm_enabled, dump_clif_enabled, verify_ir_enabled, Sha256};
use cranelift_codegen::incremental_cache::CacheKvStore;
use std::borrow::Cow;
use std::fs::{DirBuilder, File, Metadata, OpenOptions};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

// Direct mapping bounds storage and avoids scanning a directory or maintaining
// a shared index. The full key participates in the digest on every read.
const SLOTS: u16 = 1024;
const SLOT_BYTES: usize = 256 * 1024;
const DIGEST_BYTES: usize = 32;

pub(super) struct DiskCache {
    dir: File,
    pub(super) stats: bool,
}

pub(super) fn global() -> Option<&'static DiskCache> {
    static CACHE: OnceLock<Option<DiskCache>> = OnceLock::new();
    CACHE
        .get_or_init(|| {
            // SAFETY: these queries take no pointers and do not modify process state.
            let privileged = unsafe {
                libc::getauxval(libc::AT_SECURE) != 0
                    || libc::getuid() != libc::geteuid()
                    || libc::getgid() != libc::getegid()
            };
            if privileged
                || cfg!(feature = "hardened")
                || verify_ir_enabled()
                || dump_clif_enabled()
                || dump_asm_enabled()
                || std::env::var("VROOOM_SHADER_CACHE_DISABLE").as_deref() == Ok("1")
            {
                return None;
            }
            let root = std::env::var_os("XDG_CACHE_HOME")
                .map(PathBuf::from)
                .filter(|dir| dir.is_absolute())
                .or_else(|| {
                    std::env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache"))
                })?;
            DiskCache::open(&root.join("vrooom"))
        })
        .as_ref()
}

fn private(meta: &Metadata) -> bool {
    // SAFETY: geteuid has no preconditions.
    meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o077 == 0
}

fn digest(key: &[u8], blob: &[u8]) -> [u8; DIGEST_BYTES] {
    let mut h = Sha256::new();
    h.update(b"vrooom-jit-v1");
    h.update(env!("CARGO_PKG_VERSION").as_bytes());
    h.update(cranelift_codegen::VERSION.as_bytes());
    h.update(key);
    h.update(blob);
    h.finalize()
}

impl DiskCache {
    fn open(path: &Path) -> Option<Self> {
        if !path.is_absolute() {
            return None;
        }
        DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(path)
            .ok()?;
        let dir = OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(path)
            .ok()?;
        if !private(&dir.metadata().ok()?) {
            return None;
        }
        Some(Self {
            dir,
            stats: std::env::var("VROOOM_SHADER_CACHE_STATS").as_deref() == Ok("1"),
        })
    }

    fn slot(&self, key: &[u8], write: bool) -> Option<File> {
        let slot = u16::from_le_bytes(key.get(..2)?.try_into().ok()?) % SLOTS;
        // Pin the verified directory even if a parent is renamed during use.
        let path = format!("/proc/self/fd/{}/shader-{slot:03x}", self.dir.as_raw_fd());
        let file = OpenOptions::new()
            .read(true)
            .write(write)
            .create(write)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
            .ok()?;
        let meta = file.metadata().ok()?;
        (meta.is_file() && meta.nlink() == 1 && private(&meta)).then_some(file)
    }

    fn store(&self, key: &[u8], blob: &[u8]) -> Option<()> {
        if blob.len() > SLOT_BYTES - DIGEST_BYTES {
            return None;
        }
        let mut file = self.slot(key, true)?;
        file.try_lock().ok()?;
        file.set_len(0).ok()?;
        file.write_all(&digest(key, blob)).ok()?;
        file.write_all(blob).ok()?;
        file.unlock().ok()
    }
}

// Each compiler borrows the same directory. Contended slots are misses, so
// unrelated processes and shaders never serialize behind a global cache lock.
impl CacheKvStore for &DiskCache {
    fn get(&self, key: &[u8]) -> Option<Cow<'_, [u8]>> {
        let mut file = self.slot(key, false)?;
        file.try_lock_shared().ok()?;
        let len = usize::try_from(file.metadata().ok()?.len()).ok()?;
        if !(DIGEST_BYTES + 1..=SLOT_BYTES).contains(&len) {
            return None;
        }
        let mut expected = [0; DIGEST_BYTES];
        let mut blob = vec![0; len - DIGEST_BYTES];
        file.read_exact(&mut expected).ok()?;
        file.read_exact(&mut blob).ok()?;
        file.unlock().ok()?;
        (digest(key, &blob) == expected).then_some(Cow::Owned(blob))
    }

    fn insert(&mut self, key: &[u8], val: Vec<u8>) {
        let _ = self.store(key, &val);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::{symlink, PermissionsExt};

    fn temp_dir(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("vrooom-{label}-{}", std::process::id()));
        DirBuilder::new().mode(0o700).create(&path).unwrap();
        path
    }

    #[test]
    fn slot_collisions_contention_and_corruption_are_misses() {
        let path = temp_dir("slot");
        let cache = &DiskCache::open(&path).unwrap();
        let key = [0; 32];
        let mut other = key;
        other[31] = 1;
        cache.store(&key, b"one").unwrap();
        assert_eq!(cache.get(&key).unwrap().as_ref(), b"one");
        assert!(cache.get(&other).is_none());
        let mut writer = cache.slot(&key, true).unwrap();
        writer.lock().unwrap();
        assert!(cache.get(&key).is_none());
        assert!(cache.store(&other, b"two").is_none());
        writer.write_all(&[0; DIGEST_BYTES]).unwrap();
        writer.unlock().unwrap();
        assert!(cache.get(&key).is_none());
        cache.store(&other, b"two").unwrap();
        assert!(cache.get(&key).is_none());
        assert!(cache.store(&key, &vec![0; SLOT_BYTES]).is_none());
        assert_eq!(cache.get(&other).unwrap().as_ref(), b"two");
        let file = cache.slot(&key, true).unwrap();
        for size in [1, SLOT_BYTES + 1] {
            file.set_len(size as u64).unwrap();
            assert!(cache.get(&other).is_none());
        }
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn rejects_shared_directories_and_symlinks() {
        let path = temp_dir("private");
        let dir = path.join("cache");
        let cache = DiskCache::open(&dir).unwrap();
        let outside = path.join("other");
        fs::write(&outside, b"unchanged").unwrap();
        symlink(&outside, dir.join("shader-000")).unwrap();
        assert!(cache.store(&[0; 32], b"new").is_none());
        assert_eq!(fs::read(&outside).unwrap(), b"unchanged");
        let link = path.join("link");
        symlink(&dir, &link).unwrap();
        assert!(DiskCache::open(&link).is_none());
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o777)).unwrap();
        assert!(DiskCache::open(&dir).is_none());
        fs::remove_dir_all(path).unwrap();
    }

    #[test]
    #[cfg(not(any(debug_assertions, feature = "hardened")))]
    fn reuses_shader_in_another_process() {
        let root = temp_dir("jit");
        // Exercise the driver's real symbol relocations, W^X publication and
        // vertex outputs in a fresh process, without the in-memory cache.
        let run = |disabled: bool| {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "compiler::tests::jit_vkcube_shaders_ubo_mat4_mat3_lighting",
                    "--nocapture",
                ])
                .env("XDG_CACHE_HOME", &root)
                .env("VROOOM_SHADER_CACHE_STATS", "1")
                .env(
                    "VROOOM_SHADER_CACHE_DISABLE",
                    if disabled { "1" } else { "0" },
                )
                .env_remove("VROOOM_VERIFY_IR")
                .env_remove("VROOOM_DUMP_CLIF")
                .env_remove("VROOOM_DUMP_ASM")
                .output()
                .unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stderr).unwrap()
        };
        assert!(run(false).contains("miss vrooom_vertex_wave"));
        assert!(run(false).contains("hit vrooom_vertex_wave"));
        assert!(!run(true).contains("VROOOM shader cache"));
        fs::remove_dir_all(root).unwrap();
    }
}
