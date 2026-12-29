//! Bounded VRAM weight-buffer cache for [`super::gpu::GpuBackend`].
//!
//! Avoids re-uploading unchanged weight matrices across repeated `matvec` and
//! `batch_matvec` calls within the same training step, while preserving host-side
//! tensor ownership and zero-cost no-op behavior on CPU backends.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::{AxonError, ErrorCode, Result};

/// Maximum default VRAM budget reserved for cached weight matrices (256 MiB).
const DEFAULT_WEIGHT_CACHE_CAP_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    ptr: usize,
    len_elems: usize,
}

struct CachedWeight {
    buf: Arc<wgpu::Buffer>,
    cap_bytes: usize,
    fp: [u32; 3],
    valid: bool,
    last_access: u64,
}

/// Bounded per-device cache mapping host weight slices to resident `wgpu::Buffer`s.
pub(crate) struct WeightCache {
    entries: HashMap<CacheKey, CachedWeight>,
    used_bytes: usize,
    max_bytes: usize,
    access_seq: u64,
}

impl WeightCache {
    /// Creates an empty weight cache capped at `min(max_storage_bytes, 256 MiB)`.
    pub(crate) fn new(max_storage_bytes: usize) -> Self {
        Self {
            entries: HashMap::new(),
            used_bytes: 0,
            max_bytes: max_storage_bytes.min(DEFAULT_WEIGHT_CACHE_CAP_BYTES),
            access_seq: 0,
        }
    }

    /// Marks all cached entries stale without freeing their underlying VRAM buffers.
    pub(crate) fn invalidate_all(&mut self) {
        for entry in self.entries.values_mut() {
            entry.valid = false;
        }
    }

    /// Returns a resident GPU buffer containing `matrix`, uploading only on cache miss
    /// or after invalidation.
    pub(crate) fn get_or_upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        matrix: &[f32],
    ) -> Result<Arc<wgpu::Buffer>> {
        let byte_len = std::mem::size_of_val(matrix).max(4);
        if byte_len > self.max_bytes {
            return Err(AxonError::new(ErrorCode::BackendExecutionFailed));
        }

        self.access_seq = self.access_seq.wrapping_add(1);
        let seq = self.access_seq;
        let key = CacheKey {
            ptr: matrix.as_ptr() as usize,
            len_elems: matrix.len(),
        };
        let fp = sample_fingerprint(matrix);

        if let Some(entry) = self.entries.get_mut(&key) {
            if entry.valid && entry.fp == fp {
                entry.last_access = seq;
                return Ok(Arc::clone(&entry.buf));
            }
            if entry.cap_bytes >= byte_len {
                if !matrix.is_empty() {
                    queue.write_buffer(&entry.buf, 0, bytemuck::cast_slice(matrix));
                }
                entry.fp = fp;
                entry.valid = true;
                entry.last_access = seq;
                return Ok(Arc::clone(&entry.buf));
            }
            let old_cap = entry.cap_bytes;
            self.entries.remove(&key);
            self.used_bytes = self.used_bytes.saturating_sub(old_cap);
        }

        self.evict_until_fits(byte_len);

        let buf = Arc::new(device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("axonr_cached_weight"),
            size: byte_len as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
        if !matrix.is_empty() {
            queue.write_buffer(&buf, 0, bytemuck::cast_slice(matrix));
        }

        self.used_bytes += byte_len;
        self.entries.insert(
            key,
            CachedWeight {
                buf: Arc::clone(&buf),
                cap_bytes: byte_len,
                fp,
                valid: true,
                last_access: seq,
            },
        );

        Ok(buf)
    }

    fn evict_until_fits(&mut self, needed: usize) {
        while self.used_bytes.saturating_add(needed) > self.max_bytes && !self.entries.is_empty() {
            let victim = self
                .entries
                .iter()
                .min_by_key(|(_, entry)| (entry.valid, entry.last_access))
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                break;
            };
            if let Some(removed) = self.entries.remove(&victim_key) {
                self.used_bytes = self.used_bytes.saturating_sub(removed.cap_bytes);
            }
        }
    }
}

#[inline]
fn sample_fingerprint(slice: &[f32]) -> [u32; 3] {
    if slice.is_empty() {
        return [0, 0, 0];
    }
    let last = slice.len() - 1;
    let mid = slice.len() / 2;
    [
        slice[0].to_bits(),
        slice[mid].to_bits(),
        slice[last].to_bits(),
    ]
}

#[cfg(test)]
mod tests {
    use super::sample_fingerprint;

    #[test]
    fn sample_fingerprint_detects_value_changes() {
        let mut data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0];
        let fp1 = sample_fingerprint(&data);
        data[2] = 9.0;
        let fp2 = sample_fingerprint(&data);
        assert_ne!(fp1, fp2);
        assert_eq!(sample_fingerprint(&[]), [0, 0, 0]);
    }
}
