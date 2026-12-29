//! Native zero-dependency Rust CPU compute backend.
//!
//! Designed for L1/L2 cache locality, LLVM SIMD auto-vectorization, hardware `POPCNT`
//! (`u64::count_ones`), and bounded multi-thread scaling via `std::thread::scope`.

use crate::backend::{BackendCapabilities, ComputeBackend, DeviceKind};
use crate::error::{AxonError, ErrorCode, Result};

/// Minimum scalar work threshold before spawning scoped CPU worker threads.
const PARALLEL_WORK_THRESHOLD: usize = 4096;

/// Native host CPU backend with configurable thread cap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuBackend {
    max_threads: usize,
}

impl Default for CpuBackend {
    fn default() -> Self {
        Self::single_thread()
    }
}

impl CpuBackend {
    /// Creates a CPU backend capped at `max_threads` worker threads (`0` clamps to `1`).
    pub fn new(max_threads: usize) -> Self {
        Self {
            max_threads: max_threads.max(1),
        }
    }

    /// Creates a deterministic single-threaded CPU backend.
    pub const fn single_thread() -> Self {
        Self { max_threads: 1 }
    }

    /// Returns the configured maximum CPU thread count.
    pub const fn max_threads(&self) -> usize {
        self.max_threads
    }
}

impl ComputeBackend for CpuBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: DeviceKind::Cpu,
            name: "axonr-cpu-native",
            max_threads: self.max_threads,
            supports_popcnt: true,
            supports_parallel_scan: true,
        }
    }

    fn matvec(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if matrix.len() != rows.saturating_mul(cols) || x.len() != cols || out.len() != rows {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        if self.max_threads > 1 && rows * cols >= PARALLEL_WORK_THRESHOLD && rows >= 2 {
            return matvec_parallel(matrix, rows, cols, x, out, self.max_threads);
        }

        matvec_rows(matrix, cols, x, out);
        Ok(())
    }

    fn matvec_transpose(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        if matrix.len() != rows.saturating_mul(cols) || x.len() != rows || out.len() != cols {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        matvec_transpose_vec(matrix, cols, x, out);
        Ok(())
    }

    fn accumulate_outer(&self, dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
        let cols = b.len();
        if dst.len() != a.len().saturating_mul(cols) {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        accumulate_outer_vec(dst, a, b, cols);
        Ok(())
    }

    fn batch_matvec(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        xs: &[f32],
        count: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if matrix.len() != rows.saturating_mul(cols)
            || xs.len() != count.saturating_mul(cols)
            || out.len() != count.saturating_mul(rows)
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 || rows == 0 {
            return Ok(());
        }

        if self.max_threads > 1
            && count.saturating_mul(rows).saturating_mul(cols) >= PARALLEL_WORK_THRESHOLD
            && count >= 2
        {
            let workers = self.max_threads.min(count);
            let chunk_items = count.div_ceil(workers);
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in out.chunks_mut(chunk_items * rows).enumerate() {
                    let item_start = chunk_idx * chunk_items;
                    let item_count = out_chunk.len() / rows;
                    let xs_chunk = &xs[item_start * cols..(item_start + item_count) * cols];
                    scope.spawn(move || {
                        for n in 0..item_count {
                            matvec_rows(
                                matrix,
                                cols,
                                &xs_chunk[n * cols..(n + 1) * cols],
                                &mut out_chunk[n * rows..(n + 1) * rows],
                            );
                        }
                    });
                }
            });
            return Ok(());
        }

        for n in 0..count {
            matvec_rows(
                matrix,
                cols,
                &xs[n * cols..(n + 1) * cols],
                &mut out[n * rows..(n + 1) * rows],
            );
        }
        Ok(())
    }

    fn batch_matvec_transpose(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        xs: &[f32],
        count: usize,
        out: &mut [f32],
    ) -> Result<()> {
        if matrix.len() != rows.saturating_mul(cols)
            || xs.len() != count.saturating_mul(rows)
            || out.len() != count.saturating_mul(cols)
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 || cols == 0 {
            return Ok(());
        }

        if self.max_threads > 1
            && count.saturating_mul(rows).saturating_mul(cols) >= PARALLEL_WORK_THRESHOLD
            && count >= 2
        {
            let workers = self.max_threads.min(count);
            let chunk_items = count.div_ceil(workers);
            std::thread::scope(|scope| {
                for (chunk_idx, out_chunk) in out.chunks_mut(chunk_items * cols).enumerate() {
                    let item_start = chunk_idx * chunk_items;
                    let item_count = out_chunk.len() / cols;
                    let xs_chunk = &xs[item_start * rows..(item_start + item_count) * rows];
                    scope.spawn(move || {
                        for n in 0..item_count {
                            matvec_transpose_vec(
                                matrix,
                                cols,
                                &xs_chunk[n * rows..(n + 1) * rows],
                                &mut out_chunk[n * cols..(n + 1) * cols],
                            );
                        }
                    });
                }
            });
            return Ok(());
        }

        for n in 0..count {
            matvec_transpose_vec(
                matrix,
                cols,
                &xs[n * rows..(n + 1) * rows],
                &mut out[n * cols..(n + 1) * cols],
            );
        }
        Ok(())
    }

    fn batch_accumulate_outer(
        &self,
        dst: &mut [f32],
        a: &[f32],
        b: &[f32],
        rows: usize,
        cols: usize,
        count: usize,
    ) -> Result<()> {
        if dst.len() != rows.saturating_mul(cols)
            || a.len() != count.saturating_mul(rows)
            || b.len() != count.saturating_mul(cols)
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        if count == 0 || dst.is_empty() {
            return Ok(());
        }

        if self.max_threads > 1
            && count.saturating_mul(rows).saturating_mul(cols) >= PARALLEL_WORK_THRESHOLD
            && rows >= 2
        {
            let workers = self.max_threads.min(rows);
            let chunk_rows = rows.div_ceil(workers);
            std::thread::scope(|scope| {
                for (chunk_idx, dst_chunk) in dst.chunks_mut(chunk_rows * cols).enumerate() {
                    let row_start = chunk_idx * chunk_rows;
                    let chunk_r = dst_chunk.len() / cols;
                    scope.spawn(move || {
                        for n in 0..count {
                            let a_slice = &a[n * rows + row_start..n * rows + row_start + chunk_r];
                            let b_slice = &b[n * cols..(n + 1) * cols];
                            accumulate_outer_vec(dst_chunk, a_slice, b_slice, cols);
                        }
                    });
                }
            });
            return Ok(());
        }

        for n in 0..count {
            accumulate_outer_vec(
                dst,
                &a[n * rows..(n + 1) * rows],
                &b[n * cols..(n + 1) * cols],
                cols,
            );
        }
        Ok(())
    }

    fn bitmask_jaccard_batch(
        &self,
        query: u64,
        candidates: &[u64],
        out: &mut [f32],
    ) -> Result<()> {
        if candidates.len() != out.len() {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        for (&cand, slot) in candidates.iter().zip(out.iter_mut()) {
            let inter = query & cand;
            if inter == 0 {
                *slot = if (query | cand) == 0 { 1.0 } else { 0.0 };
                continue;
            }
            let union = query | cand;
            *slot = inter.count_ones() as f32 / union.count_ones() as f32;
        }

        Ok(())
    }

    fn linear_prefix_scan(
        &self,
        decay: &[f32],
        inputs: &[f32],
        initial: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let dim = decay.len();
        if dim == 0
            || initial.len() != dim
            || inputs.len() != out.len()
            || !inputs.len().is_multiple_of(dim)
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let seq_len = inputs.len() / dim;
        if seq_len == 0 {
            return Ok(());
        }

        let mut state = initial.to_vec();
        for t in 0..seq_len {
            let start = t * dim;
            let inp = &inputs[start..start + dim];
            let dst = &mut out[start..start + dim];
            for j in 0..dim {
                let next = decay[j] * state[j] + inp[j];
                state[j] = next;
                dst[j] = next;
            }
        }

        Ok(())
    }
}

fn matvec_transpose_vec(matrix: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for (i, &xi) in x.iter().enumerate() {
        if xi == 0.0 {
            continue;
        }
        let row = &matrix[i * cols..(i + 1) * cols];
        for j in 0..cols {
            out[j] += row[j] * xi;
        }
    }
}

fn accumulate_outer_vec(dst: &mut [f32], a: &[f32], b: &[f32], cols: usize) {
    for (i, &ai) in a.iter().enumerate() {
        if ai == 0.0 {
            continue;
        }
        let row = &mut dst[i * cols..(i + 1) * cols];
        for j in 0..cols {
            row[j] += ai * b[j];
        }
    }
}

fn matvec_rows(matrix: &[f32], cols: usize, x: &[f32], out: &mut [f32]) {
    for (i, slot) in out.iter_mut().enumerate() {
        let row = &matrix[i * cols..(i + 1) * cols];
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;

        let chunks = cols / 4;
        for c in 0..chunks {
            let base = c * 4;
            acc0 += row[base] * x[base];
            acc1 += row[base + 1] * x[base + 1];
            acc2 += row[base + 2] * x[base + 2];
            acc3 += row[base + 3] * x[base + 3];
        }

        let mut tail = (acc0 + acc1) + (acc2 + acc3);
        for j in (chunks * 4)..cols {
            tail += row[j] * x[j];
        }
        *slot = tail;
    }
}

fn matvec_parallel(
    matrix: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    max_threads: usize,
) -> Result<()> {
    let workers = max_threads.min(rows);
    let chunk_rows = rows.div_ceil(workers);

    std::thread::scope(|scope| {
        for (chunk_idx, out_chunk) in out.chunks_mut(chunk_rows).enumerate() {
            let row_start = chunk_idx * chunk_rows;
            let row_end = (row_start + out_chunk.len()).min(rows);
            let mat_slice = &matrix[row_start * cols..row_end * cols];
            scope.spawn(move || {
                matvec_rows(mat_slice, cols, x, out_chunk);
            });
        }
    });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_matvec_matches_single_and_multi_thread() {
        let rows = 64;
        let cols = 80;
        let matrix: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.07).sin()).collect();
        let x: Vec<f32> = (0..cols).map(|j| ((j as f32) * 0.19).cos()).collect();

        let single = CpuBackend::single_thread();
        let multi = CpuBackend::new(2);

        let mut out_s = vec![0.0f32; rows];
        let mut out_m = vec![0.0f32; rows];
        single.matvec(&matrix, rows, cols, &x, &mut out_s).expect("s");
        multi.matvec(&matrix, rows, cols, &x, &mut out_m).expect("m");

        for (a, b) in out_s.iter().zip(out_m.iter()) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn cpu_transpose_outer_jaccard_and_linear_scan_are_exact() {
        let cpu = CpuBackend::single_thread();

        // Transpose check
        let mat = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2 x 3
        let mut out_t = [0.0f32; 3];
        cpu.matvec_transpose(&mat, 2, 3, &[1.0, 2.0], &mut out_t)
            .expect("t");
        assert_eq!(out_t, [9.0, 12.0, 15.0]);

        // Outer product accumulation check
        let mut dst = [1.0f32; 4];
        cpu.accumulate_outer(&mut dst, &[2.0, 3.0], &[4.0, 5.0])
            .expect("outer");
        assert_eq!(dst, [9.0, 11.0, 13.0, 16.0]);

        // POPCNT Jaccard batch check
        let mut scores = [0.0f32; 3];
        cpu.bitmask_jaccard_batch(0b1110, &[0b1110, 0b1101, 0b0001], &mut scores)
            .expect("jaccard");
        assert!((scores[0] - 1.0).abs() < 1e-6);
        assert!((scores[1] - 0.5).abs() < 1e-6);
        assert_eq!(scores[2], 0.0);

        // Linear prefix scan check: s_0 = 0.5 * 2 + 1 = 2, s_1 = 0.5 * 2 + 3 = 4
        let mut scan_out = [0.0f32; 4];
        cpu.linear_prefix_scan(&[0.5, 0.25], &[1.0, 2.0, 3.0, 4.0], &[2.0, 4.0], &mut scan_out)
            .expect("scan");
        assert_eq!(scan_out, [2.0, 3.0, 4.0, 4.75]);
    }
}
