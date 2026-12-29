//! Compute backend abstractions for CPU, integrated GPU (iGPU), and consumer GPU execution.
//!
//! Defines the minimal set of low-level numerical primitives required across Phases 1 to 5
//! so the core engine stays independent of external ML frameworks or vendor-locked runtimes.

pub mod cpu;
pub mod gpu;
#[cfg(feature = "wgpu")]
mod gpu_cache;
pub mod gpu_shaders;
pub mod hardware;

use crate::error::{AxonError, ErrorCode, Result};

pub use cpu::CpuBackend;
pub use gpu::GpuBackend;
pub use hardware::{GpuInfo, GpuKind, HardwareDetector, HardwareInfo};

/// Runtime-selected compute backend (automatically picks hardware iGPU/GPU when enabled
/// and available, falling back cleanly to calibrated multi-thread CPU).
#[derive(Debug, Clone)]
pub enum ActiveBackend {
    /// Native host CPU backend.
    Cpu(CpuBackend),
    /// Active hardware GPU or iGPU (`wgpu`) backend.
    Gpu(GpuBackend),
}

impl ActiveBackend {
    /// Automatically selects a hardware GPU/iGPU via `wgpu` when compiled with
    /// `features = ["igpu"]` and an adapter is available, otherwise returns a
    /// hardware-calibrated [`CpuBackend`].
    pub fn auto_detect() -> Self {
        if let Some(gpu) = GpuBackend::global() {
            return Self::Gpu(gpu);
        }
        let info = HardwareDetector::new().detect_system();
        Self::Cpu(CpuBackend::new(info.recommended_threads))
    }
}

impl ComputeBackend for ActiveBackend {
    fn capabilities(&self) -> BackendCapabilities {
        match self {
            Self::Cpu(b) => b.capabilities(),
            Self::Gpu(b) => b.capabilities(),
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
        match self {
            Self::Cpu(b) => b.matvec(matrix, rows, cols, x, out),
            Self::Gpu(b) => b.matvec(matrix, rows, cols, x, out),
        }
    }

    fn matvec_transpose(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Cpu(b) => b.matvec_transpose(matrix, rows, cols, x, out),
            Self::Gpu(b) => b.matvec_transpose(matrix, rows, cols, x, out),
        }
    }

    fn accumulate_outer(&self, dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
        match self {
            Self::Cpu(b_end) => b_end.accumulate_outer(dst, a, b),
            Self::Gpu(b_end) => b_end.accumulate_outer(dst, a, b),
        }
    }

    fn bitmask_jaccard_batch(
        &self,
        query: u64,
        candidates: &[u64],
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Cpu(b) => b.bitmask_jaccard_batch(query, candidates, out),
            Self::Gpu(b) => b.bitmask_jaccard_batch(query, candidates, out),
        }
    }

    fn linear_prefix_scan(
        &self,
        decay: &[f32],
        inputs: &[f32],
        initial: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::Cpu(b) => b.linear_prefix_scan(decay, inputs, initial, out),
            Self::Gpu(b) => b.linear_prefix_scan(decay, inputs, initial, out),
        }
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
        match self {
            Self::Cpu(b) => b.batch_matvec(matrix, rows, cols, xs, count, out),
            Self::Gpu(b) => b.batch_matvec(matrix, rows, cols, xs, count, out),
        }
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
        match self {
            Self::Cpu(b) => b.batch_matvec_transpose(matrix, rows, cols, xs, count, out),
            Self::Gpu(b) => b.batch_matvec_transpose(matrix, rows, cols, xs, count, out),
        }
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
        match self {
            Self::Cpu(bk) => bk.batch_accumulate_outer(dst, a, b, rows, cols, count),
            Self::Gpu(bk) => bk.batch_accumulate_outer(dst, a, b, rows, cols, count),
        }
    }

    fn batch_accumulate_outer_deferred(
        &self,
        dst: &mut [f32],
        a: &[f32],
        b: &[f32],
        rows: usize,
        cols: usize,
        count: usize,
    ) -> Result<()> {
        match self {
            Self::Cpu(bk) => bk.batch_accumulate_outer_deferred(dst, a, b, rows, cols, count),
            Self::Gpu(bk) => bk.batch_accumulate_outer_deferred(dst, a, b, rows, cols, count),
        }
    }

    fn flush_grad(&self, dst: &mut [f32]) -> Result<()> {
        match self {
            Self::Cpu(bk) => bk.flush_grad(dst),
            Self::Gpu(bk) => bk.flush_grad(dst),
        }
    }

    fn invalidate_cache(&self) {
        match self {
            Self::Cpu(b) => b.invalidate_cache(),
            Self::Gpu(b) => b.invalidate_cache(),
        }
    }
}

/// Target execution hardware class.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceKind {
    /// Native host CPU using hardware `POPCNT` and SIMD-friendly contiguous loops.
    Cpu,
    /// Portable GPU or integrated GPU (iGPU) via compute shaders (Vulkan, Metal, DX12).
    Gpu,
}

/// Static capability descriptor reported by a [`ComputeBackend`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendCapabilities {
    /// Execution device class.
    pub kind: DeviceKind,
    /// Human-readable backend identifier.
    pub name: &'static str,
    /// Configured maximum worker threads (for CPU) or workgroup concurrency.
    pub max_threads: usize,
    /// Indicates native `u64` population count support.
    pub supports_popcnt: bool,
    /// Indicates associative linear prefix scan support.
    pub supports_parallel_scan: bool,
}

/// Core low-level compute contract implemented by hardware backends.
pub trait ComputeBackend {
    /// Returns static capability metadata for this backend instance.
    fn capabilities(&self) -> BackendCapabilities;

    /// Computes dense matrix-vector product `out = matrix * x` for row-major `rows x cols`.
    fn matvec(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()>;

    /// Computes transposed matrix-vector product `out = matrix^T * x` for row-major `rows x cols`.
    fn matvec_transpose(
        &self,
        matrix: &[f32],
        rows: usize,
        cols: usize,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()>;

    /// Accumulates outer product `dst += a * b^T` into row-major `a.len() x b.len()`.
    fn accumulate_outer(&self, dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()>;

    /// Computes binary Jaccard similarities `popcnt(query & c) / popcnt(query | c)` for a
    /// slice of 64-bit candidate signatures with 1-cycle zero-intersection short-circuit.
    fn bitmask_jaccard_batch(
        &self,
        query: u64,
        candidates: &[u64],
        out: &mut [f32],
    ) -> Result<()>;

    /// Evaluates the associative linear recurrence `s_t = decay * s_{t-1} + inputs_t`
    /// over a flattened `(T x dim)` sequence starting from `initial` (`dim`), writing
    /// all `T` states into `out` (`T x dim`).
    fn linear_prefix_scan(
        &self,
        decay: &[f32],
        inputs: &[f32],
        initial: &[f32],
        out: &mut [f32],
    ) -> Result<()>;

    /// Computes batched matrix-vector products `out[n] = matrix * xs[n]` for `count` flattened
    /// vectors (`xs.len() == count * cols`, `out.len() == count * rows`).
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
        for n in 0..count {
            self.matvec(
                matrix,
                rows,
                cols,
                &xs[n * cols..(n + 1) * cols],
                &mut out[n * rows..(n + 1) * rows],
            )?;
        }
        Ok(())
    }

    /// Computes batched transposed matrix-vector products `out[n] = matrix^T * xs[n]` for `count`
    /// flattened vectors (`xs.len() == count * rows`, `out.len() == count * cols`).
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
        for n in 0..count {
            self.matvec_transpose(
                matrix,
                rows,
                cols,
                &xs[n * rows..(n + 1) * rows],
                &mut out[n * cols..(n + 1) * cols],
            )?;
        }
        Ok(())
    }

    /// Accumulates batched outer products `dst += sum_{n=0..count} a[n] * b[n]^T` for flattened
    /// `a` (`count * rows`) and `b` (`count * cols`) into row-major `dst` (`rows * cols`).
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
        for n in 0..count {
            self.accumulate_outer(
                dst,
                &a[n * rows..(n + 1) * rows],
                &b[n * cols..(n + 1) * cols],
            )?;
        }
        Ok(())
    }

    /// Accumulates batched outer products into a resident backend buffer when available,
    /// deferring host readback until [`Self::flush_grad`] is called.
    fn batch_accumulate_outer_deferred(
        &self,
        dst: &mut [f32],
        a: &[f32],
        b: &[f32],
        rows: usize,
        cols: usize,
        count: usize,
    ) -> Result<()> {
        self.batch_accumulate_outer(dst, a, b, rows, cols, count)
    }

    /// Reads back and releases any deferred gradient buffer associated with `dst`.
    fn flush_grad(&self, _dst: &mut [f32]) -> Result<()> {
        Ok(())
    }

    /// Marks any backend-side cached weight buffers as stale after parameter updates.
    fn invalidate_cache(&self) {}
}
