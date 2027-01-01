//! Compute backend abstractions separating dedicated VRAM GPUs (`DiscreteGpu`),
//! cooperative host CPU + integrated UMA GPUs (`CpuAndIgpu`), and pure CPU (`Cpu`).
//!
//! Defines the minimal set of low-level numerical primitives required across Phases 1 to 5
//! so the core engine stays independent of external ML frameworks or vendor-locked runtimes.

pub mod cpu;
pub mod gpu;
#[cfg(feature = "wgpu")]
mod gpu_cache;
#[cfg(feature = "wgpu")]
mod gpu_dispatch;
pub mod gpu_shaders;
pub mod gpu_temporal;
pub mod gpu_temporal_shaders;
pub mod hardware;

use crate::error::{AxonError, ErrorCode, Result};

pub use cpu::CpuBackend;
pub use gpu::GpuBackend;
pub use gpu_temporal::{TemporalBackwardBatch, TemporalForwardBatch};
pub use hardware::{
    ExecutionEnvironment, GpuInfo, GpuKind, HardwareDetector, HardwareInfo, IGPU_DISPATCH_MIN_OPS,
    classify_environment, resolve_thread_count,
};

/// Runtime-selected compute backend explicitly separating dedicated GPUs, cooperative
/// CPU + integrated UMA GPUs, and calibrated multi-thread host CPU execution.
#[derive(Debug, Clone)]
pub enum ActiveBackend {
    /// Dedicated GPU with independent VRAM (maximizes VRAM residency and temporal fusion).
    DiscreteGpu(GpuBackend),
    /// Cooperative host CPU + integrated GPU sharing unified host memory (UMA).
    CpuAndIgpu {
        /// Integrated GPU backend used for heavy parallel batch dispatches.
        igpu: GpuBackend,
        /// Multi-threaded host CPU backend used for low-latency micro-steps.
        cpu: CpuBackend,
    },
    /// Native multi-threaded host CPU backend.
    Cpu(CpuBackend),
}

impl ActiveBackend {
    /// Automatically detects host hardware and selects [`Self::DiscreteGpu`],
    /// [`Self::CpuAndIgpu`], or [`Self::Cpu`].
    pub fn auto_detect() -> Self {
        let hw = HardwareDetector::new().detect_system();
        Self::from_hardware(&hw, hw.recommended_threads)
    }

    /// Selects the optimal backend for `hw` using `cpu_threads` worker threads on CPU paths.
    pub fn from_hardware(hw: &HardwareInfo, cpu_threads: usize) -> Self {
        let threads = cpu_threads.max(1);
        if let Some(gpu) = GpuBackend::global() {
            if !gpu.is_integrated() {
                return Self::DiscreteGpu(gpu);
            }
            if hw.ram_total_mb >= 3500 {
                return Self::CpuAndIgpu {
                    igpu: gpu,
                    cpu: CpuBackend::new(threads),
                };
            }
        }
        Self::Cpu(CpuBackend::new(threads))
    }

    /// Returns the classified [`ExecutionEnvironment`] of this active backend.
    pub const fn environment(&self) -> ExecutionEnvironment {
        match self {
            Self::DiscreteGpu(_) => ExecutionEnvironment::DiscreteGpu,
            Self::CpuAndIgpu { .. } => ExecutionEnvironment::CpuAndIgpu,
            Self::Cpu(_) => ExecutionEnvironment::CpuOnly,
        }
    }
}

impl ComputeBackend for ActiveBackend {
    fn capabilities(&self) -> BackendCapabilities {
        match self {
            Self::DiscreteGpu(gpu) => gpu.capabilities(),
            Self::CpuAndIgpu { igpu, .. } => igpu.capabilities(),
            Self::Cpu(cpu) => cpu.capabilities(),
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
            Self::DiscreteGpu(gpu) => gpu.matvec(matrix, rows, cols, x, out),
            Self::CpuAndIgpu { igpu, cpu } => {
                if rows.saturating_mul(cols) >= IGPU_DISPATCH_MIN_OPS {
                    igpu.matvec(matrix, rows, cols, x, out)
                } else {
                    cpu.matvec(matrix, rows, cols, x, out)
                }
            }
            Self::Cpu(cpu) => cpu.matvec(matrix, rows, cols, x, out),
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
            Self::DiscreteGpu(gpu) => gpu.matvec_transpose(matrix, rows, cols, x, out),
            Self::CpuAndIgpu { igpu, cpu } => {
                if rows.saturating_mul(cols) >= IGPU_DISPATCH_MIN_OPS {
                    igpu.matvec_transpose(matrix, rows, cols, x, out)
                } else {
                    cpu.matvec_transpose(matrix, rows, cols, x, out)
                }
            }
            Self::Cpu(cpu) => cpu.matvec_transpose(matrix, rows, cols, x, out),
        }
    }

    fn accumulate_outer(&self, dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
        match self {
            Self::DiscreteGpu(gpu) => gpu.accumulate_outer(dst, a, b),
            Self::CpuAndIgpu { igpu, cpu } => {
                if dst.len() >= IGPU_DISPATCH_MIN_OPS {
                    igpu.accumulate_outer(dst, a, b)
                } else {
                    cpu.accumulate_outer(dst, a, b)
                }
            }
            Self::Cpu(cpu) => cpu.accumulate_outer(dst, a, b),
        }
    }

    fn bitmask_jaccard_batch(
        &self,
        query: u64,
        candidates: &[u64],
        out: &mut [f32],
    ) -> Result<()> {
        match self {
            Self::DiscreteGpu(gpu) => gpu.bitmask_jaccard_batch(query, candidates, out),
            Self::CpuAndIgpu { igpu, cpu } => {
                if candidates.len() >= 2048 {
                    igpu.bitmask_jaccard_batch(query, candidates, out)
                } else {
                    cpu.bitmask_jaccard_batch(query, candidates, out)
                }
            }
            Self::Cpu(cpu) => cpu.bitmask_jaccard_batch(query, candidates, out),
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
            Self::DiscreteGpu(gpu) => gpu.linear_prefix_scan(decay, inputs, initial, out),
            Self::CpuAndIgpu { igpu, cpu } => {
                if inputs.len() >= IGPU_DISPATCH_MIN_OPS {
                    igpu.linear_prefix_scan(decay, inputs, initial, out)
                } else {
                    cpu.linear_prefix_scan(decay, inputs, initial, out)
                }
            }
            Self::Cpu(cpu) => cpu.linear_prefix_scan(decay, inputs, initial, out),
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
            Self::DiscreteGpu(gpu) => gpu.batch_matvec(matrix, rows, cols, xs, count, out),
            Self::CpuAndIgpu { igpu, cpu } => {
                let ops = count.saturating_mul(rows).saturating_mul(cols);
                if ops >= IGPU_DISPATCH_MIN_OPS {
                    igpu.batch_matvec(matrix, rows, cols, xs, count, out)
                } else {
                    cpu.batch_matvec(matrix, rows, cols, xs, count, out)
                }
            }
            Self::Cpu(cpu) => cpu.batch_matvec(matrix, rows, cols, xs, count, out),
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
            Self::DiscreteGpu(gpu) => {
                gpu.batch_matvec_transpose(matrix, rows, cols, xs, count, out)
            }
            Self::CpuAndIgpu { igpu, cpu } => {
                let ops = count.saturating_mul(rows).saturating_mul(cols);
                if ops >= IGPU_DISPATCH_MIN_OPS {
                    igpu.batch_matvec_transpose(matrix, rows, cols, xs, count, out)
                } else {
                    cpu.batch_matvec_transpose(matrix, rows, cols, xs, count, out)
                }
            }
            Self::Cpu(cpu) => cpu.batch_matvec_transpose(matrix, rows, cols, xs, count, out),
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
            Self::DiscreteGpu(gpu) => gpu.batch_accumulate_outer(dst, a, b, rows, cols, count),
            Self::CpuAndIgpu { igpu, cpu } => {
                let ops = count.saturating_mul(rows).saturating_mul(cols);
                if ops >= IGPU_DISPATCH_MIN_OPS {
                    igpu.batch_accumulate_outer(dst, a, b, rows, cols, count)
                } else {
                    cpu.batch_accumulate_outer(dst, a, b, rows, cols, count)
                }
            }
            Self::Cpu(cpu) => cpu.batch_accumulate_outer(dst, a, b, rows, cols, count),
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
            Self::DiscreteGpu(gpu) => {
                gpu.batch_accumulate_outer_deferred(dst, a, b, rows, cols, count)
            }
            Self::CpuAndIgpu { igpu, cpu } => {
                let ops = count.saturating_mul(rows).saturating_mul(cols);
                if ops >= IGPU_DISPATCH_MIN_OPS {
                    igpu.batch_accumulate_outer_deferred(dst, a, b, rows, cols, count)
                } else {
                    cpu.batch_accumulate_outer(dst, a, b, rows, cols, count)
                }
            }
            Self::Cpu(cpu) => cpu.batch_accumulate_outer_deferred(dst, a, b, rows, cols, count),
        }
    }

    fn flush_grad(&self, dst: &mut [f32]) -> Result<()> {
        match self {
            Self::DiscreteGpu(gpu) => gpu.flush_grad(dst),
            Self::CpuAndIgpu { igpu, .. } => igpu.flush_grad(dst),
            Self::Cpu(cpu) => cpu.flush_grad(dst),
        }
    }

    fn invalidate_cache(&self) {
        match self {
            Self::DiscreteGpu(gpu) => gpu.invalidate_cache(),
            Self::CpuAndIgpu { igpu, .. } => igpu.invalidate_cache(),
            Self::Cpu(cpu) => cpu.invalidate_cache(),
        }
    }

    fn try_temporal_forward_f(&self, job: TemporalForwardBatch<'_>) -> Result<bool> {
        match self {
            Self::DiscreteGpu(gpu) => gpu.try_temporal_forward_f(job),
            Self::CpuAndIgpu { .. } | Self::Cpu(_) => Ok(false),
        }
    }

    fn try_temporal_backward_f(&self, job: TemporalBackwardBatch<'_>) -> Result<bool> {
        match self {
            Self::DiscreteGpu(gpu) => gpu.try_temporal_backward_f(job),
            Self::CpuAndIgpu { .. } | Self::Cpu(_) => Ok(false),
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

    /// Attempts a single-dispatch full-sequence block-`F` forward layer scan in VRAM.
    ///
    /// Returns `Ok(true)` when executed on dedicated GPU hardware, or `Ok(false)` when
    /// the caller should run the host/cooperative execution path.
    fn try_temporal_forward_f(&self, _job: TemporalForwardBatch<'_>) -> Result<bool> {
        Ok(false)
    }

    /// Attempts a single-dispatch full-sequence block-`F` reverse layer scan in VRAM.
    ///
    /// Returns `Ok(true)` when executed on dedicated GPU hardware, or `Ok(false)` when
    /// the caller should run the host/cooperative execution path.
    fn try_temporal_backward_f(&self, _job: TemporalBackwardBatch<'_>) -> Result<bool> {
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_backend_reports_matching_execution_environment() {
        let cpu = ActiveBackend::Cpu(CpuBackend::new(2));
        assert_eq!(cpu.environment(), ExecutionEnvironment::CpuOnly);

        if let Some(gpu) = GpuBackend::global() {
            let discrete = ActiveBackend::DiscreteGpu(gpu.clone());
            assert_eq!(discrete.environment(), ExecutionEnvironment::DiscreteGpu);

            let hybrid = ActiveBackend::CpuAndIgpu {
                igpu: gpu,
                cpu: CpuBackend::new(2),
            };
            assert_eq!(hybrid.environment(), ExecutionEnvironment::CpuAndIgpu);
        }
    }

    #[test]
    fn cpu_and_igpu_cooperative_dispatch_matches_cpu_across_thresholds() {
        let Some(gpu) = GpuBackend::global() else {
            return;
        };
        let cpu_ref = CpuBackend::single_thread();
        let hybrid = ActiveBackend::CpuAndIgpu {
            igpu: gpu,
            cpu: CpuBackend::new(2),
        };

        // 1. Sub-threshold micro batch (routed to host CPU on UMA)
        let rows = 32;
        let cols = 64;
        let small_cnt = 4; // 8,192 ops < IGPU_DISPATCH_MIN_OPS
        let mat: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.03).sin()).collect();
        let xs_small: Vec<f32> = (0..small_cnt * cols).map(|i| ((i as f32) * 0.07).cos()).collect();
        let mut out_ref = vec![0.0f32; small_cnt * rows];
        let mut out_hyb = vec![0.0f32; small_cnt * rows];
        cpu_ref
            .batch_matvec(&mat, rows, cols, &xs_small, small_cnt, &mut out_ref)
            .expect("cpu small");
        hybrid
            .batch_matvec(&mat, rows, cols, &xs_small, small_cnt, &mut out_hyb)
            .expect("hybrid small");
        for (a, b) in out_ref.iter().zip(out_hyb.iter()) {
            assert!((a - b).abs() < 1e-4, "small batch parity: {a} vs {b}");
        }

        // 2. Supra-threshold heavy batch (routed to iGPU shaders)
        let big_cnt = 32; // 65,536 ops >= IGPU_DISPATCH_MIN_OPS
        let xs_big: Vec<f32> = (0..big_cnt * cols).map(|i| ((i as f32) * 0.05).sin()).collect();
        let mut out_ref_big = vec![0.0f32; big_cnt * rows];
        let mut out_hyb_big = vec![0.0f32; big_cnt * rows];
        cpu_ref
            .batch_matvec(&mat, rows, cols, &xs_big, big_cnt, &mut out_ref_big)
            .expect("cpu big");
        hybrid
            .batch_matvec(&mat, rows, cols, &xs_big, big_cnt, &mut out_hyb_big)
            .expect("hybrid big");
        for (a, b) in out_ref_big.iter().zip(out_hyb_big.iter()) {
            assert!((a - b).abs() < 1e-4, "large batch parity: {a} vs {b}");
        }
    }
}
