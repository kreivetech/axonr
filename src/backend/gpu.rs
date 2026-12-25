//! Portable GPU and integrated GPU (iGPU) backend interface with WGSL compute shader
//! kernels for Vulkan, Metal, and DX12 targets.
//!
//! When built without an active GPU runtime feature, [`GpuBackend::try_new`] cleanly
//! returns [`ErrorCode::BackendUnavailable`] (`[ERR-0700001]`) with zero panics.

use crate::backend::{BackendCapabilities, ComputeBackend, DeviceKind};
use crate::error::{AxonError, ErrorCode, Result};

/// Portable WGSL compute shader kernel for row-major `matvec` on consumer GPUs and iGPUs.
pub const WGSL_MATVEC: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> matrix: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.x;
    if (row >= dims.rows) {
        return;
    }
    var acc: f32 = 0.0;
    let base = row * dims.cols;
    for (var j: u32 = 0u; j < dims.cols; j = j + 1u) {
        acc = acc + matrix[base + j] * x[j];
    }
    out[row] = acc;
}
"#;

/// Portable WGSL compute shader kernel for 64-bit `AND + POPCNT` Jaccard batch scoring
/// using paired `u32` words (`lo`, `hi`) for universal iGPU compatibility.
pub const WGSL_BITMASK_JACCARD: &str = r#"
struct QueryMask {
    lo: u32,
    hi: u32,
    count: u32,
};

@group(0) @binding(0) var<uniform> query: QueryMask;
@group(0) @binding(1) var<storage, read> candidates: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= query.count) {
        return;
    }
    let cand = candidates[idx];
    let inter_lo = query.lo & cand.x;
    let inter_hi = query.hi & cand.y;
    if ((inter_lo | inter_hi) == 0u) {
        let union_zero = ((query.lo | cand.x) | (query.hi | cand.y)) == 0u;
        out[idx] = select(0.0, 1.0, union_zero);
        return;
    }
    let inter_bits = countOneBits(inter_lo) + countOneBits(inter_hi);
    let union_bits = countOneBits(query.lo | cand.x) + countOneBits(query.hi | cand.y);
    out[idx] = f32(inter_bits) / f32(union_bits);
}
"#;

/// Handle for the portable GPU/iGPU compute backend.
#[derive(Debug, Clone)]
pub struct GpuBackend {
    _private: (),
}

impl GpuBackend {
    /// Attempts to initialize a portable GPU/iGPU device.
    ///
    /// Returns [`ErrorCode::BackendUnavailable`] in the zero-dependency default build until
    /// an optional `wgpu` feature is enabled.
    pub fn try_new() -> Result<Self> {
        Err(AxonError::new(ErrorCode::BackendUnavailable))
    }
}

impl ComputeBackend for GpuBackend {
    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities {
            kind: DeviceKind::Gpu,
            name: "axonr-gpu-wgsl",
            max_threads: 64,
            supports_popcnt: true,
            supports_parallel_scan: true,
        }
    }

    fn matvec(
        &self,
        _matrix: &[f32],
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Result<()> {
        Err(AxonError::new(ErrorCode::BackendUnavailable))
    }

    fn matvec_transpose(
        &self,
        _matrix: &[f32],
        _rows: usize,
        _cols: usize,
        _x: &[f32],
        _out: &mut [f32],
    ) -> Result<()> {
        Err(AxonError::new(ErrorCode::BackendUnavailable))
    }

    fn accumulate_outer(&self, _dst: &mut [f32], _a: &[f32], _b: &[f32]) -> Result<()> {
        Err(AxonError::new(ErrorCode::BackendUnavailable))
    }

    fn bitmask_jaccard_batch(
        &self,
        _query: u64,
        _candidates: &[u64],
        _out: &mut [f32],
    ) -> Result<()> {
        Err(AxonError::new(ErrorCode::BackendUnavailable))
    }

    fn linear_prefix_scan(
        &self,
        _decay: &[f32],
        _inputs: &[f32],
        _initial: &[f32],
        _out: &mut [f32],
    ) -> Result<()> {
        Err(AxonError::new(ErrorCode::BackendUnavailable))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_backend_returns_sanitized_unavailable_error_in_default_build() {
        let err = GpuBackend::try_new().expect_err("gpu disabled by default");
        assert_eq!(err, AxonError::new(ErrorCode::BackendUnavailable));
        assert_eq!(
            err.sanitized_message(),
            "[ERR-0700001] Requested compute backend is unavailable"
        );
        assert!(WGSL_MATVEC.contains("@compute"));
        assert!(WGSL_BITMASK_JACCARD.contains("countOneBits"));
    }
}
