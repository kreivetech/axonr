//! Portable GPU and integrated GPU (iGPU) backend using `wgpu` compute shaders
//! (Vulkan, Metal, and DX12).
//!
//! Adapted from Kreive Tech's `infercraft` `wgpu` runtime pattern (hardware adapter
//! selection rejecting software CPU fallbacks, adapter limit introspection, and
//! reusable scratch buffers) wired directly to `axonr`'s own WGSL compute kernels.
//!
//! Enable with `features = ["igpu"]` or `features = ["wgpu"]`. When compiled with default
//! zero-dependency features, [`GpuBackend::try_new`] cleanly returns
//! [`ErrorCode::BackendUnavailable`] (`[ERR-0700001]`).

use crate::backend::{BackendCapabilities, ComputeBackend, DeviceKind};
use crate::error::{AxonError, ErrorCode, Result};

/// Portable WGSL compute shader for row-major `out = matrix * x`.
pub const WGSL_MATVEC: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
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

/// Portable WGSL compute shader for transposed `out = matrix^T * x`.
pub const WGSL_MATVEC_TRANSPOSE: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> matrix: array<f32>;
@group(0) @binding(2) var<storage, read> x: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col = gid.x;
    if (col >= dims.cols) {
        return;
    }
    var acc: f32 = 0.0;
    for (var i: u32 = 0u; i < dims.rows; i = i + 1u) {
        acc = acc + matrix[i * dims.cols + col] * x[i];
    }
    out[col] = acc;
}
"#;

/// Portable WGSL compute shader for outer product accumulation `dst += a * b^T`.
pub const WGSL_OUTER_ACC: &str = r#"
struct Dims {
    rows: u32,
    cols: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dims: Dims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let row = gid.y;
    let col = gid.x;
    if (row >= dims.rows || col >= dims.cols) {
        return;
    }
    let idx = row * dims.cols + col;
    dst[idx] = dst[idx] + a[row] * b[col];
}
"#;

/// Portable WGSL compute shader for 64-bit `AND + POPCNT` Jaccard batch scoring
/// using paired `u32` words (`lo`, `hi`) for universal iGPU compatibility.
pub const WGSL_BITMASK_JACCARD: &str = r#"
struct QueryMask {
    lo: u32,
    hi: u32,
    count: u32,
    _pad: u32,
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

/// Portable WGSL compute shader for exact per-channel linear scan `s_t = decay * s_{t-1} + in_t`
/// executing all `dim` channels in parallel across GPU/iGPU threads.
pub const WGSL_LINEAR_SCAN: &str = r#"
struct ScanDims {
    seq_len: u32,
    dim: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dims: ScanDims;
@group(0) @binding(1) var<storage, read> decay_and_init: array<f32>;
@group(0) @binding(2) var<storage, read> inputs: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ch = gid.x;
    if (ch >= dims.dim) {
        return;
    }
    let d = decay_and_init[ch];
    var state: f32 = decay_and_init[dims.dim + ch];
    for (var t: u32 = 0u; t < dims.seq_len; t = t + 1u) {
        let idx = t * dims.dim + ch;
        state = d * state + inputs[idx];
        out[idx] = state;
    }
}
"#;

/// Portable WGSL compute shader for batched `out[n] = matrix * xs[n]` over `count` vectors
/// using 16x16 workgroup shared-memory tiling.
pub const WGSL_BATCH_MATVEC: &str = r#"
struct BatchDims {
    rows: u32,
    cols: u32,
    count: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> dims: BatchDims;
@group(0) @binding(1) var<storage, read> matrix: array<f32>;
@group(0) @binding(2) var<storage, read> xs: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> tile_m: array<f32, 256>;
var<workgroup> tile_x: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.x;
    let n = gid.y;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < dims.cols; t = t + 16u) {
        let m_col = t + lid.y;
        var m_val: f32 = 0.0;
        if (row < dims.rows && m_col < dims.cols) {
            m_val = matrix[row * dims.cols + m_col];
        }
        tile_m[lid.x * 16u + lid.y] = m_val;

        let x_col = t + lid.x;
        var x_val: f32 = 0.0;
        if (n < dims.count && x_col < dims.cols) {
            x_val = xs[n * dims.cols + x_col];
        }
        tile_x[lid.y * 16u + lid.x] = x_val;

        workgroupBarrier();
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = acc + tile_m[lid.x * 16u + k] * tile_x[lid.y * 16u + k];
        }
        workgroupBarrier();
    }
    if (row < dims.rows && n < dims.count) {
        out[n * dims.rows + row] = acc;
    }
}
"#;

/// Portable WGSL compute shader for batched `out[n] = matrix^T * xs[n]` over `count` vectors
/// using 16x16 workgroup shared-memory tiling.
pub const WGSL_BATCH_MATVEC_TRANSPOSE: &str = r#"
struct BatchDims {
    rows: u32,
    cols: u32,
    count: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> dims: BatchDims;
@group(0) @binding(1) var<storage, read> matrix: array<f32>;
@group(0) @binding(2) var<storage, read> xs: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;

var<workgroup> tile_m: array<f32, 256>;
var<workgroup> tile_x: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let col = gid.x;
    let n = gid.y;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < dims.rows; t = t + 16u) {
        let m_row = t + lid.y;
        var m_val: f32 = 0.0;
        if (m_row < dims.rows && col < dims.cols) {
            m_val = matrix[m_row * dims.cols + col];
        }
        tile_m[lid.y * 16u + lid.x] = m_val;

        let x_row = t + lid.x;
        var x_val: f32 = 0.0;
        if (n < dims.count && x_row < dims.rows) {
            x_val = xs[n * dims.rows + x_row];
        }
        tile_x[lid.y * 16u + lid.x] = x_val;

        workgroupBarrier();
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = acc + tile_m[k * 16u + lid.x] * tile_x[lid.y * 16u + k];
        }
        workgroupBarrier();
    }
    if (col < dims.cols && n < dims.count) {
        out[n * dims.cols + col] = acc;
    }
}
"#;

/// Portable WGSL compute shader for batched outer-product accumulation `dst += sum_n a[n] * b[n]^T`
/// using 16x16 workgroup shared-memory tiling.
pub const WGSL_BATCH_OUTER_ACC: &str = r#"
struct BatchDims {
    rows: u32,
    cols: u32,
    count: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> dims: BatchDims;
@group(0) @binding(1) var<storage, read> a: array<f32>;
@group(0) @binding(2) var<storage, read> b: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

var<workgroup> tile_a: array<f32, 256>;
var<workgroup> tile_b: array<f32, 256>;

@compute @workgroup_size(16, 16, 1)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = gid.y;
    let col = gid.x;
    var acc: f32 = 0.0;
    for (var t: u32 = 0u; t < dims.count; t = t + 16u) {
        let a_n = t + lid.x;
        var a_val: f32 = 0.0;
        if (a_n < dims.count && row < dims.rows) {
            a_val = a[a_n * dims.rows + row];
        }
        tile_a[lid.y * 16u + lid.x] = a_val;

        let b_n = t + lid.y;
        var b_val: f32 = 0.0;
        if (b_n < dims.count && col < dims.cols) {
            b_val = b[b_n * dims.cols + col];
        }
        tile_b[lid.y * 16u + lid.x] = b_val;

        workgroupBarrier();
        for (var k: u32 = 0u; k < 16u; k = k + 1u) {
            acc = acc + tile_a[lid.y * 16u + k] * tile_b[k * 16u + lid.x];
        }
        workgroupBarrier();
    }
    if (row < dims.rows && col < dims.cols) {
        let idx = row * dims.cols + col;
        dst[idx] = dst[idx] + acc;
    }
}
"#;

#[cfg(feature = "wgpu")]
mod imp {
    use super::*;
    use crate::backend::gpu_cache::{GradCache, WeightCache};
    use bytemuck::{Pod, Zeroable};
    use std::sync::{Arc, Mutex, OnceLock};

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct Uniform4U32 {
        a: u32,
        b: u32,
        c: u32,
        d: u32,
    }

    struct ScratchPool {
        uniform_buf: wgpu::Buffer,
        in1_buf: wgpu::Buffer,
        in1_cap: u64,
        in2_buf: wgpu::Buffer,
        in2_cap: u64,
        out_buf: wgpu::Buffer,
        staging_buf: wgpu::Buffer,
        out_cap: u64,
    }

    struct WgpuInner {
        device: wgpu::Device,
        queue: wgpu::Queue,
        bgl_4: wgpu::BindGroupLayout,
        bgl_3: wgpu::BindGroupLayout,
        matvec_pipe: wgpu::ComputePipeline,
        matvec_t_pipe: wgpu::ComputePipeline,
        outer_pipe: wgpu::ComputePipeline,
        batch_matvec_pipe: wgpu::ComputePipeline,
        batch_matvec_t_pipe: wgpu::ComputePipeline,
        batch_outer_pipe: wgpu::ComputePipeline,
        jaccard_pipe: wgpu::ComputePipeline,
        scan_pipe: wgpu::ComputePipeline,
        adapter_name: String,
        is_integrated: bool,
        max_storage_bytes: usize,
        scratch: Mutex<Option<ScratchPool>>,
        weight_cache: Mutex<WeightCache>,
        grad_cache: Mutex<GradCache>,
    }

    static GLOBAL_GPU: OnceLock<Option<GpuBackend>> = OnceLock::new();

    /// Active portable GPU/iGPU compute backend powered by `wgpu` (Vulkan, Metal, DX12).
    #[derive(Clone)]
    pub struct GpuBackend {
        inner: Arc<WgpuInner>,
    }

    impl std::fmt::Debug for GpuBackend {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("GpuBackend")
                .field("adapter_name", &self.inner.adapter_name)
                .field("is_integrated", &self.inner.is_integrated)
                .field("max_storage_bytes", &self.inner.max_storage_bytes)
                .finish()
        }
    }

    impl GpuBackend {
        /// Returns a lazily initialized process-wide [`GpuBackend`] if a hardware
        /// discrete GPU or integrated GPU (iGPU) adapter is available.
        pub fn global() -> Option<Self> {
            GLOBAL_GPU
                .get_or_init(|| Self::try_new().ok())
                .clone()
        }

        /// Attempts to open a real hardware GPU or iGPU adapter via `wgpu`.
        ///
        /// Rejects software/CPU fallback adapters and returns [`ErrorCode::BackendUnavailable`]
        /// if no hardware GPU/iGPU is accessible.
        pub fn try_new() -> Result<Self> {
            let instance = wgpu::Instance::default();
            let adapter = pollster::block_on(instance.request_adapter(
                &wgpu::RequestAdapterOptions {
                    power_preference: wgpu::PowerPreference::HighPerformance,
                    compatible_surface: None,
                    force_fallback_adapter: false,
                },
            ))
            .ok_or_else(|| AxonError::new(ErrorCode::BackendUnavailable))?;

            let info = adapter.get_info();
            if info.device_type == wgpu::DeviceType::Cpu {
                return Err(AxonError::new(ErrorCode::BackendUnavailable));
            }

            let is_integrated = info.device_type == wgpu::DeviceType::IntegratedGpu;
            let (device, queue) = pollster::block_on(adapter.request_device(
                &wgpu::DeviceDescriptor {
                    label: Some("axonr-wgpu"),
                    required_features: wgpu::Features::empty(),
                    required_limits: adapter.limits(),
                    memory_hints: wgpu::MemoryHints::Performance,
                },
                None,
            ))
            .map_err(|_| AxonError::new(ErrorCode::BackendUnavailable))?;

            let limits = device.limits();
            let max_storage_bytes = (limits.max_storage_buffer_binding_size as u64)
                .min(limits.max_buffer_size) as usize;

            let bgl_4 = create_bgl_4(&device);
            let bgl_3 = create_bgl_3(&device);
            let pl_4 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("axonr_pl4"),
                bind_group_layouts: &[&bgl_4],
                push_constant_ranges: &[],
            });
            let pl_3 = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("axonr_pl3"),
                bind_group_layouts: &[&bgl_3],
                push_constant_ranges: &[],
            });

            let matvec_pipe = build_pipeline(&device, &pl_4, "matvec", WGSL_MATVEC);
            let matvec_t_pipe = build_pipeline(&device, &pl_4, "matvec_t", WGSL_MATVEC_TRANSPOSE);
            let outer_pipe = build_pipeline(&device, &pl_4, "outer_acc", WGSL_OUTER_ACC);
            let batch_matvec_pipe =
                build_pipeline(&device, &pl_4, "batch_matvec", WGSL_BATCH_MATVEC);
            let batch_matvec_t_pipe = build_pipeline(
                &device,
                &pl_4,
                "batch_matvec_t",
                WGSL_BATCH_MATVEC_TRANSPOSE,
            );
            let batch_outer_pipe =
                build_pipeline(&device, &pl_4, "batch_outer_acc", WGSL_BATCH_OUTER_ACC);
            let jaccard_pipe = build_pipeline(&device, &pl_3, "jaccard", WGSL_BITMASK_JACCARD);
            let scan_pipe = build_pipeline(&device, &pl_4, "linear_scan", WGSL_LINEAR_SCAN);

            Ok(Self {
                inner: Arc::new(WgpuInner {
                    device,
                    queue,
                    bgl_4,
                    bgl_3,
                    matvec_pipe,
                    matvec_t_pipe,
                    outer_pipe,
                    batch_matvec_pipe,
                    batch_matvec_t_pipe,
                    batch_outer_pipe,
                    jaccard_pipe,
                    scan_pipe,
                    adapter_name: info.name,
                    is_integrated,
                    max_storage_bytes,
                    scratch: Mutex::new(None),
                    weight_cache: Mutex::new(WeightCache::new(max_storage_bytes, is_integrated)),
                    grad_cache: Mutex::new(GradCache::new(max_storage_bytes, is_integrated)),
                }),
            })
        }

        /// Returns the active GPU or iGPU hardware adapter name.
        pub fn adapter_name(&self) -> &str {
            &self.inner.adapter_name
        }

        /// Returns `true` when running on an integrated GPU (UMA).
        pub fn is_integrated(&self) -> bool {
            self.inner.is_integrated
        }

        /// Returns the maximum single storage buffer binding size in bytes.
        pub fn max_storage_buffer_bytes(&self) -> usize {
            self.inner.max_storage_bytes
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_4(
            &self,
            pipeline: &wgpu::ComputePipeline,
            uniform: Uniform4U32,
            in1: &[u8],
            in2: &[u8],
            init_out: Option<&[u8]>,
            out_bytes: u64,
            wg: (u32, u32, u32),
        ) -> Result<Vec<f32>> {
            let max_b = self.inner.max_storage_bytes as u64;
            let in1_len = (in1.len() as u64).max(4);
            let in2_len = (in2.len() as u64).max(4);
            let out_len = out_bytes.max(4);
            if in1_len > max_b || in2_len > max_b || out_len > max_b {
                return Err(AxonError::new(ErrorCode::BackendExecutionFailed));
            }

            let mut guard = self
                .inner
                .scratch
                .lock()
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
            let pool = ensure_scratch(&self.inner.device, &mut guard, in1_len, in2_len, out_len);

            if !in1.is_empty() {
                self.inner.queue.write_buffer(&pool.in1_buf, 0, in1);
            }
            self.dispatch_4_pool(
                pipeline, uniform, None, in2, init_out, out_len, wg, pool,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_4_cached(
            &self,
            pipeline: &wgpu::ComputePipeline,
            uniform: Uniform4U32,
            matrix: &[f32],
            in2: &[u8],
            init_out: Option<&[u8]>,
            out_bytes: u64,
            wg: (u32, u32, u32),
        ) -> Result<Vec<f32>> {
            let max_b = self.inner.max_storage_bytes as u64;
            let in2_len = (in2.len() as u64).max(4);
            let out_len = out_bytes.max(4);
            if in2_len > max_b || out_len > max_b {
                return Err(AxonError::new(ErrorCode::BackendExecutionFailed));
            }

            let weight_buf = {
                let mut cache = self
                    .inner
                    .weight_cache
                    .lock()
                    .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
                cache.get_or_upload(&self.inner.device, &self.inner.queue, matrix)?
            };

            let mut guard = self
                .inner
                .scratch
                .lock()
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
            let pool = ensure_scratch(&self.inner.device, &mut guard, 4, in2_len, out_len);
            self.dispatch_4_pool(
                pipeline,
                uniform,
                Some(&weight_buf),
                in2,
                init_out,
                out_len,
                wg,
                pool,
            )
        }

        #[allow(clippy::too_many_arguments)]
        fn dispatch_4_pool(
            &self,
            pipeline: &wgpu::ComputePipeline,
            uniform: Uniform4U32,
            cached_in1: Option<&wgpu::Buffer>,
            in2: &[u8],
            init_out: Option<&[u8]>,
            out_len: u64,
            wg: (u32, u32, u32),
            pool: &ScratchPool,
        ) -> Result<Vec<f32>> {
            let in1_buf = cached_in1.unwrap_or(&pool.in1_buf);
            self.inner
                .queue
                .write_buffer(&pool.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            if !in2.is_empty() {
                self.inner.queue.write_buffer(&pool.in2_buf, 0, in2);
            }
            if let Some(seed_out) = init_out
                && !seed_out.is_empty()
            {
                self.inner.queue.write_buffer(&pool.out_buf, 0, seed_out);
            }

            let bg = self
                .inner
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("axonr_bg4"),
                    layout: &self.inner.bgl_4,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: pool.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: in1_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: pool.in2_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: pool.out_buf.as_entire_binding(),
                        },
                    ],
                });

            run_and_readback(&self.inner.device, &self.inner.queue, pipeline, &bg, pool, out_len, wg)
        }

        fn dispatch_3(
            &self,
            pipeline: &wgpu::ComputePipeline,
            uniform: Uniform4U32,
            in1: &[u8],
            out_bytes: u64,
            wg: (u32, u32, u32),
        ) -> Result<Vec<f32>> {
            let max_b = self.inner.max_storage_bytes as u64;
            let in1_len = (in1.len() as u64).max(4);
            let out_len = out_bytes.max(4);
            if in1_len > max_b || out_len > max_b {
                return Err(AxonError::new(ErrorCode::BackendExecutionFailed));
            }

            let mut guard = self
                .inner
                .scratch
                .lock()
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
            let pool = ensure_scratch(&self.inner.device, &mut guard, in1_len, 4, out_len);

            self.inner
                .queue
                .write_buffer(&pool.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            if !in1.is_empty() {
                self.inner.queue.write_buffer(&pool.in1_buf, 0, in1);
            }

            let bg = self
                .inner
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("axonr_bg3"),
                    layout: &self.inner.bgl_3,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: pool.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: pool.in1_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: pool.out_buf.as_entire_binding(),
                        },
                    ],
                });

            run_and_readback(&self.inner.device, &self.inner.queue, pipeline, &bg, pool, out_len, wg)
        }
    }

    impl ComputeBackend for GpuBackend {
        fn capabilities(&self) -> BackendCapabilities {
            BackendCapabilities {
                kind: DeviceKind::Gpu,
                name: if self.inner.is_integrated {
                    "axonr-igpu-wgpu"
                } else {
                    "axonr-gpu-wgpu"
                },
                max_threads: 64,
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
            if rows == 0 {
                return Ok(());
            }

            let uniform = Uniform4U32 {
                a: rows as u32,
                b: cols as u32,
                c: 0,
                d: 0,
            };
            let res = self.dispatch_4_cached(
                &self.inner.matvec_pipe,
                uniform,
                matrix,
                bytemuck::cast_slice(x),
                None,
                (rows * std::mem::size_of::<f32>()) as u64,
                ((rows as u32).div_ceil(64), 1, 1),
            )?;
            out.copy_from_slice(&res[..rows]);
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
            if cols == 0 {
                return Ok(());
            }

            let uniform = Uniform4U32 {
                a: rows as u32,
                b: cols as u32,
                c: 0,
                d: 0,
            };
            let res = self.dispatch_4_cached(
                &self.inner.matvec_t_pipe,
                uniform,
                matrix,
                bytemuck::cast_slice(x),
                None,
                (cols * std::mem::size_of::<f32>()) as u64,
                ((cols as u32).div_ceil(64), 1, 1),
            )?;
            out.copy_from_slice(&res[..cols]);
            Ok(())
        }

        fn accumulate_outer(&self, dst: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
            let rows = a.len();
            let cols = b.len();
            if dst.len() != rows.saturating_mul(cols) {
                return Err(AxonError::new(ErrorCode::DimensionMismatch));
            }
            if dst.is_empty() {
                return Ok(());
            }

            let uniform = Uniform4U32 {
                a: rows as u32,
                b: cols as u32,
                c: 0,
                d: 0,
            };
            let res = self.dispatch_4(
                &self.inner.outer_pipe,
                uniform,
                bytemuck::cast_slice(a),
                bytemuck::cast_slice(b),
                Some(bytemuck::cast_slice(dst)),
                std::mem::size_of_val(dst) as u64,
                ((cols as u32).div_ceil(16), (rows as u32).div_ceil(16), 1),
            )?;
            dst.copy_from_slice(&res[..dst.len()]);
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
            if candidates.is_empty() {
                return Ok(());
            }

            let mut pairs = Vec::with_capacity(candidates.len() * 2);
            for &c in candidates {
                pairs.push(c as u32);
                pairs.push((c >> 32) as u32);
            }

            let uniform = Uniform4U32 {
                a: query as u32,
                b: (query >> 32) as u32,
                c: candidates.len() as u32,
                d: 0,
            };
            let res = self.dispatch_3(
                &self.inner.jaccard_pipe,
                uniform,
                bytemuck::cast_slice(&pairs),
                (candidates.len() * std::mem::size_of::<f32>()) as u64,
                ((candidates.len() as u32).div_ceil(64), 1, 1),
            )?;
            out.copy_from_slice(&res[..candidates.len()]);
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

            let mut decay_and_init = Vec::with_capacity(dim * 2);
            decay_and_init.extend_from_slice(decay);
            decay_and_init.extend_from_slice(initial);

            let uniform = Uniform4U32 {
                a: seq_len as u32,
                b: dim as u32,
                c: 0,
                d: 0,
            };
            let res = self.dispatch_4(
                &self.inner.scan_pipe,
                uniform,
                bytemuck::cast_slice(&decay_and_init),
                bytemuck::cast_slice(inputs),
                None,
                std::mem::size_of_val(out) as u64,
                ((dim as u32).div_ceil(64), 1, 1),
            )?;
            out.copy_from_slice(&res[..out.len()]);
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

            let uniform = Uniform4U32 {
                a: rows as u32,
                b: cols as u32,
                c: count as u32,
                d: 0,
            };
            let res = self.dispatch_4_cached(
                &self.inner.batch_matvec_pipe,
                uniform,
                matrix,
                bytemuck::cast_slice(xs),
                None,
                std::mem::size_of_val(out) as u64,
                ((rows as u32).div_ceil(16), (count as u32).div_ceil(16), 1),
            )?;
            out.copy_from_slice(&res[..out.len()]);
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

            let uniform = Uniform4U32 {
                a: rows as u32,
                b: cols as u32,
                c: count as u32,
                d: 0,
            };
            let res = self.dispatch_4_cached(
                &self.inner.batch_matvec_t_pipe,
                uniform,
                matrix,
                bytemuck::cast_slice(xs),
                None,
                std::mem::size_of_val(out) as u64,
                ((cols as u32).div_ceil(16), (count as u32).div_ceil(16), 1),
            )?;
            out.copy_from_slice(&res[..out.len()]);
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

            let uniform = Uniform4U32 {
                a: rows as u32,
                b: cols as u32,
                c: count as u32,
                d: 0,
            };
            let res = self.dispatch_4(
                &self.inner.batch_outer_pipe,
                uniform,
                bytemuck::cast_slice(a),
                bytemuck::cast_slice(b),
                Some(bytemuck::cast_slice(dst)),
                std::mem::size_of_val(dst) as u64,
                ((cols as u32).div_ceil(16), (rows as u32).div_ceil(16), 1),
            )?;
            dst.copy_from_slice(&res[..dst.len()]);
            Ok(())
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
            if dst.len() != rows.saturating_mul(cols)
                || a.len() != count.saturating_mul(rows)
                || b.len() != count.saturating_mul(cols)
            {
                return Err(AxonError::new(ErrorCode::DimensionMismatch));
            }
            if count == 0 || dst.is_empty() {
                return Ok(());
            }

            let max_b = self.inner.max_storage_bytes as u64;
            let in1 = bytemuck::cast_slice(a);
            let in2 = bytemuck::cast_slice(b);
            let in1_len = (in1.len() as u64).max(4);
            let in2_len = (in2.len() as u64).max(4);
            let out_len = (std::mem::size_of_val(dst) as u64).max(4);
            if in1_len > max_b || in2_len > max_b || out_len > max_b {
                return Err(AxonError::new(ErrorCode::BackendExecutionFailed));
            }

            let out_buf = {
                let mut gcache = self
                    .inner
                    .grad_cache
                    .lock()
                    .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
                gcache.get_or_init(&self.inner.device, &self.inner.queue, dst)
            };
            let Some(out_buf) = out_buf else {
                return self.batch_accumulate_outer(dst, a, b, rows, cols, count);
            };

            let uniform = Uniform4U32 {
                a: rows as u32,
                b: cols as u32,
                c: count as u32,
                d: 0,
            };
            let wg = ((cols as u32).div_ceil(16), (rows as u32).div_ceil(16), 1);

            let mut guard = self
                .inner
                .scratch
                .lock()
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
            let pool = ensure_scratch(&self.inner.device, &mut guard, in1_len, in2_len, 4);
            self.inner
                .queue
                .write_buffer(&pool.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            if !in1.is_empty() {
                self.inner.queue.write_buffer(&pool.in1_buf, 0, in1);
            }
            if !in2.is_empty() {
                self.inner.queue.write_buffer(&pool.in2_buf, 0, in2);
            }

            let bg = self
                .inner
                .device
                .create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("axonr_bg4_deferred"),
                    layout: &self.inner.bgl_4,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: pool.uniform_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: pool.in1_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: pool.in2_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: out_buf.as_entire_binding(),
                        },
                    ],
                });

            let mut encoder = self
                .inner
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("axonr_encoder_deferred"),
                });
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("axonr_pass_deferred"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&self.inner.batch_outer_pipe);
                pass.set_bind_group(0, &bg, &[]);
                pass.dispatch_workgroups(wg.0, wg.1, wg.2);
            }
            self.inner.queue.submit(Some(encoder.finish()));
            Ok(())
        }

        fn flush_grad(&self, dst: &mut [f32]) -> Result<()> {
            let entry = {
                let mut gcache = self
                    .inner
                    .grad_cache
                    .lock()
                    .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
                gcache.take(dst)
            };
            let Some((buf, byte_len)) = entry else {
                return Ok(());
            };
            if dst.is_empty() {
                return Ok(());
            }

            let out_len = (byte_len as u64).max(4);
            let mut guard = self
                .inner
                .scratch
                .lock()
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
            let pool = ensure_scratch(&self.inner.device, &mut guard, 4, 4, out_len);

            let mut encoder = self
                .inner
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("axonr_flush_encoder"),
                });
            encoder.copy_buffer_to_buffer(&buf, 0, &pool.staging_buf, 0, out_len);
            self.inner.queue.submit(Some(encoder.finish()));

            let slice = pool.staging_buf.slice(0..out_len);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            self.inner.device.poll(wgpu::Maintain::Wait);
            rx.recv()
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;

            let data = slice.get_mapped_range();
            let result: &[f32] = bytemuck::cast_slice(&data);
            dst.copy_from_slice(&result[..dst.len()]);
            drop(data);
            pool.staging_buf.unmap();
            Ok(())
        }

        fn invalidate_cache(&self) {
            if let Ok(mut cache) = self.inner.weight_cache.lock() {
                cache.invalidate_all();
            }
        }
    }

    fn ensure_scratch<'a>(
        device: &wgpu::Device,
        slot: &'a mut Option<ScratchPool>,
        in1_len: u64,
        in2_len: u64,
        out_len: u64,
    ) -> &'a mut ScratchPool {
        let pool = slot.get_or_insert_with(|| ScratchPool {
            uniform_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("axonr_uniform"),
                size: std::mem::size_of::<Uniform4U32>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            in1_buf: create_storage_in(device, "axonr_in1", in1_len),
            in1_cap: in1_len,
            in2_buf: create_storage_in(device, "axonr_in2", in2_len),
            in2_cap: in2_len,
            out_buf: create_storage_out(device, "axonr_out", out_len),
            staging_buf: create_staging(device, "axonr_staging", out_len),
            out_cap: out_len,
        });

        if in1_len > pool.in1_cap {
            pool.in1_buf = create_storage_in(device, "axonr_in1", in1_len);
            pool.in1_cap = in1_len;
        }
        if in2_len > pool.in2_cap {
            pool.in2_buf = create_storage_in(device, "axonr_in2", in2_len);
            pool.in2_cap = in2_len;
        }
        if out_len > pool.out_cap {
            pool.out_buf = create_storage_out(device, "axonr_out", out_len);
            pool.staging_buf = create_staging(device, "axonr_staging", out_len);
            pool.out_cap = out_len;
        }

        pool
    }

    fn run_and_readback(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        pool: &ScratchPool,
        out_len: u64,
        wg: (u32, u32, u32),
    ) -> Result<Vec<f32>> {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("axonr_encoder"),
        });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("axonr_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(wg.0, wg.1, wg.2);
        }
        encoder.copy_buffer_to_buffer(&pool.out_buf, 0, &pool.staging_buf, 0, out_len);
        queue.submit(Some(encoder.finish()));

        let slice = pool.staging_buf.slice(0..out_len);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        device.poll(wgpu::Maintain::Wait);
        rx.recv()
            .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?
            .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;

        let data = slice.get_mapped_range();
        let result: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
        drop(data);
        pool.staging_buf.unmap();
        Ok(result)
    }

    fn create_storage_in(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_storage_out(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn create_staging(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    fn build_pipeline(
        device: &wgpu::Device,
        layout: &wgpu::PipelineLayout,
        label: &str,
        wgsl: &str,
    ) -> wgpu::ComputePipeline {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(wgsl.into()),
        });
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        })
    }

    fn create_bgl_4(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("axonr_bgl4"),
            entries: &[
                bgl_uniform(0),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
        })
    }

    fn create_bgl_3(device: &wgpu::Device) -> wgpu::BindGroupLayout {
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("axonr_bgl3"),
            entries: &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
        })
    }

    fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }
}

#[cfg(not(feature = "wgpu"))]
mod imp {
    use super::*;

    /// Handle for the portable GPU/iGPU compute backend (disabled in zero-dependency build).
    #[derive(Debug, Clone)]
    pub struct GpuBackend {
        _private: (),
    }

    impl GpuBackend {
        /// Returns `None` when compiled without `features = ["igpu"]` or `features = ["wgpu"]`.
        pub fn global() -> Option<Self> {
            None
        }

        /// Returns [`ErrorCode::BackendUnavailable`] when compiled without `wgpu`.
        pub fn try_new() -> Result<Self> {
            Err(AxonError::new(ErrorCode::BackendUnavailable))
        }

        /// Returns the static placeholder adapter label when GPU support is disabled.
        pub fn adapter_name(&self) -> &str {
            "unavailable"
        }

        /// Returns `false` when GPU support is disabled.
        pub fn is_integrated(&self) -> bool {
            false
        }

        /// Returns `0` when GPU support is disabled.
        pub fn max_storage_buffer_bytes(&self) -> usize {
            0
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
}

pub use imp::GpuBackend;

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(feature = "wgpu"))]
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

    #[cfg(feature = "wgpu")]
    #[test]
    fn wgpu_backend_matches_cpu_parity_when_hardware_adapter_is_present() {
        use crate::backend::CpuBackend;

        let Some(gpu) = GpuBackend::global() else {
            return;
        };
        let cpu = CpuBackend::single_thread();

        // 1. matvec parity
        let rows = 64;
        let cols = 80;
        let mat: Vec<f32> = (0..rows * cols).map(|i| ((i as f32) * 0.07).sin()).collect();
        let x: Vec<f32> = (0..cols).map(|j| ((j as f32) * 0.13).cos()).collect();
        let mut out_cpu = vec![0.0f32; rows];
        let mut out_gpu = vec![0.0f32; rows];
        cpu.matvec(&mat, rows, cols, &x, &mut out_cpu).expect("cpu");
        gpu.matvec(&mat, rows, cols, &x, &mut out_gpu).expect("gpu");
        for (a, b) in out_cpu.iter().zip(out_gpu.iter()) {
            assert!((a - b).abs() < 1e-4, "matvec parity: cpu={a} gpu={b}");
        }

        // 2. matvec_transpose parity
        let x_t: Vec<f32> = (0..rows).map(|i| ((i as f32) * 0.11).sin()).collect();
        let mut out_tc = vec![0.0f32; cols];
        let mut out_tg = vec![0.0f32; cols];
        cpu.matvec_transpose(&mat, rows, cols, &x_t, &mut out_tc)
            .expect("cpu t");
        gpu.matvec_transpose(&mat, rows, cols, &x_t, &mut out_tg)
            .expect("gpu t");
        for (a, b) in out_tc.iter().zip(out_tg.iter()) {
            assert!((a - b).abs() < 1e-4, "matvec_t parity: cpu={a} gpu={b}");
        }

        // 3. accumulate_outer parity
        let mut dst_c = vec![0.5f32; rows * cols];
        let mut dst_g = dst_c.clone();
        cpu.accumulate_outer(&mut dst_c, &x_t, &x).expect("cpu out");
        gpu.accumulate_outer(&mut dst_g, &x_t, &x).expect("gpu out");
        for (a, b) in dst_c.iter().zip(dst_g.iter()) {
            assert!((a - b).abs() < 1e-4, "outer parity: cpu={a} gpu={b}");
        }

        // 4. bitmask_jaccard_batch parity (including upper 32 bits)
        let query = 0xF00F_0000_AAAA_5555_u64;
        let cands = [
            0xF00F_0000_AAAA_5555_u64,
            0xF00F_0000_0000_0000_u64,
            0x0000_FFFF_0000_0000_u64,
            0u64,
        ];
        let mut jc_c = [0.0f32; 4];
        let mut jc_g = [0.0f32; 4];
        cpu.bitmask_jaccard_batch(query, &cands, &mut jc_c)
            .expect("cpu j");
        gpu.bitmask_jaccard_batch(query, &cands, &mut jc_g)
            .expect("gpu j");
        for (a, b) in jc_c.iter().zip(jc_g.iter()) {
            assert!((a - b).abs() < 1e-5, "jaccard parity: cpu={a} gpu={b}");
        }

        // 5. linear_prefix_scan parity
        let dim = 40;
        let seq = 16;
        let decay: Vec<f32> = (0..dim).map(|j| 0.7 + (j as f32) * 0.005).collect();
        let init: Vec<f32> = (0..dim).map(|j| (j as f32) * 0.02).collect();
        let inputs: Vec<f32> = (0..seq * dim).map(|i| ((i as f32) * 0.05).sin()).collect();
        let mut sc_c = vec![0.0f32; seq * dim];
        let mut sc_g = vec![0.0f32; seq * dim];
        cpu.linear_prefix_scan(&decay, &inputs, &init, &mut sc_c)
            .expect("cpu scan");
        gpu.linear_prefix_scan(&decay, &inputs, &init, &mut sc_g)
            .expect("gpu scan");
        for (a, b) in sc_c.iter().zip(sc_g.iter()) {
            assert!((a - b).abs() < 1e-4, "scan parity: cpu={a} gpu={b}");
        }
    }
}
