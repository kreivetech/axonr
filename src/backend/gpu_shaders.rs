//! Portable WGSL compute shaders for `GpuBackend` matrix, Jaccard, and scan kernels.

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
