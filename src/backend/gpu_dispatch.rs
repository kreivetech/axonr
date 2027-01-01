//! Reusable `wgpu` scratch buffer management, bind-group construction, compute pass
//! encoding, and staging buffer readback helpers extracted from `gpu.rs`.

use bytemuck::{Pod, Zeroable};

use crate::error::{AxonError, ErrorCode, Result};

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
pub(crate) struct Uniform4U32 {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub d: u32,
}

pub(crate) struct ScratchPool {
    pub uniform_buf: wgpu::Buffer,
    pub in1_buf: wgpu::Buffer,
    pub in1_cap: u64,
    pub in2_buf: wgpu::Buffer,
    pub in2_cap: u64,
    pub out_buf: wgpu::Buffer,
    pub staging_buf: wgpu::Buffer,
    pub out_cap: u64,
}

pub(crate) fn ensure_scratch<'a>(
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

pub(crate) fn create_bind_group_4(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    pool: &ScratchPool,
    in1_buf: &wgpu::Buffer,
    out_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("axonr_bg4"),
        layout,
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
                resource: out_buf.as_entire_binding(),
            },
        ],
    })
}

pub(crate) fn encode_compute_pass(
    encoder: &mut wgpu::CommandEncoder,
    pipeline: &wgpu::ComputePipeline,
    bg: &wgpu::BindGroup,
    wg: (u32, u32, u32),
) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("axonr_pass"),
        timestamp_writes: None,
    });
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, bg, &[]);
    pass.dispatch_workgroups(wg.0, wg.1, wg.2);
}

pub(crate) fn readback_staging_bytes<T: Pod>(
    device: &wgpu::Device,
    staging_buf: &wgpu::Buffer,
    byte_len: u64,
) -> Result<Vec<T>> {
    let slice = staging_buf.slice(0..byte_len);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |res| {
        let _ = tx.send(res);
    });
    device.poll(wgpu::Maintain::Wait);
    rx.recv()
        .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?
        .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;

    let data = slice.get_mapped_range();
    let result: Vec<T> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    staging_buf.unmap();
    Ok(result)
}

pub(crate) fn readback_staging_slice(
    device: &wgpu::Device,
    pool: &ScratchPool,
    out_len: u64,
) -> Result<Vec<f32>> {
    readback_staging_bytes::<f32>(device, &pool.staging_buf, out_len)
}

pub(crate) fn run_and_readback(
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
    encode_compute_pass(&mut encoder, pipeline, bg, wg);
    encoder.copy_buffer_to_buffer(&pool.out_buf, 0, &pool.staging_buf, 0, out_len);
    queue.submit(Some(encoder.finish()));
    readback_staging_slice(device, pool, out_len)
}

pub(crate) fn create_storage_in(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(crate) fn create_storage_out(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_SRC
            | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(crate) fn create_staging(device: &wgpu::Device, label: &str, size: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

pub(crate) fn build_pipeline(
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

pub(crate) fn create_bgl_4(device: &wgpu::Device) -> wgpu::BindGroupLayout {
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

pub(crate) fn create_bgl_3(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("axonr_bgl3"),
        entries: &[bgl_uniform(0), bgl_storage(1, true), bgl_storage(2, false)],
    })
}

pub(crate) fn bgl_uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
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

pub(crate) fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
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
