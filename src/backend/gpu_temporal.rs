//! Single-dispatch VRAM temporal execution engine for `DiscreteGpu` backends.
//!
//! Eliminates tens of thousands of per-token PCIe `Maintain::Wait` round-trips per training
//! step by running full-sequence block-`F` forward and reverse scans inside reusable VRAM
//! storage buffers.

/// Borrowed slices for a single-dispatch full-sequence block-`F` forward layer scan.
pub struct TemporalForwardBatch<'a> {
    /// Half model dimension `d_h` (`<= 256` for shared workgroup memory).
    pub half_dim: usize,
    /// Low-rank bottleneck dimension `r` (`<= 256`).
    pub rank: usize,
    /// Maximum category slots `K_max`.
    pub k_max: usize,
    /// Affinity blending factor `lambda`.
    pub lambda: f32,
    /// Per-step slot energy decay factor.
    pub energy_decay: f32,
    /// Row-major `V_1` (`rank * half_dim`).
    pub v1: &'a [f32],
    /// Row-major `U_1` (`half_dim * rank`).
    pub u1: &'a [f32],
    /// Direct input weight `w_x` (`half_dim`).
    pub w_x: &'a [f32],
    /// Context weight `w_ctx` (`half_dim`).
    pub w_ctx: &'a [f32],
    /// Category retention vector `rho_c` (`half_dim`).
    pub rho_c: &'a [f32],
    /// Global retention vector `rho_g` (`half_dim`).
    pub rho_g: &'a [f32],
    /// Token lengths of each sequence in the batch.
    pub seq_lens: &'a [usize],
    /// Packed `[category, bitmask_lo, bitmask_hi]` triples (`total_tokens * 3`).
    pub token_senses: &'a [u32],
    /// Flattened `[x1 || x2]` inputs (`total_tokens * 2 * half_dim`).
    pub xs_flat: &'a [f32],
    /// Output flattened `y1` (`total_tokens * half_dim`), `z_ctx` (`total_tokens`),
    /// active weights (`total_tokens * 4`), and `evicted_energy` (`total_tokens`).
    pub out_f32: &'a mut [f32],
    /// Output quantized `ctx_i16`, `prev_g_i16`, `prev_slot_i16` (`3 * total_tokens * half_dim`),
    /// followed by 7-int trace metadata (`total_tokens * 7`).
    pub out_i32: &'a mut [i32],
}

/// Borrowed slices for a single-dispatch full-sequence block-`F` reverse layer scan.
pub struct TemporalBackwardBatch<'a> {
    /// Half model dimension `d_h` (`<= 256`).
    pub half_dim: usize,
    /// Low-rank bottleneck dimension `r` (`<= 256`).
    pub rank: usize,
    /// Number of sequences in the batch.
    pub batch_size: usize,
    /// Total tokens across all sequences in the batch.
    pub total_tokens: usize,
    /// Total `f32` elements needed in `d_state` across all sequences.
    pub total_dstate_elems: usize,
    /// Row-major `V_1` (`rank * half_dim`).
    pub v1: &'a [f32],
    /// Row-major `U_1` (`half_dim * rank`).
    pub u1: &'a [f32],
    /// Direct input weight `w_x` (`half_dim`).
    pub w_x: &'a [f32],
    /// Context weight `w_ctx` (`half_dim`).
    pub w_ctx: &'a [f32],
    /// Category retention vector `rho_c` (`half_dim`).
    pub rho_c: &'a [f32],
    /// Global retention vector `rho_g` (`half_dim`).
    pub rho_g: &'a [f32],
    /// Packed sequence descriptors (`batch_size * 4`), `prev_g_i16`, `prev_slot_i16`,
    /// and 7-int trace metadata.
    pub meta_and_trace_i32: &'a [i32],
    /// Packed forward tensors (`x2_all`, `ctx_hat_all`, `z_all`, `pre_f`, `hidden_f`,
    /// `y1_all`, `dy1_all`, `dy2_all`, `d_y1_from_g_all`, `z_ctx`, `w_val`, `evicted_energy`).
    pub fwd_f32: &'a [f32],
    /// Output reconstructed `prev_xs` (`total_tokens * 2 * half_dim`) followed by
    /// `prev_dys` (`total_tokens * 2 * half_dim`).
    pub out_prev_x_and_dy: &'a mut [f32],
    /// Accumulated `V_1` gradient (`rank * half_dim`).
    pub d_v1: &'a mut [f32],
    /// Accumulated `U_1` gradient (`half_dim * rank`).
    pub d_u1: &'a mut [f32],
    /// Accumulated `w_x` gradient (`half_dim`).
    pub d_wx: &'a mut [f32],
    /// Accumulated `w_ctx` gradient (`half_dim`).
    pub d_wctx: &'a mut [f32],
    /// Accumulated `rho_c` gradient (`half_dim`).
    pub d_rho_c: &'a mut [f32],
    /// Accumulated `rho_g` gradient (`half_dim`).
    pub d_rho_g: &'a mut [f32],
}

#[cfg(feature = "wgpu")]
pub(crate) mod imp {
    use std::sync::Mutex;

    use bytemuck::{Pod, Zeroable};

    use super::{TemporalBackwardBatch, TemporalForwardBatch};
    use crate::backend::gpu_dispatch::{
        bgl_storage, bgl_uniform, build_pipeline, create_staging, create_storage_in,
        create_storage_out, encode_compute_pass, readback_staging_bytes,
    };
    use crate::backend::gpu_temporal_shaders::{
        WGSL_TEMPORAL_BACKWARD_F, WGSL_TEMPORAL_FORWARD_F,
    };
    use crate::error::{AxonError, ErrorCode, Result};

    #[repr(C)]
    #[derive(Copy, Clone, Pod, Zeroable)]
    struct Uniform8U32 {
        v: [u32; 8],
    }

    struct TemporalPool {
        uniform_buf: wgpu::Buffer,
        weights_buf: wgpu::Buffer,
        weights_cap: u64,
        meta_buf: wgpu::Buffer,
        meta_cap: u64,
        in_buf: wgpu::Buffer,
        in_cap: u64,
        scratch_buf: wgpu::Buffer,
        scratch_cap: u64,
        out1_buf: wgpu::Buffer,
        staging1_buf: wgpu::Buffer,
        out1_cap: u64,
        out2_buf: wgpu::Buffer,
        staging2_buf: wgpu::Buffer,
        out2_cap: u64,
    }

    pub(crate) struct TemporalEngine {
        bgl: wgpu::BindGroupLayout,
        fwd_pipe: wgpu::ComputePipeline,
        bwd_pipe: wgpu::ComputePipeline,
        pool: Mutex<Option<TemporalPool>>,
    }

    impl TemporalEngine {
        pub(crate) fn new(device: &wgpu::Device) -> Self {
            let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("axonr_temporal_bgl"),
                entries: &[
                    bgl_uniform(0),
                    bgl_storage(1, true),
                    bgl_storage(2, true),
                    bgl_storage(3, true),
                    bgl_storage(4, false),
                    bgl_storage(5, false),
                    bgl_storage(6, false),
                ],
            });
            let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("axonr_temporal_pl"),
                bind_group_layouts: &[&bgl],
                push_constant_ranges: &[],
            });
            let fwd_pipe = build_pipeline(device, &pl, "temporal_fwd_f", WGSL_TEMPORAL_FORWARD_F);
            let bwd_pipe = build_pipeline(device, &pl, "temporal_bwd_f", WGSL_TEMPORAL_BACKWARD_F);
            Self {
                bgl,
                fwd_pipe,
                bwd_pipe,
                pool: Mutex::new(None),
            }
        }

        pub(crate) fn try_forward(
            &self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            max_storage_bytes: usize,
            job: TemporalForwardBatch<'_>,
        ) -> Result<bool> {
            let dh = job.half_dim;
            let rk = job.rank;
            let batch_size = job.seq_lens.len();
            if batch_size == 0 || dh == 0 || dh > 256 || rk == 0 || rk > 256 {
                return Ok(false);
            }

            let total_tokens: usize = job.seq_lens.iter().sum();
            if total_tokens == 0 {
                return Ok(false);
            }

            let mut weights = Vec::with_capacity(2 * dh * rk + 4 * dh);
            weights.extend_from_slice(job.v1);
            weights.extend_from_slice(job.u1);
            weights.extend_from_slice(job.w_x);
            weights.extend_from_slice(job.w_ctx);
            weights.extend_from_slice(job.rho_c);
            weights.extend_from_slice(job.rho_g);

            let slot_stride = 5 + 2 * dh;
            let mut meta = Vec::with_capacity(batch_size * 4 + job.token_senses.len());
            let mut tok_off = 0usize;
            let mut state_words = 0usize;
            for &slen in job.seq_lens {
                let slot_cap = job.k_max.min(slen).max(1);
                meta.push(tok_off as u32);
                meta.push(slen as u32);
                meta.push(state_words as u32);
                meta.push(slot_cap as u32);
                tok_off += slen;
                state_words += 2 * dh + slot_cap * slot_stride;
            }
            meta.extend_from_slice(job.token_senses);

            let w_bytes = (std::mem::size_of_val(weights.as_slice()) as u64).max(4);
            let m_bytes = (std::mem::size_of_val(meta.as_slice()) as u64).max(4);
            let in_bytes = (std::mem::size_of_val(job.xs_flat) as u64).max(4);
            let scr_bytes = ((state_words * std::mem::size_of::<u32>()) as u64).max(4);
            let o1_bytes = (std::mem::size_of_val(&*job.out_f32) as u64).max(4);
            let o2_bytes = (std::mem::size_of_val(&*job.out_i32) as u64).max(4);
            let max_b = max_storage_bytes as u64;
            if [w_bytes, m_bytes, in_bytes, scr_bytes, o1_bytes, o2_bytes]
                .into_iter()
                .any(|b| b > max_b)
            {
                return Ok(false);
            }

            let mut guard = self
                .pool
                .lock()
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
            let pool = ensure_pool(
                device, &mut guard, w_bytes, m_bytes, in_bytes, scr_bytes, o1_bytes, o2_bytes,
            );

            let uniform = Uniform8U32 {
                v: [
                    batch_size as u32,
                    dh as u32,
                    rk as u32,
                    total_tokens as u32,
                    job.lambda.to_bits(),
                    job.energy_decay.to_bits(),
                    0,
                    0,
                ],
            };
            queue.write_buffer(&pool.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            queue.write_buffer(&pool.weights_buf, 0, bytemuck::cast_slice(&weights));
            queue.write_buffer(&pool.meta_buf, 0, bytemuck::cast_slice(&meta));
            queue.write_buffer(&pool.in_buf, 0, bytemuck::cast_slice(job.xs_flat));

            let bg = create_bg_7(device, &self.bgl, pool);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("axonr_temporal_fwd_enc"),
            });
            encode_compute_pass(&mut encoder, &self.fwd_pipe, &bg, (batch_size as u32, 1, 1));
            encoder.copy_buffer_to_buffer(&pool.out1_buf, 0, &pool.staging1_buf, 0, o1_bytes);
            encoder.copy_buffer_to_buffer(&pool.out2_buf, 0, &pool.staging2_buf, 0, o2_bytes);
            queue.submit(Some(encoder.finish()));

            let res_f32 = readback_staging_bytes::<f32>(device, &pool.staging1_buf, o1_bytes)?;
            let res_i32 = readback_staging_bytes::<i32>(device, &pool.staging2_buf, o2_bytes)?;
            job.out_f32.copy_from_slice(&res_f32[..job.out_f32.len()]);
            job.out_i32.copy_from_slice(&res_i32[..job.out_i32.len()]);
            Ok(true)
        }

        pub(crate) fn try_backward(
            &self,
            device: &wgpu::Device,
            queue: &wgpu::Queue,
            max_storage_bytes: usize,
            job: TemporalBackwardBatch<'_>,
        ) -> Result<bool> {
            let dh = job.half_dim;
            let rk = job.rank;
            let batch_size = job.batch_size;
            if batch_size == 0 || dh == 0 || dh > 256 || rk == 0 || rk > 256 || job.total_tokens == 0
            {
                return Ok(false);
            }

            let grad_stride = 2 * dh * rk + 4 * dh;
            let mut weights = Vec::with_capacity(grad_stride);
            weights.extend_from_slice(job.v1);
            weights.extend_from_slice(job.u1);
            weights.extend_from_slice(job.w_x);
            weights.extend_from_slice(job.w_ctx);
            weights.extend_from_slice(job.rho_c);
            weights.extend_from_slice(job.rho_g);

            let seq_grads_len = batch_size * grad_stride;
            let w_bytes = (std::mem::size_of_val(weights.as_slice()) as u64).max(4);
            let m_bytes = (std::mem::size_of_val(job.meta_and_trace_i32) as u64).max(4);
            let in_bytes = (std::mem::size_of_val(job.fwd_f32) as u64).max(4);
            let scr_bytes = ((job.total_dstate_elems * std::mem::size_of::<f32>()) as u64).max(4);
            let o1_bytes = (std::mem::size_of_val(&*job.out_prev_x_and_dy) as u64).max(4);
            let o2_bytes = ((seq_grads_len * std::mem::size_of::<f32>()) as u64).max(4);
            let max_b = max_storage_bytes as u64;
            if [w_bytes, m_bytes, in_bytes, scr_bytes, o1_bytes, o2_bytes]
                .into_iter()
                .any(|b| b > max_b)
            {
                return Ok(false);
            }

            let mut guard = self
                .pool
                .lock()
                .map_err(|_| AxonError::new(ErrorCode::BackendExecutionFailed))?;
            let pool = ensure_pool(
                device, &mut guard, w_bytes, m_bytes, in_bytes, scr_bytes, o1_bytes, o2_bytes,
            );

            let uniform = Uniform8U32 {
                v: [
                    batch_size as u32,
                    dh as u32,
                    rk as u32,
                    job.total_tokens as u32,
                    0,
                    0,
                    0,
                    0,
                ],
            };
            queue.write_buffer(&pool.uniform_buf, 0, bytemuck::bytes_of(&uniform));
            queue.write_buffer(&pool.weights_buf, 0, bytemuck::cast_slice(&weights));
            queue.write_buffer(
                &pool.meta_buf,
                0,
                bytemuck::cast_slice(job.meta_and_trace_i32),
            );
            queue.write_buffer(&pool.in_buf, 0, bytemuck::cast_slice(job.fwd_f32));

            let bg = create_bg_7(device, &self.bgl, pool);
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("axonr_temporal_bwd_enc"),
            });
            encode_compute_pass(&mut encoder, &self.bwd_pipe, &bg, (batch_size as u32, 1, 1));
            encoder.copy_buffer_to_buffer(&pool.out1_buf, 0, &pool.staging1_buf, 0, o1_bytes);
            encoder.copy_buffer_to_buffer(&pool.out2_buf, 0, &pool.staging2_buf, 0, o2_bytes);
            queue.submit(Some(encoder.finish()));

            let res_x_dy = readback_staging_bytes::<f32>(device, &pool.staging1_buf, o1_bytes)?;
            let res_grads = readback_staging_bytes::<f32>(device, &pool.staging2_buf, o2_bytes)?;
            job.out_prev_x_and_dy
                .copy_from_slice(&res_x_dy[..job.out_prev_x_and_dy.len()]);

            let mat = dh * rk;
            for s in 0..batch_size {
                let gb = s * grad_stride;
                let dv1 = &res_grads[gb..gb + mat];
                let du1 = &res_grads[gb + mat..gb + 2 * mat];
                let dwx = &res_grads[gb + 2 * mat..gb + 2 * mat + dh];
                let dwctx = &res_grads[gb + 2 * mat + dh..gb + 2 * mat + 2 * dh];
                let drhoc = &res_grads[gb + 2 * mat + 2 * dh..gb + 2 * mat + 3 * dh];
                let drhog = &res_grads[gb + 2 * mat + 3 * dh..gb + 2 * mat + 4 * dh];

                for (d, &v) in job.d_v1.iter_mut().zip(dv1.iter()) {
                    *d += v;
                }
                for (d, &v) in job.d_u1.iter_mut().zip(du1.iter()) {
                    *d += v;
                }
                for (d, &v) in job.d_wx.iter_mut().zip(dwx.iter()) {
                    *d += v;
                }
                for (d, &v) in job.d_wctx.iter_mut().zip(dwctx.iter()) {
                    *d += v;
                }
                for (d, &v) in job.d_rho_c.iter_mut().zip(drhoc.iter()) {
                    *d += v;
                }
                for (d, &v) in job.d_rho_g.iter_mut().zip(drhog.iter()) {
                    *d += v;
                }
            }
            Ok(true)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn ensure_pool<'a>(
        device: &wgpu::Device,
        slot: &'a mut Option<TemporalPool>,
        w_len: u64,
        m_len: u64,
        in_len: u64,
        scr_len: u64,
        o1_len: u64,
        o2_len: u64,
    ) -> &'a mut TemporalPool {
        let pool = slot.get_or_insert_with(|| TemporalPool {
            uniform_buf: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("axonr_temp_uniform"),
                size: std::mem::size_of::<Uniform8U32>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            weights_buf: create_storage_in(device, "axonr_temp_w", w_len),
            weights_cap: w_len,
            meta_buf: create_storage_in(device, "axonr_temp_meta", m_len),
            meta_cap: m_len,
            in_buf: create_storage_in(device, "axonr_temp_in", in_len),
            in_cap: in_len,
            scratch_buf: create_storage_out(device, "axonr_temp_scr", scr_len),
            scratch_cap: scr_len,
            out1_buf: create_storage_out(device, "axonr_temp_o1", o1_len),
            staging1_buf: create_staging(device, "axonr_temp_st1", o1_len),
            out1_cap: o1_len,
            out2_buf: create_storage_out(device, "axonr_temp_o2", o2_len),
            staging2_buf: create_staging(device, "axonr_temp_st2", o2_len),
            out2_cap: o2_len,
        });

        if w_len > pool.weights_cap {
            pool.weights_buf = create_storage_in(device, "axonr_temp_w", w_len);
            pool.weights_cap = w_len;
        }
        if m_len > pool.meta_cap {
            pool.meta_buf = create_storage_in(device, "axonr_temp_meta", m_len);
            pool.meta_cap = m_len;
        }
        if in_len > pool.in_cap {
            pool.in_buf = create_storage_in(device, "axonr_temp_in", in_len);
            pool.in_cap = in_len;
        }
        if scr_len > pool.scratch_cap {
            pool.scratch_buf = create_storage_out(device, "axonr_temp_scr", scr_len);
            pool.scratch_cap = scr_len;
        }
        if o1_len > pool.out1_cap {
            pool.out1_buf = create_storage_out(device, "axonr_temp_o1", o1_len);
            pool.staging1_buf = create_staging(device, "axonr_temp_st1", o1_len);
            pool.out1_cap = o1_len;
        }
        if o2_len > pool.out2_cap {
            pool.out2_buf = create_storage_out(device, "axonr_temp_o2", o2_len);
            pool.staging2_buf = create_staging(device, "axonr_temp_st2", o2_len);
            pool.out2_cap = o2_len;
        }
        pool
    }

    fn create_bg_7(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        pool: &TemporalPool,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("axonr_temp_bg7"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pool.uniform_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: pool.weights_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pool.meta_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: pool.in_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: pool.scratch_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: pool.out1_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: pool.out2_buf.as_entire_binding(),
                },
            ],
        })
    }
}
