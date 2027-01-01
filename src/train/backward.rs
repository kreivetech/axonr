//! Phase 5 backward engine: exact layer-by-layer reversal (`L -> 1`) paired with
//! exact full-sequence linear reverse scan (`T -> 1`, no temporal truncation).
//!
//! Implements Sections 5.2 and 5.3 of the `axonr` mathematical specification.

use crate::backend::{ComputeBackend, CpuBackend};
use crate::error::{AxonError, ErrorCode, Result};
use crate::layer::{LayerGrads, LayerStack, ReversibleLayer, SlotUpdateKind, StepTrace};
use crate::tensor::{dequantize_i16, dequantize_slice_i16};

type SingleLayerBackwardOutput = (Vec<Vec<f32>>, Vec<Vec<f32>>, LayerGrads);
/// Output of batched stack backward propagation: `(per_seq_d_xs, per_layer_grads)`.
pub type BatchStackBackwardOutput = (Vec<Vec<Vec<f32>>>, Vec<LayerGrads>);
type BatchLayerBackwardOutput = (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>, LayerGrads);

/// Runs exact backward propagation through all `L` reversible layers in `stack` on CPU.
pub fn backward_stack(
    stack: &LayerStack,
    final_ys: &[Vec<f32>],
    d_ys: &[Vec<f32>],
    layer_traces: &[Vec<StepTrace>],
    k_max: usize,
) -> Result<(Vec<Vec<f32>>, Vec<LayerGrads>)> {
    backward_stack_with_backend(
        stack,
        final_ys,
        d_ys,
        layer_traces,
        k_max,
        &CpuBackend::single_thread(),
    )
}

/// Runs exact backward propagation through all `L` reversible layers dispatching matrix
/// operations through `backend` (CPU, iGPU, or GPU).
///
/// Reconstructs each layer's inputs `x_t` from `final_ys` and quantized `ctx_i8`
/// without reading saved intermediate `x_t` activations, and propagates gradients
/// through the full sequence `T` using only `1 + K_max` L1-sized accumulators.
pub fn backward_stack_with_backend(
    stack: &LayerStack,
    final_ys: &[Vec<f32>],
    d_ys: &[Vec<f32>],
    layer_traces: &[Vec<StepTrace>],
    k_max: usize,
    backend: &dyn ComputeBackend,
) -> Result<(Vec<Vec<f32>>, Vec<LayerGrads>)> {
    let num_layers = stack.layers().len();
    if final_ys.is_empty() || d_ys.len() != final_ys.len() || layer_traces.len() != num_layers {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }

    let mut curr_ys = final_ys.to_vec();
    let mut curr_dys = d_ys.to_vec();
    let mut all_grads: Vec<Option<LayerGrads>> = vec![None; num_layers];

    for l in (0..num_layers).rev() {
        let layer = &stack.layers()[l];
        let traces = &layer_traces[l];
        if traces.len() != curr_ys.len() {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let (prev_xs, prev_dys, grads) =
            backward_single_layer(layer, &curr_ys, &curr_dys, traces, k_max, backend)?;

        validate_layer_grads_finite(&grads)?;
        all_grads[l] = Some(grads);
        curr_ys = prev_xs;
        curr_dys = prev_dys;
    }

    let mut ordered_grads = Vec::with_capacity(num_layers);
    for slot in all_grads {
        let g = slot.ok_or_else(|| AxonError::new(ErrorCode::ReversibleReconstructionFailed))?;
        ordered_grads.push(g);
    }

    Ok((curr_dys, ordered_grads))
}

/// Runs exact batched backward propagation across all `B` sequences in `batch_final_ys`
/// through all `L` reversible layers, batching `G` and `eval_f` across all tokens in the
/// batch and `backward_f` across active sequences at each reverse step `t`.
pub fn backward_stack_batch_with_backend(
    stack: &LayerStack,
    batch_final_ys: &[Vec<Vec<f32>>],
    batch_dys: &[Vec<Vec<f32>>],
    batch_layer_traces: &[Vec<Vec<StepTrace>>],
    k_max: usize,
    backend: &dyn ComputeBackend,
) -> Result<BatchStackBackwardOutput> {
    let batch_size = batch_final_ys.len();
    let num_layers = stack.layers().len();
    if batch_size == 0
        || batch_dys.len() != batch_size
        || batch_layer_traces.len() != batch_size
    {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }

    let mut curr_ys: Vec<Vec<Vec<f32>>> = batch_final_ys.to_vec();
    let mut curr_dys: Vec<Vec<Vec<f32>>> = batch_dys.to_vec();
    let mut all_grads: Vec<Option<LayerGrads>> = vec![None; num_layers];

    for l in (0..num_layers).rev() {
        let layer = &stack.layers()[l];
        let layer_traces: Vec<&[StepTrace]> = (0..batch_size)
            .map(|s| {
                if batch_layer_traces[s].len() != num_layers {
                    return Err(AxonError::new(ErrorCode::DimensionMismatch));
                }
                Ok(batch_layer_traces[s][l].as_slice())
            })
            .collect::<Result<Vec<_>>>()?;

        let (prev_xs, prev_dys, grads) = backward_batch_layer(
            layer,
            &curr_ys,
            &curr_dys,
            &layer_traces,
            k_max,
            backend,
        )?;
        validate_layer_grads_finite(&grads)?;
        all_grads[l] = Some(grads);
        curr_ys = prev_xs;
        curr_dys = prev_dys;
    }

    let mut ordered_grads = Vec::with_capacity(num_layers);
    for slot in all_grads {
        let g = slot.ok_or_else(|| AxonError::new(ErrorCode::ReversibleReconstructionFailed))?;
        ordered_grads.push(g);
    }

    Ok((curr_dys, ordered_grads))
}

fn backward_batch_layer(
    layer: &ReversibleLayer,
    batch_ys: &[Vec<Vec<f32>>],
    batch_dys: &[Vec<Vec<f32>>],
    batch_traces: &[&[StepTrace]],
    k_max: usize,
    backend: &dyn ComputeBackend,
) -> Result<BatchLayerBackwardOutput> {
    let batch_size = batch_ys.len();
    let half_dim = layer.half_dim();
    let model_dim = layer.model_dim();
    let rank = layer.rank();

    let mut max_len = 0usize;
    let mut total_tokens = 0usize;
    let mut seq_offsets = Vec::with_capacity(batch_size);
    for s in 0..batch_size {
        let seq_len = batch_ys[s].len();
        if seq_len == 0
            || batch_dys[s].len() != seq_len
            || batch_traces[s].len() != seq_len
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        seq_offsets.push(total_tokens);
        max_len = max_len.max(seq_len);
        total_tokens += seq_len;
    }

    let total_half = total_tokens * half_dim;
    let mut y1_all = Vec::with_capacity(total_half);
    let mut y2_all = Vec::with_capacity(total_half);
    let mut dy2_all = Vec::with_capacity(total_half);
    let mut ctx_hat_all = vec![0.0f32; total_half];

    let mut token_idx = 0usize;
    for s in 0..batch_size {
        for t in 0..batch_ys[s].len() {
            let y_t = &batch_ys[s][t];
            let dy_t = &batch_dys[s][t];
            if y_t.len() != model_dim
                || dy_t.len() != model_dim
                || batch_traces[s][t].ctx_i16.len() != half_dim
            {
                return Err(AxonError::new(ErrorCode::DimensionMismatch));
            }
            y1_all.extend_from_slice(&y_t[..half_dim]);
            y2_all.extend_from_slice(&y_t[half_dim..]);
            dy2_all.extend_from_slice(&dy_t[half_dim..]);
            dequantize_slice_i16(
                &batch_traces[s][t].ctx_i16,
                &mut ctx_hat_all[token_idx * half_dim..(token_idx + 1) * half_dim],
            )?;
            token_idx += 1;
        }
    }

    let mut grads = LayerGrads::zeros(half_dim, rank);
    let (g_out_all, pre_g, hidden_g) =
        layer.eval_g_batch_with_backend(&y1_all, total_tokens, backend)?;
    let d_y1_from_g_all = layer.backward_g_batch_with_cache(
        &y1_all,
        &dy2_all,
        &pre_g,
        &hidden_g,
        total_tokens,
        &mut grads,
        backend,
    )?;

    let mut x2_all = vec![0.0f32; total_half];
    for i in 0..total_half {
        x2_all[i] = y2_all[i] - g_out_all[i];
    }
    let (z_all, pre_f, hidden_f) =
        layer.eval_f_batch_with_backend(&x2_all, &ctx_hat_all, total_tokens, backend)?;

    if let Some((prev_xs, prev_dys)) =
        crate::layer::temporal_bridge::try_layer_temporal_backward(
            layer,
            batch_ys,
            batch_dys,
            batch_traces,
            &x2_all,
            &ctx_hat_all,
            &z_all,
            &pre_f,
            &hidden_f,
            &y1_all,
            &dy2_all,
            &d_y1_from_g_all,
            total_tokens,
            &mut grads,
            backend,
        )?
    {
        backend.flush_grad(&mut grads.d_u2)?;
        backend.flush_grad(&mut grads.d_v2)?;
        return Ok((prev_xs, prev_dys, grads));
    }

    let mut d_gs = vec![vec![0.0f32; half_dim]; batch_size];
    let mut d_slots: Vec<Vec<Vec<f32>>> = batch_traces
        .iter()
        .map(|traces| {
            let needed = crate::layer::temporal_bridge::max_slots_touched(traces).max(1);
            if needed > k_max {
                return Err(AxonError::new(ErrorCode::InvalidLayerState));
            }
            Ok(vec![vec![0.0f32; half_dim]; needed])
        })
        .collect::<Result<Vec<_>>>()?;
    let mut d_z_from_g = vec![0.0f32; half_dim];
    let mut d_z_from_m = vec![0.0f32; half_dim];

    let mut prev_xs: Vec<Vec<Vec<f32>>> = batch_ys
        .iter()
        .map(|ys| vec![Vec::new(); ys.len()])
        .collect();
    let mut prev_dys: Vec<Vec<Vec<f32>>> = batch_ys
        .iter()
        .map(|ys| vec![Vec::new(); ys.len()])
        .collect();

    let mut active_seqs = Vec::with_capacity(batch_size);
    let mut x2_step = Vec::with_capacity(batch_size * half_dim);
    let mut ctx_step = Vec::with_capacity(batch_size * half_dim);
    let mut df_step = Vec::with_capacity(batch_size * half_dim);
    let mut pre_f_step = Vec::with_capacity(batch_size * half_dim);
    let mut hidden_f_step = Vec::with_capacity(batch_size * rank);
    let mut tilde_dy1_step: Vec<Vec<f32>> = Vec::with_capacity(batch_size);

    for t in (0..max_len).rev() {
        active_seqs.clear();
        x2_step.clear();
        ctx_step.clear();
        df_step.clear();
        pre_f_step.clear();
        hidden_f_step.clear();
        tilde_dy1_step.clear();

        for s in 0..batch_size {
            if t >= batch_ys[s].len() {
                continue;
            }
            let flat_idx = seq_offsets[s] + t;
            let base = flat_idx * half_dim;
            let z_t = &z_all[base..base + half_dim];
            let trace = &batch_traces[s][t];

            reverse_state_write(
                layer,
                trace,
                z_t,
                &mut d_gs[s],
                &mut d_slots[s],
                &mut d_z_from_g,
                &mut d_z_from_m,
                &mut grads,
            )?;

            let dy1 = &batch_dys[s][t][..half_dim];
            let d_y1_from_g = &d_y1_from_g_all[base..base + half_dim];
            let mut ty1_vec = Vec::with_capacity(half_dim);
            for j in 0..half_dim {
                let ty1 = dy1[j] + d_y1_from_g[j];
                ty1_vec.push(ty1);
                df_step.push(ty1 + d_z_from_g[j] + d_z_from_m[j]);
            }

            active_seqs.push(s);
            x2_step.extend_from_slice(&x2_all[base..base + half_dim]);
            ctx_step.extend_from_slice(&ctx_hat_all[base..base + half_dim]);
            pre_f_step.extend_from_slice(&pre_f[base..base + half_dim]);
            hidden_f_step.extend_from_slice(&hidden_f[flat_idx * rank..(flat_idx + 1) * rank]);
            tilde_dy1_step.push(ty1_vec);
        }

        let active_count = active_seqs.len();
        let (d_x2_step, d_ctx_step) = layer.backward_f_batch_with_cache(
            &x2_step,
            &ctx_step,
            &df_step,
            &pre_f_step,
            &hidden_f_step,
            active_count,
            &mut grads,
            backend,
        )?;

        for (idx, &s) in active_seqs.iter().enumerate() {
            let flat_idx = seq_offsets[s] + t;
            let base_all = flat_idx * half_dim;
            let base_step = idx * half_dim;
            let trace = &batch_traces[s][t];

            reverse_context_read(
                trace,
                &d_ctx_step[base_step..base_step + half_dim],
                &mut d_gs[s],
                &mut d_slots[s],
            )?;

            let y1 = &y1_all[base_all..base_all + half_dim];
            let z_t = &z_all[base_all..base_all + half_dim];
            let x2_t = &x2_all[base_all..base_all + half_dim];
            let mut x_t = Vec::with_capacity(model_dim);
            for j in 0..half_dim {
                x_t.push(y1[j] - z_t[j]);
            }
            x_t.extend_from_slice(x2_t);

            let dy2 = &batch_dys[s][t][half_dim..];
            let mut dx_t = Vec::with_capacity(model_dim);
            dx_t.extend_from_slice(&tilde_dy1_step[idx]);
            for j in 0..half_dim {
                dx_t.push(dy2[j] + d_x2_step[base_step + j]);
            }

            prev_xs[s][t] = x_t;
            prev_dys[s][t] = dx_t;
        }
    }

    backend.flush_grad(&mut grads.d_u2)?;
    backend.flush_grad(&mut grads.d_v2)?;
    backend.flush_grad(&mut grads.d_u1)?;
    backend.flush_grad(&mut grads.d_v1)?;

    Ok((prev_xs, prev_dys, grads))
}

fn backward_single_layer(
    layer: &ReversibleLayer,
    ys: &[Vec<f32>],
    dys: &[Vec<f32>],
    traces: &[StepTrace],
    k_max: usize,
    backend: &dyn ComputeBackend,
) -> Result<SingleLayerBackwardOutput> {
    let seq_len = ys.len();
    let half_dim = layer.half_dim();
    let model_dim = layer.model_dim();

    let mut grads = LayerGrads::zeros(half_dim, layer.rank());
    let mut d_g = vec![0.0f32; half_dim];
    let needed_slots = crate::layer::temporal_bridge::max_slots_touched(traces).max(1);
    if needed_slots > k_max {
        return Err(AxonError::new(ErrorCode::InvalidLayerState));
    }
    let mut d_slots = vec![vec![0.0f32; half_dim]; needed_slots];

    let total_half = seq_len * half_dim;
    let mut y1_flat = Vec::with_capacity(total_half);
    let mut y2_flat = Vec::with_capacity(total_half);
    let mut dy2_flat = Vec::with_capacity(total_half);
    let mut ctx_hat_flat = vec![0.0f32; total_half];

    for t in 0..seq_len {
        let y_t = &ys[t];
        let dy_t = &dys[t];
        if y_t.len() != model_dim
            || dy_t.len() != model_dim
            || traces[t].ctx_i16.len() != half_dim
        {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }
        y1_flat.extend_from_slice(&y_t[..half_dim]);
        y2_flat.extend_from_slice(&y_t[half_dim..]);
        dy2_flat.extend_from_slice(&dy_t[half_dim..]);
        dequantize_slice_i16(
            &traces[t].ctx_i16,
            &mut ctx_hat_flat[t * half_dim..(t + 1) * half_dim],
        )?;
    }

    let (g_out_flat, pre_g, hidden_g) =
        layer.eval_g_batch_with_backend(&y1_flat, seq_len, backend)?;
    let d_y1_from_g_flat = layer.backward_g_batch_with_cache(
        &y1_flat,
        &dy2_flat,
        &pre_g,
        &hidden_g,
        seq_len,
        &mut grads,
        backend,
    )?;

    let mut x2_flat = vec![0.0f32; total_half];
    for i in 0..total_half {
        x2_flat[i] = y2_flat[i] - g_out_flat[i];
    }

    let (z_flat, pre_f, hidden_f) =
        layer.eval_f_batch_with_backend(&x2_flat, &ctx_hat_flat, seq_len, backend)?;

    let mut d_z_from_g = vec![0.0f32; half_dim];
    let mut d_z_from_m = vec![0.0f32; half_dim];
    let mut df_total = vec![0.0f32; half_dim];
    let mut prev_xs = vec![Vec::new(); seq_len];
    let mut prev_dys = vec![Vec::new(); seq_len];
    let rank = layer.rank();

    for t in (0..seq_len).rev() {
        let base = t * half_dim;
        let z_t = &z_flat[base..base + half_dim];
        let x2_t = &x2_flat[base..base + half_dim];
        let ctx_hat_t = &ctx_hat_flat[base..base + half_dim];
        let trace = &traces[t];

        reverse_state_write(
            layer,
            trace,
            z_t,
            &mut d_g,
            &mut d_slots,
            &mut d_z_from_g,
            &mut d_z_from_m,
            &mut grads,
        )?;

        let dy1 = &dys[t][..half_dim];
        let dy2 = &dys[t][half_dim..];
        let y1 = &y1_flat[base..base + half_dim];
        let d_y1_from_g = &d_y1_from_g_flat[base..base + half_dim];

        let mut tilde_dy1 = Vec::with_capacity(half_dim);
        for j in 0..half_dim {
            let ty1 = dy1[j] + d_y1_from_g[j];
            tilde_dy1.push(ty1);
            df_total[j] = ty1 + d_z_from_g[j] + d_z_from_m[j];
        }

        let (d_x2_from_f, d_ctx) = layer.backward_f_with_cache_step(
            x2_t,
            ctx_hat_t,
            &df_total,
            &pre_f[base..base + half_dim],
            &hidden_f[t * rank..(t + 1) * rank],
            &mut grads,
            backend,
        )?;
        reverse_context_read(trace, &d_ctx, &mut d_g, &mut d_slots)?;

        let mut x_t = Vec::with_capacity(model_dim);
        for j in 0..half_dim {
            x_t.push(y1[j] - z_t[j]);
        }
        x_t.extend_from_slice(x2_t);

        let mut dx_t = Vec::with_capacity(model_dim);
        dx_t.extend_from_slice(&tilde_dy1);
        for j in 0..half_dim {
            dx_t.push(dy2[j] + d_x2_from_f[j]);
        }

        prev_xs[t] = x_t;
        prev_dys[t] = dx_t;
    }

    backend.flush_grad(&mut grads.d_u2)?;
    backend.flush_grad(&mut grads.d_v2)?;

    Ok((prev_xs, prev_dys, grads))
}

#[allow(clippy::too_many_arguments)]
fn reverse_state_write(
    layer: &ReversibleLayer,
    trace: &StepTrace,
    z_t: &[f32],
    d_g: &mut [f32],
    d_slots: &mut [Vec<f32>],
    d_z_from_g: &mut [f32],
    d_z_from_m: &mut [f32],
    grads: &mut LayerGrads,
) -> Result<()> {
    let half_dim = layer.half_dim();

    match trace.slot_update {
        SlotUpdateKind::UpdatedExisting { slot_idx } => {
            if slot_idx >= d_slots.len() {
                return Err(AxonError::new(ErrorCode::InvalidLayerState));
            }
            let d_slot = &mut d_slots[slot_idx];
            for j in 0..half_dim {
                let dm = d_slot[j];
                let rc = layer.rho_c[j];
                d_z_from_m[j] = (1.0 - rc) * dm;
                let prev_m = dequantize_i16(trace.prev_slot_i16[j]);
                grads.d_rho_c[j] += dm * (prev_m - z_t[j]);
                d_slot[j] = rc * dm;
            }
        }
        SlotUpdateKind::AllocatedEmpty { slot_idx } => {
            if slot_idx >= d_slots.len() {
                return Err(AxonError::new(ErrorCode::InvalidLayerState));
            }
            let d_slot = &mut d_slots[slot_idx];
            d_z_from_m.copy_from_slice(d_slot);
            d_slot.fill(0.0);
        }
        SlotUpdateKind::EvictedAndAbsorbed {
            slot_idx,
            evicted_energy,
        } => {
            if slot_idx >= d_slots.len() {
                return Err(AxonError::new(ErrorCode::InvalidLayerState));
            }
            let d_slot = &mut d_slots[slot_idx];
            d_z_from_m.copy_from_slice(d_slot);
            for j in 0..half_dim {
                d_slot[j] = evicted_energy * d_g[j];
            }
        }
    }

    for j in 0..half_dim {
        let dg = d_g[j];
        let rg = layer.rho_g[j];
        d_z_from_g[j] = (1.0 - rg) * dg;
        let prev_g = dequantize_i16(trace.prev_g_i16[j]);
        grads.d_rho_g[j] += dg * (prev_g - z_t[j]);
        d_g[j] = rg * dg;
    }

    Ok(())
}

fn reverse_context_read(
    trace: &StepTrace,
    d_ctx: &[f32],
    d_g: &mut [f32],
    d_slots: &mut [Vec<f32>],
) -> Result<()> {
    if trace.z_ctx <= 0.0 || !trace.z_ctx.is_finite() {
        return Err(AxonError::new(ErrorCode::InvalidLayerState));
    }

    let inv_z = 1.0 / trace.z_ctx;
    for j in 0..d_ctx.len() {
        d_g[j] += inv_z * d_ctx[j];
    }

    for &(slot_idx, w) in &trace.active_weights {
        if slot_idx >= d_slots.len() {
            return Err(AxonError::new(ErrorCode::InvalidLayerState));
        }
        let scale = w * inv_z;
        let d_slot = &mut d_slots[slot_idx];
        for j in 0..d_ctx.len() {
            d_slot[j] += scale * d_ctx[j];
        }
    }

    Ok(())
}

fn validate_layer_grads_finite(grads: &LayerGrads) -> Result<()> {
    let slices: [&[f32]; 9] = [
        &grads.d_v1,
        &grads.d_u1,
        &grads.d_v2,
        &grads.d_u2,
        &grads.d_wx,
        &grads.d_wctx,
        &grads.d_wg,
        &grads.d_rho_c,
        &grads.d_rho_g,
    ];
    for slice in slices {
        if !slice.iter().all(|v| v.is_finite()) {
            return Err(AxonError::new(ErrorCode::NonFiniteGradient));
        }
    }
    Ok(())
}
