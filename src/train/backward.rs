//! Phase 5 backward engine: exact layer-by-layer reversal (`L -> 1`) paired with
//! exact full-sequence linear reverse scan (`T -> 1`, no temporal truncation).
//!
//! Implements Sections 5.2 and 5.3 of the `axonr` mathematical specification.

use crate::backend::{ComputeBackend, CpuBackend};
use crate::error::{AxonError, ErrorCode, Result};
use crate::layer::{LayerGrads, LayerStack, ReversibleLayer, SlotUpdateKind, StepTrace};
use crate::tensor::{dequantize_i16, dequantize_slice_i16};

type SingleLayerBackwardOutput = (Vec<Vec<f32>>, Vec<Vec<f32>>, LayerGrads);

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
    let mut d_slots = vec![vec![0.0f32; half_dim]; k_max];
    let mut prev_xs = vec![Vec::new(); seq_len];
    let mut prev_dys = vec![Vec::new(); seq_len];

    let mut ctx_hat = vec![0.0f32; half_dim];
    let mut d_z_from_g = vec![0.0f32; half_dim];
    let mut d_z_from_m = vec![0.0f32; half_dim];
    let mut tilde_dy1 = vec![0.0f32; half_dim];
    let mut df_total = vec![0.0f32; half_dim];

    for t in (0..seq_len).rev() {
        let y_t = &ys[t];
        let dy_t = &dys[t];
        let trace = &traces[t];

        if y_t.len() != model_dim || dy_t.len() != model_dim {
            return Err(AxonError::new(ErrorCode::DimensionMismatch));
        }

        let (x_t, z_t) = layer.reverse_token_with_backend(y_t, &trace.ctx_i16, backend)?;
        dequantize_slice_i16(&trace.ctx_i16, &mut ctx_hat)?;

        reverse_state_write(
            layer,
            trace,
            &z_t,
            &mut d_g,
            &mut d_slots,
            &mut d_z_from_g,
            &mut d_z_from_m,
            &mut grads,
        )?;

        let (y1, _) = y_t.split_at(half_dim);
        let (dy1, dy2) = dy_t.split_at(half_dim);
        let (_, x2) = x_t.split_at(half_dim);

        let d_y1_from_g = layer.backward_g_with_backend(y1, dy2, &mut grads, backend)?;
        for j in 0..half_dim {
            tilde_dy1[j] = dy1[j] + d_y1_from_g[j];
            df_total[j] = tilde_dy1[j] + d_z_from_g[j] + d_z_from_m[j];
        }

        let (d_x2_from_f, d_ctx) =
            layer.backward_f_with_backend(x2, &ctx_hat, &df_total, &mut grads, backend)?;
        reverse_context_read(trace, &d_ctx, &mut d_g, &mut d_slots)?;

        let mut dx_t = Vec::with_capacity(model_dim);
        dx_t.extend_from_slice(&tilde_dy1);
        for j in 0..half_dim {
            dx_t.push(dy2[j] + d_x2_from_f[j]);
        }

        prev_xs[t] = x_t;
        prev_dys[t] = dx_t;
    }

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
