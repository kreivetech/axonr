//! Packing and unpacking bridge between Phase 3/5 [`StepTrace`] structures and the
//! single-dispatch VRAM temporal jobs ([`TemporalForwardBatch`], [`TemporalBackwardBatch`]).

use crate::backend::{ComputeBackend, TemporalBackwardBatch, TemporalForwardBatch};
use crate::error::Result;
use crate::layer::{LayerGrads, ReversibleLayer, SlotUpdateKind, StepTrace};
use crate::tokenizer::ResolvedToken;

pub(crate) type TemporalForwardOut = (Vec<f32>, Vec<Vec<StepTrace>>);
pub(crate) type TemporalBackwardOut = (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>);

/// Attempts to execute an entire layer's block-`F` + [`crate::layer::LayerState`] forward pass
/// across all `batch_xs` sequences in a single dedicated-GPU dispatch.
///
/// Returns `Ok(Some((y1_all_flat, layer_traces)))` when executed in VRAM, or `Ok(None)` when
/// `backend` delegates to the host/cooperative execution path.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_layer_temporal_forward(
    layer: &ReversibleLayer,
    current: &[Vec<Vec<f32>>],
    batch_tokens: &[&[ResolvedToken]],
    k_max: usize,
    lambda: f32,
    energy_decay: f32,
    total_tokens: usize,
    backend: &dyn ComputeBackend,
) -> Result<Option<TemporalForwardOut>> {
    let half_dim = layer.half_dim();
    let batch_size = current.len();
    let mut seq_lens = Vec::with_capacity(batch_size);
    let mut token_senses = Vec::with_capacity(total_tokens * 3);
    let mut xs_flat = Vec::with_capacity(total_tokens * half_dim * 2);

    for (xs, toks) in current.iter().zip(batch_tokens.iter()) {
        seq_lens.push(xs.len());
        for (x_t, tok) in xs.iter().zip(toks.iter()) {
            xs_flat.extend_from_slice(x_t);
            token_senses.push(tok.coord.category);
            token_senses.push(tok.coord.bitmask as u32);
            token_senses.push((tok.coord.bitmask >> 32) as u32);
        }
    }

    let mut out_f32 = vec![0.0f32; total_tokens * (half_dim + 6)];
    let mut out_i32 = vec![0i32; total_tokens * (3 * half_dim + 7)];

    let ran = backend.try_temporal_forward_f(TemporalForwardBatch {
        half_dim,
        rank: layer.rank(),
        k_max,
        lambda,
        energy_decay,
        v1: &layer.v1,
        u1: &layer.u1,
        w_x: &layer.w_x,
        w_ctx: &layer.w_ctx,
        rho_c: &layer.rho_c,
        rho_g: &layer.rho_g,
        seq_lens: &seq_lens,
        token_senses: &token_senses,
        xs_flat: &xs_flat,
        out_f32: &mut out_f32,
        out_i32: &mut out_i32,
    })?;

    if !ran {
        return Ok(None);
    }

    let zctx_base = total_tokens * half_dim;
    let wval_base = zctx_base + total_tokens;
    let evict_base = wval_base + total_tokens * 4;

    let ctx_q_base = 0usize;
    let prev_g_base = total_tokens * half_dim;
    let prev_s_base = 2 * total_tokens * half_dim;
    let tmeta_base = 3 * total_tokens * half_dim;

    let y1_all_flat = out_f32[..zctx_base].to_vec();
    let mut layer_traces = Vec::with_capacity(batch_size);
    let mut ft = 0usize;

    for &slen in &seq_lens {
        let mut seq_traces = Vec::with_capacity(slen);
        for _ in 0..slen {
            let ctx_i16: Vec<i16> = out_i32[ctx_q_base + ft * half_dim..ctx_q_base + (ft + 1) * half_dim]
                .iter()
                .map(|&v| v as i16)
                .collect();
            let prev_g_i16: Vec<i16> =
                out_i32[prev_g_base + ft * half_dim..prev_g_base + (ft + 1) * half_dim]
                    .iter()
                    .map(|&v| v as i16)
                    .collect();
            let prev_slot_i16: Vec<i16> =
                out_i32[prev_s_base + ft * half_dim..prev_s_base + (ft + 1) * half_dim]
                    .iter()
                    .map(|&v| v as i16)
                    .collect();

            let tm = tmeta_base + ft * 7;
            let cnt = (out_i32[tm] as usize).min(4);
            let mut active_weights = Vec::with_capacity(cnt);
            for m in 0..cnt {
                let idx = out_i32[tm + 1 + m] as usize;
                let w = out_f32[wval_base + ft * 4 + m];
                active_weights.push((idx, w));
            }

            let ukind = out_i32[tm + 5];
            let slot_idx = out_i32[tm + 6] as usize;
            let slot_update = match ukind {
                0 => SlotUpdateKind::UpdatedExisting { slot_idx },
                1 => SlotUpdateKind::AllocatedEmpty { slot_idx },
                _ => SlotUpdateKind::EvictedAndAbsorbed {
                    slot_idx,
                    evicted_energy: out_f32[evict_base + ft],
                },
            };

            seq_traces.push(StepTrace {
                ctx_i16,
                z_ctx: out_f32[zctx_base + ft],
                active_weights,
                slot_update,
                prev_g_i16,
                prev_slot_i16,
            });
            ft += 1;
        }
        layer_traces.push(seq_traces);
    }

    Ok(Some((y1_all_flat, layer_traces)))
}

/// Computes the exact number of category slots touched by `traces` (`max_slot_idx + 1`, clamped to `>= 1`).
pub(crate) fn max_slots_touched(traces: &[StepTrace]) -> usize {
    let mut max_idx = 0usize;
    for tr in traces {
        let u_idx = match tr.slot_update {
            SlotUpdateKind::UpdatedExisting { slot_idx }
            | SlotUpdateKind::AllocatedEmpty { slot_idx }
            | SlotUpdateKind::EvictedAndAbsorbed { slot_idx, .. } => slot_idx,
        };
        max_idx = max_idx.max(u_idx);
        for &(w_idx, _) in &tr.active_weights {
            max_idx = max_idx.max(w_idx);
        }
    }
    max_idx + 1
}

/// Attempts to execute an entire layer's reverse state scan + `backward_f` across all sequences
/// in a single dedicated-GPU dispatch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn try_layer_temporal_backward(
    layer: &ReversibleLayer,
    batch_ys: &[Vec<Vec<f32>>],
    batch_dys: &[Vec<Vec<f32>>],
    batch_traces: &[&[StepTrace]],
    x2_all: &[f32],
    ctx_hat_all: &[f32],
    z_all: &[f32],
    pre_f: &[f32],
    hidden_f: &[f32],
    y1_all: &[f32],
    dy2_all: &[f32],
    d_y1_from_g_all: &[f32],
    total_tokens: usize,
    grads: &mut LayerGrads,
    backend: &dyn ComputeBackend,
) -> Result<Option<TemporalBackwardOut>> {
    let half_dim = layer.half_dim();
    let rank = layer.rank();
    let model_dim = layer.model_dim();
    let batch_size = batch_ys.len();

    let mut meta_i32 = Vec::with_capacity(batch_size * 4 + total_tokens * (2 * half_dim + 7));
    let mut tok_off = 0usize;
    let mut total_dstate_elems = 0usize;

    for traces in batch_traces {
        let slen = traces.len();
        let slot_cap = max_slots_touched(traces);
        meta_i32.push(tok_off as i32);
        meta_i32.push(slen as i32);
        meta_i32.push(total_dstate_elems as i32);
        meta_i32.push(slot_cap as i32);
        tok_off += slen;
        total_dstate_elems += (1 + slot_cap) * half_dim;
    }

    for traces in batch_traces {
        for tr in *traces {
            meta_i32.extend(tr.prev_g_i16.iter().map(|&q| i32::from(q)));
        }
    }
    for traces in batch_traces {
        for tr in *traces {
            meta_i32.extend(tr.prev_slot_i16.iter().map(|&q| i32::from(q)));
        }
    }

    let mut z_ctx_vec = Vec::with_capacity(total_tokens);
    let mut w_val_vec = Vec::with_capacity(total_tokens * 4);
    let mut evict_vec = Vec::with_capacity(total_tokens);

    for traces in batch_traces {
        for tr in *traces {
            let cnt = tr.active_weights.len().min(4);
            meta_i32.push(cnt as i32);
            for m in 0..4 {
                if m < cnt {
                    meta_i32.push(tr.active_weights[m].0 as i32);
                    w_val_vec.push(tr.active_weights[m].1);
                } else {
                    meta_i32.push(0);
                    w_val_vec.push(0.0);
                }
            }
            let (ukind, uslot, ev_e) = match tr.slot_update {
                SlotUpdateKind::UpdatedExisting { slot_idx } => (0, slot_idx as i32, 0.0),
                SlotUpdateKind::AllocatedEmpty { slot_idx } => (1, slot_idx as i32, 0.0),
                SlotUpdateKind::EvictedAndAbsorbed {
                    slot_idx,
                    evicted_energy,
                } => (2, slot_idx as i32, evicted_energy),
            };
            meta_i32.push(ukind);
            meta_i32.push(uslot);
            z_ctx_vec.push(tr.z_ctx);
            evict_vec.push(ev_e);
        }
    }

    let mut dy1_all = Vec::with_capacity(total_tokens * half_dim);
    for seq_dys in batch_dys {
        for dy_t in seq_dys {
            dy1_all.extend_from_slice(&dy_t[..half_dim]);
        }
    }

    let mut fwd_f32 =
        Vec::with_capacity(total_tokens * (8 * half_dim + rank + 6));
    fwd_f32.extend_from_slice(x2_all);
    fwd_f32.extend_from_slice(ctx_hat_all);
    fwd_f32.extend_from_slice(z_all);
    fwd_f32.extend_from_slice(pre_f);
    fwd_f32.extend_from_slice(hidden_f);
    fwd_f32.extend_from_slice(y1_all);
    fwd_f32.extend_from_slice(&dy1_all);
    fwd_f32.extend_from_slice(dy2_all);
    fwd_f32.extend_from_slice(d_y1_from_g_all);
    fwd_f32.extend_from_slice(&z_ctx_vec);
    fwd_f32.extend_from_slice(&w_val_vec);
    fwd_f32.extend_from_slice(&evict_vec);

    let mut out_prev_x_and_dy = vec![0.0f32; total_tokens * model_dim * 2];

    let ran = backend.try_temporal_backward_f(TemporalBackwardBatch {
        half_dim,
        rank,
        batch_size,
        total_tokens,
        total_dstate_elems,
        v1: &layer.v1,
        u1: &layer.u1,
        w_x: &layer.w_x,
        w_ctx: &layer.w_ctx,
        rho_c: &layer.rho_c,
        rho_g: &layer.rho_g,
        meta_and_trace_i32: &meta_i32,
        fwd_f32: &fwd_f32,
        out_prev_x_and_dy: &mut out_prev_x_and_dy,
        d_v1: &mut grads.d_v1,
        d_u1: &mut grads.d_u1,
        d_wx: &mut grads.d_wx,
        d_wctx: &mut grads.d_wctx,
        d_rho_c: &mut grads.d_rho_c,
        d_rho_g: &mut grads.d_rho_g,
    })?;

    if !ran {
        return Ok(None);
    }

    let prev_dy_base = total_tokens * model_dim;
    let mut prev_xs = Vec::with_capacity(batch_size);
    let mut prev_dys = Vec::with_capacity(batch_size);
    let mut ft = 0usize;

    for seq_ys in batch_ys {
        let slen = seq_ys.len();
        let mut s_xs = Vec::with_capacity(slen);
        let mut s_dys = Vec::with_capacity(slen);
        for _ in 0..slen {
            let xo = ft * model_dim;
            let dyo = prev_dy_base + ft * model_dim;
            s_xs.push(out_prev_x_and_dy[xo..xo + model_dim].to_vec());
            s_dys.push(out_prev_x_and_dy[dyo..dyo + model_dim].to_vec());
            ft += 1;
        }
        prev_xs.push(s_xs);
        prev_dys.push(s_dys);
    }

    Ok(Some((prev_xs, prev_dys)))
}

#[cfg(all(test, feature = "wgpu"))]
mod tests {
    use crate::backend::{ActiveBackend, ComputeBackend, CpuBackend, GpuBackend, TemporalBackwardBatch, TemporalForwardBatch};
    use crate::config::{ModelConfig, TrainConfig};
    use crate::error::Result;
    use crate::tokenizer::HybridTokenizer;
    use crate::train::{AxonModel, Trainer, backward_stack_batch_with_backend};

    struct ForcedTemporalGpu(GpuBackend);

    impl ComputeBackend for ForcedTemporalGpu {
        fn capabilities(&self) -> crate::backend::BackendCapabilities {
            self.0.capabilities()
        }
        fn matvec(&self, m: &[f32], r: usize, c: usize, x: &[f32], o: &mut [f32]) -> Result<()> {
            self.0.matvec(m, r, c, x, o)
        }
        fn matvec_transpose(&self, m: &[f32], r: usize, c: usize, x: &[f32], o: &mut [f32]) -> Result<()> {
            self.0.matvec_transpose(m, r, c, x, o)
        }
        fn accumulate_outer(&self, d: &mut [f32], a: &[f32], b: &[f32]) -> Result<()> {
            self.0.accumulate_outer(d, a, b)
        }
        fn bitmask_jaccard_batch(&self, q: u64, c: &[u64], o: &mut [f32]) -> Result<()> {
            self.0.bitmask_jaccard_batch(q, c, o)
        }
        fn linear_prefix_scan(&self, d: &[f32], i: &[f32], init: &[f32], o: &mut [f32]) -> Result<()> {
            self.0.linear_prefix_scan(d, i, init, o)
        }
        fn batch_matvec(&self, m: &[f32], r: usize, c: usize, xs: &[f32], n: usize, o: &mut [f32]) -> Result<()> {
            self.0.batch_matvec(m, r, c, xs, n, o)
        }
        fn batch_matvec_transpose(&self, m: &[f32], r: usize, c: usize, xs: &[f32], n: usize, o: &mut [f32]) -> Result<()> {
            self.0.batch_matvec_transpose(m, r, c, xs, n, o)
        }
        fn batch_accumulate_outer(&self, d: &mut [f32], a: &[f32], b: &[f32], r: usize, c: usize, n: usize) -> Result<()> {
            self.0.batch_accumulate_outer(d, a, b, r, c, n)
        }
        fn batch_accumulate_outer_deferred(&self, d: &mut [f32], a: &[f32], b: &[f32], r: usize, c: usize, n: usize) -> Result<()> {
            self.0.batch_accumulate_outer_deferred(d, a, b, r, c, n)
        }
        fn flush_grad(&self, d: &mut [f32]) -> Result<()> {
            self.0.flush_grad(d)
        }
        fn invalidate_cache(&self) {
            self.0.invalidate_cache();
        }
        fn try_temporal_forward_f(&self, job: TemporalForwardBatch<'_>) -> Result<bool> {
            self.0.execute_temporal_forward_f(job)
        }
        fn try_temporal_backward_f(&self, job: TemporalBackwardBatch<'_>) -> Result<bool> {
            self.0.execute_temporal_backward_f(job)
        }
    }

    #[test]
    fn vram_temporal_forward_and_backward_match_cpu_across_evictions_and_variable_lengths() {
        let Some(gpu) = GpuBackend::global() else {
            return;
        };
        let forced_gpu = ForcedTemporalGpu(gpu);
        let cpu = ActiveBackend::Cpu(CpuBackend::single_thread());

        // k_max = 3 forces AllocatedEmpty, UpdatedExisting, EvictedAndAbsorbed, and top-4 gating.
        let cfg = ModelConfig {
            chebyshev_order: 16,
            rank: 8,
            k_max: 3,
            num_layers: 2,
            ..ModelConfig::default()
        };
        let mut tok = HybridTokenizer::with_defaults(&cfg).expect("tokenizer");
        let s1 = tok
            .tokenize("en", "alpha beta gamma delta alpha epsilon zeta eta")
            .expect("s1");
        let s2 = tok
            .tokenize("en", "one two three four five two six seven eight nine ten")
            .expect("s2");
        let s3 = tok
            .tokenize("en", "red blue green yellow red purple")
            .expect("s3");
        let batch_refs = [s1.as_slice(), s2.as_slice(), s3.as_slice()];

        let mut model = AxonModel::new(
            cfg.clone(),
            tok.lexicon().category_count(),
            tok.lexicon().subcategory_count(),
            42,
        )
        .expect("model");
        // Force small k_max=3 on stack to exercise slot eviction & absorption thoroughly
        let stack = crate::layer::LayerStack::new(&cfg, 99).expect("stack");
        let mut batch_xs = Vec::new();
        for seq in &batch_refs {
            batch_xs.push(model.encoder_mut().encode_sequence(seq).expect("enc"));
        }

        let (ys_cpu, traces_cpu) = stack
            .forward_batch_with_backend(&batch_xs, &batch_refs, &cpu)
            .expect("cpu fwd");
        let (ys_gpu, traces_gpu) = stack
            .forward_batch_with_backend(&batch_xs, &batch_refs, &forced_gpu)
            .expect("gpu temporal fwd");

        for s in 0..batch_refs.len() {
            for t in 0..batch_refs[s].len() {
                for (a, b) in ys_cpu[s][t].iter().zip(ys_gpu[s][t].iter()) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "fwd y mismatch seq={s} t={t}: cpu={a} gpu={b}"
                    );
                }
                assert_eq!(
                    traces_cpu[s][0][t].slot_update,
                    traces_gpu[s][0][t].slot_update,
                    "slot update branch mismatch at seq={s} t={t}"
                );
            }
        }

        let dim = cfg.model_dim();
        let batch_dys: Vec<Vec<Vec<f32>>> = batch_refs
            .iter()
            .enumerate()
            .map(|(s, seq)| {
                (0..seq.len())
                    .map(|t| {
                        (0..dim)
                            .map(|j| (((s * 31 + t * 17 + j) as f32) * 0.11).sin() * 0.2)
                            .collect()
                    })
                    .collect()
            })
            .collect();

        let (dxs_cpu, grads_cpu) = backward_stack_batch_with_backend(
            &stack,
            &ys_cpu,
            &batch_dys,
            &traces_cpu,
            cfg.k_max,
            &cpu,
        )
        .expect("cpu bwd");
        let (dxs_gpu, grads_gpu) = backward_stack_batch_with_backend(
            &stack,
            &ys_gpu,
            &batch_dys,
            &traces_gpu,
            cfg.k_max,
            &forced_gpu,
        )
        .expect("gpu temporal bwd");

        for s in 0..batch_refs.len() {
            for t in 0..batch_refs[s].len() {
                for (a, b) in dxs_cpu[s][t].iter().zip(dxs_gpu[s][t].iter()) {
                    assert!(
                        (a - b).abs() < 1e-4,
                        "bwd dx mismatch seq={s} t={t}: cpu={a} gpu={b}"
                    );
                }
            }
        }

        for l in 0..cfg.num_layers {
            let gc = &grads_cpu[l];
            let gg = &grads_gpu[l];
            for (name, (sc, sg)) in [
                ("d_v1", (&gc.d_v1, &gg.d_v1)),
                ("d_u1", (&gc.d_u1, &gg.d_u1)),
                ("d_v2", (&gc.d_v2, &gg.d_v2)),
                ("d_u2", (&gc.d_u2, &gg.d_u2)),
                ("d_wx", (&gc.d_wx, &gg.d_wx)),
                ("d_wctx", (&gc.d_wctx, &gg.d_wctx)),
                ("d_wg", (&gc.d_wg, &gg.d_wg)),
                ("d_rho_c", (&gc.d_rho_c, &gg.d_rho_c)),
                ("d_rho_g", (&gc.d_rho_g, &gg.d_rho_g)),
            ] {
                for (idx, (a, b)) in sc.iter().zip(sg.iter()).enumerate() {
                    assert!(
                        (a - b).abs() < 1e-3,
                        "layer {l} {name}[{idx}] mismatch: cpu={a} gpu={b}"
                    );
                }
            }
        }

        // End-to-end Trainer parity across DiscreteGpu, CpuAndIgpu, and Cpu
        let train_cfg = TrainConfig {
            learning_rate: 1e-2,
            ..TrainConfig::default()
        };
        let gpu_handle = GpuBackend::global().expect("gpu");
        let mut m_cpu = model.clone();
        let mut m_disc = model.clone();
        let mut m_hyb = model;
        let mut tr_cpu = Trainer::with_backend(&cfg, train_cfg.clone(), cpu).expect("tr cpu");
        let mut tr_disc = Trainer::with_backend(
            &cfg,
            train_cfg.clone(),
            ActiveBackend::DiscreteGpu(gpu_handle.clone()),
        )
        .expect("tr disc");
        let mut tr_hyb = Trainer::with_backend(
            &cfg,
            train_cfg,
            ActiveBackend::CpuAndIgpu {
                igpu: gpu_handle,
                cpu: CpuBackend::new(2),
            },
        )
        .expect("tr hyb");

        let r_cpu = tr_cpu.train_batch(&mut m_cpu, &batch_refs).expect("step cpu");
        let r_disc = tr_disc.train_batch(&mut m_disc, &batch_refs).expect("step disc");
        let r_hyb = tr_hyb.train_batch(&mut m_hyb, &batch_refs).expect("step hyb");
        assert!((r_cpu.mean_loss - r_disc.mean_loss).abs() < 1e-4);
        assert!((r_cpu.mean_loss - r_hyb.mean_loss).abs() < 1e-4);
    }
}
