//! Fused WGSL compute shaders for single-dispatch full-sequence temporal `F` forward
//! and reverse scans on dedicated GPUs (`ExecutionEnvironment::DiscreteGpu`).
//!
//! Assigns one 64-thread workgroup per independent sequence `s` in the batch so all
//! `t = 0..T_s` (or `T_s - 1 ..= 0`) recurrent steps execute inside VRAM without
//! per-token PCIe `Maintain::Wait` round-trips.

/// WGSL kernel executing the entire temporal forward pass of block `F` + `LayerState`
/// across `batch_size` sequences in a single GPU dispatch.
pub const WGSL_TEMPORAL_FORWARD_F: &str = r#"
struct Params {
    batch_size: u32,
    half_dim: u32,
    rank: u32,
    total_tokens: u32,
    lambda_bits: u32,
    energy_decay_bits: u32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> seq_info: array<u32>;
@group(0) @binding(3) var<storage, read> xs_in: array<f32>;
@group(0) @binding(4) var<storage, read_write> state_buf: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_f32: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_i32: array<i32>;

var<workgroup> wg_x2: array<f32, 256>;
var<workgroup> wg_ctx_hat: array<f32, 256>;
var<workgroup> wg_hidden: array<f32, 256>;
var<workgroup> wg_z: array<f32, 256>;
var<workgroup> wg_high_water: u32;
var<workgroup> wg_top_idx: array<u32, 4>;
var<workgroup> wg_top_w: array<f32, 4>;
var<workgroup> wg_top_cnt: u32;
var<workgroup> wg_z_ctx: f32;
var<workgroup> wg_x2_norm: f32;
var<workgroup> wg_upd_kind: i32;
var<workgroup> wg_upd_slot: u32;
var<workgroup> wg_evict_e: f32;

fn quantize_i16(v: f32) -> i32 {
    let s = v * 32767.0;
    let r = select(ceil(s - 0.5), floor(s + 0.5), s >= 0.0);
    return i32(clamp(r, -32767.0, 32767.0));
}

fn dequantize_i16(q: i32) -> f32 {
    let c = max(q, -32767);
    return f32(c) * (1.0 / 32767.0);
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid_vec: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
) {
    let s = wid_vec.x;
    let tid = lid_vec.x;
    if (s >= params.batch_size) {
        return;
    }

    let dh = params.half_dim;
    let rk = params.rank;
    let tot = params.total_tokens;
    let lambda = bitcast<f32>(params.lambda_bits);
    let energy_decay = bitcast<f32>(params.energy_decay_bits);

    let v1_off = 0u;
    let u1_off = rk * dh;
    let wx_off = u1_off + dh * rk;
    let wctx_off = wx_off + dh;
    let rhoc_off = wctx_off + dh;
    let rhog_off = rhoc_off + dh;

    let tok_off = seq_info[s * 4u + 0u];
    let seq_len = seq_info[s * 4u + 1u];
    let state_base = seq_info[s * 4u + 2u];
    let slot_cap = seq_info[s * 4u + 3u];
    let sense_base = params.batch_size * 4u;

    let g_q_off = state_base;
    let g_err_off = state_base + dh;
    let slots_off = state_base + 2u * dh;
    let slot_stride = 5u + 2u * dh;

    let y1_base = 0u;
    let zctx_base = tot * dh;
    let wval_base = zctx_base + tot;
    let evict_base = wval_base + tot * 4u;

    let ctx_q_base = 0u;
    let prev_g_base = tot * dh;
    let prev_s_base = 2u * tot * dh;
    let tmeta_base = 3u * tot * dh;

    for (var j = tid; j < dh; j = j + 64u) {
        state_buf[g_q_off + j] = 0u;
        state_buf[g_err_off + j] = bitcast<u32>(0.0);
    }
    if (tid == 0u) {
        wg_high_water = 0u;
    }
    workgroupBarrier();

    for (var t: u32 = 0u; t < seq_len; t = t + 1u) {
        let ft = tok_off + t;
        let sb = sense_base + ft * 3u;
        let tok_cat = seq_info[sb + 0u];
        let tok_lo = seq_info[sb + 1u];
        let tok_hi = seq_info[sb + 2u];

        for (var j = tid; j < dh; j = j + 64u) {
            wg_x2[j] = xs_in[ft * 2u * dh + dh + j];
        }
        workgroupBarrier();

        if (tid == 0u) {
            var sq = 0.0;
            for (var j = 0u; j < dh; j = j + 1u) {
                let v = wg_x2[j];
                sq = sq + v * v;
            }
            wg_x2_norm = sqrt(sq);
        }
        workgroupBarrier();

        let hw = wg_high_water;
        let x2_norm = wg_x2_norm;
        for (var k = tid; k < hw; k = k + 64u) {
            let so = slots_off + k * slot_stride;
            let s_cat = state_buf[so + 0u];
            let s_lo = state_buf[so + 1u];
            let s_hi = state_buf[so + 2u];
            let s_energy = bitcast<f32>(state_buf[so + 3u]);

            var base_w = 0.0;
            if (s_energy > 0.0) {
                if (s_cat == tok_cat) {
                    base_w = 1.0;
                } else {
                    let inter_lo = tok_lo & s_lo;
                    let inter_hi = tok_hi & s_hi;
                    if ((inter_lo | inter_hi) != 0u) {
                        let inter_cnt = countOneBits(inter_lo) + countOneBits(inter_hi);
                        let union_cnt = countOneBits(tok_lo | s_lo) + countOneBits(tok_hi | s_hi);
                        base_w = lambda * (f32(inter_cnt) / f32(union_cnt));
                    }
                }
            }

            var w = 0.0;
            if (base_w > 0.0) {
                var dot_v = 0.0;
                var slot_sq = 0.0;
                let sq_off = so + 5u;
                for (var j = 0u; j < dh; j = j + 1u) {
                    let sv = dequantize_i16(bitcast<i32>(state_buf[sq_off + j]));
                    dot_v = dot_v + wg_x2[j] * sv;
                    slot_sq = slot_sq + sv * sv;
                }
                let denom = x2_norm * sqrt(slot_sq) + 1e-6;
                let cos_sim = clamp(dot_v / denom, -1.0, 1.0);
                let gate = 0.5 + 0.5 * cos_sim;
                w = base_w * gate * gate;
            }
            state_buf[so + 4u] = bitcast<u32>(w);
        }
        workgroupBarrier();

        if (tid == 0u) {
            var cnt = 0u;
            for (var m = 0u; m < 4u; m = m + 1u) {
                wg_top_idx[m] = 0u;
                wg_top_w[m] = 0.0;
            }
            for (var k = 0u; k < hw; k = k + 1u) {
                let w = bitcast<f32>(state_buf[slots_off + k * slot_stride + 4u]);
                if (w > 0.0) {
                    if (cnt < 4u) {
                        var pos = cnt;
                        while (pos > 0u && w > wg_top_w[pos - 1u]) {
                            wg_top_w[pos] = wg_top_w[pos - 1u];
                            wg_top_idx[pos] = wg_top_idx[pos - 1u];
                            pos = pos - 1u;
                        }
                        wg_top_w[pos] = w;
                        wg_top_idx[pos] = k;
                        cnt = cnt + 1u;
                    } else if (w > wg_top_w[3u]) {
                        var pos = 3u;
                        while (pos > 0u && w > wg_top_w[pos - 1u]) {
                            wg_top_w[pos] = wg_top_w[pos - 1u];
                            wg_top_idx[pos] = wg_top_idx[pos - 1u];
                            pos = pos - 1u;
                        }
                        wg_top_w[pos] = w;
                        wg_top_idx[pos] = k;
                    }
                }
            }
            wg_top_cnt = cnt;
            var zc = 1.0;
            for (var m = 0u; m < cnt; m = m + 1u) {
                zc = zc + wg_top_w[m];
            }
            wg_z_ctx = zc;
            out_f32[zctx_base + ft] = zc;
            out_i32[tmeta_base + ft * 7u + 0u] = i32(cnt);
            for (var m = 0u; m < 4u; m = m + 1u) {
                out_f32[wval_base + ft * 4u + m] = select(0.0, wg_top_w[m], m < cnt);
                out_i32[tmeta_base + ft * 7u + 1u + m] = select(0, i32(wg_top_idx[m]), m < cnt);
            }
        }
        workgroupBarrier();

        let top_cnt = wg_top_cnt;
        let inv_z = 1.0 / wg_z_ctx;
        for (var j = tid; j < dh; j = j + 64u) {
            var c = dequantize_i16(bitcast<i32>(state_buf[g_q_off + j]));
            for (var m = 0u; m < top_cnt; m = m + 1u) {
                let k = wg_top_idx[m];
                let sq_off = slots_off + k * slot_stride + 5u;
                c = c + wg_top_w[m] * dequantize_i16(bitcast<i32>(state_buf[sq_off + j]));
            }
            let c_norm = clamp(c * inv_z, -1.0, 1.0);
            let q_ctx = quantize_i16(c_norm);
            out_i32[ctx_q_base + ft * dh + j] = q_ctx;
            wg_ctx_hat[j] = dequantize_i16(q_ctx);
        }
        workgroupBarrier();

        for (var r_idx = tid; r_idx < rk; r_idx = r_idx + 64u) {
            var acc = 0.0;
            let row_off = v1_off + r_idx * dh;
            for (var j = 0u; j < dh; j = j + 1u) {
                acc = acc + weights[row_off + j] * (wg_x2[j] + wg_ctx_hat[j]);
            }
            wg_hidden[r_idx] = acc;
        }
        workgroupBarrier();

        for (var j = tid; j < dh; j = j + 64u) {
            var proj = 0.0;
            let row_off = u1_off + j * rk;
            for (var r_idx = 0u; r_idx < rk; r_idx = r_idx + 1u) {
                proj = proj + weights[row_off + r_idx] * wg_hidden[r_idx];
            }
            let p = weights[wx_off + j] * wg_x2[j] + weights[wctx_off + j] * wg_ctx_hat[j] + proj;
            let z_val = p / (1.0 + abs(p));
            wg_z[j] = z_val;
            let x1_val = xs_in[ft * 2u * dh + j];
            out_f32[y1_base + ft * dh + j] = x1_val + z_val;
        }
        workgroupBarrier();

        for (var k = tid; k < hw; k = k + 64u) {
            let e_idx = slots_off + k * slot_stride + 3u;
            let e = bitcast<f32>(state_buf[e_idx]);
            if (e > 0.0) {
                state_buf[e_idx] = bitcast<u32>(e * energy_decay);
            }
        }
        for (var j = tid; j < dh; j = j + 64u) {
            let prev_gq = bitcast<i32>(state_buf[g_q_off + j]);
            out_i32[prev_g_base + ft * dh + j] = prev_gq;
            let g_prev = dequantize_i16(prev_gq);
            let rg = weights[rhog_off + j];
            let g_err = bitcast<f32>(state_buf[g_err_off + j]);
            let next_g = rg * g_prev + (1.0 - rg) * wg_z[j] + g_err;
            let q_g = quantize_i16(clamp(next_g, -1.0, 1.0));
            let new_err = clamp(next_g - dequantize_i16(q_g), -(1.0 / 32767.0), 1.0 / 32767.0);
            state_buf[g_err_off + j] = bitcast<u32>(new_err);
            state_buf[g_q_off + j] = bitcast<u32>(q_g);
        }
        workgroupBarrier();

        if (tid == 0u) {
            var found_cat = false;
            var target_idx = 0u;
            for (var k = 0u; k < hw; k = k + 1u) {
                let so = slots_off + k * slot_stride;
                let e = bitcast<f32>(state_buf[so + 3u]);
                if (e > 0.0 && state_buf[so + 0u] == tok_cat) {
                    found_cat = true;
                    target_idx = k;
                    break;
                }
            }
            if (found_cat) {
                wg_upd_kind = 0;
                wg_upd_slot = target_idx;
                wg_evict_e = 0.0;
            } else {
                var found_empty = false;
                for (var k = 0u; k < hw; k = k + 1u) {
                    let e = bitcast<f32>(state_buf[slots_off + k * slot_stride + 3u]);
                    if (!(e > 0.0)) {
                        found_empty = true;
                        target_idx = k;
                        break;
                    }
                }
                if (!found_empty && hw < slot_cap) {
                    found_empty = true;
                    target_idx = hw;
                    wg_high_water = hw + 1u;
                }
                if (found_empty) {
                    wg_upd_kind = 1;
                    wg_upd_slot = target_idx;
                    wg_evict_e = 0.0;
                } else {
                    var best_k = 0u;
                    var min_e = bitcast<f32>(state_buf[slots_off + 3u]);
                    for (var k = 1u; k < hw; k = k + 1u) {
                        let e = bitcast<f32>(state_buf[slots_off + k * slot_stride + 3u]);
                        if (e < min_e) {
                            min_e = e;
                            best_k = k;
                        }
                    }
                    wg_upd_kind = 2;
                    wg_upd_slot = best_k;
                    wg_evict_e = min_e;
                }
            }
            out_i32[tmeta_base + ft * 7u + 5u] = wg_upd_kind;
            out_i32[tmeta_base + ft * 7u + 6u] = i32(wg_upd_slot);
            out_f32[evict_base + ft] = wg_evict_e;
        }
        workgroupBarrier();

        let ukind = wg_upd_kind;
        let uslot = wg_upd_slot;
        let evict_e = wg_evict_e;
        let target_so = slots_off + uslot * slot_stride;
        let target_sq = target_so + 5u;
        let target_err = target_sq + dh;

        for (var j = tid; j < dh; j = j + 64u) {
            if (ukind == 0) {
                let prev_sq = bitcast<i32>(state_buf[target_sq + j]);
                out_i32[prev_s_base + ft * dh + j] = prev_sq;
                let m_prev = dequantize_i16(prev_sq);
                let rc = weights[rhoc_off + j];
                let s_err = bitcast<f32>(state_buf[target_err + j]);
                let next_m = rc * m_prev + (1.0 - rc) * wg_z[j] + s_err;
                let q_m = quantize_i16(clamp(next_m, -1.0, 1.0));
                let new_serr = clamp(next_m - dequantize_i16(q_m), -(1.0 / 32767.0), 1.0 / 32767.0);
                state_buf[target_err + j] = bitcast<u32>(new_serr);
                state_buf[target_sq + j] = bitcast<u32>(q_m);
            } else if (ukind == 1) {
                out_i32[prev_s_base + ft * dh + j] = 0;
                state_buf[target_err + j] = bitcast<u32>(0.0);
                state_buf[target_sq + j] = bitcast<u32>(quantize_i16(wg_z[j]));
            } else {
                let prev_sq = bitcast<i32>(state_buf[target_sq + j]);
                out_i32[prev_s_base + ft * dh + j] = prev_sq;
                let g_curr = dequantize_i16(bitcast<i32>(state_buf[g_q_off + j]));
                let m_evict = dequantize_i16(prev_sq);
                let absorbed = clamp(g_curr + evict_e * m_evict, -1.0, 1.0);
                state_buf[g_q_off + j] = bitcast<u32>(quantize_i16(absorbed));
                state_buf[target_err + j] = bitcast<u32>(0.0);
                state_buf[target_sq + j] = bitcast<u32>(quantize_i16(wg_z[j]));
            }
        }
        if (tid == 0u) {
            if (ukind != 0) {
                state_buf[target_so + 0u] = tok_cat;
            }
            state_buf[target_so + 1u] = tok_lo;
            state_buf[target_so + 2u] = tok_hi;
            state_buf[target_so + 3u] = bitcast<u32>(1.0);
        }
        workgroupBarrier();
    }
}
"#;

/// WGSL kernel executing the entire temporal reverse scan + `backward_f` across
/// `batch_size` sequences in a single GPU dispatch.
pub const WGSL_TEMPORAL_BACKWARD_F: &str = r#"
struct Params {
    batch_size: u32,
    half_dim: u32,
    rank: u32,
    total_tokens: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> weights: array<f32>;
@group(0) @binding(2) var<storage, read> meta_i32: array<i32>;
@group(0) @binding(3) var<storage, read> fwd_f32: array<f32>;
@group(0) @binding(4) var<storage, read_write> d_state: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_x_dy: array<f32>;
@group(0) @binding(6) var<storage, read_write> seq_grads: array<f32>;

var<workgroup> wg_d_pre: array<f32, 256>;
var<workgroup> wg_sum_in: array<f32, 256>;
var<workgroup> wg_hidden_f: array<f32, 256>;
var<workgroup> wg_d_hidden: array<f32, 256>;

fn dequantize_i16(q: i32) -> f32 {
    let c = max(q, -32767);
    return f32(c) * (1.0 / 32767.0);
}

fn softsign_deriv(u: f32) -> f32 {
    let d = 1.0 + abs(u);
    return 1.0 / (d * d);
}

@compute @workgroup_size(64)
fn main(
    @builtin(workgroup_id) wid_vec: vec3<u32>,
    @builtin(local_invocation_id) lid_vec: vec3<u32>,
) {
    let s = wid_vec.x;
    let tid = lid_vec.x;
    if (s >= params.batch_size) {
        return;
    }

    let dh = params.half_dim;
    let rk = params.rank;
    let tot = params.total_tokens;

    let v1_off = 0u;
    let u1_off = rk * dh;
    let wx_off = u1_off + dh * rk;
    let wctx_off = wx_off + dh;
    let rhoc_off = wctx_off + dh;
    let rhog_off = rhoc_off + dh;

    let tok_off = u32(meta_i32[s * 4u + 0u]);
    let seq_len = u32(meta_i32[s * 4u + 1u]);
    let dstate_base = u32(meta_i32[s * 4u + 2u]);
    let slot_cap = u32(meta_i32[s * 4u + 3u]);

    let prev_g_base = params.batch_size * 4u;
    let prev_s_base = prev_g_base + tot * dh;
    let tmeta_base = prev_s_base + tot * dh;

    let x2_base = 0u;
    let ctx_base = tot * dh;
    let z_base = 2u * tot * dh;
    let pref_base = 3u * tot * dh;
    let hidf_base = 4u * tot * dh;
    let y1_base = hidf_base + tot * rk;
    let dy1_base = y1_base + tot * dh;
    let dy2_base = dy1_base + tot * dh;
    let dy1g_base = dy2_base + tot * dh;
    let zctx_base = dy1g_base + tot * dh;
    let wval_base = zctx_base + tot;
    let evict_base = wval_base + tot * 4u;

    let prev_x_base = 0u;
    let prev_dy_base = tot * 2u * dh;

    let grad_stride = 2u * dh * rk + 4u * dh;
    let g_base = s * grad_stride;
    let dv1_off = g_base;
    let du1_off = dv1_off + rk * dh;
    let dwx_off = du1_off + dh * rk;
    let dwctx_off = dwx_off + dh;
    let drhoc_off = dwctx_off + dh;
    let drhog_off = drhoc_off + dh;

    let dg_off = dstate_base;
    let dslots_off = dstate_base + dh;
    let dstate_len = (1u + slot_cap) * dh;

    for (var i = tid; i < dstate_len; i = i + 64u) {
        d_state[dstate_base + i] = 0.0;
    }
    for (var i = tid; i < grad_stride; i = i + 64u) {
        seq_grads[g_base + i] = 0.0;
    }
    workgroupBarrier();

    var rem = seq_len;
    while (rem > 0u) {
        rem = rem - 1u;
        let ft = tok_off + rem;
        let tm = tmeta_base + ft * 7u;
        let num_w = u32(meta_i32[tm + 0u]);
        let ukind = meta_i32[tm + 5u];
        let uslot = u32(meta_i32[tm + 6u]);
        let evict_e = fwd_f32[evict_base + ft];
        let z_ctx = fwd_f32[zctx_base + ft];

        for (var j = tid; j < dh; j = j + 64u) {
            let z_j = fwd_f32[z_base + ft * dh + j];
            let slot_idx = dslots_off + uslot * dh + j;
            let dm = d_state[slot_idx];
            var dz_m = 0.0;
            if (ukind == 0) {
                let rc = weights[rhoc_off + j];
                dz_m = (1.0 - rc) * dm;
                let prev_m = dequantize_i16(meta_i32[prev_s_base + ft * dh + j]);
                seq_grads[drhoc_off + j] = seq_grads[drhoc_off + j] + dm * (prev_m - z_j);
                d_state[slot_idx] = rc * dm;
            } else if (ukind == 1) {
                dz_m = dm;
                d_state[slot_idx] = 0.0;
            } else {
                dz_m = dm;
                d_state[slot_idx] = evict_e * d_state[dg_off + j];
            }

            let dg = d_state[dg_off + j];
            let rg = weights[rhog_off + j];
            let dz_g = (1.0 - rg) * dg;
            let prev_g = dequantize_i16(meta_i32[prev_g_base + ft * dh + j]);
            seq_grads[drhog_off + j] = seq_grads[drhog_off + j] + dg * (prev_g - z_j);
            d_state[dg_off + j] = rg * dg;

            let ty1 = fwd_f32[dy1_base + ft * dh + j] + fwd_f32[dy1g_base + ft * dh + j];
            let df = ty1 + dz_g + dz_m;
            let dp = df * softsign_deriv(fwd_f32[pref_base + ft * dh + j]);
            let x2_j = fwd_f32[x2_base + ft * dh + j];
            let ctx_j = fwd_f32[ctx_base + ft * dh + j];

            wg_d_pre[j] = dp;
            wg_sum_in[j] = x2_j + ctx_j;
            seq_grads[dwx_off + j] = seq_grads[dwx_off + j] + dp * x2_j;
            seq_grads[dwctx_off + j] = seq_grads[dwctx_off + j] + dp * ctx_j;

            let y1_j = fwd_f32[y1_base + ft * dh + j];
            out_x_dy[prev_x_base + ft * 2u * dh + j] = y1_j - z_j;
            out_x_dy[prev_x_base + ft * 2u * dh + dh + j] = x2_j;
            out_x_dy[prev_dy_base + ft * 2u * dh + j] = ty1;
        }
        for (var r_idx = tid; r_idx < rk; r_idx = r_idx + 64u) {
            wg_hidden_f[r_idx] = fwd_f32[hidf_base + ft * rk + r_idx];
        }
        workgroupBarrier();

        for (var j = tid; j < dh; j = j + 64u) {
            let dp = wg_d_pre[j];
            let row_off = du1_off + j * rk;
            for (var r_idx = 0u; r_idx < rk; r_idx = r_idx + 1u) {
                seq_grads[row_off + r_idx] = seq_grads[row_off + r_idx] + dp * wg_hidden_f[r_idx];
            }
        }
        for (var r_idx = tid; r_idx < rk; r_idx = r_idx + 64u) {
            var dh_val = 0.0;
            for (var j = 0u; j < dh; j = j + 1u) {
                dh_val = dh_val + weights[u1_off + j * rk + r_idx] * wg_d_pre[j];
            }
            wg_d_hidden[r_idx] = dh_val;
            let v_row = dv1_off + r_idx * dh;
            for (var j = 0u; j < dh; j = j + 1u) {
                seq_grads[v_row + j] = seq_grads[v_row + j] + dh_val * wg_sum_in[j];
            }
        }
        workgroupBarrier();

        let inv_z = 1.0 / z_ctx;
        for (var j = tid; j < dh; j = j + 64u) {
            var d_sum = 0.0;
            for (var r_idx = 0u; r_idx < rk; r_idx = r_idx + 1u) {
                d_sum = d_sum + weights[v1_off + r_idx * dh + j] * wg_d_hidden[r_idx];
            }
            let dp = wg_d_pre[j];
            let dx2 = dp * weights[wx_off + j] + d_sum;
            let dctx = dp * weights[wctx_off + j] + d_sum;

            out_x_dy[prev_dy_base + ft * 2u * dh + dh + j] = fwd_f32[dy2_base + ft * dh + j] + dx2;

            d_state[dg_off + j] = d_state[dg_off + j] + inv_z * dctx;
            for (var m = 0u; m < num_w; m = m + 1u) {
                let w_slot = u32(meta_i32[tm + 1u + m]);
                let w_val = fwd_f32[wval_base + ft * 4u + m];
                let s_idx = dslots_off + w_slot * dh + j;
                d_state[s_idx] = d_state[s_idx] + (w_val * inv_z) * dctx;
            }
        }
        workgroupBarrier();
    }
}
"#;
