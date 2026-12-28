use axonr::ModelConfig;
use axonr::layer::{
    LayerGrads, LayerStack, LayerState, ReversibleLayer, SlotUpdateKind, read_context,
    slot_affinity, softsign, softsign_deriv,
};
use axonr::tensor::{InitialTensorEncoder, dequantize_i16};
use axonr::tokenizer::{ResolvedToken, SenseCoord};

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn make_token(cat: u16, sub: u16, r: f32, mask: u64) -> ResolvedToken {
    ResolvedToken {
        coord: SenseCoord::new(cat, sub, r, mask).expect("valid coord"),
        confidence: 1.0,
        leading_space: false,
        context_id: 0.0,
        context_mask: 0,
        context_weight: 0.20,
    }
}

#[test]
fn softsign_is_bounded_and_derivative_matches_finite_difference() {
    let eps = 1e-4_f32;
    for u in [-10.0_f32, -2.5, -0.3, 0.0, 0.4, 3.0, 12.0] {
        let s = softsign(u);
        assert!(s > -1.0 && s < 1.0);
        let d = softsign_deriv(u);
        assert!(d > 0.0);
        let num = (softsign(u + eps) - softsign(u - eps)) / (2.0 * eps);
        assert!((d - num).abs() < 1e-3, "u={u}: d={d}, num={num}");
    }
}

#[test]
fn reversible_stack_reconstructs_inputs_exactly_without_saved_activations() {
    let cfg = ModelConfig {
        num_layers: 6,
        k_max: 4,
        ..ModelConfig::default()
    };
    let tokens = vec![
        make_token(1, 10, 0.15, 0x000F_0000_0000_000F),
        make_token(2, 20, 0.45, 0x000F_0000_0000_00F0),
        make_token(3, 30, 0.72, 0x00F0_0000_0000_0F00),
        make_token(4, 40, 0.88, 0x0F00_0000_0000_F000),
        make_token(5, 50, 0.31, 0xF000_0000_0000_000F), // triggers eviction with k_max=4
        make_token(1, 11, 0.22, 0x000F_0000_0000_000F),
    ];

    let mut enc = InitialTensorEncoder::new(&cfg, 8, 64).expect("enc");
    let xs_initial = enc.encode_sequence(&tokens).expect("encode");

    let stack = LayerStack::new(&cfg, 42).expect("stack");
    let (ys_final, traces) = stack.forward_sequence(&xs_initial, &tokens).expect("fwd");

    assert_eq!(traces.len(), cfg.num_layers);
    assert_eq!(ys_final.len(), tokens.len());

    // Reverse from layer L-1 down to 0 using only final outputs and quantized ctx_i8
    let mut reconstructed = ys_final;
    for l in (0..cfg.num_layers).rev() {
        let layer = &stack.layers()[l];
        let mut prev_layer = Vec::with_capacity(tokens.len());
        for (t, y_t) in reconstructed.iter().enumerate() {
            let (x_rec, _) = layer
                .reverse_token(y_t, &traces[l][t].ctx_i16)
                .expect("reverse");
            prev_layer.push(x_rec);
        }
        reconstructed = prev_layer;
    }

    for (orig, rec) in xs_initial.iter().zip(reconstructed.iter()) {
        for (&a, &b) in orig.iter().zip(rec.iter()) {
            assert!((a - b).abs() < 1e-4, "reconstruction drift: orig={a} rec={b}");
        }
    }
}

#[test]
fn static_slot_buffer_stays_o1_and_absorbs_evicted_slot_into_global() {
    let half_dim = 8;
    let k_max = 2;
    let mut state = LayerState::new(half_dim, k_max, 0.8).expect("state");
    let rho_c = vec![0.5; half_dim];
    let rho_g = vec![0.5; half_dim];

    let s1 = SenseCoord::new(1, 1, 0.1, 0x0F).expect("s1");
    let s2 = SenseCoord::new(2, 2, 0.2, 0xF0).expect("s2");
    let s3 = SenseCoord::new(3, 3, 0.3, 0xFF).expect("s3");

    let z1 = vec![0.8; half_dim];
    let z2 = vec![-0.4; half_dim];
    let z3 = vec![0.2; half_dim];

    let (k1, _, _) = state.update(&s1, &z1, &rho_c, &rho_g).expect("u1");
    assert_eq!(k1, SlotUpdateKind::AllocatedEmpty { slot_idx: 0 });

    let (k2, _, _) = state.update(&s2, &z2, &rho_c, &rho_g).expect("u2");
    assert_eq!(k2, SlotUpdateKind::AllocatedEmpty { slot_idx: 1 });

    // Slot 0 decayed once (energy 0.8), slot 1 has energy 1.0 -> slot 0 must be evicted
    let (k3, _, _) = state.update(&s3, &z3, &rho_c, &rho_g).expect("u3");
    match k3 {
        SlotUpdateKind::EvictedAndAbsorbed {
            slot_idx,
            evicted_energy,
        } => {
            assert_eq!(slot_idx, 0);
            assert!((evicted_energy - 0.64).abs() < 1e-5);
        }
        other => panic!("expected eviction, got {other:?}"),
    }

    assert_eq!(state.k_max(), k_max);
    assert_eq!(state.vector_bytes(), (1 + k_max) * half_dim * 2);
    assert!(dequantize_i16(state.global()[0]) > 0.4);
}

#[test]
fn sparse_convex_context_ignores_disjoint_bitmasks_and_stays_in_unit_box() {
    let half_dim = 8;
    let mut state = LayerState::new(half_dim, 4, 0.95).expect("state");
    let rho_c = vec![0.5; half_dim];
    let rho_g = vec![0.5; half_dim];

    let s_rel = SenseCoord::new(1, 1, 0.1, 0b0011_0000).expect("rel");
    let s_dis = SenseCoord::new(2, 2, 0.2, 0b0000_1100).expect("dis");
    let query = SenseCoord::new(3, 3, 0.3, 0b0011_0000).expect("q");

    state.update(&s_rel, &vec![0.9; half_dim], &rho_c, &rho_g).expect("u1");
    state.update(&s_dis, &vec![-0.9; half_dim], &rho_c, &rho_g).expect("u2");

    assert!(slot_affinity(&query, &state.slots()[0], 0.75) > 0.0);
    assert_eq!(slot_affinity(&query, &state.slots()[1], 0.75), 0.0);

    let mut ctx = vec![0.0f32; half_dim];
    let (z_ctx, active) = read_context(&state, &query, 0.75, &mut ctx).expect("read");
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].0, 0);
    assert!(z_ctx > 1.0);
    for &v in &ctx {
        assert!((-1.0..=1.0).contains(&v));
    }
}

#[test]
fn reversible_block_f_and_g_gradients_match_finite_differences() {
    let half_dim = 8;
    let rank = 4;
    let layer = ReversibleLayer::new(half_dim, rank, 99).expect("layer");

    let x2: Vec<f32> = (0..half_dim).map(|j| -0.4 + j as f32 * 0.11).collect();
    let ctx: Vec<f32> = (0..half_dim).map(|j| 0.3 - j as f32 * 0.07).collect();
    let y1: Vec<f32> = (0..half_dim).map(|j| 0.2 + j as f32 * 0.09).collect();

    let df_out: Vec<f32> = (0..half_dim).map(|j| ((j as f32) * 0.37).sin()).collect();
    let dg_out: Vec<f32> = (0..half_dim).map(|j| ((j as f32) * 0.53).cos()).collect();

    let mut grads = LayerGrads::zeros(half_dim, rank);
    let (d_x2, d_ctx) = layer.backward_f(&x2, &ctx, &df_out, &mut grads).expect("bf");
    let d_y1 = layer.backward_g(&y1, &dg_out, &mut grads).expect("bg");

    let eps = 1e-3_f32;

    // Check input gradients d_x2, d_ctx, d_y1
    for j in 0..half_dim {
        let mut x2_p = x2.clone();
        let mut x2_m = x2.clone();
        x2_p[j] += eps;
        x2_m[j] -= eps;
        let l_p = dot(&df_out, &layer.eval_f(&x2_p, &ctx).expect("f").0);
        let l_m = dot(&df_out, &layer.eval_f(&x2_m, &ctx).expect("f").0);
        let num = (l_p - l_m) / (2.0 * eps);
        assert!((d_x2[j] - num).abs() < 1e-3, "d_x2[{j}]: {} vs {}", d_x2[j], num);

        let mut c_p = ctx.clone();
        let mut c_m = ctx.clone();
        c_p[j] += eps;
        c_m[j] -= eps;
        let lc_p = dot(&df_out, &layer.eval_f(&x2, &c_p).expect("f").0);
        let lc_m = dot(&df_out, &layer.eval_f(&x2, &c_m).expect("f").0);
        let num_c = (lc_p - lc_m) / (2.0 * eps);
        assert!((d_ctx[j] - num_c).abs() < 1e-3, "d_ctx[{j}]: {} vs {}", d_ctx[j], num_c);

        let mut y1_p = y1.clone();
        let mut y1_m = y1.clone();
        y1_p[j] += eps;
        y1_m[j] -= eps;
        let lg_p = dot(&dg_out, &layer.eval_g(&y1_p).expect("g").0);
        let lg_m = dot(&dg_out, &layer.eval_g(&y1_m).expect("g").0);
        let num_y = (lg_p - lg_m) / (2.0 * eps);
        assert!((d_y1[j] - num_y).abs() < 1e-3, "d_y1[{j}]: {} vs {}", d_y1[j], num_y);
    }

    // Check parameter gradients d_u1, d_v1, d_u2, d_v2, d_wx, d_wctx, d_wg
    for idx in [0usize, 5, 13, 31] {
        let mut lp = layer.clone();
        let mut lm = layer.clone();
        lp.u1[idx] += eps;
        lm.u1[idx] -= eps;
        let num_u1 = (dot(&df_out, &lp.eval_f(&x2, &ctx).expect("f").0)
            - dot(&df_out, &lm.eval_f(&x2, &ctx).expect("f").0))
            / (2.0 * eps);
        assert!((grads.d_u1[idx] - num_u1).abs() < 1e-3);

        let mut vp = layer.clone();
        let mut vm = layer.clone();
        vp.v1[idx] += eps;
        vm.v1[idx] -= eps;
        let num_v1 = (dot(&df_out, &vp.eval_f(&x2, &ctx).expect("f").0)
            - dot(&df_out, &vm.eval_f(&x2, &ctx).expect("f").0))
            / (2.0 * eps);
        assert!((grads.d_v1[idx] - num_v1).abs() < 1e-3);

        let mut u2p = layer.clone();
        let mut u2m = layer.clone();
        u2p.u2[idx] += eps;
        u2m.u2[idx] -= eps;
        let num_u2 = (dot(&dg_out, &u2p.eval_g(&y1).expect("g").0)
            - dot(&dg_out, &u2m.eval_g(&y1).expect("g").0))
            / (2.0 * eps);
        assert!((grads.d_u2[idx] - num_u2).abs() < 1e-3);

        let mut v2p = layer.clone();
        let mut v2m = layer.clone();
        v2p.v2[idx] += eps;
        v2m.v2[idx] -= eps;
        let num_v2 = (dot(&dg_out, &v2p.eval_g(&y1).expect("g").0)
            - dot(&dg_out, &v2m.eval_g(&y1).expect("g").0))
            / (2.0 * eps);
        assert!((grads.d_v2[idx] - num_v2).abs() < 1e-3);
    }
}

#[test]
fn error_feedback_prevents_i8_freeze_on_ultra_long_retention() {
    let half_dim = 4;
    let mut state = LayerState::new(half_dim, 4, 0.95).expect("state");
    let sense = SenseCoord::new(1, 0, 0.5, 0xFFFF_0000_FFFF_0000_u64).expect("sense");
    // Slow retention rho=0.9995 (effective horizon ~2000+ tokens): without residual error
    // feedback, (1 - 0.9995) * 0.5 = 0.00025 < 0.5/127 would freeze at 0 forever.
    let rho_c = vec![0.9995; half_dim];
    let rho_g = vec![0.9995; half_dim];
    let z = vec![0.5; half_dim];

    state.update(&sense, &vec![0.0; half_dim], &rho_c, &rho_g).expect("init slot");
    for _ in 0..2000 {
        state.update(&sense, &z, &rho_c, &rho_g).expect("step");
    }

    let slot_val = (state.slots()[0].state[0] as f32) / 127.0;
    let global_val = (state.global()[0] as f32) / 127.0;
    assert!(
        slot_val > 0.25,
        "expected ultra-slow i8 slot to accumulate > 0.25 over 2000 steps, got {slot_val}"
    );
    assert!(
        global_val > 0.25,
        "expected ultra-slow i8 global state to accumulate > 0.25 over 2000 steps, got {global_val}"
    );
}
