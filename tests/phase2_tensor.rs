use axonr::tensor::{
    AffineModulation, InitialTensorEncoder, chebyshev_basis, dequantize_slice_i8,
    quantize_slice_i8, synthesize_base,
};
use axonr::tokenizer::{
    DEFAULT_SIMILARITY_THRESHOLD, HybridTokenizer, Lexicon, ResolvedToken, SenseCandidate,
    SenseCoord,
};
use axonr::{AxonError, ErrorCode, ModelConfig};

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[test]
fn chebyshev_matches_exact_analytical_polynomials_and_bounds() {
    let r = 0.72_f32;
    let z = 2.0 * r - 1.0;
    let mut out = [0.0f32; 4];
    chebyshev_basis(r, &mut out).expect("chebyshev");

    let t1 = z;
    let t2 = 2.0 * z * z - 1.0;
    let t3 = 4.0 * z.powi(3) - 3.0 * z;
    let t4 = 8.0 * z.powi(4) - 8.0 * z * z + 1.0;

    assert!((out[0] - t1).abs() < 1e-6);
    assert!((out[1] - t2).abs() < 1e-6);
    assert!((out[2] - t3).abs() < 1e-6);
    assert!((out[3] - t4).abs() < 1e-6);

    for val in out {
        assert!((-1.0..=1.0).contains(&val));
    }
}

#[test]
fn base_synthesis_is_bounded_and_preserves_phase1_geometry_at_step_zero() {
    let cfg = ModelConfig::default();
    let mut lex = Lexicon::with_default_symbols().expect("symbols");

    let cat_nat = lex.get_or_create_category("nature").expect("nat");
    let cat_act = lex.get_or_create_category("action").expect("act");

    let mask_liquid = 0x0000_0000_0000_FFFF_u64;
    let mask_motion = 0xFFFF_0000_0000_0000_u64;

    let sub_liq = lex
        .get_or_create_subcategory(cat_nat, "liquid", mask_liquid)
        .expect("sub liq");
    let sub_mot = lex
        .get_or_create_subcategory(cat_act, "motion", mask_motion)
        .expect("sub mot");

    let c_water = SenseCoord::new(cat_nat, sub_liq, 0.25, mask_liquid).expect("water");
    let c_agua = SenseCoord::new(cat_nat, sub_liq, 0.255, mask_liquid).expect("agua");
    let c_run = SenseCoord::new(cat_act, sub_mot, 0.80, mask_motion).expect("run");

    lex.insert_entry("en", "water", SenseCandidate::new(c_water, 1.0).expect("s"), Some("water"))
        .expect("ins");
    lex.insert_entry("pt", "água", SenseCandidate::new(c_agua, 1.0).expect("s"), Some("water"))
        .expect("ins");
    lex.insert_entry("en", "run", SenseCandidate::new(c_run, 1.0).expect("s"), Some("run"))
        .expect("ins");

    let mut tok = HybridTokenizer::new(lex, &cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tok");
    let t_water = tok.tokenize("en", "water").expect("water");
    let t_agua = tok.tokenize("pt", "água").expect("agua");
    let t_run = tok.tokenize("en", "run").expect("run");

    let mut enc = InitialTensorEncoder::new(
        &cfg,
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
    )
    .expect("encoder");

    let x_water = enc.encode_sequence(&t_water).expect("enc water");
    let x_agua = enc.encode_sequence(&t_agua).expect("enc agua");
    let x_run = enc.encode_sequence(&t_run).expect("enc run");

    let h_water = synthesize_base(&t_water[0].coord, cfg.chebyshev_order).expect("h");
    assert_eq!(x_water[0], h_water);

    let norm_sq: f32 = x_water[0].iter().map(|v| v * v).sum();
    assert!(norm_sq <= cfg.model_dim() as f32 + 1e-4);

    let sim_aligned = dot(&x_water[0], &x_agua[0]);
    let sim_unrelated = dot(&x_water[0], &x_run[0]);
    assert!(sim_aligned > sim_unrelated);
}

#[test]
fn dynamic_modulation_grows_automatically_for_new_phase1_subcategories() {
    let cfg = ModelConfig::default();
    let mut enc = InitialTensorEncoder::new(&cfg, 1, 1).expect("enc");

    let dynamic_token = ResolvedToken {
        coord: SenseCoord::new(5, 42, 0.37, 0x00FF_00FF_00FF_00FF).expect("coord"),
        confidence: 1.0,
        leading_space: false,
        context_id: 0.0,
        context_mask: 0,
        context_weight: 0.20,
    };

    let xs = enc.encode_sequence(&[dynamic_token]).expect("encode dynamic");
    assert_eq!(xs.len(), 1);
    assert_eq!(xs[0].len(), cfg.model_dim());
    assert_eq!(enc.modulation().num_categories(), 6);
    assert_eq!(enc.modulation().num_subcategories(), 43);

    // Newly created rows must initialize to gamma=1, beta=0 -> x == h
    let expected_h = synthesize_base(&dynamic_token.coord, cfg.chebyshev_order).expect("h");
    assert_eq!(xs[0], expected_h);
}

#[test]
fn zero_activation_backward_matches_finite_differences_and_stays_sparse() {
    let cfg = ModelConfig::default();
    let dim = cfg.model_dim();
    let mut enc = InitialTensorEncoder::new(&cfg, 4, 8).expect("enc");

    // Perturb initial gamma and beta slightly to test non-trivial operating point
    {
        let g = enc.modulation_mut().gamma_row_mut(1).expect("g1");
        for (j, val) in g.iter_mut().enumerate() {
            *val = 0.8 + (j as f32) * 0.005;
        }
        let b = enc.modulation_mut().beta_row_mut(3).expect("b3");
        for (j, val) in b.iter_mut().enumerate() {
            *val = -0.2 + (j as f32) * 0.004;
        }
    }

    let tok_a = ResolvedToken {
        coord: SenseCoord::new(1, 3, 0.31, 0xAAAA_5555_00FF_0F0F).expect("a"),
        confidence: 1.0,
        leading_space: false,
        context_id: 0.0,
        context_mask: 0,
        context_weight: 0.20,
    };
    let tok_b = ResolvedToken {
        coord: SenseCoord::new(1, 5, 0.77, 0x0F0F_F0F0_1234_5678).expect("b"),
        confidence: 1.0,
        leading_space: true,
        context_id: 0.0,
        context_mask: 0,
        context_weight: 0.20,
    };
    let tokens = [tok_a, tok_b];

    // Linear objective L = sum_t <dx_t, x_t> so dL/dx_t == dx_t exactly
    let dx_a: Vec<f32> = (0..dim).map(|j| ((j as f32) * 0.13).sin()).collect();
    let dx_b: Vec<f32> = (0..dim).map(|j| ((j as f32) * 0.21).cos()).collect();
    let d_xs = vec![dx_a.clone(), dx_b.clone()];

    let grads = enc.backward_sequence(&tokens, &d_xs).expect("backward");

    // Active-only check: only category {1} and subcategories {3, 5} must exist
    assert_eq!(grads.d_gamma().len(), 1);
    assert!(grads.d_gamma().contains_key(&1));
    assert!(!grads.d_gamma().contains_key(&0));
    assert_eq!(grads.d_beta().len(), 2);
    assert!(grads.d_beta().contains_key(&3));
    assert!(grads.d_beta().contains_key(&5));
    assert!(!grads.d_beta().contains_key(&0));

    let eval_loss = |m: &AffineModulation| -> f32 {
        let mut base = vec![0.0f32; dim];
        let mut xa = vec![0.0f32; dim];
        let mut xb = vec![0.0f32; dim];
        m.forward_read_only(&tok_a.coord, &mut base, &mut xa)
            .expect("fwd a");
        m.forward_read_only(&tok_b.coord, &mut base, &mut xb)
            .expect("fwd b");
        dot(&dx_a, &xa) + dot(&dx_b, &xb)
    };

    let eps = 1e-3_f32;
    let d_gamma_1 = &grads.d_gamma()[&1];
    let d_beta_3 = &grads.d_beta()[&3];

    for j in [0usize, 17, 63, 64, 71, 79] {
        let mut m_plus = enc.modulation().clone();
        let mut m_minus = enc.modulation().clone();
        m_plus.gamma_row_mut(1).expect("g")[j] += eps;
        m_minus.gamma_row_mut(1).expect("g")[j] -= eps;
        let num_g = (eval_loss(&m_plus) - eval_loss(&m_minus)) / (2.0 * eps);
        assert!(
            (d_gamma_1[j] - num_g).abs() < 1e-3,
            "d_gamma mismatch at {j}: analytic={} numeric={}",
            d_gamma_1[j],
            num_g
        );

        let mut b_plus = enc.modulation().clone();
        let mut b_minus = enc.modulation().clone();
        b_plus.beta_row_mut(3).expect("b")[j] += eps;
        b_minus.beta_row_mut(3).expect("b")[j] -= eps;
        let num_b = (eval_loss(&b_plus) - eval_loss(&b_minus)) / (2.0 * eps);
        assert!(
            (d_beta_3[j] - num_b).abs() < 1e-3,
            "d_beta mismatch at {j}: analytic={} numeric={}",
            d_beta_3[j],
            num_b
        );
    }
}

#[test]
fn slice_quantization_round_trip_and_error_sanitization() {
    let src = [-1.0_f32, -0.5, 0.0, 0.5, 1.0];
    let mut q = [0i8; 5];
    let mut rec = [0.0f32; 5];

    quantize_slice_i8(&src, &mut q).expect("quant");
    dequantize_slice_i8(&q, &mut rec).expect("dequant");

    for (orig, approx) in src.iter().zip(rec.iter()) {
        assert!((orig - approx).abs() <= 1.0 / 127.0 + 1e-6);
    }

    let err = quantize_slice_i8(&[f32::NAN; 5], &mut q).expect_err("nan must fail");
    assert_eq!(err, AxonError::new(ErrorCode::InvalidQuantizationInput));
    assert_eq!(
        err.sanitized_message(),
        "[ERR-0300001] Non-finite value in quantization input"
    );
}
