use axonr::head::{
    CrossHead, DecodeOptions, HeadGrads, HeadPrediction, OutputHead, R_LOSS_SCALE,
    decode_prediction, decode_prediction_with_options, hybrid_loss, hybrid_loss_with_space,
};
use axonr::tokenizer::{Lexicon, SenseCandidate, SenseCoord};
use axonr::{AxonError, BITMASK_BITS, ErrorCode, ModelConfig};

#[test]
fn perfect_margin_prediction_yields_exact_zero_loss_and_gradient() {
    let target = SenseCoord::new(1, 3, 0.42, 0x0F0F_AAAA_5555_1234).expect("target");
    let mut bit_logits = [0.0f32; BITMASK_BITS];
    for (i, slot) in bit_logits.iter_mut().enumerate() {
        *slot = if ((target.bitmask >> i) & 1) == 1 {
            1.5
        } else {
            -1.5
        };
    }

    let pred = HeadPrediction {
        bit_logits,
        r_pred: target.coord,
        space_logit: 1.5,
    };
    let out = hybrid_loss(&pred, &target, 0.75, 0.1).expect("loss");

    assert_eq!(out.total, 0.0);
    assert_eq!(out.bit_loss, 0.0);
    assert_eq!(out.r_loss, 0.0);
    assert_eq!(out.space_loss, 0.0);
    assert_eq!(out.d_p_r, 0.0);
    assert_eq!(out.d_p_space, 0.0);
    assert!(out.d_p_bit.iter().all(|&g| g == 0.0));

    let out_sp = hybrid_loss_with_space(&pred, &target, true, 0.75, 0.1).expect("space loss");
    assert_eq!(out_sp.total, 0.0);
    assert_eq!(out_sp.d_p_space, 0.0);
}

#[test]
fn wrong_sign_bit_has_strong_nonzero_gradient_with_no_dead_zone() {
    let target = SenseCoord::new(1, 1, 0.2, 1u64).expect("target"); // bit 0 is +1
    let mut bit_logits = [-1.5f32; BITMASK_BITS];
    bit_logits[0] = -2.5; // strongly wrong sign on bit 0

    let pred = HeadPrediction {
        bit_logits,
        r_pred: 0.7, // |err| = 0.5 > delta = 0.1 (linear Huber regime)
        space_logit: -0.5,
    };
    let out = hybrid_loss(&pred, &target, 0.75, 0.1).expect("loss");

    assert!(out.d_p_bit[0] < 0.0, "must pull bit 0 strongly upward");
    assert!((out.d_p_r - R_LOSS_SCALE * 0.25 * 0.1).abs() < 1e-6);

    // Measure exact r_loss and gradient amplification at minimum inflection gap (err = 0.06).
    let inflection_pred = HeadPrediction {
        bit_logits: [1.5f32; BITMASK_BITS],
        r_pred: 0.26, // err = +0.06 vs target.coord = 0.20 (within quadratic Huber region)
        space_logit: 1.5,
    };
    let infl_out = hybrid_loss(&inflection_pred, &target, 0.75, 0.1).expect("infl loss");
    let expected_weight = R_LOSS_SCALE * (1.0 - 0.75);
    let expected_grad = expected_weight * 0.06;
    let expected_r_loss = expected_weight * 0.5 * 0.06 * 0.06;
    println!(
        "r_loss weight measurement (lambda=0.75, scale={R_LOSS_SCALE}): r_weight={expected_weight:.2} err=0.06 -> r_loss={:.6} d_p_r={:.6}",
        infl_out.r_loss, infl_out.d_p_r
    );
    assert!((infl_out.d_p_r - expected_grad).abs() < 1e-6);
    assert!((infl_out.r_loss - expected_r_loss).abs() < 1e-6);
}

#[test]
fn cross_head_and_hybrid_loss_gradients_match_finite_differences() {
    let cfg = ModelConfig::default();
    let dim = cfg.model_dim();
    let head = OutputHead::new(&cfg, 77).expect("head");
    let target = SenseCoord::new(2, 5, 0.63, 0xAAAA_00FF_1234_5678).expect("target");
    let y: Vec<f32> = (0..dim).map(|j| ((j as f32) * 0.17).sin() * 0.6).collect();

    let mut grads = HeadGrads::zeros(dim);
    let (_, dy) = head
        .loss_and_backward(&y, &target, &mut grads)
        .expect("loss_and_backward");

    let eval_with = |proj: &CrossHead, input: &[f32]| -> f32 {
        let p = proj.forward(input).expect("fwd");
        hybrid_loss(&p, &target, cfg.lambda, cfg.huber_delta)
            .expect("loss")
            .total
    };

    let eps = 1e-3_f32;

    for j in [0usize, 13, 39, 64, 79] {
        let mut y_p = y.clone();
        let mut y_m = y.clone();
        y_p[j] += eps;
        y_m[j] -= eps;
        let num_dy = (eval_with(head.projection(), &y_p) - eval_with(head.projection(), &y_m))
            / (2.0 * eps);
        assert!(
            (dy[j] - num_dy).abs() < 1e-3,
            "dy[{j}]: analytic={} numeric={}",
            dy[j],
            num_dy
        );

        let mut wp = head.projection().clone();
        let mut wm = head.projection().clone();
        wp.w_r[j] += eps;
        wm.w_r[j] -= eps;
        let num_wr = (eval_with(&wp, &y) - eval_with(&wm, &y)) / (2.0 * eps);
        assert!((grads.d_w_r[j] - num_wr).abs() < 1e-3);
    }

    for row in [0usize, 17, 63] {
        let col = (row * 3) % dim;
        let idx = row * dim + col;
        let mut wp = head.projection().clone();
        let mut wm = head.projection().clone();
        wp.w_bit[idx] += eps;
        wm.w_bit[idx] -= eps;
        let num = (eval_with(&wp, &y) - eval_with(&wm, &y)) / (2.0 * eps);
        assert!(
            (grads.d_w_bit[idx] - num).abs() < 1e-3,
            "d_w_bit[{row},{col}]: analytic={} numeric={}",
            grads.d_w_bit[idx],
            num
        );
    }
}

#[test]
fn popcnt_and_binary_search_decode_translates_directly_across_languages() {
    let mut lex = Lexicon::new();
    let cat_nat = lex.get_or_create_category("nature").expect("cat");
    let mask_liq = 0x0000_0000_00FF_00FF_u64;
    let mask_solid = 0xFF00_0000_0000_0000_u64;

    let sub_liq = lex
        .get_or_create_subcategory(cat_nat, "liquid", mask_liq)
        .expect("sub liq");
    let sub_solid = lex
        .get_or_create_subcategory(cat_nat, "solid", mask_solid)
        .expect("sub solid");

    // Multiple siblings sorted by r inside sub_liq
    let items = [
        (0.20, "water", "água"),
        (0.50, "milk", "leite"),
        (0.80, "oil", "óleo"),
    ];
    for (r, en_w, pt_w) in items {
        let c = SenseCoord::new(cat_nat, sub_liq, r, mask_liq).expect("c");
        lex.insert_entry("en", en_w, SenseCandidate::new(c, 1.0).expect("s"), Some(en_w))
            .expect("en");
        lex.insert_entry("pt", pt_w, SenseCandidate::new(c, 1.0).expect("s"), Some(en_w))
            .expect("pt");
    }
    let c_stone = SenseCoord::new(cat_nat, sub_solid, 0.30, mask_solid).expect("stone");
    lex.insert_entry(
        "en",
        "stone",
        SenseCandidate::new(c_stone, 1.0).expect("s"),
        Some("stone"),
    )
    .expect("stone");

    // Slightly noisy bitmask (1 flipped bit) and r_pred near 0.50 ("milk" / "leite")
    let noisy_mask = mask_liq ^ 1u64;
    let mut bit_logits = [0.0f32; BITMASK_BITS];
    for (i, slot) in bit_logits.iter_mut().enumerate() {
        *slot = if ((noisy_mask >> i) & 1) == 1 {
            0.8
        } else {
            -0.8
        };
    }
    let pred = HeadPrediction {
        bit_logits,
        r_pred: 0.53,
        space_logit: 0.75,
    };

    let dec_en = decode_prediction(&pred, &lex, "en").expect("decode en");
    let dec_pt = decode_prediction(&pred, &lex, "pt").expect("decode pt");

    assert_eq!(dec_en.subcategory, sub_liq);
    assert_eq!(dec_en.term, "milk");
    assert!(dec_en.leading_space);
    assert_eq!(dec_en.format_piece(), " milk");
    assert_eq!(dec_pt.term, "leite");
    assert!(dec_en.jaccard_score > 0.9);
}

#[test]
fn invalid_prediction_and_empty_decode_return_sanitized_errors() {
    let target = SenseCoord::new(0, 0, 0.5, 1).expect("t");
    let bad_pred = HeadPrediction {
        bit_logits: [0.0; BITMASK_BITS],
        r_pred: f32::NAN,
        space_logit: 0.0,
    };
    let err_loss = hybrid_loss(&bad_pred, &target, 0.75, 0.1).expect_err("nan");
    assert_eq!(err_loss, AxonError::new(ErrorCode::InvalidPredictionShape));
    assert_eq!(
        err_loss.sanitized_message(),
        "[ERR-0500001] Invalid output head prediction shape"
    );

    let empty_lex = Lexicon::new();
    let ok_pred = HeadPrediction {
        bit_logits: [0.1; BITMASK_BITS],
        r_pred: 0.5,
        space_logit: -0.5,
    };
    let err_dec = decode_prediction(&ok_pred, &empty_lex, "en").expect_err("empty");
    assert_eq!(err_dec, AxonError::new(ErrorCode::DecodeFailed));
    assert_eq!(
        err_dec.sanitized_message(),
        "[ERR-0500002] Output coordinate decoding failed"
    );

    let bad_opts = DecodeOptions {
        repetition_penalty: -0.1,
        ..DecodeOptions::default()
    };
    let err_opts = decode_prediction_with_options(&ok_pred, &empty_lex, "en", &[], &bad_opts)
        .expect_err("negative penalty");
    assert_eq!(err_opts, AxonError::new(ErrorCode::InvalidHyperparameter));
}

#[test]
fn bipolar_margin_decoding_respects_confidence_and_damps_repetition() {
    let mut lex = Lexicon::new();
    let cat = lex.get_or_create_category("test").expect("cat");

    // Two balanced 32-of-64 masks differing on 6 bits:
    // mask_a has bits 0..32 set; mask_b flips bits {0,1,2} off and {32,33,34} on.
    let mask_a: u64 = 0x0000_0000_FFFF_FFFF;
    let mask_b: u64 = (mask_a & !0x7) | (0x7u64 << 32);
    assert_eq!(mask_a.count_ones(), 32);
    assert_eq!(mask_b.count_ones(), 32);

    let sub_a = lex.get_or_create_subcategory(cat, "a", mask_a).expect("sa");
    let sub_b = lex.get_or_create_subcategory(cat, "b", mask_b).expect("sb");

    for (r, term) in [(0.20, "river"), (0.50, "stream"), (0.80, "ocean")] {
        let c = SenseCoord::new(cat, sub_a, r, mask_a).expect("ca");
        lex.insert_entry("en", term, SenseCandidate::new(c, 1.0).expect("s"), Some(term))
            .expect("ins a");
    }
    let cb = SenseCoord::new(cat, sub_b, 0.50, mask_b).expect("cb");
    lex.insert_entry("en", "stone", SenseCandidate::new(cb, 1.0).expect("s"), Some("stone"))
        .expect("ins b");

    // Construct logits matching mask_a strongly (+1/-1) on bits 0,1 (high confidence),
    // while 4 other bits (2 and 32,33,34) have tiny uncertain noise (+0.02/-0.02) favoring mask_b.
    // Hard binarization would pick mask_b (4 vs 2 bits), but bipolar margin picks mask_a!
    let mut bit_logits = [-1.0f32; BITMASK_BITS];
    bit_logits[..32].fill(1.0);
    bit_logits[2] = -0.02;
    bit_logits[32] = 0.02;
    bit_logits[33] = 0.02;
    bit_logits[34] = 0.02;

    let pred = HeadPrediction {
        bit_logits,
        r_pred: 0.51,
        space_logit: -0.4,
    };

    let dec = decode_prediction(&pred, &lex, "en").expect("margin decode");
    assert_eq!(dec.subcategory, sub_a);
    assert_eq!(dec.term, "stream");
    assert!(!dec.leading_space);
    assert_eq!(dec.format_piece(), "stream");
    assert!(dec.margin_score > 0.90);

    // Linear repetition damping shifts deterministically away from recently emitted "stream"
    let damped_opts = DecodeOptions {
        lambda: 0.75,
        candidate_subcategories: 4,
        repetition_penalty: 0.25,
        repetition_window: 4,
    };
    let dec_damped =
        decode_prediction_with_options(&pred, &lex, "en", &["river", "stream"], &damped_opts)
            .expect("damped decode");
    assert_ne!(dec_damped.term, "stream");
    assert_ne!(dec_damped.term, "river");
}

#[test]
fn space_channel_gradients_match_finite_differences() {
    use axonr::backend::CpuBackend;

    let cfg = ModelConfig::default();
    let dim = cfg.model_dim();
    let head = OutputHead::new(&cfg, 99).expect("head");
    let target = SenseCoord::new(1, 2, 0.40, 0xAAAA_5555_FFFF_0000).expect("target");
    let y: Vec<f32> = (0..dim).map(|j| ((j as f32) * 0.23).cos() * 0.5).collect();

    let mut grads = HeadGrads::zeros(dim);
    let (_, dy) = head
        .loss_and_backward_with_space_and_backend(
            &y,
            &target,
            true,
            &mut grads,
            &CpuBackend::single_thread(),
        )
        .expect("loss_and_backward_with_space");

    let eval_with = |proj: &CrossHead, input: &[f32]| -> f32 {
        let p = proj.forward(input).expect("fwd");
        hybrid_loss_with_space(&p, &target, true, cfg.lambda, cfg.huber_delta)
            .expect("loss")
            .total
    };

    let eps = 1e-3_f32;
    for j in [0usize, 17, 45, 79] {
        let mut y_p = y.clone();
        let mut y_m = y.clone();
        y_p[j] += eps;
        y_m[j] -= eps;
        let num_dy = (eval_with(head.projection(), &y_p) - eval_with(head.projection(), &y_m))
            / (2.0 * eps);
        assert!((dy[j] - num_dy).abs() < 1e-3);

        let mut wp = head.projection().clone();
        let mut wm = head.projection().clone();
        wp.w_space[j] += eps;
        wm.w_space[j] -= eps;
        let num_ws = (eval_with(&wp, &y) - eval_with(&wm, &y)) / (2.0 * eps);
        assert!((grads.d_w_space[j] - num_ws).abs() < 1e-3);
    }

    let mut bp = head.projection().clone();
    let mut bm = head.projection().clone();
    bp.d_space += eps;
    bm.d_space -= eps;
    let num_ds = (eval_with(&bp, &y) - eval_with(&bm, &y)) / (2.0 * eps);
    assert!((grads.d_d_space - num_ds).abs() < 1e-3);
}
