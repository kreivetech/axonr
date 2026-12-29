use axonr::layer::LayerStack;
use axonr::tokenizer::{
    DEFAULT_SIMILARITY_THRESHOLD, HybridTokenizer, Lexicon, ResolvedToken, SenseCandidate,
    SenseCoord,
};
use axonr::train::{AxonModel, FactoredMatrixState, Trainer, algebraic_lr, backward_stack};
use axonr::{AxonError, ErrorCode, ModelConfig, TrainConfig};

fn build_training_lexicon() -> Lexicon {
    let mut lex = Lexicon::with_default_symbols().expect("symbols");

    let cat_actor = lex.get_or_create_category("actor").expect("actor");
    let cat_action = lex.get_or_create_category("action").expect("action");
    let cat_nature = lex.get_or_create_category("nature").expect("nature");
    let cat_unused = lex.get_or_create_category("unused").expect("unused");

    let m_actor = 0x0001_0000_0000_000F_u64;
    let m_action = 0x0002_0000_0000_00F0_u64;
    let m_liquid = 0x0004_0000_0000_0F00_u64;
    let m_unused = 0x8000_0000_0000_0000_u64;

    let s_actor = lex
        .get_or_create_subcategory(cat_actor, "person", m_actor)
        .expect("s_actor");
    let s_action = lex
        .get_or_create_subcategory(cat_action, "consume", m_action)
        .expect("s_action");
    let s_liquid = lex
        .get_or_create_subcategory(cat_nature, "liquid", m_liquid)
        .expect("s_liquid");
    let s_unused = lex
        .get_or_create_subcategory(cat_unused, "dormant", m_unused)
        .expect("s_unused");

    let entries = [
        (cat_actor, s_actor, 0.25, m_actor, "cat", "gato"),
        (cat_action, s_action, 0.40, m_action, "drinks", "bebe"),
        (cat_nature, s_liquid, 0.65, m_liquid, "water", "água"),
        (cat_unused, s_unused, 0.50, m_unused, "stone", "pedra"),
    ];

    for (c, s, r, mask, en_w, pt_w) in entries {
        let coord = SenseCoord::new(c, s, r, mask).expect("coord");
        lex.insert_entry("en", en_w, SenseCandidate::new(coord, 1.0).expect("s"), Some(en_w))
            .expect("en");
        lex.insert_entry("pt", pt_w, SenseCandidate::new(coord, 1.0).expect("s"), Some(en_w))
            .expect("pt");
    }

    lex
}

#[test]
fn end_to_end_cpu_training_converges_and_decodes_multilingually() {
    let model_cfg = ModelConfig {
        num_layers: 3,
        rank: 8,
        k_max: 8,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 2e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 1,
    };

    let lex = build_training_lexicon();
    let mut tok = HybridTokenizer::new(lex, &model_cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tok");
    let tokens = tok.tokenize("en", "cat drinks water").expect("tokenize");

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        1234,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    let first = trainer.train_step(&mut model, &tokens).expect("step 1");
    let mut last = first;
    for _ in 0..79 {
        last = trainer.train_step(&mut model, &tokens).expect("step");
    }

    assert_eq!(last.step, 80);
    assert!(
        last.mean_loss < first.mean_loss * 0.2,
        "expected strong convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    // Active-Only invariant: untouched "unused" category and subcategory must remain at init (1.0 / 0.0)
    let unused_cat = tok
        .lexicon()
        .categories()
        .iter()
        .find(|c| c.name == "unused")
        .expect("unused cat")
        .id;
    let unused_sub = tok
        .lexicon()
        .subcategories()
        .iter()
        .find(|s| s.name == "dormant")
        .expect("unused sub")
        .id;

    let g_unused = model
        .encoder()
        .modulation()
        .gamma_row(unused_cat)
        .expect("g");
    let b_unused = model
        .encoder()
        .modulation()
        .beta_row(unused_sub)
        .expect("b");
    assert!(g_unused.iter().all(|&v| v == 1.0));
    assert!(b_unused.iter().all(|&v| v == 0.0));

    // Predict next word after "cat drinks" directly in English AND translated into Portuguese
    // including the learned structural leading_space flag (" water" / " água")
    let prompt = &tokens[..2];
    let pred_en = model
        .decode_next(prompt, tok.lexicon(), "en")
        .expect("decode en");
    let pred_pt = model
        .decode_next(prompt, tok.lexicon(), "pt")
        .expect("decode pt");

    assert_eq!(pred_en.term, "water");
    assert!(pred_en.leading_space);
    assert_eq!(pred_en.format_piece(), " water");
    assert_eq!(pred_pt.term, "água");
    assert!(pred_pt.leading_space);
}

#[test]
fn full_sequence_reverse_scan_propagates_gradients_beyond_sixteen_tokens() {
    let cfg = ModelConfig {
        num_layers: 2,
        rank: 4,
        k_max: 4,
        ..ModelConfig::default()
    };
    let dim = cfg.model_dim();
    let seq_len = 24;

    let tokens: Vec<ResolvedToken> = (0..seq_len)
        .map(|t| ResolvedToken {
            coord: SenseCoord::new(1, 1, ((t % 10) as f32) * 0.09, 0x00FF_00FF_0000_0001)
                .expect("coord"),
            confidence: 1.0,
            leading_space: t > 0,
            context_id: 0,
            context_weight: 0.20,
        })
        .collect();

    let xs: Vec<Vec<f32>> = (0..seq_len)
        .map(|t| (0..dim).map(|j| (((t + j) as f32) * 0.13).sin() * 0.5).collect())
        .collect();

    let stack = LayerStack::new(&cfg, 77).expect("stack");
    let (final_ys, traces) = stack.forward_sequence(&xs, &tokens).expect("fwd");

    // Inject non-zero loss gradient ONLY at the final token t = 23
    let mut d_ys = vec![vec![0.0f32; dim]; seq_len];
    d_ys[seq_len - 1] = vec![1.0; dim];

    let (d_xs, _) = backward_stack(&stack, &final_ys, &d_ys, &traces, cfg.k_max).expect("bwd");

    // Gradient must flow all the way back to t = 0 without truncation
    let norm_t0: f32 = d_xs[0].iter().map(|v| v.abs()).sum();
    assert!(
        norm_t0 > 1e-5,
        "expected non-truncated gradient reaching t=0, got sum={norm_t0}"
    );
}

#[test]
fn factored_matrix_state_uses_row_plus_col_memory_and_reduces_error() {
    let mut state = FactoredMatrixState::new(16, 40).expect("state");
    assert_eq!(state.state_len(), 16 + 40);

    let cfg = TrainConfig {
        learning_rate: 5e-2,
        weight_decay: 0.0,
        ..TrainConfig::default()
    };
    let mut w = vec![1.0f32; 16 * 40];
    for _ in 0..30 {
        let grad = w.clone(); // minimize 0.5 * ||w||^2
        state.step(&mut w, &grad, &cfg).expect("step");
    }

    let max_abs = w.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
    assert!(max_abs < 0.25, "expected weights shrunk near zero, got {max_abs}");
}

#[test]
fn short_sequence_and_non_finite_gradient_return_sanitized_errors() {
    let model_cfg = ModelConfig {
        num_layers: 1,
        rank: 4,
        k_max: 4,
        ..ModelConfig::default()
    };
    let mut model = AxonModel::new(model_cfg.clone(), 2, 2, 1).expect("model");
    let mut trainer = Trainer::new(&model_cfg, TrainConfig::default()).expect("trainer");

    let one_token = [ResolvedToken {
        coord: SenseCoord::new(0, 0, 0.5, 1).expect("c"),
        confidence: 1.0,
        leading_space: false,
        context_id: 0,
        context_weight: 0.20,
    }];
    let err = trainer
        .train_step(&mut model, &one_token)
        .expect_err("len < 2 must fail");
    assert_eq!(err, AxonError::new(ErrorCode::EmptySequence));
    assert_eq!(
        err.sanitized_message(),
        "[ERR-0600001] Training sequence must contain at least two tokens"
    );

    let mut mat_state = FactoredMatrixState::new(2, 2).expect("ms");
    let mut w = [0.0f32; 4];
    let nan_err = mat_state
        .step(&mut w, &[f32::NAN, 0.0, 0.0, 0.0], &TrainConfig::default())
        .expect_err("nan grad");
    assert_eq!(nan_err, AxonError::new(ErrorCode::NonFiniteGradient));
    assert_eq!(
        nan_err.sanitized_message(),
        "[ERR-0600002] Non-finite gradient detected during training"
    );
}

#[test]
fn trainer_dispatches_end_to_end_through_active_backend_with_cpu_parity() {
    use axonr::backend::{ActiveBackend, ComputeBackend, CpuBackend};

    let model_cfg = ModelConfig {
        num_layers: 2,
        rank: 8,
        k_max: 4,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 1e-2,
        ..TrainConfig::default()
    };

    let lex = build_training_lexicon();
    let mut tok = HybridTokenizer::new(lex, &model_cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tok");
    let tokens = tok.tokenize("en", "cat drinks water").expect("tokenize");

    let mut model_cpu = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        2026,
    )
    .expect("model cpu");
    let mut model_auto = model_cpu.clone();

    let mut trainer_cpu = Trainer::with_backend(
        &model_cfg,
        train_cfg.clone(),
        ActiveBackend::Cpu(CpuBackend::single_thread()),
    )
    .expect("trainer cpu");
    let mut trainer_auto = Trainer::new(&model_cfg, train_cfg).expect("trainer auto");

    assert!(!trainer_auto.backend().capabilities().name.is_empty());

    let mut last_cpu = trainer_cpu
        .train_step(&mut model_cpu, &tokens)
        .expect("cpu step 1");
    let mut last_auto = trainer_auto
        .train_step(&mut model_auto, &tokens)
        .expect("auto step 1");
    assert!(
        (last_cpu.mean_loss - last_auto.mean_loss).abs() < 1e-4,
        "step 1 parity: cpu={} auto={}",
        last_cpu.mean_loss,
        last_auto.mean_loss
    );

    let initial_loss = last_auto.mean_loss;
    for _ in 0..4 {
        last_cpu = trainer_cpu
            .train_step(&mut model_cpu, &tokens)
            .expect("cpu step");
        last_auto = trainer_auto
            .train_step(&mut model_auto, &tokens)
            .expect("auto step");
        assert!(
            (last_cpu.mean_loss - last_auto.mean_loss).abs() < 1e-3,
            "multi-step parity: cpu={} auto={}",
            last_cpu.mean_loss,
            last_auto.mean_loss
        );
    }

    assert!(last_auto.mean_loss < initial_loss);
}

#[test]
fn model_bundle_save_and_load_preserves_exact_predictions_and_sanitizes_corruption() {
    let model_cfg = ModelConfig {
        num_layers: 2,
        rank: 8,
        k_max: 4,
        ..ModelConfig::default()
    };
    let lex = build_training_lexicon();
    let mut tok = HybridTokenizer::new(lex, &model_cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tok");
    let tokens = tok.tokenize("en", "cat drinks water").expect("tokens");

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        31415,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, TrainConfig::default()).expect("trainer");
    trainer.train_step(&mut model, &tokens).expect("step");

    let pred_before = model.predict_next(&tokens[..2]).expect("pred before");

    let dir = std::env::temp_dir().join(format!("axonr_bundle_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    model.save_bundle(tok.lexicon(), &dir).expect("save_bundle");
    assert!(dir.join("model.axon").is_file());
    assert!(dir.join("config.json").is_file());
    assert!(dir.join("lexicon").join("en.tsv").is_file());

    let (mut reloaded_model, reloaded_lex) = AxonModel::load_bundle(&dir).expect("load_bundle");
    let pred_after = reloaded_model
        .predict_next(&tokens[..2])
        .expect("pred after");
    assert_eq!(pred_before, pred_after);
    assert_eq!(
        reloaded_lex.subcategory_count(),
        tok.lexicon().subcategory_count()
    );

    // Corrupted checkpoint header returns sanitized [ERR-0600005]
    let bad_path = dir.join("corrupt.axon");
    std::fs::write(&bad_path, b"NOPE1234").expect("write bad");
    let err = AxonModel::load_checkpoint(&bad_path).expect_err("corrupt must fail");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(err, AxonError::new(ErrorCode::CheckpointFormatInvalid));
    assert_eq!(
        err.sanitized_message(),
        "[ERR-0600005] Invalid or corrupted model checkpoint format"
    );
}

#[test]
fn train_batch_lr_control_and_algebraic_schedule_work_cleanly() {
    let model_cfg = ModelConfig {
        num_layers: 2,
        rank: 8,
        k_max: 4,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 2e-2,
        ..TrainConfig::default()
    };

    let lex = build_training_lexicon();
    let mut tok = HybridTokenizer::new(lex, &model_cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tok");
    let seq1 = tok.tokenize("en", "cat drinks water").expect("seq1");
    let seq2 = tok.tokenize("pt", "gato bebe água").expect("seq2");

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        909,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    // Empty batch must return sanitized EmptySequence
    let empty_err = trainer.train_batch(&mut model, &[]).expect_err("empty batch");
    assert_eq!(empty_err, AxonError::new(ErrorCode::EmptySequence));

    // Invalid LR must return sanitized InvalidHyperparameter
    assert_eq!(
        trainer.set_learning_rate(0.0).expect_err("zero lr"),
        AxonError::new(ErrorCode::InvalidHyperparameter)
    );
    assert_eq!(
        trainer.set_learning_rate(f32::NAN).expect_err("nan lr"),
        AxonError::new(ErrorCode::InvalidHyperparameter)
    );

    // Algebraic warmup + hyperbolic decay check
    let lr0 = algebraic_lr(1e-2, 1e-3, 0, 10, 0.01);
    let lr9 = algebraic_lr(1e-2, 1e-3, 9, 10, 0.01);
    let lr110 = algebraic_lr(1e-2, 1e-3, 110, 10, 0.01);
    assert!(lr0 > 1e-3 && lr0 < lr9);
    assert!((lr9 - 1e-2).abs() < 1e-6);
    assert!(lr110 < lr9 && lr110 > 1e-3);

    // Multi-sequence batch training with dynamic LR update preserving step_count
    let batch: [&[ResolvedToken]; 2] = [&seq1, &seq2];
    let first = trainer.train_batch(&mut model, &batch).expect("batch 1");
    let mut last = first;
    for step in 1..40u64 {
        let lr = algebraic_lr(2e-2, 2e-3, step, 5, 0.02);
        trainer.set_learning_rate(lr).expect("set lr");
        last = trainer.train_batch(&mut model, &batch).expect("batch");
    }

    assert_eq!(last.step, 40);
    assert!(last.mean_loss < first.mean_loss * 0.35);
    assert!((trainer.learning_rate() - algebraic_lr(2e-2, 2e-3, 39, 5, 0.02)).abs() < 1e-7);
}

#[test]
fn incremental_generation_session_matches_full_sequence_predict_next_exactly() {
    let model_cfg = ModelConfig {
        num_layers: 3,
        rank: 8,
        k_max: 6,
        ..ModelConfig::default()
    };
    let lex = build_training_lexicon();
    let mut tok = HybridTokenizer::new(lex, &model_cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tok");
    let tokens = tok
        .tokenize("en", "cat drinks water.\ncat drinks")
        .expect("tokens");
    assert!(tokens.len() >= 6);

    let mut model = AxonModel::new(
        model_cfg,
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        4242,
    )
    .expect("model");

    // Full-sequence reference prediction
    let pred_full = model.predict_next(&tokens).expect("full");

    // Incremental O(1) session: feed prompt prefix, then step remaining tokens one by one
    let split = tokens.len() - 3;
    let mut session = model.start_session().expect("session");
    let _ = model
        .feed_prompt_session(&mut session, &tokens[..split])
        .expect("feed prompt");
    let mut pred_inc = None;
    for t in &tokens[split..] {
        pred_inc = Some(model.step_session(&mut session, t).expect("step"));
    }
    let pred_inc = pred_inc.expect("final pred");

    assert_eq!(session.steps_processed(), tokens.len());
    assert!(model.encoder().base_cache_len() > 0);
    assert!((pred_full.r_pred - pred_inc.r_pred).abs() < 1e-6);
    for i in 0..64 {
        assert!(
            (pred_full.bit_logits[i] - pred_inc.bit_logits[i]).abs() < 1e-6,
            "bit {i} mismatch: full={} inc={}",
            pred_full.bit_logits[i],
            pred_inc.bit_logits[i]
        );
    }
}

#[test]
fn zero_dictionary_multi_sentence_training_learns_emergent_proximity_and_answers() {
    let model_cfg = ModelConfig {
        num_layers: 4,
        rank: 16,
        k_max: 16,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 2e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 1,
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("default tok");
    let corpus = [
        "User: What does the cat drink? Assistant: milk.",
        "User: Where do you deposit money? Assistant: bank.",
        "User: Where do you sit in the park? Assistant: bench.",
    ];
    let seqs: Vec<_> = corpus
        .iter()
        .map(|s| tok.tokenize("en", s).expect("tokenize sentence"))
        .collect();
    let batch_refs: Vec<&[_]> = seqs.iter().map(Vec::as_slice).collect();

    // Live Jaccard proximity must spawn multiple emergent categories with zero hardcoded "dynamic"
    assert!(tok.lexicon().category_count() > 2);
    assert!(tok.lexicon().categories().iter().all(|c| c.name != "dynamic"));

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        2026,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    let first = trainer.train_batch(&mut model, &batch_refs).expect("step 1");
    let mut last = first;
    for _ in 0..299 {
        last = trainer.train_batch(&mut model, &batch_refs).expect("step");
    }

    assert!(
        last.mean_loss < first.mean_loss * 0.25,
        "expected convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    let cases = [
        ("User: What does the cat drink? Assistant:", "milk"),
        ("User: Where do you deposit money? Assistant:", "bank"),
        ("User: Where do you sit in the park? Assistant:", "bench"),
    ];
    for (prompt_str, expected_term) in cases {
        let prompt = tok.tokenize("en", prompt_str).expect("prompt");
        let pred = model
            .decode_next(&prompt, tok.lexicon(), "en")
            .expect("decode answer");
        assert_eq!(
            pred.term, expected_term,
            "prompt '{prompt_str}' decoded '{}' instead of '{expected_term}'",
            pred.term
        );
        assert!(pred.leading_space);
    }
}

#[test]
fn zero_dictionary_arithmetic_training_learns_simple_math_answers() {
    let model_cfg = ModelConfig {
        num_layers: 4,
        rank: 16,
        k_max: 16,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 2e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 1,
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("default tok");
    let corpus = [
        "User: What is 1 + 1? Assistant: 2.",
        "User: What is 2 + 3? Assistant: 5.",
        "User: What is 4 + 4? Assistant: 8.",
    ];
    let seqs: Vec<_> = corpus
        .iter()
        .map(|s| tok.tokenize("en", s).expect("tokenize math"))
        .collect();
    let batch_refs: Vec<&[_]> = seqs.iter().map(Vec::as_slice).collect();

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        777,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    let first = trainer.train_batch(&mut model, &batch_refs).expect("step 1");
    let mut last = first;
    for _ in 0..299 {
        last = trainer.train_batch(&mut model, &batch_refs).expect("step");
    }

    assert!(
        last.mean_loss < first.mean_loss * 0.25,
        "expected math convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    let cases = [
        ("User: What is 1 + 1? Assistant:", "2"),
        ("User: What is 2 + 3? Assistant:", "5"),
        ("User: What is 4 + 4? Assistant:", "8"),
    ];
    for (prompt_str, expected_digit) in cases {
        let prompt = tok.tokenize("en", prompt_str).expect("math prompt");
        let pred = model
            .decode_next(&prompt, tok.lexicon(), "en")
            .expect("decode math");
        assert_eq!(
            pred.term, expected_digit,
            "math prompt '{prompt_str}' decoded '{}' instead of '{expected_digit}'",
            pred.term
        );
        assert!(pred.leading_space);
    }
}

#[test]
fn zero_dictionary_code_training_learns_programming_completions() {
    let model_cfg = ModelConfig {
        num_layers: 4,
        rank: 16,
        k_max: 16,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 2e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 1,
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("default tok");
    let corpus = [
        "fn add_nums(a, b) { return a + b; }",
        "let user_name = get_user(id);",
        "def compute_sum(x, y): return x + y",
    ];
    let seqs: Vec<_> = corpus
        .iter()
        .map(|s| tok.tokenize("en", s).expect("tokenize code"))
        .collect();
    let batch_refs: Vec<&[_]> = seqs.iter().map(Vec::as_slice).collect();

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        909,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    let first = trainer.train_batch(&mut model, &batch_refs).expect("step 1");
    let mut last = first;
    for _ in 0..299 {
        last = trainer.train_batch(&mut model, &batch_refs).expect("step");
    }

    assert!(
        last.mean_loss < first.mean_loss * 0.25,
        "expected code convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    let cases = [
        ("fn add_nums(a, b) { return a +", "b", true),
        ("let user_name = get_user(", "id", false),
        ("def compute_sum(x, y): return x +", "y", true),
    ];
    for (prompt_str, expected_tok, expected_space) in cases {
        let prompt = tok.tokenize("en", prompt_str).expect("code prompt");
        let pred = model
            .decode_next(&prompt, tok.lexicon(), "en")
            .expect("decode code");
        assert_eq!(
            pred.term, expected_tok,
            "code prompt '{prompt_str}' decoded '{}' instead of '{expected_tok}'",
            pred.term
        );
        assert_eq!(
            pred.leading_space, expected_space,
            "code prompt '{prompt_str}' leading_space mismatch"
        );
    }
}

fn generate_multi_token(
    model: &mut AxonModel,
    tok: &mut HybridTokenizer,
    prompt: &str,
    num_tokens: usize,
) -> String {
    let prompt_tokens = tok.tokenize("en", prompt).expect("tokenize prompt");
    let mut session = model.start_session().expect("session");
    let mut pred = model
        .feed_prompt_session(&mut session, &prompt_tokens)
        .expect("feed prompt");
    let opts = axonr::head::DecodeOptions {
        lambda: model.config().lambda,
        candidate_subcategories: 8,
        repetition_penalty: 0.0,
        repetition_window: 8,
    };

    let mut out = String::new();
    for step in 0..num_tokens {
        let dec = model
            .head()
            .decode_with_options(&pred, tok.lexicon(), "en", &[], &opts)
            .expect("decode step");
        out.push_str(&dec.format_piece());
        if step + 1 < num_tokens {
            let mut next_tok = if let Some(ch) = dec.term.chars().next().filter(|_| dec.term.chars().count() == 1)
                && let Some(fast) = tok.fast_ascii_token(ch)
            {
                fast
            } else {
                tok.tokenize("en", &dec.term).expect("re-tokenize")[0]
            };
            next_tok.leading_space = dec.leading_space;
            pred = model
                .step_session(&mut session, &next_tok)
                .expect("step session");
        }
    }
    out
}

#[test]
fn zero_dictionary_full_sentence_generation_learns_complete_answers() {
    let model_cfg = ModelConfig {
        num_layers: 4,
        rank: 16,
        k_max: 32,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 2e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 1,
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("default tok");
    let corpus = [
        "User: Where is the cat? Assistant: The cat is on the mat.",
        "User: What color is the sky? Assistant: The sky is blue.",
    ];
    let seqs: Vec<_> = corpus
        .iter()
        .map(|s| tok.tokenize("en", s).expect("tokenize sentence"))
        .collect();
    let batch_refs: Vec<&[_]> = seqs.iter().map(Vec::as_slice).collect();

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        31337,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    let first = trainer.train_batch(&mut model, &batch_refs).expect("step 1");
    let mut last = first;
    for step in 1..450 {
        trainer
            .set_learning_rate(algebraic_lr(2e-2, 2e-3, step as u64, 10, 0.01))
            .expect("set lr");
        last = trainer.train_batch(&mut model, &batch_refs).expect("step");
    }

    assert!(
        last.mean_loss < first.mean_loss * 0.20,
        "expected full-sentence convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    let cat_ans = generate_multi_token(
        &mut model,
        &mut tok,
        "User: Where is the cat? Assistant:",
        7,
    );
    assert_eq!(cat_ans, " the cat is on the mat.");

    let sky_ans = generate_multi_token(
        &mut model,
        &mut tok,
        "User: What color is the sky? Assistant:",
        5,
    );
    assert_eq!(sky_ans, " the sky is blue.");
}

#[test]
fn zero_dictionary_multi_word_math_and_code_phrases() {
    let model_cfg = ModelConfig {
        num_layers: 4,
        rank: 16,
        k_max: 32,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 2e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 1,
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("default tok");
    let corpus = [
        "User: What is 2 + 3? Assistant: It equals 5.",
        "let sum = a + b;",
    ];
    let seqs: Vec<_> = corpus
        .iter()
        .map(|s| tok.tokenize("en", s).expect("tokenize phrase"))
        .collect();
    let batch_refs: Vec<&[_]> = seqs.iter().map(Vec::as_slice).collect();

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        42424,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    let first = trainer.train_batch(&mut model, &batch_refs).expect("step 1");
    let mut last = first;
    for step in 1..450 {
        trainer
            .set_learning_rate(algebraic_lr(2e-2, 2e-3, step as u64, 10, 0.01))
            .expect("set lr");
        last = trainer.train_batch(&mut model, &batch_refs).expect("step");
    }

    assert!(
        last.mean_loss < first.mean_loss * 0.20,
        "expected multi-word convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    let math_ans = generate_multi_token(
        &mut model,
        &mut tok,
        "User: What is 2 + 3? Assistant:",
        4,
    );
    assert_eq!(math_ans, " it equals 5.");

    let code_ans = generate_multi_token(&mut model, &mut tok, "let sum =", 4);
    assert_eq!(code_ans, " a + b;");
}

fn extract_first_sentence_with_leading_space(raw_answer: &str) -> String {
    let before_next_user = raw_answer.split(" User:").next().unwrap_or(raw_answer);
    let trimmed = before_next_user.trim_start();
    let bytes = trimmed.as_bytes();
    let mut end = trimmed.len();
    for (idx, ch) in trimmed.char_indices() {
        if matches!(ch, '.' | '!' | '?') {
            let next_idx = idx + ch.len_utf8();
            if next_idx == bytes.len() || bytes[next_idx].is_ascii_whitespace() {
                end = next_idx;
                break;
            }
        }
    }
    format!(" {}", trimmed[..end].trim_end())
}

#[test]
fn large_dimension_above_128_trains_and_decodes_end_to_end() {
    let model_cfg = ModelConfig {
        chebyshev_order: 192, // d = 64 + 192 = 256 (> 128)
        num_layers: 2,
        rank: 16,
        k_max: 32,
        ..ModelConfig::default()
    };
    assert_eq!(model_cfg.model_dim(), 256);

    let train_cfg = TrainConfig {
        learning_rate: 2e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 2,
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("default tok");
    let seq = tok
        .tokenize("en", "User: What is the sky color? Assistant: blue")
        .expect("tokenize d=256");
    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        256,
    )
    .expect("model d=256");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer d=256");

    let first = trainer.train_step(&mut model, &seq).expect("step 1");
    let mut last = first;
    for _ in 1..60 {
        last = trainer.train_step(&mut model, &seq).expect("step");
    }
    assert!(
        last.mean_loss < first.mean_loss * 0.5,
        "expected d=256 loss drop: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    let prompt = tok
        .tokenize("en", "User: What is the sky color? Assistant:")
        .expect("prompt d=256");
    let pred = model
        .decode_next(&prompt, tok.lexicon(), "en")
        .expect("decode d=256");
    assert_eq!(pred.term, "blue");
}

#[test]
#[ignore = "long 10-line eval_chat benchmark; run with --release -- --ignored"]
fn zero_dictionary_eval_chat_10_lines_learns_dynamic_answers() {
    let eval_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data/corpus/eval_chat.txt");
    if !eval_path.exists() {
        return;
    }

    let content = std::fs::read_to_string(&eval_path).expect("read eval_chat.txt");
    let pairs: Vec<(String, String)> = content
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .take(10)
        .filter_map(|line| {
            let (user_part, raw_answer) = line.split_once(" Assistant:")?;
            let prompt = format!("{user_part} Assistant:");
            let expected = extract_first_sentence_with_leading_space(raw_answer);
            Some((prompt, expected))
        })
        .collect();
    assert_eq!(pairs.len(), 10, "expected 10 parsed prompt/answer pairs");

    let model_cfg = ModelConfig {
        chebyshev_order: 64, // d = 128
        num_layers: 4,
        rank: 32,
        k_max: 32,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 3e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 3,
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("default tok");
    let mut seqs = Vec::with_capacity(pairs.len());
    let mut expected_token_counts = Vec::with_capacity(pairs.len());
    for (prompt, expected) in &pairs {
        let full_line = format!("{prompt}{expected}");
        seqs.push(tok.tokenize("en", &full_line).expect("tokenize full line"));
        expected_token_counts.push(
            tok.tokenize("en", expected.trim_start())
                .expect("tokenize expected")
                .len(),
        );
    }

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        5150,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    for (idx, (prompt, _)) in pairs.iter().enumerate() {
        let ptoks = tok.tokenize("en", prompt).expect("prompt");
        let last_ctx = ptoks.last().map(|t| t.context_id).unwrap_or(0);
        eprintln!(
            "line {} prompt_tokens={} last_context_id={:#018x}",
            idx + 1,
            ptoks.len(),
            last_ctx
        );
    }

    let seq_refs: Vec<&[_]> = seqs.iter().map(Vec::as_slice).collect();
    let first = trainer.train_batch(&mut model, &seq_refs).expect("batch 1");
    eprintln!("step=0 mean_loss={:.4}", first.mean_loss);
    let mut last = first;
    let max_steps = 2000usize;
    let target_loss = 0.002f32;
    let mut best_loss = first.mean_loss;
    let mut stagnant_steps = 0usize;
    for step in 1..max_steps {
        let lr = algebraic_lr(3e-2, 3e-4, step as u64, 10, 0.015);
        trainer.set_learning_rate(lr).expect("lr");
        last = trainer.train_batch(&mut model, &seq_refs).expect("batch");
        if last.mean_loss + 2e-4 < best_loss {
            best_loss = last.mean_loss;
            stagnant_steps = 0;
        } else {
            stagnant_steps += 1;
        }
        if step % 50 == 0 || last.mean_loss <= target_loss || step == max_steps - 1 {
            eprintln!("step={step} mean_loss={:.4} lr={lr:.6}", last.mean_loss);
        }
        if step >= 300 && last.mean_loss <= target_loss {
            break;
        }
        if step >= 500 && stagnant_steps >= 200 {
            eprintln!("plateau stop at step={step} best_loss={best_loss:.4}");
            break;
        }
        if step >= 400 && step % 200 == 0 && last.mean_loss <= 0.010 {
            let all_match = pairs
                .iter()
                .zip(expected_token_counts.iter())
                .all(|((prompt, expected), &expected_len)| {
                    generate_multi_token(&mut model, &mut tok, prompt, expected_len)
                        == expected.to_lowercase()
                });
            if all_match {
                eprintln!("early stop at step={step}: 10/10 exact match!");
                break;
            }
        }
    }

    assert!(
        last.mean_loss < first.mean_loss * 0.25,
        "expected 10-line convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    let mut passed_lines = 0usize;
    let mut failed_lines = Vec::new();
    for (idx, ((prompt, expected), &expected_len)) in
        pairs.iter().zip(expected_token_counts.iter()).enumerate()
    {
        let ans = generate_multi_token(&mut model, &mut tok, prompt, expected_len);
        let exp = expected.to_lowercase();
        if ans == exp {
            passed_lines += 1;
            eprintln!("LINE {}: PASS", idx + 1);
        } else {
            eprintln!("LINE {}: FAIL\n  got:      {ans:?}\n  expected: {exp:?}", idx + 1);
            failed_lines.push(idx + 1);
        }
    }
    eprintln!("SUMMARY: {passed_lines}/{} lines exact match", pairs.len());
    assert!(
        failed_lines.is_empty(),
        "mismatch on eval_chat lines: {failed_lines:?}"
    );
}

#[test]
fn think_and_eos_training_generates_until_stop_without_length_cap() {
    let model_cfg = ModelConfig {
        chebyshev_order: 16,
        num_layers: 3,
        rank: 16,
        context_decay: 0.99,
        ..ModelConfig::default()
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("tok");
    tok.register_special_token("<think>").expect("think");
    tok.register_special_token("</think>").expect("/think");
    tok.register_special_token("<eos>").expect("eos");

    let pairs = [
        (
            "user: sum two and three assistant:",
            "<think> add two plus three gives five </think> five <eos>",
        ),
        (
            "user: capital of france assistant:",
            "<think> france capital city is paris </think> paris <eos>",
        ),
    ];

    let seqs: Vec<Vec<_>> = pairs
        .iter()
        .map(|(p, a)| tok.tokenize("en", &format!("{p} {a}")).expect("seq"))
        .collect();
    let seq_refs: Vec<&[_]> = seqs.iter().map(Vec::as_slice).collect();

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        777,
    )
    .expect("model");
    let train_cfg = TrainConfig {
        learning_rate: 3e-2,
        ..TrainConfig::default()
    };
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    let first = trainer.train_batch(&mut model, &seq_refs).expect("first");
    let mut last = first;
    for step in 1..400u64 {
        let lr = algebraic_lr(3e-2, 5e-4, step, 10, 0.015);
        trainer.set_learning_rate(lr).expect("lr");
        last = trainer.train_batch(&mut model, &seq_refs).expect("batch");
    }
    assert!(
        last.mean_loss < first.mean_loss * 0.25,
        "expected <think> convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    for (prompt_str, expected_with_eos) in pairs {
        let prompt = tok.tokenize("en", prompt_str).expect("prompt");
        let generated = model
            .generate_until_eos(&prompt, &mut tok, "en", "<eos>", None)
            .expect("generate_until_eos");
        let expected_trimmed = expected_with_eos
            .strip_suffix(" <eos>")
            .unwrap_or(expected_with_eos);
        assert_eq!(
            generated, expected_trimmed,
            "prompt '{prompt_str}' generated '{generated}' instead of '{expected_trimmed}'"
        );
    }
}

#[test]
fn zero_dictionary_think_10_lines_learns_reasoning_and_eos() {
    let model_cfg = ModelConfig {
        chebyshev_order: 64, // d = 128
        num_layers: 4,
        rank: 32,
        k_max: 32,
        context_decay: 0.99,
        ..ModelConfig::default()
    };
    let train_cfg = TrainConfig {
        learning_rate: 3e-2,
        beta2: 0.95,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: 3,
    };

    let mut tok = HybridTokenizer::with_defaults(&model_cfg).expect("default tok");
    tok.register_special_token("<think>").expect("think");
    tok.register_special_token("</think>").expect("/think");
    tok.register_special_token("<eos>").expect("eos");

    let pairs = [
        (
            "user: sum two and three assistant:",
            "<think> add two plus three equals five </think> five <eos>",
        ),
        (
            "user: capital of france assistant:",
            "<think> france capital city is paris </think> paris <eos>",
        ),
        (
            "user: color of clear sky assistant:",
            "<think> clear daytime sky looks blue </think> blue <eos>",
        ),
        (
            "user: opposite of hot assistant:",
            "<think> thermal opposite of hot is cold </think> cold <eos>",
        ),
        (
            "user: days in a week assistant:",
            "<think> one standard week contains seven days </think> seven <eos>",
        ),
        (
            "user: largest ocean on earth assistant:",
            "<think> biggest ocean basin is pacific </think> pacific <eos>",
        ),
        (
            "user: boiling point of water celsius assistant:",
            "<think> pure water boils at hundred </think> hundred <eos>",
        ),
        (
            "user: planet closest to sun assistant:",
            "<think> innermost solar planet is mercury </think> mercury <eos>",
        ),
        (
            "user: legs on a spider assistant:",
            "<think> arachnid spider walks on eight legs </think> eight <eos>",
        ),
        (
            "user: language of rust compiler assistant:",
            "<think> cargo builds safe rust code </think> rust <eos>",
        ),
    ];

    let seqs: Vec<Vec<_>> = pairs
        .iter()
        .map(|(p, a)| tok.tokenize("en", &format!("{p} {a}")).expect("seq"))
        .collect();
    let seq_refs: Vec<&[_]> = seqs.iter().map(Vec::as_slice).collect();

    let mut model = AxonModel::new(
        model_cfg.clone(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
        5151,
    )
    .expect("model");
    let mut trainer = Trainer::new(&model_cfg, train_cfg).expect("trainer");

    let first = trainer.train_batch(&mut model, &seq_refs).expect("batch 1");
    eprintln!("think_10 step=0 mean_loss={:.4}", first.mean_loss);
    let mut last = first;
    let max_steps = 2000usize;
    let target_loss = 0.002f32;
    let mut best_loss = first.mean_loss;
    let mut stagnant_steps = 0usize;

    for step in 1..max_steps {
        let lr = algebraic_lr(3e-2, 3e-4, step as u64, 10, 0.015);
        trainer.set_learning_rate(lr).expect("lr");
        last = trainer.train_batch(&mut model, &seq_refs).expect("batch");
        if last.mean_loss + 2e-4 < best_loss {
            best_loss = last.mean_loss;
            stagnant_steps = 0;
        } else {
            stagnant_steps += 1;
        }
        if step % 50 == 0 || last.mean_loss <= target_loss || step == max_steps - 1 {
            eprintln!("think_10 step={step} mean_loss={:.4} lr={lr:.6}", last.mean_loss);
        }
        if step >= 300 && last.mean_loss <= target_loss {
            break;
        }
        if step >= 500 && stagnant_steps >= 200 {
            eprintln!("think_10 plateau stop at step={step} best_loss={best_loss:.4}");
            break;
        }
        if step >= 400 && step % 200 == 0 && last.mean_loss <= 0.010 {
            let all_match = pairs.iter().all(|(prompt_str, expected_with_eos)| {
                let prompt = tok.tokenize("en", prompt_str).expect("prompt");
                let generated = model
                    .generate_until_eos(&prompt, &mut tok, "en", "<eos>", None)
                    .expect("generate_until_eos");
                let expected_trimmed = expected_with_eos
                    .strip_suffix(" <eos>")
                    .unwrap_or(expected_with_eos);
                generated == expected_trimmed
            });
            if all_match {
                eprintln!("think_10 early stop at step={step}: 10/10 exact match!");
                break;
            }
        }
    }

    assert!(
        last.mean_loss < first.mean_loss * 0.25,
        "expected <think> 10-line convergence: first={} last={}",
        first.mean_loss,
        last.mean_loss
    );

    let mut passed_lines = 0usize;
    let mut failed_lines = Vec::new();
    for (idx, (prompt_str, expected_with_eos)) in pairs.iter().enumerate() {
        let prompt = tok.tokenize("en", prompt_str).expect("prompt");
        let generated = model
            .generate_until_eos(&prompt, &mut tok, "en", "<eos>", None)
            .expect("generate_until_eos");
        let expected_trimmed = expected_with_eos
            .strip_suffix(" <eos>")
            .unwrap_or(expected_with_eos);
        if generated == expected_trimmed {
            passed_lines += 1;
            eprintln!("THINK LINE {}: PASS", idx + 1);
        } else {
            eprintln!(
                "THINK LINE {}: FAIL\n  got:      {generated:?}\n  expected: {expected_trimmed:?}",
                idx + 1
            );
            failed_lines.push(idx + 1);
        }
    }
    eprintln!("THINK SUMMARY: {passed_lines}/{} lines exact match", pairs.len());
    assert!(
        failed_lines.is_empty(),
        "mismatch on <think> lines: {failed_lines:?}"
    );
}
