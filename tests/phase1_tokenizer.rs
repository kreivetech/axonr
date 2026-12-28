use axonr::tokenizer::{
    DEFAULT_SIMILARITY_THRESHOLD, HybridTokenizer, Lexicon, SenseCandidate, SenseCoord,
    damerau_levenshtein, orthographic_similarity, proximity,
};
use axonr::{AxonError, ErrorCode, ModelConfig};

fn build_multilingual_tokenizer() -> HybridTokenizer {
    let cfg = ModelConfig::default();
    let mut lex = Lexicon::with_default_symbols().expect("default symbols");

    let cat_nature = lex.get_or_create_category("nature").expect("cat nature");
    let cat_econ = lex.get_or_create_category("economy").expect("cat econ");
    let cat_object = lex.get_or_create_category("object").expect("cat object");
    let cat_action = lex.get_or_create_category("action").expect("cat action");
    let cat_identity = lex.get_or_create_category("identity").expect("cat identity");

    let mask_liquid = 0x0001_0000_0000_000F_u64;
    let mask_finance = 0x0002_0000_0000_00F0_u64;
    let mask_payment = 0x0002_0000_0000_0070_u64;
    let mask_furniture = 0x0004_0000_0000_0F00_u64;
    let mask_park = 0x0004_0000_0000_0700_u64;
    let mask_motion = 0x0008_0000_0000_F000_u64;
    let mask_user = 0x0010_0000_000F_0000_u64;
    let mask_name = 0x0010_0000_00F0_0000_u64;

    let sub_liquid = lex
        .get_or_create_subcategory(cat_nature, "liquid", mask_liquid)
        .expect("sub liquid");
    let sub_finance = lex
        .get_or_create_subcategory(cat_econ, "finance", mask_finance)
        .expect("sub finance");
    let sub_payment = lex
        .get_or_create_subcategory(cat_econ, "payment", mask_payment)
        .expect("sub payment");
    let sub_furniture = lex
        .get_or_create_subcategory(cat_object, "furniture", mask_furniture)
        .expect("sub furniture");
    let sub_park = lex
        .get_or_create_subcategory(cat_nature, "park", mask_park)
        .expect("sub park");
    let sub_motion = lex
        .get_or_create_subcategory(cat_action, "motion", mask_motion)
        .expect("sub motion");
    let sub_user = lex
        .get_or_create_subcategory(cat_identity, "user", mask_user)
        .expect("sub user");
    let sub_name = lex
        .get_or_create_subcategory(cat_identity, "name", mask_name)
        .expect("sub name");

    // Multilingual water / agua alignment
    let c_water = SenseCoord::new(cat_nature, sub_liquid, 0.25, mask_liquid).expect("water");
    let c_agua = SenseCoord::new(cat_nature, sub_liquid, 0.255, mask_liquid).expect("agua");
    lex.insert_entry("en", "water", SenseCandidate::new(c_water, 1.0).expect("s"), Some("water"))
        .expect("ins");
    lex.insert_entry("pt", "água", SenseCandidate::new(c_agua, 1.0).expect("s"), Some("water"))
        .expect("ins");

    // Polysemous "banco": finance ("bank") vs. furniture ("bench")
    let c_bank_fin = SenseCoord::new(cat_econ, sub_finance, 0.30, mask_finance).expect("bank");
    let c_bench_fur =
        SenseCoord::new(cat_object, sub_furniture, 0.60, mask_furniture).expect("bench");
    lex.insert_entry("pt", "banco", SenseCandidate::new(c_bank_fin, 0.5).expect("s"), Some("bank"))
        .expect("ins");
    lex.insert_entry(
        "pt",
        "banco",
        SenseCandidate::new(c_bench_fur, 0.5).expect("s"),
        Some("bench"),
    )
    .expect("ins");

    // Context words for disambiguation
    let c_pagar = SenseCoord::new(cat_econ, sub_payment, 0.40, mask_payment).expect("pagar");
    let c_conta = SenseCoord::new(cat_econ, sub_payment, 0.50, mask_payment).expect("conta");
    let c_sentar = SenseCoord::new(cat_nature, sub_park, 0.35, mask_park).expect("sentar");
    let c_praca = SenseCoord::new(cat_nature, sub_park, 0.45, mask_park).expect("praca");
    lex.insert_entry("pt", "pagar", SenseCandidate::new(c_pagar, 1.0).expect("s"), Some("pay"))
        .expect("ins");
    lex.insert_entry("pt", "conta", SenseCandidate::new(c_conta, 1.0).expect("s"), Some("bill"))
        .expect("ins");
    lex.insert_entry("pt", "sentar", SenseCandidate::new(c_sentar, 1.0).expect("s"), Some("sit"))
        .expect("ins");
    lex.insert_entry("pt", "praça", SenseCandidate::new(c_praca, 1.0).expect("s"), Some("square"))
        .expect("ins");

    // Morphological variation: "break" / "breaking"
    let c_break = SenseCoord::new(cat_action, sub_motion, 0.20, mask_motion).expect("break");
    lex.insert_entry("en", "break", SenseCandidate::new(c_break, 1.0).expect("s"), Some("break"))
        .expect("ins");

    // Components for composite subcategory creation: "userName" and "user_name"
    let c_user = SenseCoord::new(cat_identity, sub_user, 0.20, mask_user).expect("user");
    let c_name = SenseCoord::new(cat_identity, sub_name, 0.60, mask_name).expect("name");
    lex.insert_entry("en", "user", SenseCandidate::new(c_user, 1.0).expect("s"), Some("user"))
        .expect("ins");
    lex.insert_entry("en", "name", SenseCandidate::new(c_name, 1.0).expect("s"), Some("name"))
        .expect("ins");

    HybridTokenizer::new(lex, &cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tokenizer")
}

#[test]
fn damerau_levenshtein_handles_transposition_and_utf8() {
    assert_eq!(damerau_levenshtein("water", "watre"), 1);
    assert_eq!(damerau_levenshtein("água", "água"), 0);
    assert_eq!(damerau_levenshtein("água", "aguá"), 2);
    assert!((orthographic_similarity("water", "watre") - 0.8).abs() < 1e-6);
}

#[test]
fn multilingual_alignment_and_typo_tolerance_converge() {
    let mut tok = build_multilingual_tokenizer();
    let en = tok.tokenize("en", "watre").expect("en typo");
    let pt = tok.tokenize("pt", "água").expect("pt exact");

    assert_eq!(en.len(), 1);
    assert_eq!(pt.len(), 1);
    assert_eq!(en[0].coord.subcategory, pt[0].coord.subcategory);
    assert!(proximity(&en[0].coord, &pt[0].coord, 0.75) > 0.95);
}

#[test]
fn polysemy_disambiguates_banco_to_bank_or_bench_by_context() {
    let mut tok = build_multilingual_tokenizer();

    let fin_seq = tok.tokenize("pt", "banco pagar conta").expect("finance");
    let fur_seq = tok.tokenize("pt", "sentar banco praça").expect("furniture");

    let fin_sub = fin_seq[0].coord.subcategory;
    let fur_sub = fur_seq[1].coord.subcategory;

    assert_ne!(fin_sub, fur_sub);
    assert_eq!(tok.lexicon().translate_to_en("banco", fin_sub), Some("bank"));
    assert_eq!(tok.lexicon().translate_to_en("banco", fur_sub), Some("bench"));
    assert!(fin_seq[0].confidence > 0.5);
    assert!(fur_seq[1].confidence > 0.5);
}

#[test]
fn morphological_variation_keeps_same_subcategory_with_distinct_r() {
    let mut tok = build_multilingual_tokenizer();
    let seq = tok.tokenize("en", "break breaking").expect("break");

    assert_eq!(seq[0].coord.category, seq[1].coord.category);
    assert_eq!(seq[0].coord.subcategory, seq[1].coord.subcategory);
    assert!(proximity(&seq[0].coord, &seq[1].coord, 0.75) >= 0.75);
    let break_dr = (seq[0].coord.coord - seq[1].coord.coord).abs();
    assert!(
        (0.06..=0.18).contains(&break_dr),
        "expected morphological r separation in [0.06, 0.18], got {break_dr:.4}"
    );

    // Real inflections from emergent vocabulary ("propose"/"proposes", "animal"/"animals",
    // "elizabeth"/"elizabethan") must stay in the same subcategory with >= 0.06 separation in r.
    let mut emergent_tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");
    for pair in ["propose proposes", "animal animals", "elizabeth elizabethan"] {
        let pseq = emergent_tok.tokenize("en", pair).expect("pair");
        assert_eq!(pseq[0].coord.subcategory, pseq[1].coord.subcategory, "pair: {pair}");
        let dr = (pseq[0].coord.coord - pseq[1].coord.coord).abs();
        let prox = proximity(&pseq[0].coord, &pseq[1].coord, 0.75);
        println!("morphology pair '{pair}': same_subcat=true dr={dr:.4} prox={prox:.4}");
        assert!(
            dr >= 0.06,
            "expected >= 0.06 separation in r for '{pair}', got {dr:.4}"
        );
        assert!(prox >= 0.75);
    }

    // Even if "ed" exists as a standalone entry, "remembered" must resolve via morphology
    // into "remember"'s subcategory (Section 1.3 item 1), NOT as "comp:remembered".
    let cat_act = tok.lexicon_mut().get_or_create_category("action").expect("act");
    let sub_mem = tok
        .lexicon_mut()
        .get_or_create_subcategory(cat_act, "memory", 0xAAAA_5555_0F0F_F0F0)
        .expect("sub");
    let c_rem = SenseCoord::new(cat_act, sub_mem, 0.30, 0xAAAA_5555_0F0F_F0F0).expect("rem");
    let c_ed = SenseCoord::new(cat_act, sub_mem, 0.80, 0xAAAA_5555_0F0F_F0F0).expect("ed");
    tok.lexicon_mut()
        .insert_entry("en", "remember", SenseCandidate::new(c_rem, 1.0).expect("s"), Some("remember"))
        .expect("ins rem");
    tok.lexicon_mut()
        .insert_entry("en", "ed", SenseCandidate::new(c_ed, 1.0).expect("s"), Some("ed"))
        .expect("ins ed");

    let rem_seq = tok.tokenize("en", "remember remembered").expect("rem seq");
    assert_eq!(rem_seq[0].coord.subcategory, rem_seq[1].coord.subcategory);
    let meta = tok
        .lexicon()
        .subcategory_meta(rem_seq[1].coord.subcategory)
        .expect("meta");
    assert!(!meta.name.starts_with("comp:"));
}

#[test]
fn composite_terms_and_symbols_create_dynamic_subcategories_naturally() {
    let mut tok = build_multilingual_tokenizer();
    let before = tok.lexicon().subcategory_count();

    let base = tok.tokenize("en", "user name").expect("base");
    let camel = tok.tokenize("en", "userName").expect("camel");
    let snake = tok.tokenize("en", "user_name").expect("snake");

    assert!(tok.lexicon().subcategory_count() > before);

    // Composite bitmask is b_user | b_name
    let expected_camel_mask = base[0].coord.bitmask | base[1].coord.bitmask;
    assert_eq!(camel[0].coord.bitmask, expected_camel_mask);
    assert!((camel[0].coord.coord - 0.40).abs() < 1e-6);

    // High cross-proximity to both "user" and "name"
    assert!(proximity(&camel[0].coord, &base[0].coord, 0.75) > 0.0);
    assert!(proximity(&camel[0].coord, &base[1].coord, 0.75) > 0.0);

    // Snake case includes "_" symbol bitmask from the dictionary itself
    assert_ne!(snake[0].coord.bitmask & expected_camel_mask, 0);
    assert!(proximity(&snake[0].coord, &camel[0].coord, 0.75) > 0.0);
}

#[test]
fn empty_input_returns_sanitized_error_code() {
    let mut tok = build_multilingual_tokenizer();
    let err = tok.tokenize("en", "   \n\t  ").expect_err("empty must fail");
    assert_eq!(err, AxonError::new(ErrorCode::EmptyInput));
    assert_eq!(
        err.sanitized_message(),
        "[ERR-0200001] Input sequence must not be empty"
    );
}

#[test]
fn lexicon_directory_save_and_load_round_trip_preserves_dynamic_subcategories() {
    let mut tok = build_multilingual_tokenizer();

    // Trigger dynamic composite subcategory creation before saving
    let camel_before = tok.tokenize("en", "userName").expect("camel before");
    let sub_count_before = tok.lexicon().subcategory_count();

    let dir = std::env::temp_dir().join(format!("axonr_lexicon_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    tok.lexicon().save_dir(&dir).expect("save_dir");

    let cfg = ModelConfig::default();
    let mut reloaded = HybridTokenizer::from_lexicon_dir(&dir, &cfg).expect("from_lexicon_dir");
    let _ = std::fs::remove_dir_all(&dir);

    assert_eq!(reloaded.lexicon().subcategory_count(), sub_count_before);

    let camel_after = reloaded.tokenize("en", "userName").expect("camel after");
    assert_eq!(camel_after[0].coord.bitmask, camel_before[0].coord.bitmask);
    assert!((camel_after[0].coord.coord - camel_before[0].coord.coord).abs() < 1e-5);

    // Multilingual polysemy disambiguation preserved identically after reload
    let fin = reloaded.tokenize("pt", "banco pagar conta").expect("fin");
    let fur = reloaded.tokenize("pt", "sentar banco praça").expect("fur");
    assert_eq!(
        reloaded
            .lexicon()
            .translate_to_en("banco", fin[0].coord.subcategory),
        Some("bank")
    );
    assert_eq!(
        reloaded
            .lexicon()
            .translate_to_en("banco", fur[1].coord.subcategory),
        Some("bench")
    );
}

#[test]
fn lexicon_load_dir_supports_minimal_single_tsv_and_sanitizes_errors() {
    let dir = std::env::temp_dir().join(format!("axonr_lexicon_min_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    std::fs::write(
        dir.join("en.tsv"),
        "# minimal single-file dictionary\nwater\tnature\tliquid\t0.25\t1.0\nfire\tnature\tenergy\t0.75\t1.0\n",
    )
    .expect("write en.tsv");

    let cfg = ModelConfig::default();
    let mut tok = HybridTokenizer::from_lexicon_dir(&dir, &cfg).expect("minimal load");
    let res = tok.tokenize("en", "water fire").expect("tokenize");
    assert_eq!(res.len(), 2);
    assert_eq!(res[0].coord.category, res[1].coord.category);
    assert_ne!(res[0].coord.subcategory, res[1].coord.subcategory);
    assert!(proximity(&res[0].coord, &res[1].coord, 0.75) > 0.0);

    // Malformed TSV returns sanitized [ERR-0200005]
    std::fs::write(dir.join("bad.tsv"), "only_two_columns\tbroken\n").expect("write bad");
    let parse_err = Lexicon::load_dir(&dir).expect_err("malformed must fail");
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(parse_err, AxonError::new(ErrorCode::LexiconParseFailed));
    assert_eq!(
        parse_err.sanitized_message(),
        "[ERR-0200005] Invalid lexicon file format"
    );

    // Missing directory returns sanitized [ERR-0200004] with zero path leakage
    let missing_err = Lexicon::load_dir(&dir).expect_err("missing dir must fail");
    assert_eq!(missing_err, AxonError::new(ErrorCode::LexiconIoFailed));
    assert_eq!(
        missing_err.sanitized_message(),
        "[ERR-0200004] Lexicon directory read or write failed"
    );
}

#[test]
fn balanced_default_symbols_and_composites_never_saturate_popcount() {
    let mut lex = Lexicon::with_default_symbols().expect("default symbols");

    // All built-in symbol subcategories (32 individual symbols + whitespace)
    // must have exact 32-of-64 balance across 5 distinct symbol macro-categories
    assert_eq!(lex.category_count(), 5);
    assert_eq!(lex.subcategory_count(), 33);
    for sub in lex.subcategories() {
        assert_eq!(sub.bitmask.count_ones(), 32);
        assert_eq!((sub.bitmask & 0xFFFF_FFFF).count_ones(), 16);
    }

    // Add balanced 32-of-64 numeric tokens and compose a 5-component expression ("90-60=30")
    let cat_num = lex.get_or_create_category("number").expect("cat num");
    let mask_90 = 0xAAAA_5555_0F0F_F0F0_u64;
    let mask_60 = 0xAAAA_3333_0F0F_CC33_u64;
    let mask_30 = 0xAAAA_0F0F_0F0F_AA55_u64;
    assert_eq!(mask_90.count_ones(), 32);
    assert_eq!(mask_60.count_ones(), 32);
    assert_eq!(mask_30.count_ones(), 32);

    let s90 = lex.get_or_create_subcategory(cat_num, "n90", mask_90).expect("s90");
    let s60 = lex.get_or_create_subcategory(cat_num, "n60", mask_60).expect("s60");
    let s30 = lex.get_or_create_subcategory(cat_num, "n30", mask_30).expect("s30");
    lex.insert_entry("en", "90", SenseCandidate::new(SenseCoord::new(cat_num, s90, 0.9, mask_90).expect("c"), 1.0).expect("s"), Some("90")).expect("ins");
    lex.insert_entry("en", "60", SenseCandidate::new(SenseCoord::new(cat_num, s60, 0.6, mask_60).expect("c"), 1.0).expect("s"), Some("60")).expect("ins");
    lex.insert_entry("en", "30", SenseCandidate::new(SenseCoord::new(cat_num, s30, 0.3, mask_30).expect("c"), 1.0).expect("s"), Some("30")).expect("ins");

    let cfg = ModelConfig::default();
    let mut tok = HybridTokenizer::new(lex, &cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tok");

    // 2-component and 5-component composites must stay strictly balanced at 32 ones
    let pair = tok.tokenize("en", "90-60").expect("pair");
    let expr = tok.tokenize("en", "90-60=30").expect("expr");
    assert_eq!(pair[0].coord.bitmask.count_ones(), 32);
    assert_eq!(expr[0].coord.bitmask.count_ones(), 32);

    // Every bit shared across all components of 90-60=30 must remain set
    let c90 = tok.tokenize("en", "90").expect("90")[0].coord;
    let c60 = tok.tokenize("en", "60").expect("60")[0].coord;
    let c30 = tok.tokenize("en", "30").expect("30")[0].coord;
    let c_minus = tok.tokenize("en", "-").expect("-")[0].coord;
    let c_eq = tok.tokenize("en", "=").expect("=")[0].coord;
    let shared_all = c90.bitmask & c60.bitmask & c30.bitmask & c_minus.bitmask & c_eq.bitmask;
    assert_eq!(expr[0].coord.bitmask & shared_all, shared_all);

    // Strong proximity preserved to constituent components, ordered by component share
    let prox_num = proximity(&expr[0].coord, &c90, 0.75);
    let prox_minus = proximity(&expr[0].coord, &c_minus, 0.75);
    assert!(prox_num > 0.3);
    assert!(prox_num > prox_minus);
    assert!(prox_minus > 0.15);

    // Single-letter alphabetic pieces inside contiguous words must NOT trigger false composition
    // (e.g. "tom" must not falsely decompose into "to" + "m").
    let mut lex2 = Lexicon::with_default_symbols().expect("symbols");
    let c_fn = lex2.get_or_create_category("function").expect("fn");
    let s_fn = lex2
        .get_or_create_subcategory(c_fn, "prep", 0xAAAA_AAAA_5555_5555)
        .expect("s_fn");
    let c_to = SenseCoord::new(c_fn, s_fn, 0.2, 0xAAAA_AAAA_5555_5555).expect("to");
    let c_m = SenseCoord::new(c_fn, s_fn, 0.8, 0xAAAA_AAAA_5555_5555).expect("m");
    lex2.insert_entry("en", "to", SenseCandidate::new(c_to, 1.0).expect("s"), Some("to"))
        .expect("ins to");
    lex2.insert_entry("en", "m", SenseCandidate::new(c_m, 1.0).expect("s"), Some("m"))
        .expect("ins m");

    let mut tok2 = HybridTokenizer::new(lex2, &cfg, DEFAULT_SIMILARITY_THRESHOLD).expect("tok2");
    let tom = tok2.tokenize("en", "tom").expect("tom");
    let tom_sub = tok2
        .lexicon()
        .subcategory_meta(tom[0].coord.subcategory)
        .expect("meta");
    assert!(
        !tom_sub.name.starts_with("comp:"),
        "expected 'tom' not to falsely compose from 'to' + 'm', got {}",
        tom_sub.name
    );
}

#[test]
fn whitespace_tokens_punctuation_splitting_and_fast_caches_work_end_to_end() {
    let mut tok = build_multilingual_tokenizer();
    let subs_before = tok.lexicon().subcategory_count();

    // Direct O(1) ASCII pointer cache for space, newline, tab, and punctuation
    let sp = tok.fast_ascii_token(' ').expect("cached space");
    let nl = tok.fast_ascii_token('\n').expect("cached newline");
    let dot = tok.fast_ascii_token('.').expect("cached dot");
    assert_eq!(sp.coord.bitmask.count_ones(), 32);
    assert_eq!(nl.coord.bitmask.count_ones(), 32);
    assert_eq!(dot.coord.bitmask.count_ones(), 32);
    assert_eq!(sp.coord.subcategory, nl.coord.subcategory);
    assert_ne!(sp.coord.coord, nl.coord.coord);

    // Structural leading_space is active by default without duplicating subcategories or T:
    // "water" and " water" share the exact same SenseCoord (same category, subcategory, r, mask).
    let pair = tok.tokenize("en", "water water").expect("pair");
    assert_eq!(pair.len(), 2);
    assert!(!pair[0].leading_space);
    assert!(pair[1].leading_space);
    assert_eq!(pair[0].coord, pair[1].coord);
    assert_eq!(tok.lexicon().subcategory_count(), subs_before);

    // Outer punctuation splits cleanly while newlines emit explicit O(1) tokens
    let seq = tok.tokenize("en", "water.\nbreak").expect("tokenize ws");
    assert_eq!(seq.len(), 4); // water, ., \n, break
    assert!(!seq[0].leading_space);
    assert_eq!(seq[1].coord, dot.coord);
    assert!(!seq[1].leading_space);
    assert_eq!(seq[2].coord, nl.coord);
    assert!(!seq[3].leading_space);

    // Multi-space code indentation preserves extra spaces as explicit " " tokens + leading_space
    let indent = tok.tokenize("en", "    break").expect("indent");
    assert_eq!(indent.len(), 4); // 3 explicit " " tokens + "break" with leading_space=true
    assert_eq!(indent[0].coord, sp.coord);
    assert_eq!(indent[1].coord, sp.coord);
    assert_eq!(indent[2].coord, sp.coord);
    assert!(indent[3].leading_space);

    // Polysemy disambiguation keeps T=3 and exact leading_space flags
    let fin_ws = tok.tokenize("pt", "banco pagar conta").expect("fin ws");
    let fur_ws = tok.tokenize("pt", "sentar banco praça").expect("fur ws");
    assert_eq!(fin_ws.len(), 3);
    assert!(!fin_ws[0].leading_space && fin_ws[1].leading_space && fin_ws[2].leading_space);
    assert_eq!(
        tok.lexicon().translate_to_en("banco", fin_ws[0].coord.subcategory),
        Some("bank")
    );
    assert_eq!(
        tok.lexicon().translate_to_en("banco", fur_ws[1].coord.subcategory),
        Some("bench")
    );

    // TSV save/load round-trip preserves space, newline, tab, and backslash losslessly
    let dir = std::env::temp_dir().join(format!("axonr_ws_rt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    tok.lexicon().save_dir(&dir).expect("save_dir");
    let reloaded_lex = Lexicon::load_dir_exact(&dir).expect("load_dir_exact");
    let _ = std::fs::remove_dir_all(&dir);
    assert!(reloaded_lex.lookup_exact("en", " ").is_some());
    assert!(reloaded_lex.lookup_exact("en", "\n").is_some());
    assert!(reloaded_lex.lookup_exact("en", "\t").is_some());
    assert!(reloaded_lex.lookup_exact("en", "\\").is_some());
}

#[test]
fn novel_terms_stay_bounded_and_registered_outer_punctuation_stays_whole() {
    let mut tok = build_multilingual_tokenizer();

    // Register "c++" as a real multi-char entry containing outer punctuation;
    // Section 1.3 pre-split lookup must keep "c++" whole instead of splitting '+' twice.
    let cat_tech = tok.lexicon_mut().get_or_create_category("tech").expect("tech");
    let mask_cpp = 0x5555_AAAA_0F0F_F0F0_u64;
    let sub_cpp = tok
        .lexicon_mut()
        .get_or_create_subcategory(cat_tech, "lang", mask_cpp)
        .expect("sub");
    let c_cpp = SenseCoord::new(cat_tech, sub_cpp, 0.42, mask_cpp).expect("c_cpp");
    tok.lexicon_mut()
        .insert_entry("en", "c++", SenseCandidate::new(c_cpp, 1.0).expect("s"), Some("c++"))
        .expect("ins c++");

    let cpp_seq = tok.tokenize("en", "c++ water.").expect("c++ water.");
    assert_eq!(cpp_seq.len(), 3); // "c++", " water", "."
    assert_eq!(cpp_seq[0].coord, c_cpp);
    assert!(!cpp_seq[0].leading_space);
    assert!(cpp_seq[1].leading_space);
    assert!(!cpp_seq[2].leading_space);

    // 150 distinct unseen novel words must bucket into <= 64 balanced dynamic subcategories
    let subs_before = tok.lexicon().subcategory_count();
    let noisy: String = (0..150)
        .map(|i| format!("zxqvterm{i:03}"))
        .collect::<Vec<_>>()
        .join(" ");
    let noisy_toks = tok.tokenize("en", &noisy).expect("noisy");
    assert_eq!(noisy_toks.len(), 150);
    let subs_added = tok.lexicon().subcategory_count() - subs_before;
    assert!(
        subs_added <= 64,
        "expected bounded <= 64 novel subcategories, got {subs_added}"
    );
    for t in &noisy_toks {
        assert_eq!(t.coord.bitmask.count_ones(), 32);
    }
}

#[test]
fn pure_raw_word_list_dictionary_builds_subcategories_and_coords_in_phase1() {
    let dir = std::env::temp_dir().join(format!("axonr_raw_dict_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("mkdir");

    // Plain JSON string-array English dictionary with ZERO pre-computed categories, bitmasks, or r
    std::fs::write(
        dir.join("en.json"),
        r#"["water", "break", "user", "name", "apple"]"#,
    )
    .expect("write en.json");

    let cfg = ModelConfig::default();
    let mut tok = HybridTokenizer::from_lexicon_dir(&dir, &cfg).expect("load raw json array");
    let _ = std::fs::remove_dir_all(&dir);

    // Phase 1 built balanced 32-bit subcategories itself and handles exact, typo, morphology, and composition
    let seq = tok
        .tokenize("en", "watre breaking userName.")
        .expect("tokenize raw");
    assert_eq!(seq.len(), 4); // watre->water, breaking->break, userName->comp, .
    for t in &seq {
        assert_eq!(t.coord.bitmask.count_ones(), 32);
    }
    let exact_break = tok.tokenize("en", "break").expect("break");
    assert_eq!(seq[1].coord.subcategory, exact_break[0].coord.subcategory);
    assert_ne!(seq[1].coord.coord, exact_break[0].coord.coord);

    // Also verify direct in-memory string-array constructor Lexicon::from_terms
    let lex_mem = Lexicon::from_terms("en", &["water", "break", "user", "name"]).expect("from_terms");
    assert!(lex_mem.lookup_exact("en", "water").is_some());
}

#[test]
fn glued_prose_punctuation_splits_into_words_while_joiners_stay_intact() {
    use axonr::tokenizer::segment_text;

    fn pieces_text(s: &str) -> Vec<(&str, bool)> {
        segment_text(s)
            .into_iter()
            .map(|p| (p.text, p.leading_space))
            .collect()
    }

    // Glued prose punctuation must split cleanly into words and punctuation
    assert_eq!(
        pieces_text("there,he clever.can"),
        vec![
            ("there", false),
            (",", false),
            ("he", false),
            ("clever", true),
            (".", false),
            ("can", false),
        ]
    );
    assert_eq!(
        pieces_text("says...butterfly"),
        vec![
            ("says", false),
            (".", false),
            (".", false),
            (".", false),
            ("butterfly", false),
        ]
    );
    assert_eq!(
        pieces_text("uh...i...i'm"),
        vec![
            ("uh", false),
            (".", false),
            (".", false),
            (".", false),
            ("i", false),
            (".", false),
            (".", false),
            (".", false),
            ("i'm", false),
        ]
    );
    assert_eq!(
        pieces_text("else--a spoken--\"nuts"),
        vec![
            ("else", false),
            ("-", false),
            ("-", false),
            ("a", false),
            ("spoken", true),
            ("-", false),
            ("-", false),
            ("\"", false),
            ("nuts", false),
        ]
    );
    assert_eq!(
        pieces_text("e(x^y)=e(x)"),
        vec![
            ("e", false),
            ("(", false),
            ("x", false),
            ("^", false),
            ("y", false),
            (")", false),
            ("=", false),
            ("e", false),
            ("(", false),
            ("x", false),
            (")", false),
        ]
    );

    // Contractions and decimals stay intact while code identifiers, hyphens, and equations split cleanly
    assert_eq!(
        pieces_text("don't 3.14 user_name self-control 90-60=30"),
        vec![
            ("don't", false),
            ("3.14", true),
            ("user", true),
            ("_", false),
            ("name", false),
            ("self", true),
            ("-", false),
            ("control", false),
            ("90", true),
            ("-", false),
            ("60", false),
            ("=", false),
            ("30", false),
        ]
    );

    // End-to-end Phase 1 tokenization produces clean separate words with 32-of-64 bitmasks
    let mut tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");
    let seq = tok
        .tokenize("en", "Lily says...butterfly,don't stop!")
        .expect("tokenize glued prose");
    assert_eq!(seq.len(), 10); // Lily, says, ., ., ., butterfly, ,, don't, stop, !
    assert!(!seq[0].leading_space);
    assert!(seq[1].leading_space);
    assert!(seq[8].leading_space);
    for t in &seq {
        assert_eq!(t.coord.bitmask.count_ones(), 32);
    }
}

#[test]
fn unseen_terms_create_emergent_categories_via_live_jaccard_proximity() {
    let mut tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");
    let cats_before = tok.lexicon().category_count();

    // Feed genuinely distinct unseen words; live Jaccard proximity must spawn multiple
    // emergent categories rather than collapsing everything into one hardcoded bucket.
    let distinct = tok
        .tokenize(
            "en",
            "quantum xylophone umbrella flamingo telescope",
        )
        .expect("distinct unseen");
    assert_eq!(distinct.len(), 5);
    assert!(
        tok.lexicon().category_count() > cats_before + 1,
        "expected multiple emergent categories, got before={cats_before} after={}",
        tok.lexicon().category_count()
    );
    for cat in tok.lexicon().categories() {
        assert_ne!(cat.name, "dynamic");
    }

    // Related structural terms must gravitate to the same category via live proximity
    let base = tok.tokenize("en", "astrophotography").expect("astro1")[0];
    let related = tok.tokenize("en", "astrophotographer").expect("astro2")[0];
    assert_eq!(base.coord.category, related.coord.category);
    assert!(proximity(&base.coord, &related.coord, 0.75) > 0.4);
}

#[test]
fn emergent_categories_and_subcategories_group_related_words_and_separate_outliers() {
    let mut tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");
    let cats_before = tok.lexicon().category_count();

    // 5 related word families + 5 disconnected outlier words
    let groups = [
        ("apple", "apples"),
        ("water", "waters"),
        ("compute", "computer"),
        ("astrophotography", "astrophotographer"),
        ("microscope", "microscopes"),
    ];
    let outliers = ["quantum", "xylophone", "umbrella", "flamingo", "volcano"];

    for (root, variant) in groups {
        let a = tok.tokenize("en", root).expect("root")[0];
        let b = tok.tokenize("en", variant).expect("variant")[0];
        assert_eq!(
            a.coord.category, b.coord.category,
            "expected '{root}' and '{variant}' in same category"
        );
        assert_eq!(
            a.coord.subcategory, b.coord.subcategory,
            "expected '{root}' and '{variant}' in same subcategory"
        );
        assert!(
            (a.coord.coord - b.coord.coord).abs() > 1e-4,
            "expected distinct r for '{root}' vs '{variant}'"
        );
        assert!(
            proximity(&a.coord, &b.coord, 0.75) >= 0.75,
            "expected high proximity >= 0.75 between '{root}' and '{variant}', got {}",
            proximity(&a.coord, &b.coord, 0.75)
        );
        let table = tok
            .lexicon()
            .decode_table("en", b.coord.subcategory)
            .expect("decode table");
        assert!(
            table.iter().any(|(_, term)| term == variant),
            "expected '{variant}' to be registered in output decode_table"
        );
    }

    // Typos must resolve to the nearest root without polluting the output decode_table
    let typo = tok.tokenize("en", "watre").expect("typo")[0];
    let water_table = tok
        .lexicon()
        .decode_table("en", typo.coord.subcategory)
        .expect("water table");
    assert!(
        !water_table.iter().any(|(_, term)| term == "watre"),
        "typo 'watre' must not pollute output decode_table"
    );

    let mut outlier_cats = std::collections::HashSet::new();
    for word in outliers {
        let t = tok.tokenize("en", word).expect("outlier")[0];
        outlier_cats.insert(t.coord.category);
    }

    let total_new_cats = tok.lexicon().category_count() - cats_before;
    assert!(
        total_new_cats >= 5,
        "expected at least 5 emergent categories across families + outliers, got {total_new_cats}"
    );
    assert!(
        outlier_cats.len() >= 3,
        "expected disconnected outliers to spread across >= 3 distinct categories, got {:?}",
        outlier_cats
    );
}

#[test]
fn emergent_macro_categories_stay_bounded_within_k_max_budget() {
    let mut tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");
    let diverse_words: Vec<String> = (0..120)
        .map(|i| {
            let a = (b'a' + (i % 26) as u8) as char;
            let b = (b'a' + ((i * 7 + 3) % 26) as u8) as char;
            let c = (b'a' + ((i * 13 + 5) % 26) as u8) as char;
            let d = (b'a' + ((i * 19 + 11) % 26) as u8) as char;
            let e = (b'a' + ((i * 23 + 17) % 26) as u8) as char;
            format!("{a}{b}{c}{d}{e}{i:02}")
        })
        .collect();
    let sentence = diverse_words.join(" ");
    let seq = tok.tokenize("en", &sentence).expect("tokenize diverse");
    assert_eq!(seq.len(), 120);
    assert!(
        tok.lexicon().category_count() > 32 && tok.lexicon().category_count() <= 120,
        "expected emergent macro categories to scale above 32 automatically (<= 120), got {}",
        tok.lexicon().category_count()
    );
    assert!(tok.lexicon().subcategory_count() >= tok.lexicon().category_count());
}

#[test]
fn similar_spelling_unrelated_words_separate_subcategories_while_inflections_group() {
    let mut tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");

    for (root, inflected) in [("apple", "apples"), ("maçã", "maçãs")] {
        let a = tok.tokenize("en", root).expect("root")[0];
        let b = tok.tokenize("en", inflected).expect("inflected")[0];
        assert_eq!(
            a.coord.subcategory, b.coord.subcategory,
            "expected '{root}' and '{inflected}' to share subcategory"
        );
    }

    for (w1, w2) in [
        ("white", "write"),
        ("would", "could"),
        ("that", "what"),
        ("maçã", "massa"),
    ] {
        let a = tok.tokenize("en", w1).expect("w1")[0];
        let b = tok.tokenize("en", w2).expect("w2")[0];
        assert_ne!(
            a.coord.subcategory, b.coord.subcategory,
            "expected '{w1}' and '{w2}' to have distinct subcategories"
        );
        assert_ne!(
            a.coord.bitmask, b.coord.bitmask,
            "expected '{w1}' and '{w2}' to have distinct bitmasks"
        );
    }
}

#[test]
fn short_words_numbers_single_letters_and_code_tokens_stay_distinct() {
    let mut tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");

    let pairs = [
        // Short 3-char roots must not swallow longer unrelated words
        ("the", "themes"),
        ("his", "history"),
        ("for", "form"),
        ("man", "manner"),
        // Single letters
        ("a", "i"),
        ("x", "y"),
        // Numbers (single-digit, length-extended, and 1-digit-apart)
        ("1", "2"),
        ("100", "1000"),
        ("2024", "2025"),
        // Code identifiers and operators
        ("u32", "u64"),
        ("var1", "var2"),
        ("user_id", "user_name"),
        ("camelCase", "snake_case"),
        ("==", "!="),
    ];

    for (t1, t2) in pairs {
        let seq_a = tok.tokenize("en", t1).expect("t1");
        let seq_b = tok.tokenize("en", t2).expect("t2");
        assert_ne!(
            seq_a, seq_b,
            "expected '{t1}' and '{t2}' to tokenize distinctly"
        );
        if seq_a.len() == 1 && seq_b.len() == 1 {
            let a = seq_a[0];
            let b = seq_b[0];
            assert_ne!(
                a.coord.subcategory, b.coord.subcategory,
                "expected '{t1}' and '{t2}' to have distinct subcategories"
            );
            assert_ne!(
                a.coord.bitmask, b.coord.bitmask,
                "expected '{t1}' and '{t2}' to have distinct bitmasks"
            );
        }
    }
}

#[test]
fn causal_context_id_distribution_across_diverse_prompts() {
    let mut tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");

    let prompts = [
        "quantum entanglement experiments measure photon polarization across distant detectors",
        "fotosíntese em plantas de arroz mantém equilíbrio energético sob estresse térmico",
        "fn parse_json_stream(input: &[u8]) -> Result<Value, ParseError> { unimplemented!() }",
        "select customer_id, sum(amount) from invoices where status = 'paid' group by 1;",
        "world war ii history focuses on alliances, logistics, and civilian resilience",
        "gourmet catering recipes balance acidity, texture, and plating temperature",
        "cotton t-shirt screen printing uses plastisol ink cured at high temperature",
        "podcast production workflows include audio mastering, show notes, and distribution",
        "queen elizabeth i navigated parliamentary politics and maritime diplomacy",
        "linear algebra eigenvalues determine stability of discrete dynamical systems",
        "async function fetchUserProfile(id) { return await api.get(`/users/${id}`); }",
        "def gradient_descent(weights, grad, lr): return weights - lr * grad",
        "o banco central ajustou a taxa básica de juros após o relatório de inflação",
        "sentamos no banco da praça observando o movimento da estação ferroviária",
        "organic chemistry synthesis requires anhydrous solvents under nitrogen atmosphere",
        "medieval cathedral architecture relies on flying buttresses and ribbed vaults",
        "cargo test --release --test phase5_train -- --ignored --nocapture",
        "docker build -t axonr:latest --platform linux/amd64 .",
        "solve 3*x^2 + 7*x - 12 = 0 using the quadratic formula",
        "compute integral of sin(2*x) * exp(-x) from 0 to infinity",
        "astronomy telescopes detect exoplanet transits via millimagnitude photometry",
        "marine biology surveys coral reef bleaching across tropical archipelagos",
        "microeconomics elasticity measures demand sensitivity to marginal price shifts",
        "constitutional law separates executive, legislative, and judicial powers",
        "chess endgame theory studies king opposition and passed pawn promotion",
        "sourdough fermentation depends on wild yeast, lactobacilli, and hydration",
        "linux kernel scheduler balances cpu affinity, latency, and cgroup quotas",
        "rust borrow checker enforces aliasing xor mutability at compile time",
        "kubernetes pod autoscaler scales replicas from prometheus cpu metrics",
        "postgresql btree index accelerates range queries on timestamp columns",
        "compiler optimization performs dead code elimination and loop unrolling",
        "distributed consensus algorithms tolerate network partitions via raft terms",
        "robotics inverse kinematics solves joint angles for end-effector poses",
        "photovoltaic solar cells convert incident photons into direct current",
        "epidemiology models track basic reproduction numbers across populations",
        "violin acoustics depend on spruce soundboard resonance and bridge geometry",
        "baroque counterpoint weaves independent melodic voices with harmonic rigor",
        "aerospace propulsion optimizes specific impulse in cryogenic rocket engines",
        "geothermal power plants extract steam from fractured volcanic reservoirs",
        "cryptography zero knowledge proofs verify statements without revealing secrets",
        "neuroscience synapses modulate plasticity through long term potentiation",
        "linguistic morphology studies inflectional paradigms and derivational affixes",
        "typography kerning adjusts horizontal spacing between adjacent letterforms",
        "hydrology models forecast watershed runoff after extreme rainfall events",
        "ceramic glazes vitrify silica and metallic oxides inside reduction kilns",
        "origami tessellations fold flat sheets into rigid deployable structures",
        "archaeology stratigraphy dates artifacts from undisturbed sediment layers",
        "beekeeping colony management monitors varroa mites and nectar flows",
        "let x = vec![1, 2, 3, 4].into_iter().map(|v| v * 2).sum::<i32>();",
        "for i in 0..n { acc += matrix[i * stride + j] * vector[j]; }",
        "if err != nil { return fmt.Errorf(\"open config: %w\", err) }",
        "git rebase --onto main feature-a feature-b && git push --force-with-lease",
        "a economia circular reduz desperdício industrial por meio de remanufatura",
        "sistemas embarcados em tempo real exigem latência determinística de interrupção",
        "a literatura modernista brasileira rompeu com métricas parnasianas tradicionais",
        "análise combinatória calcula permutações com repetição em grafos bipartidos",
        "user: explain splitting k-12 science education into majors and nonmajors. assistant:",
        "user: explain photosynthetic capacity under suboptimal low temperatures. assistant:",
        "user: write a story about liesel in a small dark basement. assistant:",
        "user: describe gourmet catering secrets and presenting dishes. assistant:",
        "user: design a t-shirt with animals and bright colors. assistant:",
        "user: suggest services for a podcast production business. assistant:",
        "user: discuss queen elizabeth i leadership and diplomacy. assistant:",
        "user: explain how human spirit rises up against adversity. assistant:",
    ];

    let mut ctx_ids = std::collections::HashSet::with_capacity(prompts.len());
    let mut popcnt_sum = 0u32;
    for p in prompts {
        let toks = tok.tokenize("en", p).expect("tokenize prompt");
        let last = toks.last().expect("non-empty");
        assert_ne!(last.context_id, 0, "expected non-zero u64 context_id");
        popcnt_sum += last.context_id.count_ones();
        ctx_ids.insert(last.context_id);
    }

    let mean_bits = popcnt_sum as f32 / prompts.len() as f32;
    println!(
        "context_id u64 stats (N={}): unique_u64={}/{} mean_active_bits={:.2}/64",
        prompts.len(),
        ctx_ids.len(),
        prompts.len(),
        mean_bits
    );
    assert_eq!(
        ctx_ids.len(),
        prompts.len(),
        "expected all {} prompts to produce unique 64-bit context_id signatures",
        prompts.len()
    );

    // 1. Causal prefix invariance: appending tokens never alters earlier context_ids.
    let short_seq = tok.tokenize("en", "quantum physics explains").expect("short");
    let long_seq = tok
        .tokenize("en", "quantum physics explains photon entanglement experiments")
        .expect("long");
    assert!(long_seq.len() > short_seq.len());
    for i in 0..short_seq.len() {
        assert_eq!(
            short_seq[i].context_id, long_seq[i].context_id,
            "causal invariance violated at token {i}: {:#018x} vs {:#018x}",
            short_seq[i].context_id, long_seq[i].context_id
        );
    }

    // 2. Identical trailing token under distinct topics receives distinct context_id.
    let seq_a = tok
        .tokenize("en", "quantum entanglement photon detectors in")
        .expect("seq_a");
    let seq_b = tok
        .tokenize("en", "gourmet catering recipes balancing acidity in")
        .expect("seq_b");
    let last_a = seq_a.last().expect("last_a").context_id;
    let last_b = seq_b.last().expect("last_b").context_id;
    assert_ne!(
        last_a, last_b,
        "expected distinct context_id for shared trailing 'in': {last_a:#018x} vs {last_b:#018x}"
    );
}

#[test]
fn subcategory_and_r_order_reflects_edit_distance() {
    let mut tok = HybridTokenizer::with_defaults(&ModelConfig::default()).expect("default tok");

    let families = [
        ("break", &["breaks", "breaking"][..]),
        ("propose", &["proposes", "proposing"][..]),
        ("remember", &["remembers", "remembered"][..]),
        ("elizabeth", &["elizabeths", "elizabethan"][..]),
    ];

    for (root_word, variants) in families {
        let root_tok = tok.tokenize("en", root_word).expect("root")[0];
        let mut dist_dr_pairs = Vec::new();
        for &var in variants {
            let var_tok = tok.tokenize("en", var).expect("var")[0];
            let edit_dist = damerau_levenshtein(root_word, var);
            let dr = (var_tok.coord.coord - root_tok.coord.coord).abs();
            let prox = proximity(&root_tok.coord, &var_tok.coord, 0.75);
            let same_sub = root_tok.coord.subcategory == var_tok.coord.subcategory;
            println!(
                "family '{root_word}' -> '{var}': edit_dist={edit_dist} same_subcat={same_sub} r_root={:.4} r_var={:.4} dr={dr:.4} prox={prox:.4}",
                root_tok.coord.coord, var_tok.coord.coord
            );
            assert!(same_sub, "expected '{root_word}' and '{var}' in same subcategory");
            assert!(prox > 0.95, "expected prox > 0.95 for '{var}', got {prox:.4}");
            dist_dr_pairs.push((edit_dist, dr, var));
        }

        let monotonic = dist_dr_pairs[0].1 < dist_dr_pairs[1].1;
        println!(
            "family '{root_word}' order monotonic (dist={} dr={:.4} < dist={} dr={:.4}): {monotonic}",
            dist_dr_pairs[0].0, dist_dr_pairs[0].1, dist_dr_pairs[1].0, dist_dr_pairs[1].1
        );
        assert!(
            monotonic,
            "expected closer variation '{}' (dist={}) to have smaller dr than '{}' (dist={})",
            dist_dr_pairs[0].2, dist_dr_pairs[0].0, dist_dr_pairs[1].2, dist_dr_pairs[1].0
        );
    }
}

#[test]
fn special_tokens_and_slow_context_decay_preserve_think_boundaries() {
    let cfg = ModelConfig {
        context_decay: 0.99,
        ..ModelConfig::default()
    };
    let mut tok = HybridTokenizer::with_defaults(&cfg).expect("tok");
    tok.register_special_token("<think>").expect("reg think");
    tok.register_special_token("</think>").expect("reg /think");
    tok.register_special_token("<eos>").expect("reg eos");

    let seq = tok
        .tokenize("en", "user: question <think> step one </think> answer <eos>")
        .expect("tokenize");
    // "user" ":" "question" "<think>" "step" "one" "</think>" "answer" "<eos>" -> 9 atomic tokens
    assert_eq!(seq.len(), 9, "expected atomic special tokens, got {} tokens", seq.len());
    assert_ne!(seq[3].coord, seq[6].coord);
    assert_ne!(seq[6].coord, seq[8].coord);

    // After 150 identical shared reasoning filler tokens, slow context_decay=0.99 must still
    // separate two prompts with different origins.
    let filler = "step next check ".repeat(50);
    let seq_a = tok
        .tokenize("en", &format!("quantum photon laser <think> {filler}</think>"))
        .expect("seq_a");
    let seq_b = tok
        .tokenize("en", &format!("gourmet pastry kitchen <think> {filler}</think>"))
        .expect("seq_b");
    let ctx_a = seq_a.last().expect("last a").context_id;
    let ctx_b = seq_b.last().expect("last b").context_id;
    assert_ne!(
        ctx_a, ctx_b,
        "expected slow context_decay=0.99 to keep prompt context distinct after 150 <think> tokens"
    );
}
