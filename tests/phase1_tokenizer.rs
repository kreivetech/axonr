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
