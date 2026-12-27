//! Real inference runner for a trained `axonr` bundle (`model.axon` + `lexicon/`).
//!
//! Usage:
//!   cargo run --release --example infer_chat -- "User: Which is a species of fish? Tope or Rope Assistant:"
//!   AXONR_MODEL_DIR=runs/axonr-chat-v2/checkpoint_latest cargo run --release --example infer_chat

use std::env;
use std::io::{self, BufRead, Write};
use std::path::Path;
use std::time::Instant;

use axonr::head::DecodeOptions;
use axonr::tokenizer::{DEFAULT_SIMILARITY_THRESHOLD, HybridTokenizer};
use axonr::train::{AxonModel, load_model_bundle};

fn generate_answer(
    model: &mut AxonModel,
    tok: &mut HybridTokenizer,
    prompt: &str,
    max_tokens: usize,
    opts: &DecodeOptions,
) -> (String, f64) {
    let t0 = Instant::now();
    let Ok(tokens) = tok.tokenize("en", prompt) else {
        return (String::from("[empty prompt]"), 0.0);
    };
    let Ok(mut session) = model.start_session() else {
        return (String::from("[session error]"), 0.0);
    };
    let Ok(mut pred) = model.feed_prompt_session(&mut session, &tokens) else {
        return (String::from("[forward error]"), 0.0);
    };

    let mut out = String::new();
    let mut recent: Vec<String> = Vec::new();
    for step in 0..max_tokens {
        let refs: Vec<&str> = recent.iter().map(String::as_str).collect();
        let Ok(dec) = model
            .head()
            .decode_with_options(&pred, tok.lexicon(), "en", &refs, opts)
        else {
            break;
        };
        out.push_str(&dec.format_piece());
        recent.push(dec.term.clone());

        if step + 1 < max_tokens {
            let Ok(next_toks) = tok.tokenize("en", &dec.term) else {
                break;
            };
            let Some(mut next_tok) = next_toks.into_iter().next() else {
                break;
            };
            next_tok.leading_space = dec.leading_space;
            let Ok(next_pred) = model.step_session(&mut session, &next_tok) else {
                break;
            };
            pred = next_pred;
        }
    }
    let ms = t0.elapsed().as_secs_f64() * 1000.0;
    (out, ms)
}

fn main() {
    let model_dir = env::var("AXONR_MODEL_DIR")
        .unwrap_or_else(|_| "runs/axonr-chat-v2/checkpoint_latest".to_string());
    let max_tokens = env::var("AXONR_MAX_TOKENS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(24);

    let t_load = Instant::now();
    let (mut model, lexicon) = match load_model_bundle(Path::new(&model_dir)) {
        Ok(bundle) => bundle,
        Err(e) => {
            eprintln!("Failed to load bundle from {model_dir}: {e}");
            std::process::exit(1);
        }
    };
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let cfg = model.config().clone();
    let mut tok = match HybridTokenizer::new(lexicon, &cfg, DEFAULT_SIMILARITY_THRESHOLD) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Failed to initialize tokenizer: {e}");
            std::process::exit(1);
        }
    };

    println!(
        "Loaded bundle '{}' in {:.1} ms | params={} | cats={} | subs={}",
        model_dir,
        load_ms,
        model.total_param_count(),
        tok.lexicon().category_count(),
        tok.lexicon().subcategory_count(),
    );

    let opts = DecodeOptions {
        lambda: cfg.lambda,
        candidate_subcategories: 8,
        repetition_penalty: 0.14,
        repetition_window: 8,
    };

    if let Some(prompt) = env::args().nth(1) {
        let (ans, ms) = generate_answer(&mut model, &mut tok, &prompt, max_tokens, &opts);
        println!("\nPrompt: {prompt}\nAnswer ({ms:.1} ms):{ans}");
        return;
    }

    println!("Interactive mode (empty line or Ctrl+D to quit):");
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("\n> ");
        let _ = io::stdout().flush();
        line.clear();
        let Ok(n) = stdin.lock().read_line(&mut line) else {
            break;
        };
        if n == 0 || line.trim().is_empty() {
            break;
        }
        let prompt = line.trim();
        let (ans, ms) = generate_answer(&mut model, &mut tok, prompt, max_tokens, &opts);
        println!("Answer ({ms:.1} ms):{ans}");
    }
}
