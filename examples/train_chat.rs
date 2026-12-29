//! Convergence-driven training pipeline for `axonr-chat-v2` (no artificial time cap).
//!
//! Trains on clean, natural-punctuation corpora prepared by `scripts/fetch_training_data.py`:
//! - Lexicon: `data/lexicon/` (semantic-graph WordNet built by `scripts/build_lexicon.py`)
//! - Stage A: `data/corpus/stage_a_stories.txt` (TinyStoriesV2-GPT4 fluency)
//! - Stage B: `data/corpus/stage_b_chat.txt` (Dolly-15k + GSM8K chat and reasoning)
//! - Held-out eval: `data/corpus/eval_stories.txt` + `data/corpus/eval_chat.txt`
//!
//! Features:
//! - Full pre-tokenized corpus kept hot in dedicated RAM (<= 1 GB budget, zero I/O stalls)
//! - Deterministic per-epoch sequence shuffling
//! - Fixed-memory `O(1)` gradient accumulation (`train_batch`) + continuous `algebraic_lr`
//! - Periodic held-out evaluation (`loss`, `bit_acc`, `subcat_top1`, `term_top1`, `space_acc`)
//! - Automatic `checkpoint_latest/` and `checkpoint_best/` saving + `--resume` via `AXONR_RESUME_DIR`
//! - Real convergence early stopping (no artificial wall-clock limit)

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use axonr::backend::{ActiveBackend, CpuBackend, HardwareDetector};
use axonr::head::{DecodeOptions, decode_prediction, hybrid_loss_with_space};
use axonr::tokenizer::{HybridTokenizer, Lexicon, ResolvedToken};
use axonr::train::{AxonModel, Trainer, algebraic_lr};
use axonr::{ModelConfig, TrainConfig};

const LEXICON_DIR: &str = "data/lexicon";
const CORPUS_DATA_DIR: &str = "data/corpus";
const DEFAULT_OUT_DIR: &str = "runs/axonr-chat-v2";

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(default)
}

fn env_f32(name: &str, default: f32) -> f32 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default)
}

fn read_vm_rss_kb() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(kb_str) = rest.split_whitespace().next()
            && let Ok(kb) = kb_str.parse::<u64>()
        {
            return kb;
        }
    }
    0
}

fn load_lines(path: &Path) -> Vec<String> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    BufReader::new(file)
        .lines()
        .map_while(std::result::Result::ok)
        .filter(|l| !l.trim().is_empty())
        .collect()
}

fn tokenize_corpus(tok: &mut HybridTokenizer, lines: &[String]) -> (Vec<Vec<ResolvedToken>>, usize) {
    let mut seqs = Vec::with_capacity(lines.len());
    let mut total_tokens = 0usize;
    for line in lines {
        if let Ok(tokens) = tok.tokenize("en", line)
            && tokens.len() >= 4
        {
            total_tokens += tokens.len();
            seqs.push(tokens);
        }
    }
    (seqs, total_tokens)
}

fn shuffle_indices(indices: &mut [usize], seed: u64) {
    let mut state = seed;
    for i in (1..indices.len()).rev() {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let j = (z as usize) % (i + 1);
        indices.swap(i, j);
    }
}

#[derive(Debug, Clone, Copy)]
struct EvalMetrics {
    mean_loss: f32,
    mean_bit_loss: f32,
    mean_r_loss: f32,
    mean_space_loss: f32,
    bit_acc: f32,
    space_acc: f32,
    subcat_top1_acc: f32,
    term_top1_acc: f32,
}

fn evaluate_heldout(
    model: &mut AxonModel,
    seqs: &[Vec<ResolvedToken>],
    lexicon: &Lexicon,
    max_seqs: usize,
) -> EvalMetrics {
    let cfg = model.config().clone();
    let mut total_loss = 0.0f32;
    let mut total_bit = 0.0f32;
    let mut total_r = 0.0f32;
    let mut total_space = 0.0f32;
    let mut correct_bits = 0u64;
    let mut total_bits = 0u64;
    let mut correct_space = 0u64;
    let mut correct_subcat = 0u64;
    let mut correct_term = 0u64;
    let mut count = 0u64;

    for seq in seqs.iter().take(max_seqs) {
        if seq.len() < 2 {
            continue;
        }
        let Ok(xs) = model.encoder().clone().encode_sequence(seq) else {
            continue;
        };
        let Ok((ys, _)) = model.stack().forward_sequence(&xs, seq) else {
            continue;
        };
        for t in 0..(seq.len() - 1) {
            let Ok(pred) = model.head().forward(&ys[t]) else {
                continue;
            };
            let target_tok = &seq[t + 1];
            let target = &target_tok.coord;
            let Ok(loss_out) = hybrid_loss_with_space(
                &pred,
                target,
                target_tok.leading_space,
                cfg.lambda,
                cfg.huber_delta,
            ) else {
                continue;
            };
            total_loss += loss_out.total;
            total_bit += loss_out.bit_loss;
            total_r += loss_out.r_loss;
            total_space += loss_out.space_loss;
            count += 1;

            for i in 0..64 {
                let pred_bit = pred.bit_logits[i] >= 0.0;
                let tgt_bit = ((target.bitmask >> i) & 1) == 1;
                if pred_bit == tgt_bit {
                    correct_bits += 1;
                }
                total_bits += 1;
            }
            if (pred.space_logit >= 0.0) == target_tok.leading_space {
                correct_space += 1;
            }

            // Sample top-1 subcategory & exact term accuracy every 4th token for fast eval
            if count.is_multiple_of(4)
                && let Ok(dec) = decode_prediction(&pred, lexicon, "en")
                && dec.subcategory == target.subcategory
            {
                correct_subcat += 1;
                if let Some(table) = lexicon.decode_table("en", target.subcategory) {
                    let pos = table.partition_point(|(r, _)| *r < target.coord);
                    let nearest_tgt = if pos == 0 {
                        table.first().map(|(_, s)| s.as_str())
                    } else if pos >= table.len() {
                        table.last().map(|(_, s)| s.as_str())
                    } else {
                        let l = &table[pos - 1];
                        let r = &table[pos];
                        if (target.coord - l.0).abs() <= (r.0 - target.coord).abs() {
                            Some(l.1.as_str())
                        } else {
                            Some(r.1.as_str())
                        }
                    };
                    if nearest_tgt == Some(dec.term.as_str()) {
                        correct_term += 1;
                    }
                }
            }
        }
    }

    let denom = count.max(1) as f32;
    let decoded_samples = (count / 4).max(1) as f32;
    EvalMetrics {
        mean_loss: total_loss / denom,
        mean_bit_loss: total_bit / denom,
        mean_r_loss: total_r / denom,
        mean_space_loss: total_space / denom,
        bit_acc: if total_bits > 0 {
            correct_bits as f32 / total_bits as f32
        } else {
            0.0
        },
        space_acc: correct_space as f32 / denom,
        subcat_top1_acc: correct_subcat as f32 / decoded_samples,
        term_top1_acc: correct_term as f32 / decoded_samples,
    }
}

fn generate_continuation(
    model: &mut AxonModel,
    tok: &mut HybridTokenizer,
    prompt: &str,
    max_new_tokens: usize,
    decode_opts: &DecodeOptions,
) -> String {
    let Ok(tokens) = tok.tokenize("en", prompt) else {
        return String::new();
    };
    let Ok(mut session) = model.start_session() else {
        return String::new();
    };
    let Ok(mut pred) = model.feed_prompt_session(&mut session, &tokens) else {
        return String::new();
    };

    let mut recent_terms: Vec<String> = Vec::with_capacity(max_new_tokens);
    let mut out_text = String::new();

    for _ in 0..max_new_tokens {
        let recent_refs: Vec<&str> = recent_terms.iter().map(String::as_str).collect();
        let Ok(dec) = model.head().decode_with_options(
            &pred,
            tok.lexicon(),
            "en",
            &recent_refs,
            decode_opts,
        ) else {
            break;
        };

        out_text.push_str(&dec.format_piece());
        recent_terms.push(dec.term.clone());

        let next_tok = if dec.term.len() == 1
            && let Some(ch) = dec.term.chars().next()
            && let Some(mut fast) = tok.fast_ascii_token(ch)
        {
            fast.leading_space = dec.leading_space;
            fast
        } else {
            let Ok(next_toks) = tok.tokenize("en", &dec.term) else {
                break;
            };
            let Some(mut first) = next_toks.first().copied() else {
                break;
            };
            first.leading_space = dec.leading_space;
            first
        };

        let Ok(next_pred) = model.step_session(&mut session, &next_tok) else {
            break;
        };
        pred = next_pred;
    }

    out_text
}

fn main() {
    let start_all = Instant::now();
    let hw = HardwareDetector::new().detect_system();
    let out_dir = std::env::var("AXONR_OUT_DIR").unwrap_or_else(|_| DEFAULT_OUT_DIR.to_string());
    let resume_dir = std::env::var("AXONR_RESUME_DIR").ok();

    let cheb_order = env_usize("AXONR_CHEB", 16); // d = 64 + 16 = 80 (L1/L2 cache-resident, ~1,150 tok/s on Atom CPU)
    let rank = env_usize("AXONR_RANK", 16);
    let k_max = env_usize("AXONR_KMAX", 32);
    let num_layers = env_usize("AXONR_LAYERS", 12);
    let batch_size = env_usize("AXONR_BATCH_SIZE", 8);
    let epochs_a = env_usize("AXONR_EPOCHS_A", 3);
    let epochs_b = env_usize("AXONR_EPOCHS_B", 4);
    let eval_every = env_usize("AXONR_EVAL_EVERY", 1000) as u64;
    let patience = env_usize("AXONR_PATIENCE", 3);
    let base_lr = env_f32("AXONR_LR", 1.0e-2);
    let min_lr = env_f32("AXONR_MIN_LR", 1.5e-3);

    let model_cfg = ModelConfig {
        chebyshev_order: cheb_order,
        rank,
        k_max,
        num_layers,
        lambda: 0.55,
        huber_delta: 0.25,
        ..ModelConfig::default()
    };

    println!("=== axonr-chat-v2 Convergence Training (No Time Cap) ===");
    println!(
        "Hardware: {} CPU cores | {} MB RAM | threads={} | batch_size={}",
        hw.cpu_cores, hw.ram_total_mb, hw.recommended_threads, batch_size
    );
    println!(
        "ModelConfig: L={}, d={}, half_dim={}, r={}, K_max={}, lambda={}, huber_delta={}",
        model_cfg.num_layers,
        model_cfg.model_dim(),
        model_cfg.half_dim(),
        model_cfg.rank,
        model_cfg.k_max,
        model_cfg.lambda,
        model_cfg.huber_delta
    );

    let t_lex = Instant::now();
    let mut tok = if let Some(ref rdir) = resume_dir {
        let lex = Lexicon::load_dir(Path::new(rdir).join("lexicon")).expect("load resume lexicon");
        HybridTokenizer::new(lex, &model_cfg, 0.75).expect("create tokenizer")
    } else if std::env::var("AXONR_USE_DICT").ok().as_deref() == Some("1") {
        let lex = Lexicon::load_dir(LEXICON_DIR).expect("load optional dictionary");
        HybridTokenizer::new(lex, &model_cfg, 0.75).expect("create tokenizer")
    } else {
        // Pure emergent Phase 1: zero external dictionary required!
        HybridTokenizer::with_defaults(&model_cfg).expect("create zero-dict tokenizer")
    };
    for sp in ["<think>", "</think>", "<eos>"] {
        tok.register_special_token(sp).expect("register special token");
    }
    let init_subs = tok.lexicon().subcategory_count();
    println!(
        "Lexicon loaded in {:.1} ms: {} categories, {} subcategories | VmRSS = {:.2} MB",
        t_lex.elapsed().as_secs_f64() * 1000.0,
        tok.lexicon().category_count(),
        init_subs,
        read_vm_rss_kb() as f64 / 1024.0
    );

    let stage_a_lines = load_lines(&Path::new(CORPUS_DATA_DIR).join("stage_a_stories.txt"));
    let eval_a_lines = load_lines(&Path::new(CORPUS_DATA_DIR).join("eval_stories.txt"));
    let stage_b_path = Path::new(CORPUS_DATA_DIR).join("stage_b_chat.txt");
    let eval_b_lines = load_lines(&Path::new(CORPUS_DATA_DIR).join("eval_chat.txt"));

    let t_tok = Instant::now();
    let (stage_a_seqs, stage_a_tokens) = tokenize_corpus(&mut tok, &stage_a_lines);
    let (eval_a_seqs, eval_a_tokens) = tokenize_corpus(&mut tok, &eval_a_lines);
    let (eval_b_seqs, eval_b_tokens) = tokenize_corpus(&mut tok, &eval_b_lines);
    let tok_secs = t_tok.elapsed().as_secs_f64().max(1e-6);
    let total_corpus_tokens = stage_a_tokens + eval_a_tokens + eval_b_tokens;

    let min_pop = tok
        .lexicon()
        .subcategories()
        .iter()
        .map(|s| s.bitmask.count_ones())
        .min()
        .unwrap_or(0);
    let max_pop = tok
        .lexicon()
        .subcategories()
        .iter()
        .map(|s| s.bitmask.count_ones())
        .max()
        .unwrap_or(0);

    println!(
        "Pre-tokenized {} tokens ({} stories + {} eval; stage_b streamed from {}) in {:.2} s ({:.0} tok/s) | subcats: {} -> {} | popcnt: {}..={} | VmRSS = {:.2} MB",
        total_corpus_tokens,
        stage_a_tokens,
        eval_a_tokens + eval_b_tokens,
        stage_b_path.display(),
        tok_secs,
        total_corpus_tokens as f64 / tok_secs,
        init_subs,
        tok.lexicon().subcategory_count(),
        min_pop,
        max_pop,
        read_vm_rss_kb() as f64 / 1024.0
    );

    let mut model = if let Some(ref rdir) = resume_dir {
        println!("Resuming model checkpoint from {rdir}/model.axon ...");
        AxonModel::load_checkpoint(Path::new(rdir).join("model.axon")).expect("resume model")
    } else {
        AxonModel::new(
            model_cfg.clone(),
            tok.lexicon().category_count(),
            tok.lexicon().subcategory_count(),
            202604,
        )
        .expect("create AxonModel")
    };

    let param_count = model.total_param_count();
    println!(
        "AxonModel ready: params={} ({:.2} MB f32) | VmRSS = {:.2} MB",
        param_count,
        (param_count * 4) as f64 / (1024.0 * 1024.0),
        read_vm_rss_kb() as f64 / 1024.0
    );

    fs::create_dir_all(&out_dir).expect("create out_dir");
    let latest_dir = Path::new(&out_dir).join("checkpoint_latest");
    let best_dir = Path::new(&out_dir).join("checkpoint_best");

    let mut train_csv =
        BufWriter::new(File::create(Path::new(&out_dir).join("metrics.csv")).expect("metrics.csv"));
    writeln!(
        train_csv,
        "step,stage,epoch,lr,batch_tokens,mean_loss,bit_loss,r_loss,active_cats,active_subs,vm_rss_kb,elapsed_s,tokens_per_s"
    )
    .expect("train csv header");

    let mut eval_csv =
        BufWriter::new(File::create(Path::new(&out_dir).join("eval_log.csv")).expect("eval_log.csv"));
    writeln!(
        eval_csv,
        "step,stage,epoch,story_loss,story_bit_acc,story_sub_top1,story_term_top1,story_space_acc,chat_loss,chat_bit_acc,chat_sub_top1,chat_term_top1,chat_space_acc,vm_rss_kb,elapsed_s"
    )
    .expect("eval csv header");

    let decode_opts = DecodeOptions {
        lambda: model_cfg.lambda,
        candidate_subcategories: 8,
        repetition_penalty: 0.14,
        repetition_window: 8,
    };
    let prompts_a = [
        (
            "Once upon a time, in a pretty forest, there lived",
            " a big bear and a small rabbit. They were good friends",
        ),
        (
            "Once upon a time there was a yellow table. It belonged to",
            " a little boy who was three years old.",
        ),
        (
            "Once upon a time there were two friends, a fox and",
            " a bear. They played together a lot and had great fun",
        ),
    ];
    let prompts_b = [
        (
            "User: Which is a species of fish? Tope or Rope Assistant:",
            " Tope",
        ),
        (
            "User: Why can camels survive for long without water? Assistant:",
            " Camels use the fat in their humps to keep them filled",
        ),
        (
            "User: The girl scouts earned $30 total from selling delicious cookies. They want to go to the pool. It will cost them $2.50 per person to go and 10 people are going. What is the amount left? Assistant:",
            " The girls paid $2.50/person * 10 people = $25.",
        ),
    ];

    let warmup_steps = 50u64;
    let decay_rate = 0.0004_f32;
    let train_cfg = TrainConfig {
        learning_rate: algebraic_lr(base_lr, min_lr, 0, warmup_steps, decay_rate),
        beta2: 0.98,
        weight_decay: 1e-4,
        rms_clip: 1.0,
        epsilon: 1e-6,
        max_threads: hw.recommended_threads,
    };
    let mut trainer = Trainer::with_backend(
        &model_cfg,
        train_cfg,
        ActiveBackend::Cpu(CpuBackend::new(hw.recommended_threads)),
    )
    .expect("create trainer");

    let t_train = Instant::now();
    let mut processed_tokens = 0u64;
    let mut best_eval_loss = f32::INFINITY;

    let run_eval_and_checkpoint = |stage: &str,
                                   epoch: usize,
                                   step: u64,
                                   model: &mut AxonModel,
                                   tok: &mut HybridTokenizer,
                                   eval_csv: &mut BufWriter<File>,
                                   best_loss: &mut f32|
     -> (EvalMetrics, EvalMetrics, bool) {
        let ev_s = evaluate_heldout(model, &eval_a_seqs, tok.lexicon(), 60);
        let ev_c = evaluate_heldout(model, &eval_b_seqs, tok.lexicon(), 60);
        let combined = if stage == "stage_a" {
            ev_s.mean_loss
        } else {
            0.4 * ev_s.mean_loss + 0.6 * ev_c.mean_loss
        };
        let improved = combined + 1e-4 < *best_loss;
        if improved {
            *best_loss = combined;
            let _ = model.save_bundle(tok.lexicon(), &best_dir);
        }
        let _ = model.save_bundle(tok.lexicon(), &latest_dir);

        let rss = read_vm_rss_kb();
        let elapsed = t_train.elapsed().as_secs_f64();
        let _ = writeln!(
            eval_csv,
            "{},{},{},{:.6},{:.4},{:.4},{:.4},{:.4},{:.6},{:.4},{:.4},{:.4},{:.4},{},{:.2}",
            step,
            stage,
            epoch,
            ev_s.mean_loss,
            ev_s.bit_acc * 100.0,
            ev_s.subcat_top1_acc * 100.0,
            ev_s.term_top1_acc * 100.0,
            ev_s.space_acc * 100.0,
            ev_c.mean_loss,
            ev_c.bit_acc * 100.0,
            ev_c.subcat_top1_acc * 100.0,
            ev_c.term_top1_acc * 100.0,
            ev_c.space_acc * 100.0,
            rss,
            elapsed
        );
        let _ = eval_csv.flush();

        println!(
            "\n--- [EVAL | {stage} ep {epoch} step {step} | elapsed={elapsed:.1}s | VmRSS={:.1} MB | {}] ---",
            rss as f64 / 1024.0,
            if improved { "NEW BEST" } else { "no-improve" }
        );
        println!(
            "  Stories held-out: loss={:.4} (bit={:.4}, r={:.4}, sp={:.4}) | bit_acc={:.2}% | sub_top1={:.2}% | term_top1={:.2}% | space_acc={:.2}%",
            ev_s.mean_loss,
            ev_s.mean_bit_loss,
            ev_s.mean_r_loss,
            ev_s.mean_space_loss,
            ev_s.bit_acc * 100.0,
            ev_s.subcat_top1_acc * 100.0,
            ev_s.term_top1_acc * 100.0,
            ev_s.space_acc * 100.0
        );
        println!(
            "  Chat+GSM held-out: loss={:.4} (bit={:.4}, r={:.4}, sp={:.4}) | bit_acc={:.2}% | sub_top1={:.2}% | term_top1={:.2}% | space_acc={:.2}%",
            ev_c.mean_loss,
            ev_c.mean_bit_loss,
            ev_c.mean_r_loss,
            ev_c.mean_space_loss,
            ev_c.bit_acc * 100.0,
            ev_c.subcat_top1_acc * 100.0,
            ev_c.term_top1_acc * 100.0,
            ev_c.space_acc * 100.0
        );
        let active_prompts = if stage == "stage_b" {
            &prompts_b
        } else {
            &prompts_a
        };
        for (p, expected) in active_prompts {
            let generated = generate_continuation(model, tok, p, 16, &decode_opts);
            println!("  Sample \"{p}\"");
            println!("    Expected: \"{expected}\"");
            println!("    Got:      \"{generated}\"");
        }
        println!();

        (ev_s, ev_c, improved)
    };

    // Initial baseline evaluation before step 1
    let _ = run_eval_and_checkpoint(
        "init",
        0,
        0,
        &mut model,
        &mut tok,
        &mut eval_csv,
        &mut best_eval_loss,
    );

    // Stage A: Optional TinyStories fluency pre-training (skipped when stage_a_stories.txt is absent)
    if !stage_a_seqs.is_empty() {
        let mut order_a: Vec<usize> = (0..stage_a_seqs.len()).collect();
        let mut no_improve_a = 0usize;
        'stage_a: for epoch in 1..=epochs_a {
        shuffle_indices(&mut order_a, 10_000 + epoch as u64);
        let mut ep_loss = 0.0f32;
        let mut ep_batches = 0usize;

        for chunk in order_a.chunks(batch_size) {
            let step_idx = trainer.optimizer().step_count();
            let lr = algebraic_lr(base_lr, min_lr, step_idx, warmup_steps, decay_rate);
            trainer.set_learning_rate(lr).expect("set lr A");

            let refs: Vec<&[ResolvedToken]> =
                chunk.iter().map(|&idx| stage_a_seqs[idx].as_slice()).collect();
            let batch_tokens: usize = refs.iter().map(|s| s.len()).sum();
            let rep = trainer.train_batch(&mut model, &refs).expect("train batch A");

            ep_loss += rep.mean_loss;
            ep_batches += 1;
            processed_tokens += batch_tokens as u64;

            if rep.step.is_multiple_of(25) || rep.step == 1 {
                let rss = read_vm_rss_kb();
                let elapsed = t_train.elapsed().as_secs_f64().max(1e-6);
                let tps = processed_tokens as f64 / elapsed;
                let _ = writeln!(
                    train_csv,
                    "{},stage_a,{},{:.6},{},{:.6},{:.6},{:.6},{},{},{},{:.2},{:.1}",
                    rep.step,
                    epoch,
                    lr,
                    batch_tokens,
                    rep.mean_loss,
                    rep.mean_bit_loss,
                    rep.mean_r_loss,
                    rep.active_categories,
                    rep.active_subcategories,
                    rss,
                    elapsed,
                    tps
                );
                let _ = train_csv.flush();
                if rep.step.is_multiple_of(100) || rep.step == 1 {
                    println!(
                        "[Stage A ep {epoch}/{epochs_a} step {}] loss={:.4} (bit={:.4}, r={:.4}) | lr={:.5} | {:.0} tok/s | VmRSS={:.1} MB | {:.1}s",
                        rep.step,
                        rep.mean_loss,
                        rep.mean_bit_loss,
                        rep.mean_r_loss,
                        lr,
                        tps,
                        rss as f64 / 1024.0,
                        elapsed
                    );
                }
            }

            if rep.step.is_multiple_of(eval_every) {
                let (_, _, improved) = run_eval_and_checkpoint(
                    "stage_a",
                    epoch,
                    rep.step,
                    &mut model,
                    &mut tok,
                    &mut eval_csv,
                    &mut best_eval_loss,
                );
                if improved {
                    no_improve_a = 0;
                } else {
                    no_improve_a += 1;
                    if no_improve_a >= patience {
                        println!(
                            "Stage A converged (no held-out improvement for {patience} evals). Moving to Stage B."
                        );
                        break 'stage_a;
                    }
                }
            }
        }

        println!(
            "[Stage A Epoch {epoch}/{epochs_a} Complete] mean_train_loss={:.4} | tokens={} | elapsed={:.1}s",
            ep_loss / ep_batches.max(1) as f32,
            processed_tokens,
            t_train.elapsed().as_secs_f64()
        );
        let (_, _, improved) = run_eval_and_checkpoint(
            "stage_a",
            epoch,
            trainer.optimizer().step_count(),
            &mut model,
            &mut tok,
            &mut eval_csv,
            &mut best_eval_loss,
        );
        if improved {
            no_improve_a = 0;
        } else {
            no_improve_a += 1;
            if no_improve_a >= patience {
                println!(
                    "Stage A converged at epoch {epoch} (no held-out improvement for {patience} evals)."
                );
                break 'stage_a;
            }
        }
    }
    }

    // Stage B: Streaming Chat Training (keeps RAM bounded on 1M+ / multi-GB datasets)
    let mut best_stage_b_loss = f32::INFINITY;
    let mut no_improve_b = 0usize;
    let stream_chunk_lines = env_usize("AXONR_STREAM_CHUNK", 512);

    'stage_b: for epoch in 1..=epochs_b {
        let mut ep_loss = 0.0f32;
        let mut ep_batches = 0usize;
        let file = File::open(&stage_b_path).expect("open stage_b_chat.txt");
        let mut reader = BufReader::new(file);
        let mut line_buf = String::new();
        let mut eof = false;

        while !eof {
            let mut raw_chunk = Vec::with_capacity(stream_chunk_lines);
            for _ in 0..stream_chunk_lines {
                line_buf.clear();
                let n = reader.read_line(&mut line_buf).expect("read chat line");
                if n == 0 {
                    eof = true;
                    break;
                }
                let trimmed = line_buf.trim();
                if !trimmed.is_empty() {
                    raw_chunk.push(trimmed.to_string());
                }
            }
            if raw_chunk.is_empty() {
                continue;
            }

            let (chunk_seqs, _) = tokenize_corpus(&mut tok, &raw_chunk);
            if chunk_seqs.is_empty() {
                continue;
            }
            let mut order_chunk: Vec<usize> = (0..chunk_seqs.len()).collect();
            shuffle_indices(&mut order_chunk, 20_000 + (epoch as u64) * 1009 + ep_batches as u64);

            for batch_idx in order_chunk.chunks(batch_size) {
                let step_idx = trainer.optimizer().step_count();
                let lr = algebraic_lr(base_lr, min_lr, step_idx, warmup_steps, decay_rate);
                trainer.set_learning_rate(lr).expect("set lr B");

                let refs: Vec<&[ResolvedToken]> =
                    batch_idx.iter().map(|&idx| chunk_seqs[idx].as_slice()).collect();
                let batch_tokens: usize = refs.iter().map(|s| s.len()).sum();
                let rep = trainer.train_batch(&mut model, &refs).expect("train batch B");

                ep_loss += rep.mean_loss;
                ep_batches += 1;
                processed_tokens += batch_tokens as u64;

                if rep.step.is_multiple_of(25) {
                    let rss = read_vm_rss_kb();
                    let elapsed = t_train.elapsed().as_secs_f64().max(1e-6);
                    let tps = processed_tokens as f64 / elapsed;
                    let _ = writeln!(
                        train_csv,
                        "{},stage_b,{},{:.6},{},{:.6},{:.6},{:.6},{},{},{},{:.2},{:.1}",
                        rep.step,
                        epoch,
                        lr,
                        batch_tokens,
                        rep.mean_loss,
                        rep.mean_bit_loss,
                        rep.mean_r_loss,
                        rep.active_categories,
                        rep.active_subcategories,
                        rss,
                        elapsed,
                        tps
                    );
                    let _ = train_csv.flush();
                    if rep.step.is_multiple_of(100) {
                        println!(
                            "[Stage B ep {epoch}/{epochs_b} step {}] loss={:.4} (bit={:.4}, r={:.4}) | lr={:.5} | {:.0} tok/s | VmRSS={:.1} MB | {:.1}s",
                            rep.step,
                            rep.mean_loss,
                            rep.mean_bit_loss,
                            rep.mean_r_loss,
                            lr,
                            tps,
                            rss as f64 / 1024.0,
                            elapsed
                        );
                    }
                }

                if rep.step.is_multiple_of(eval_every) {
                    let (_, _, improved) = run_eval_and_checkpoint(
                        "stage_b",
                        epoch,
                        rep.step,
                        &mut model,
                        &mut tok,
                        &mut eval_csv,
                        &mut best_stage_b_loss,
                    );
                    if improved {
                        no_improve_b = 0;
                    } else {
                        no_improve_b += 1;
                        if no_improve_b >= patience {
                            println!(
                                "Stage B converged (no held-out improvement for {patience} evals)."
                            );
                            break 'stage_b;
                        }
                    }
                }
            }
        }

        println!(
            "[Stage B Epoch {epoch}/{epochs_b} Complete] mean_train_loss={:.4} | tokens={} | elapsed={:.1}s",
            ep_loss / ep_batches.max(1) as f32,
            processed_tokens,
            t_train.elapsed().as_secs_f64()
        );
        let (_, _, improved) = run_eval_and_checkpoint(
            "stage_b",
            epoch,
            trainer.optimizer().step_count(),
            &mut model,
            &mut tok,
            &mut eval_csv,
            &mut best_stage_b_loss,
        );
        if improved {
            no_improve_b = 0;
        } else {
            no_improve_b += 1;
            if no_improve_b >= patience {
                println!(
                    "Stage B converged at epoch {epoch} (no held-out improvement for {patience} evals)."
                );
                break 'stage_b;
            }
        }
    }

    // Export final bundle into out_dir root
    model
        .save_bundle(tok.lexicon(), &out_dir)
        .expect("save final bundle");

    let total_train_s = t_train.elapsed().as_secs_f64().max(1e-6);
    println!("\n=== Real Convergence Training Finished ===");
    println!(
        "Total steps: {} | Tokens processed: {} | Train time: {:.1} s ({:.0} tok/s) | Wall time: {:.1} s | Final VmRSS: {:.1} MB",
        trainer.optimizer().step_count(),
        processed_tokens,
        total_train_s,
        processed_tokens as f64 / total_train_s,
        start_all.elapsed().as_secs_f64(),
        read_vm_rss_kb() as f64 / 1024.0
    );
}
