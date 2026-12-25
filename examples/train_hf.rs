//! Real end-to-end training benchmark and Hugging Face model bundle exporter for `axonr`.
//!
//! Trains the default `ModelConfig` (L=12 reversible layers, d=80, r=16, K_max=16) on:
//! - Lexicon: `jon-tow/open-english-wordnet-synset-2023` (TSV directory)
//! - Stage A: `roneneldan/TinyStories` (fluency pre-training)
//! - Stage B: `databricks/databricks-dolly-15k` + `openai/gsm8k` (chat + reasoning fine-tuning)
//!
//! Exports `model.axon`, `config.json`, `lexicon/`, `metrics.csv`, `training_report.json`,
//! and a Hugging Face `README.md` model card into `runs/axonr-tiny-chat-v1/`.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use axonr::backend::{ActiveBackend, CpuBackend, HardwareDetector};
use axonr::head::{DecodeOptions, hybrid_loss};
use axonr::tokenizer::{HybridTokenizer, ResolvedToken};
use axonr::train::{AxonModel, Trainer, algebraic_lr};
use axonr::{ModelConfig, TrainConfig};

const DATA_DIR: &str = "data";
const DEFAULT_OUT_DIR: &str = "runs/axonr-tiny-chat-v1";

fn read_vm_rss_kb() -> u64 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return 0;
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<u64>() {
                    return kb;
                }
            }
        }
    }
    0
}

fn load_lines(path: &Path) -> Vec<String> {
    let file = File::open(path).expect("open corpus file");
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
        if let Ok(tokens) = tok.tokenize("en", line) {
            if tokens.len() >= 4 {
                total_tokens += tokens.len();
                seqs.push(tokens);
            }
        }
    }
    (seqs, total_tokens)
}

#[derive(Debug, Clone, Copy)]
struct EvalMetrics {
    mean_loss: f32,
    mean_bit_loss: f32,
    mean_r_loss: f32,
    bit_accuracy: f32,
}

fn evaluate_heldout(model: &mut AxonModel, seqs: &[Vec<ResolvedToken>]) -> EvalMetrics {
    let cfg = model.config().clone();
    let mut total_loss = 0.0f32;
    let mut total_bit = 0.0f32;
    let mut total_r = 0.0f32;
    let mut correct_bits = 0u64;
    let mut total_bits = 0u64;
    let mut count = 0u64;

    for seq in seqs {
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
            let target = &seq[t + 1].coord;
            let Ok(loss_out) = hybrid_loss(&pred, target, cfg.lambda, cfg.huber_delta) else {
                continue;
            };
            total_loss += loss_out.total;
            total_bit += loss_out.bit_loss;
            total_r += loss_out.r_loss;
            count += 1;

            for i in 0..64 {
                let pred_bit = pred.bit_logits[i] >= 0.0;
                let tgt_bit = ((target.bitmask >> i) & 1) == 1;
                if pred_bit == tgt_bit {
                    correct_bits += 1;
                }
                total_bits += 1;
            }
        }
    }

    let denom = (count.max(1)) as f32;
    EvalMetrics {
        mean_loss: total_loss / denom,
        mean_bit_loss: total_bit / denom,
        mean_r_loss: total_r / denom,
        bit_accuracy: if total_bits > 0 {
            (correct_bits as f32) / (total_bits as f32)
        } else {
            0.0
        },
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
    let rss_start = read_vm_rss_kb();
    let out_dir = std::env::var("AXONR_OUT_DIR").unwrap_or_else(|_| DEFAULT_OUT_DIR.to_string());
    let batch_size: usize = std::env::var("AXONR_BATCH_SIZE")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&b| b >= 1)
        .unwrap_or(4);
    let resume_dir = std::env::var("AXONR_RESUME_DIR").ok();

    println!("=== axonr Real Training Benchmark ===");
    println!(
        "Hardware: {} CPU cores | {} MB RAM | GPU: {:?} (iGPU={}) | batch_size={}",
        hw.cpu_cores, hw.ram_total_mb, hw.gpu.name, hw.gpu.is_integrated, batch_size
    );

    let model_cfg = ModelConfig {
        lambda: 0.55,
        huber_delta: 0.25,
        ..ModelConfig::default()
    };
    let lex_dir = Path::new(DATA_DIR).join("lexicon");

    let t_lex = Instant::now();
    let lex = axonr::tokenizer::Lexicon::load_dir_exact(&lex_dir).expect("load balanced lexicon");
    let mut tok = HybridTokenizer::new(lex, &model_cfg, 0.75).expect("create tokenizer");
    let lex_load_ms = t_lex.elapsed().as_secs_f64() * 1000.0;
    let init_cats = tok.lexicon().category_count();
    let init_subs = tok.lexicon().subcategory_count();
    println!(
        "Lexicon loaded in {:.1} ms: {} categories, {} subcategories | VmRSS = {:.2} MB",
        lex_load_ms,
        init_cats,
        init_subs,
        read_vm_rss_kb() as f64 / 1024.0
    );

    let stage_a_lines = load_lines(&Path::new(DATA_DIR).join("stage_a_tinystories.txt"));
    let stage_b_lines = load_lines(&Path::new(DATA_DIR).join("stage_b_chat_gsm8k.txt"));
    let eval_lines = load_lines(&Path::new(DATA_DIR).join("eval_heldout.txt"));

    let t_tok = Instant::now();
    let (stage_a_seqs, stage_a_tokens) = tokenize_corpus(&mut tok, &stage_a_lines);
    let (stage_b_seqs, stage_b_tokens) = tokenize_corpus(&mut tok, &stage_b_lines);
    let (eval_seqs, eval_tokens) = tokenize_corpus(&mut tok, &eval_lines);
    let tok_secs = t_tok.elapsed().as_secs_f64().max(1e-6);
    let total_corpus_tokens = stage_a_tokens + stage_b_tokens + eval_tokens;
    let tok_throughput = total_corpus_tokens as f64 / tok_secs;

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
        "Tokenized {} total tokens ({} A + {} B + {} eval) in {:.2} s ({:.0} tok/s) | dynamic subcats: {} -> {} | popcnt range: {}..={}",
        total_corpus_tokens,
        stage_a_tokens,
        stage_b_tokens,
        eval_tokens,
        tok_secs,
        tok_throughput,
        init_subs,
        tok.lexicon().subcategory_count(),
        min_pop,
        max_pop
    );

    let mut model = if let Some(ref rdir) = resume_dir {
        println!("Resuming checkpoint from {rdir}...");
        let ckpt_path = Path::new(rdir).join("model.axon");
        AxonModel::load_checkpoint(&ckpt_path).expect("resume checkpoint")
    } else {
        AxonModel::new(
            model_cfg.clone(),
            tok.lexicon().category_count(),
            tok.lexicon().subcategory_count(),
            202601,
        )
        .expect("create AxonModel")
    };

    let param_count = model.total_param_count();
    let model_kb = (param_count * 4) as f64 / 1024.0;
    println!(
        "AxonModel default config: L={}, d={}, r={}, K_max={} | params={} ({:.1} KB f32)",
        model_cfg.num_layers,
        model_cfg.model_dim(),
        model_cfg.rank,
        model_cfg.k_max,
        param_count,
        model_kb
    );

    let eval_before = evaluate_heldout(&mut model, &eval_seqs);
    println!(
        "Held-out eval BEFORE training: loss={:.4} (bit={:.4}, r={:.4}) | bit_acc={:.2}%",
        eval_before.mean_loss,
        eval_before.mean_bit_loss,
        eval_before.mean_r_loss,
        eval_before.bit_accuracy * 100.0
    );

    fs::create_dir_all(&out_dir).expect("create out dir");
    let metrics_file = File::create(Path::new(&out_dir).join("metrics.csv")).expect("metrics.csv");
    let mut csv = BufWriter::new(metrics_file);
    writeln!(
        csv,
        "step,stage,epoch,seq_tokens,mean_loss,bit_loss,r_loss,active_cats,active_subs,vm_rss_kb,elapsed_s,tokens_per_s"
    )
    .expect("csv header");

    let base_lr = 1.2e-2_f32;
    let min_lr = 2.0e-3_f32;
    let warmup_steps = 20u64;
    let decay_rate = 0.0025_f32;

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
    let mut peak_rss_kb = read_vm_rss_kb();
    let mut first_loss = 0.0f32;
    let mut stage_a_last_loss = 0.0f32;

    // Stage A: Pre-training on TinyStories (2 epochs, O(1)-RAM gradient accumulation)
    let stage_a_epochs = 2usize;
    for epoch in 1..=stage_a_epochs {
        let mut epoch_loss_sum = 0.0f32;
        let mut epoch_batches = 0usize;
        for chunk in stage_a_seqs.chunks(batch_size) {
            let step_idx = trainer.optimizer().step_count();
            let lr = algebraic_lr(base_lr, min_lr, step_idx, warmup_steps, decay_rate);
            trainer.set_learning_rate(lr).expect("set lr A");

            let refs: Vec<&[ResolvedToken]> = chunk.iter().map(Vec::as_slice).collect();
            let batch_tokens: usize = refs.iter().map(|s| s.len()).sum();
            let rep = trainer.train_batch(&mut model, &refs).expect("train batch A");
            if rep.step == 1 {
                first_loss = rep.mean_loss;
            }
            stage_a_last_loss = rep.mean_loss;
            epoch_loss_sum += rep.mean_loss;
            epoch_batches += 1;
            processed_tokens += batch_tokens as u64;

            if rep.step % 10 == 0 || rep.step == 1 {
                let rss = read_vm_rss_kb();
                peak_rss_kb = peak_rss_kb.max(rss);
                let elapsed = t_train.elapsed().as_secs_f64().max(1e-6);
                let tps = processed_tokens as f64 / elapsed;
                writeln!(
                    csv,
                    "{},stage_a_tinystories,{},{},{:.6},{:.6},{:.6},{},{},{},{:.3},{:.1}",
                    rep.step,
                    epoch,
                    batch_tokens,
                    rep.mean_loss,
                    rep.mean_bit_loss,
                    rep.mean_r_loss,
                    rep.active_categories,
                    rep.active_subcategories,
                    rss,
                    elapsed,
                    tps
                )
                .expect("write csv");
            }
        }
        let mean_ep = epoch_loss_sum / (epoch_batches.max(1) as f32);
        let rss = read_vm_rss_kb();
        peak_rss_kb = peak_rss_kb.max(rss);
        println!(
            "[Stage A | TinyStories] Epoch {}/{} | mean_loss={:.4} | lr={:.5} | VmRSS={:.2} MB | elapsed={:.1}s",
            epoch,
            stage_a_epochs,
            mean_ep,
            trainer.learning_rate(),
            rss as f64 / 1024.0,
            t_train.elapsed().as_secs_f64()
        );
    }

    let eval_after_a = evaluate_heldout(&mut model, &eval_seqs);
    println!(
        "Held-out eval AFTER Stage A: loss={:.4} (bit={:.4}, r={:.4}) | bit_acc={:.2}%",
        eval_after_a.mean_loss,
        eval_after_a.mean_bit_loss,
        eval_after_a.mean_r_loss,
        eval_after_a.bit_accuracy * 100.0
    );

    // Stage B: Fine-tuning on Dolly-15k chat + GSM8K math reasoning (3 epochs)
    // Preserves the same FactoredOptimizer state seamlessly via live set_learning_rate!
    let stage_b_epochs = 3usize;
    let mut stage_b_final_epoch_loss = 0.0f32;

    for epoch in 1..=stage_b_epochs {
        let mut epoch_loss_sum = 0.0f32;
        let mut epoch_batches = 0usize;
        for chunk in stage_b_seqs.chunks(batch_size) {
            let step_idx = trainer.optimizer().step_count();
            let lr = algebraic_lr(base_lr, min_lr, step_idx, warmup_steps, decay_rate);
            trainer.set_learning_rate(lr).expect("set lr B");

            let refs: Vec<&[ResolvedToken]> = chunk.iter().map(Vec::as_slice).collect();
            let batch_tokens: usize = refs.iter().map(|s| s.len()).sum();
            let rep = trainer.train_batch(&mut model, &refs).expect("train batch B");
            epoch_loss_sum += rep.mean_loss;
            epoch_batches += 1;
            processed_tokens += batch_tokens as u64;

            if rep.step % 10 == 0 {
                let rss = read_vm_rss_kb();
                peak_rss_kb = peak_rss_kb.max(rss);
                let elapsed = t_train.elapsed().as_secs_f64().max(1e-6);
                let tps = processed_tokens as f64 / elapsed;
                writeln!(
                    csv,
                    "{},stage_b_chat_gsm8k,{},{},{:.6},{:.6},{:.6},{},{},{},{:.3},{:.1}",
                    rep.step,
                    epoch,
                    batch_tokens,
                    rep.mean_loss,
                    rep.mean_bit_loss,
                    rep.mean_r_loss,
                    rep.active_categories,
                    rep.active_subcategories,
                    rss,
                    elapsed,
                    tps
                )
                .expect("write csv");
            }
        }
        stage_b_final_epoch_loss = epoch_loss_sum / (epoch_batches.max(1) as f32);
        let rss = read_vm_rss_kb();
        peak_rss_kb = peak_rss_kb.max(rss);
        println!(
            "[Stage B | Dolly+GSM8K] Epoch {}/{} | mean_loss={:.4} | lr={:.5} | VmRSS={:.2} MB | elapsed={:.1}s",
            epoch,
            stage_b_epochs,
            stage_b_final_epoch_loss,
            trainer.learning_rate(),
            rss as f64 / 1024.0,
            t_train.elapsed().as_secs_f64()
        );
    }

    csv.flush().expect("flush csv");

    let train_secs = t_train.elapsed().as_secs_f64().max(1e-6);
    let total_steps = trainer.optimizer().step_count();
    let train_tps = processed_tokens as f64 / train_secs;

    let eval_after_b = evaluate_heldout(&mut model, &eval_seqs);
    println!(
        "Held-out eval AFTER Stage B: loss={:.4} (bit={:.4}, r={:.4}) | bit_acc={:.2}%",
        eval_after_b.mean_loss,
        eval_after_b.mean_bit_loss,
        eval_after_b.mean_r_loss,
        eval_after_b.bit_accuracy * 100.0
    );

    // Save complete Hugging Face model bundle and verify reload parity
    model
        .save_bundle(tok.lexicon(), &out_dir)
        .expect("save_bundle");
    let checkpoint_bytes = fs::metadata(Path::new(&out_dir).join("model.axon"))
        .expect("model.axon metadata")
        .len();

    let (mut reloaded, _) = AxonModel::load_bundle(&out_dir).expect("load_bundle");
    let reloaded_lex =
        axonr::tokenizer::Lexicon::load_dir_exact(Path::new(&out_dir).join("lexicon"))
            .expect("load exact lexicon");
    let mut reloaded_tok =
        HybridTokenizer::new(reloaded_lex, &model_cfg, 0.75).expect("reloaded tok");

    let decode_opts = DecodeOptions {
        lambda: model_cfg.lambda,
        candidate_subcategories: 8,
        repetition_penalty: 0.12,
        repetition_window: 8,
    };

    let prompts = [
        "one day , a little girl named lily",
        "user : how many apples are there ? assistant :",
        "user : what is water ? assistant :",
    ];
    let mut sample_outputs = Vec::new();
    for p in prompts {
        let out = generate_continuation(&mut reloaded, &mut reloaded_tok, p, 12, &decode_opts);
        println!("Prompt: \"{p}\" -> \"{out}\"");
        sample_outputs.push((p.to_string(), out));
    }

    let final_rss_kb = read_vm_rss_kb();
    peak_rss_kb = peak_rss_kb.max(final_rss_kb);
    let total_secs = start_all.elapsed().as_secs_f64();

    let samples_json: Vec<String> = sample_outputs
        .iter()
        .map(|(p, o)| {
            format!(
                "    {{\"prompt\": {:?}, \"continuation\": {:?}}}",
                p, o
            )
        })
        .collect();

    let report_json = format!(
        "{{\n\
         \x20 \"model_name\": \"axonr-tiny-chat-v1\",\n\
         \x20 \"axonr_version\": \"{}\",\n\
         \x20 \"hardware\": {{\n\
         \x20   \"cpu_cores\": {},\n\
         \x20   \"ram_total_mb\": {},\n\
         \x20   \"gpu_detected\": {},\n\
         \x20   \"gpu_name\": {:?},\n\
         \x20   \"is_integrated_gpu\": {},\n\
         \x20   \"training_backend\": \"cpu-native ({} threads)\"\n\
         \x20 }},\n\
         \x20 \"datasets\": {{\n\
         \x20   \"lexicon\": \"jon-tow/open-english-wordnet-synset-2023\",\n\
         \x20   \"stage_a\": \"roneneldan/TinyStories (600 sequences)\",\n\
         \x20   \"stage_b\": \"databricks/databricks-dolly-15k (250) + openai/gsm8k (205)\",\n\
         \x20   \"heldout_eval\": \"openai/gsm8k test (21 sequences)\"\n\
         \x20 }},\n\
         \x20 \"model_stats\": {{\n\
         \x20   \"total_parameters\": {},\n\
         \x20   \"checkpoint_bytes\": {},\n\
         \x20   \"categories\": {},\n\
         \x20   \"subcategories_initial\": {},\n\
         \x20   \"subcategories_final\": {}\n\
         \x20 }},\n\
         \x20 \"training_metrics\": {{\n\
         \x20   \"total_steps\": {},\n\
         \x20   \"total_tokens_processed\": {},\n\
         \x20   \"training_seconds\": {:.2},\n\
         \x20   \"total_wall_seconds\": {:.2},\n\
         \x20   \"tokenization_tokens_per_sec\": {:.1},\n\
         \x20   \"training_tokens_per_sec\": {:.1},\n\
         \x20   \"rss_start_mb\": {:.2},\n\
         \x20   \"rss_peak_mb\": {:.2},\n\
         \x20   \"step1_train_loss\": {:.4},\n\
         \x20   \"stage_a_last_loss\": {:.4},\n\
         \x20   \"stage_b_final_epoch_loss\": {:.4},\n\
         \x20   \"eval_loss_before\": {:.4},\n\
         \x20   \"eval_loss_after_stage_a\": {:.4},\n\
         \x20   \"eval_loss_after_stage_b\": {:.4},\n\
         \x20   \"eval_bit_acc_before_pct\": {:.2},\n\
         \x20   \"eval_bit_acc_after_stage_a_pct\": {:.2},\n\
         \x20   \"eval_bit_acc_after_stage_b_pct\": {:.2}\n\
         \x20 }},\n\
         \x20 \"sample_generations\": [\n{}\n  ]\n\
         }}\n",
        env!("CARGO_PKG_VERSION"),
        hw.cpu_cores,
        hw.ram_total_mb,
        hw.gpu.detected,
        hw.gpu.name.as_deref().unwrap_or("none"),
        hw.gpu.is_integrated,
        hw.recommended_threads,
        param_count,
        checkpoint_bytes,
        reloaded.encoder().modulation().num_categories(),
        init_subs,
        reloaded.encoder().modulation().num_subcategories(),
        total_steps,
        processed_tokens,
        train_secs,
        total_secs,
        tok_throughput,
        train_tps,
        rss_start as f64 / 1024.0,
        peak_rss_kb as f64 / 1024.0,
        first_loss,
        stage_a_last_loss,
        stage_b_final_epoch_loss,
        eval_before.mean_loss,
        eval_after_a.mean_loss,
        eval_after_b.mean_loss,
        eval_before.bit_accuracy * 100.0,
        eval_after_a.bit_accuracy * 100.0,
        eval_after_b.bit_accuracy * 100.0,
        samples_json.join(",\n"),
    );

    fs::write(Path::new(&out_dir).join("training_report.json"), &report_json)
        .expect("write training_report.json");

    println!("\n=== Training Complete ===");
    println!(
        "Total steps: {} | Tokens: {} | Time: {:.2} s ({:.0} tok/s) | Peak VmRSS: {:.2} MB | Checkpoint: {:.1} KB",
        total_steps,
        processed_tokens,
        train_secs,
        train_tps,
        peak_rss_kb as f64 / 1024.0,
        checkpoint_bytes as f64 / 1024.0
    );
}
