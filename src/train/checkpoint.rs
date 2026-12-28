//! Compact native binary checkpoint (`.axon`) and Hugging Face bundle persistence
//! (`model.axon`, `config.json`, and `lexicon/`) with zero external dependencies.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::config::{BITMASK_BITS, ModelConfig};
use crate::error::{AxonError, ErrorCode, Result};
use crate::head::{CrossHead, OutputHead};
use crate::layer::{LayerStack, ReversibleLayer};
use crate::tensor::{AffineModulation, InitialTensorEncoder};
use crate::tokenizer::Lexicon;
use crate::train::AxonModel;

/// Four-byte magic header identifying an `axonr` binary checkpoint.
pub const CHECKPOINT_MAGIC: &[u8; 4] = b"AXON";

/// Binary checkpoint schema version (`v4` adds 2nd head mixing block `w_mix2`/`b_mix2`).
pub const CHECKPOINT_VERSION: u32 = 4;

/// Writes `model` to a standalone compact little-endian binary `.axon` file.
pub fn save_checkpoint(model: &AxonModel, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent).map_err(|_| AxonError::new(ErrorCode::CheckpointIoFailed))?;
    }

    let file = File::create(path).map_err(|_| AxonError::new(ErrorCode::CheckpointIoFailed))?;
    let mut w = BufWriter::new(file);

    write_bytes(&mut w, CHECKPOINT_MAGIC)?;
    write_u32(&mut w, CHECKPOINT_VERSION)?;

    let cfg = model.config();
    write_u32(&mut w, cfg.chebyshev_order as u32)?;
    write_u32(&mut w, cfg.rank as u32)?;
    write_u32(&mut w, cfg.k_max as u32)?;
    write_u32(&mut w, cfg.num_layers as u32)?;
    write_f32(&mut w, cfg.lambda)?;
    write_f32(&mut w, cfg.huber_delta)?;
    write_f32(&mut w, cfg.energy_decay)?;
    write_u32(&mut w, cfg.disambiguate_window as u32)?;

    let modulation = model.encoder().modulation();
    write_u32(&mut w, modulation.num_categories() as u32)?;
    write_u32(&mut w, modulation.num_subcategories() as u32)?;
    write_f32_slice(&mut w, modulation.gamma_data())?;
    write_f32_slice(&mut w, modulation.beta_data())?;

    for layer in model.stack().layers() {
        write_f32_slice(&mut w, &layer.v1)?;
        write_f32_slice(&mut w, &layer.u1)?;
        write_f32_slice(&mut w, &layer.v2)?;
        write_f32_slice(&mut w, &layer.u2)?;
        write_f32_slice(&mut w, &layer.w_x)?;
        write_f32_slice(&mut w, &layer.w_ctx)?;
        write_f32_slice(&mut w, &layer.w_g)?;
        write_f32_slice(&mut w, &layer.rho_c)?;
        write_f32_slice(&mut w, &layer.rho_g)?;
    }

    let proj = model.head().projection();
    write_f32_slice(&mut w, &proj.w_bit)?;
    write_f32_slice(&mut w, &proj.d_bit)?;
    write_f32_slice(&mut w, &proj.w_r)?;
    write_f32(&mut w, proj.d_r)?;
    write_f32_slice(&mut w, &proj.w_space)?;
    write_f32(&mut w, proj.d_space)?;
    write_f32_slice(&mut w, &proj.w_mix)?;
    write_f32_slice(&mut w, &proj.b_mix)?;
    write_f32_slice(&mut w, &proj.w_mix2)?;
    write_f32_slice(&mut w, &proj.b_mix2)?;

    w.flush()
        .map_err(|_| AxonError::new(ErrorCode::CheckpointIoFailed))
}

/// Loads an [`AxonModel`] from a compact binary `.axon` checkpoint file, validating
/// header magic, version, hyperparameters, and tensor lengths.
pub fn load_checkpoint(path: &Path) -> Result<AxonModel> {
    let file = File::open(path).map_err(|_| AxonError::new(ErrorCode::CheckpointIoFailed))?;
    let mut r = BufReader::new(file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)
        .map_err(|_| AxonError::new(ErrorCode::CheckpointFormatInvalid))?;
    if &magic != CHECKPOINT_MAGIC {
        return Err(AxonError::new(ErrorCode::CheckpointFormatInvalid));
    }

    let version = read_u32(&mut r)?;
    if version == 0 || version > CHECKPOINT_VERSION {
        return Err(AxonError::new(ErrorCode::CheckpointFormatInvalid));
    }

    let config = ModelConfig {
        chebyshev_order: read_u32(&mut r)? as usize,
        rank: read_u32(&mut r)? as usize,
        k_max: read_u32(&mut r)? as usize,
        num_layers: read_u32(&mut r)? as usize,
        lambda: read_f32(&mut r)?,
        huber_delta: read_f32(&mut r)?,
        energy_decay: read_f32(&mut r)?,
        disambiguate_window: read_u32(&mut r)? as usize,
        context_decay: ModelConfig::default().context_decay,
    };
    config.validate()?;

    let dim = config.model_dim();
    let half_dim = config.half_dim();
    let rank = config.rank;

    let num_cats = read_u32(&mut r)? as usize;
    let num_subs = read_u32(&mut r)? as usize;
    let gamma = read_f32_vec(&mut r, num_cats.saturating_mul(dim))?;
    let beta = read_f32_vec(&mut r, num_subs.saturating_mul(dim))?;
    let modulation = AffineModulation::from_raw(dim, num_cats, num_subs, gamma, beta)?;
    let encoder = InitialTensorEncoder::from_modulation(modulation);

    let mat_len = half_dim.saturating_mul(rank);
    let mut layers = Vec::with_capacity(config.num_layers);
    for _ in 0..config.num_layers {
        let mut layer = ReversibleLayer::new(half_dim, rank, 0)?;
        layer.v1 = read_f32_vec(&mut r, mat_len)?;
        layer.u1 = read_f32_vec(&mut r, mat_len)?;
        layer.v2 = read_f32_vec(&mut r, mat_len)?;
        layer.u2 = read_f32_vec(&mut r, mat_len)?;
        layer.w_x = read_f32_vec(&mut r, half_dim)?;
        layer.w_ctx = read_f32_vec(&mut r, half_dim)?;
        layer.w_g = read_f32_vec(&mut r, half_dim)?;
        layer.rho_c = read_f32_vec(&mut r, half_dim)?;
        layer.rho_g = read_f32_vec(&mut r, half_dim)?;
        layers.push(layer);
    }
    let stack = LayerStack::from_layers(&config, layers)?;

    let mut proj = CrossHead::new(dim, 0)?;
    proj.w_bit = read_f32_vec(&mut r, BITMASK_BITS.saturating_mul(dim))?;
    let d_bit_vec = read_f32_vec(&mut r, BITMASK_BITS)?;
    proj.d_bit.copy_from_slice(&d_bit_vec);
    proj.w_r = read_f32_vec(&mut r, dim)?;
    proj.d_r = read_f32(&mut r)?;
    if version >= 2 {
        proj.w_space = read_f32_vec(&mut r, dim)?;
        proj.d_space = read_f32(&mut r)?;
    } else {
        proj.w_space = vec![0.0; dim];
        proj.d_space = 0.0;
    }
    if version >= 3 {
        proj.w_mix = read_f32_vec(&mut r, dim.saturating_mul(dim))?;
        proj.b_mix = read_f32_vec(&mut r, dim)?;
    } else {
        proj.w_mix = vec![0.0; dim.saturating_mul(dim)];
        proj.b_mix = vec![0.0; dim];
    }
    if version >= 4 {
        proj.w_mix2 = read_f32_vec(&mut r, dim.saturating_mul(dim))?;
        proj.b_mix2 = read_f32_vec(&mut r, dim)?;
    } else {
        proj.w_mix2 = vec![0.0; dim.saturating_mul(dim)];
        proj.b_mix2 = vec![0.0; dim];
    }
    let head = OutputHead::from_projection(&config, proj)?;

    Ok(AxonModel::from_parts(config, encoder, stack, head))
}

/// Saves a complete portable model bundle (`model.axon`, `config.json`, and `lexicon/`)
/// ready for distribution or Hugging Face publishing.
pub fn save_model_bundle(model: &AxonModel, lexicon: &Lexicon, dir: &Path) -> Result<()> {
    fs::create_dir_all(dir).map_err(|_| AxonError::new(ErrorCode::CheckpointIoFailed))?;
    save_checkpoint(model, &dir.join("model.axon"))?;
    write_config_json(model, &dir.join("config.json"))?;
    lexicon.save_dir(dir.join("lexicon"))?;
    Ok(())
}

/// Loads a complete model bundle (`model.axon` + `lexicon/`) from `dir`.
pub fn load_model_bundle(dir: &Path) -> Result<(AxonModel, Lexicon)> {
    let model = load_checkpoint(&dir.join("model.axon"))?;
    let lexicon = Lexicon::load_dir(dir.join("lexicon"))?;
    Ok((model, lexicon))
}

fn write_config_json(model: &AxonModel, path: &Path) -> Result<()> {
    let cfg = model.config();
    let json = format!(
        "{{\n\
         \x20 \"architecture\": \"axonr\",\n\
         \x20 \"axonr_version\": \"{}\",\n\
         \x20 \"checkpoint_format_version\": {},\n\
         \x20 \"model_dim\": {},\n\
         \x20 \"chebyshev_order\": {},\n\
         \x20 \"rank\": {},\n\
         \x20 \"k_max\": {},\n\
         \x20 \"num_layers\": {},\n\
         \x20 \"lambda\": {},\n\
         \x20 \"huber_delta\": {},\n\
         \x20 \"energy_decay\": {},\n\
         \x20 \"disambiguate_window\": {},\n\
         \x20 \"num_categories\": {},\n\
         \x20 \"num_subcategories\": {},\n\
         \x20 \"total_parameters\": {}\n\
         }}\n",
        env!("CARGO_PKG_VERSION"),
        CHECKPOINT_VERSION,
        cfg.model_dim(),
        cfg.chebyshev_order,
        cfg.rank,
        cfg.k_max,
        cfg.num_layers,
        cfg.lambda,
        cfg.huber_delta,
        cfg.energy_decay,
        cfg.disambiguate_window,
        model.encoder().modulation().num_categories(),
        model.encoder().modulation().num_subcategories(),
        model.total_param_count(),
    );

    fs::write(path, json).map_err(|_| AxonError::new(ErrorCode::CheckpointIoFailed))
}

fn write_bytes<W: Write>(w: &mut W, bytes: &[u8]) -> Result<()> {
    w.write_all(bytes)
        .map_err(|_| AxonError::new(ErrorCode::CheckpointIoFailed))
}

fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<()> {
    write_bytes(w, &v.to_le_bytes())
}

fn write_f32<W: Write>(w: &mut W, v: f32) -> Result<()> {
    write_bytes(w, &v.to_le_bytes())
}

fn write_f32_slice<W: Write>(w: &mut W, slice: &[f32]) -> Result<()> {
    for &v in slice {
        write_f32(w, v)?;
    }
    Ok(())
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|_| AxonError::new(ErrorCode::CheckpointFormatInvalid))?;
    Ok(u32::from_le_bytes(buf))
}

fn read_f32<R: Read>(r: &mut R) -> Result<f32> {
    let mut buf = [0u8; 4];
    r.read_exact(&mut buf)
        .map_err(|_| AxonError::new(ErrorCode::CheckpointFormatInvalid))?;
    let val = f32::from_le_bytes(buf);
    if !val.is_finite() {
        return Err(AxonError::new(ErrorCode::CheckpointFormatInvalid));
    }
    Ok(val)
}

fn read_f32_vec<R: Read>(r: &mut R, len: usize) -> Result<Vec<f32>> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(read_f32(r)?);
    }
    Ok(out)
}
