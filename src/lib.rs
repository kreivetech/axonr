//! `axonr`: Low-memory, low-precision neural model training library in Rust.
//!
//! Designed for fast execution on CPU, iGPU, and consumer GPUs without requiring
//! high-VRAM datacenter hardware.

pub mod backend;
pub mod config;
pub mod error;
pub mod head;
pub mod layer;
pub mod tensor;
pub mod tokenizer;
pub mod train;

pub use config::{BITMASK_BITS, ModelConfig, TrainConfig};
pub use error::{AxonError, ErrorCode, Result};
