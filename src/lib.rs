//! `axonr`: Memory-efficient neural model training library in Rust.
//!
//! Engineered from first principles to train capable models fast on CPUs,
//! integrated GPUs (iGPUs), and consumer GPUs without requiring datacenter H100 hardware.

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
