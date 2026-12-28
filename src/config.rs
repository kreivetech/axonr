use crate::error::{AxonError, ErrorCode, Result};

/// Number of semantic bitmask channels encoded in each `SenseCoord`.
pub const BITMASK_BITS: usize = 64;

/// Core architectural hyperparameters for an `axonr` model.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// Chebyshev polynomial basis order (`K_r`). Must be positive and even so `d = 64 + K_r` is even.
    pub chebyshev_order: usize,
    /// Low-rank bottleneck dimension (`r`) inside reversible F/G blocks (`0 < r <= d / 2`).
    pub rank: usize,
    /// Fixed number of active category slots (`K_max`) per layer in `i8` context memory.
    pub k_max: usize,
    /// Number of stacked reversible layers (`L`).
    pub num_layers: usize,
    /// Scale separation factor (`lambda`) in `(0, 1)` balancing bitmask vs. fine coordinate `r`.
    pub lambda: f32,
    /// Huber loss transition threshold (`delta > 0`) for fine coordinate `r`.
    pub huber_delta: f32,
    /// Per-step slot energy decay factor (`eta`) in `(0, 1)`.
    pub energy_decay: f32,
    /// Local half-window radius (`W`) for Phase 1 polysemy disambiguation.
    pub disambiguate_window: usize,
    /// Per-step decay factor in `(0, 1)` for Phase 1 causal `context_id: u64` bit votes.
    pub context_decay: f32,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            chebyshev_order: 16,
            rank: 16,
            k_max: 32,
            num_layers: 12,
            lambda: 0.75,
            huber_delta: 0.1,
            energy_decay: 0.95,
            disambiguate_window: 4,
            context_decay: 0.94,
        }
    }
}

impl ModelConfig {
    /// Returns total model hidden dimension `d = 64 + K_r`.
    pub const fn model_dim(&self) -> usize {
        BITMASK_BITS + self.chebyshev_order
    }

    /// Returns half dimension `d_h = d / 2` used by reversible blocks and context states.
    pub const fn half_dim(&self) -> usize {
        self.model_dim() / 2
    }

    /// Validates all architectural invariants before allocating any structures.
    pub fn validate(&self) -> Result<()> {
        if self.chebyshev_order == 0 || !self.chebyshev_order.is_multiple_of(2) {
            return Err(AxonError::new(ErrorCode::InvalidModelDimension));
        }

        let half_dim = self.half_dim();
        if self.rank == 0 || self.rank > half_dim {
            return Err(AxonError::new(ErrorCode::InvalidRank));
        }

        if self.k_max == 0 {
            return Err(AxonError::new(ErrorCode::InvalidSlotCapacity));
        }

        if self.num_layers == 0 {
            return Err(AxonError::new(ErrorCode::InvalidLayerCount));
        }

        validate_open_unit(self.lambda)?;
        validate_open_unit(self.energy_decay)?;
        validate_open_unit(self.context_decay)?;
        validate_positive_finite(self.huber_delta)?;

        if self.disambiguate_window == 0 {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }

        Ok(())
    }
}

/// Hyperparameters for Phase 5 training and the factored adaptive optimizer.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainConfig {
    /// Base learning rate (`eta > 0`).
    pub learning_rate: f32,
    /// Exponential moving average decay (`beta_2`) for factored second-moment estimates in `(0, 1)`.
    pub beta2: f32,
    /// Decoupled weight decay coefficient (`lambda_wd >= 0`).
    pub weight_decay: f32,
    /// RMS update clipping ceiling (`d_clip > 0`).
    pub rms_clip: f32,
    /// Numerical stability floor (`epsilon > 0`).
    pub epsilon: f32,
    /// Maximum CPU worker threads (`0` means single-threaded default).
    pub max_threads: usize,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            learning_rate: 1e-3,
            beta2: 0.99,
            weight_decay: 1e-2,
            rms_clip: 1.0,
            epsilon: 1e-6,
            max_threads: 1,
        }
    }
}

impl TrainConfig {
    /// Validates all training and optimizer hyperparameters.
    pub fn validate(&self) -> Result<()> {
        if !is_positive_finite(self.learning_rate)
            || !is_open_unit(self.beta2)
            || !is_non_negative_finite(self.weight_decay)
            || !is_positive_finite(self.rms_clip)
            || !is_positive_finite(self.epsilon)
        {
            return Err(AxonError::new(ErrorCode::InvalidTrainingConfig));
        }

        Ok(())
    }
}

fn is_positive_finite(value: f32) -> bool {
    value.is_finite() && value > 0.0
}

fn is_non_negative_finite(value: f32) -> bool {
    value.is_finite() && value >= 0.0
}

fn is_open_unit(value: f32) -> bool {
    value.is_finite() && value > 0.0 && value < 1.0
}

fn validate_positive_finite(value: f32) -> Result<()> {
    if is_positive_finite(value) {
        Ok(())
    } else {
        Err(AxonError::new(ErrorCode::InvalidHyperparameter))
    }
}

fn validate_open_unit(value: f32) -> Result<()> {
    if is_open_unit(value) {
        Ok(())
    } else {
        Err(AxonError::new(ErrorCode::InvalidHyperparameter))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_model_config_is_valid() {
        let cfg = ModelConfig::default();
        assert_eq!(cfg.model_dim(), 80);
        assert_eq!(cfg.half_dim(), 40);
        assert_eq!(cfg.validate(), Ok(()));
    }

    #[test]
    fn rejects_invalid_model_dimensions_and_hyperparameters() {
        let odd_kr = ModelConfig {
            chebyshev_order: 15,
            ..ModelConfig::default()
        };
        assert_eq!(
            odd_kr.validate(),
            Err(AxonError::new(ErrorCode::InvalidModelDimension))
        );

        let oversized_rank = ModelConfig {
            rank: 41,
            ..ModelConfig::default()
        };
        assert_eq!(
            oversized_rank.validate(),
            Err(AxonError::new(ErrorCode::InvalidRank))
        );

        let bad_lambda = ModelConfig {
            lambda: 1.0,
            ..ModelConfig::default()
        };
        assert_eq!(
            bad_lambda.validate(),
            Err(AxonError::new(ErrorCode::InvalidHyperparameter))
        );
    }

    #[test]
    fn default_train_config_is_valid() {
        let cfg = TrainConfig::default();
        assert_eq!(cfg.validate(), Ok(()));
    }

    #[test]
    fn rejects_invalid_train_config() {
        let bad_lr = TrainConfig {
            learning_rate: f32::NAN,
            ..TrainConfig::default()
        };
        assert_eq!(
            bad_lr.validate(),
            Err(AxonError::new(ErrorCode::InvalidTrainingConfig))
        );
    }
}
