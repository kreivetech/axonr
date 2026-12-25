use std::fmt;

/// Standardized result type for all `axonr` operations.
pub type Result<T> = std::result::Result<T, AxonError>;

/// Searchable domain-grouped error codes documented in `ERROR_CODES.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorCode {
    // 01: Core and Configuration
    InvalidModelDimension,
    InvalidRank,
    InvalidSlotCapacity,
    InvalidLayerCount,
    InvalidHyperparameter,
    InvalidTrainingConfig,
    DimensionMismatch,

    // 02: Tokenizer and Lexicon
    EmptyInput,
    LexiconLookupFailed,
    SubcategoryCapacityExceeded,
    LexiconIoFailed,
    LexiconParseFailed,

    // 03: Tensor and Synthesis
    InvalidQuantizationInput,
    ModulationIndexOutOfBounds,

    // 04: Reversible Layer and State
    InvalidLayerState,
    ReversibleReconstructionFailed,

    // 05: Output Head, Loss and Decode
    InvalidPredictionShape,
    DecodeFailed,

    // 06: Training, Backward and Optimizer
    EmptySequence,
    NonFiniteGradient,
    OptimizerStateMismatch,
    CheckpointIoFailed,
    CheckpointFormatInvalid,

    // 07: Compute Backend
    BackendUnavailable,
    BackendExecutionFailed,
}

impl ErrorCode {
    /// Returns the standardized catalog identifier (`ERR-DDNNNNN`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidModelDimension => "ERR-0100001",
            Self::InvalidRank => "ERR-0100002",
            Self::InvalidSlotCapacity => "ERR-0100003",
            Self::InvalidLayerCount => "ERR-0100004",
            Self::InvalidHyperparameter => "ERR-0100005",
            Self::InvalidTrainingConfig => "ERR-0100006",
            Self::DimensionMismatch => "ERR-0100007",

            Self::EmptyInput => "ERR-0200001",
            Self::LexiconLookupFailed => "ERR-0200002",
            Self::SubcategoryCapacityExceeded => "ERR-0200003",
            Self::LexiconIoFailed => "ERR-0200004",
            Self::LexiconParseFailed => "ERR-0200005",

            Self::InvalidQuantizationInput => "ERR-0300001",
            Self::ModulationIndexOutOfBounds => "ERR-0300002",

            Self::InvalidLayerState => "ERR-0400001",
            Self::ReversibleReconstructionFailed => "ERR-0400002",

            Self::InvalidPredictionShape => "ERR-0500001",
            Self::DecodeFailed => "ERR-0500002",

            Self::EmptySequence => "ERR-0600001",
            Self::NonFiniteGradient => "ERR-0600002",
            Self::OptimizerStateMismatch => "ERR-0600003",
            Self::CheckpointIoFailed => "ERR-0600004",
            Self::CheckpointFormatInvalid => "ERR-0600005",

            Self::BackendUnavailable => "ERR-0700001",
            Self::BackendExecutionFailed => "ERR-0700002",
        }
    }

    /// Returns a safe, concise user-facing message with zero internal leakage.
    pub const fn public_message(self) -> &'static str {
        match self {
            Self::InvalidModelDimension => "Invalid model dimension configuration",
            Self::InvalidRank => "Invalid low-rank projection size",
            Self::InvalidSlotCapacity => "Invalid context slot capacity",
            Self::InvalidLayerCount => "Invalid layer count configuration",
            Self::InvalidHyperparameter => "Invalid model hyperparameter value",
            Self::InvalidTrainingConfig => "Invalid training configuration",
            Self::DimensionMismatch => "Tensor dimension mismatch",

            Self::EmptyInput => "Input sequence must not be empty",
            Self::LexiconLookupFailed => "Lexicon lookup failed",
            Self::SubcategoryCapacityExceeded => "Subcategory table capacity exceeded",
            Self::LexiconIoFailed => "Lexicon directory read or write failed",
            Self::LexiconParseFailed => "Invalid lexicon file format",

            Self::InvalidQuantizationInput => "Non-finite value in quantization input",
            Self::ModulationIndexOutOfBounds => "Category or subcategory index out of bounds",

            Self::InvalidLayerState => "Invalid layer state configuration",
            Self::ReversibleReconstructionFailed => "Reversible layer reconstruction failed",

            Self::InvalidPredictionShape => "Invalid output head prediction shape",
            Self::DecodeFailed => "Output coordinate decoding failed",

            Self::EmptySequence => "Training sequence must contain at least two tokens",
            Self::NonFiniteGradient => "Non-finite gradient detected during training",
            Self::OptimizerStateMismatch => "Optimizer state does not match parameter shape",
            Self::CheckpointIoFailed => "Model checkpoint read or write failed",
            Self::CheckpointFormatInvalid => "Invalid or corrupted model checkpoint format",

            Self::BackendUnavailable => "Requested compute backend is unavailable",
            Self::BackendExecutionFailed => "Compute backend execution failed",
        }
    }
}

/// Centralized, sanitized error type for `axonr`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AxonError {
    code: ErrorCode,
}

impl AxonError {
    /// Creates a new sanitized error from a catalog error code.
    pub const fn new(code: ErrorCode) -> Self {
        Self { code }
    }

    /// Returns the machine-readable error code.
    pub const fn code(&self) -> ErrorCode {
        self.code
    }

    /// Formats the error through the single centralized sanitizer.
    pub fn sanitized_message(&self) -> String {
        format!("[{}] {}", self.code.as_str(), self.code.public_message())
    }
}

impl fmt::Display for AxonError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "[{}] {}",
            self.code.as_str(),
            self.code.public_message()
        )
    }
}

impl std::error::Error for AxonError {}
