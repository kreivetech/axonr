# Error Codes Catalog

Internal reference for all sanitized `axonr` error codes. Every user-facing error is routed through `AxonError::sanitized_message` and formatted as `[ERR-DDNNNNN] <message>` without exposing stack traces or internal paths.

## Domain Prefixes

| Prefix | Domain | Source Module |
| :-: | :--- | :--- |
| `01` | Core and Configuration | `src/config.rs`, `src/error.rs` |
| `02` | Tokenizer and Lexicon | `src/tokenizer/` |
| `03` | Tensor and Synthesis | `src/tensor/` |
| `04` | Reversible Layer and State | `src/layer/` |
| `05` | Output Head, Loss and Decode | `src/head/` |
| `06` | Training, Backward and Optimizer | `src/train/` |
| `07` | Compute Backend | `src/backend/` |

---

## 01: Core and Configuration

| Code | Variant | Public Message |
| :--- | :--- | :--- |
| `ERR-0100001` | `InvalidModelDimension` | Invalid model dimension configuration |
| `ERR-0100002` | `InvalidRank` | Invalid low-rank projection size |
| `ERR-0100003` | `InvalidSlotCapacity` | Invalid context slot capacity |
| `ERR-0100004` | `InvalidLayerCount` | Invalid layer count configuration |
| `ERR-0100005` | `InvalidHyperparameter` | Invalid model hyperparameter value |
| `ERR-0100006` | `InvalidTrainingConfig` | Invalid training configuration |
| `ERR-0100007` | `DimensionMismatch` | Tensor dimension mismatch |

## 02: Tokenizer and Lexicon

| Code | Variant | Public Message |
| :--- | :--- | :--- |
| `ERR-0200001` | `EmptyInput` | Input sequence must not be empty |
| `ERR-0200002` | `LexiconLookupFailed` | Lexicon lookup failed |
| `ERR-0200003` | `SubcategoryCapacityExceeded` | Subcategory table capacity exceeded |
| `ERR-0200004` | `LexiconIoFailed` | Lexicon directory read or write failed |
| `ERR-0200005` | `LexiconParseFailed` | Invalid lexicon file format |

## 03: Tensor and Synthesis

| Code | Variant | Public Message |
| :--- | :--- | :--- |
| `ERR-0300001` | `InvalidQuantizationInput` | Non-finite value in quantization input |
| `ERR-0300002` | `ModulationIndexOutOfBounds` | Category or subcategory index out of bounds |

## 04: Reversible Layer and State

| Code | Variant | Public Message |
| :--- | :--- | :--- |
| `ERR-0400001` | `InvalidLayerState` | Invalid layer state configuration |
| `ERR-0400002` | `ReversibleReconstructionFailed` | Reversible layer reconstruction failed |

## 05: Output Head, Loss and Decode

| Code | Variant | Public Message |
| :--- | :--- | :--- |
| `ERR-0500001` | `InvalidPredictionShape` | Invalid output head prediction shape |
| `ERR-0500002` | `DecodeFailed` | Output coordinate decoding failed |

## 06: Training, Backward and Optimizer

| Code | Variant | Public Message |
| :--- | :--- | :--- |
| `ERR-0600001` | `EmptySequence` | Training sequence must contain at least two tokens |
| `ERR-0600002` | `NonFiniteGradient` | Non-finite gradient detected during training |
| `ERR-0600003` | `OptimizerStateMismatch` | Optimizer state does not match parameter shape |
| `ERR-0600004` | `CheckpointIoFailed` | Model checkpoint read or write failed |
| `ERR-0600005` | `CheckpointFormatInvalid` | Invalid or corrupted model checkpoint format |

## 07: Compute Backend

| Code | Variant | Public Message |
| :--- | :--- | :--- |
| `ERR-0700001` | `BackendUnavailable` | Requested compute backend is unavailable |
| `ERR-0700002` | `BackendExecutionFailed` | Compute backend execution failed |
