//! Fixed-scale symmetric `i8` quantization (`Q_8`) and dequantization (`Q_8^-1`).
//!
//! Maps bounded signals in `[-1.0, 1.0]` directly to `[-127, 127]` without per-block
//! scale tables, matching Section 3.2 of the `axonr` mathematical specification.

use crate::error::{AxonError, ErrorCode, Result};

/// Fixed quantization scale factor mapping `[-1.0, 1.0]` to `[-127, 127]`.
pub const I8_SCALE: f32 = 127.0;

/// Reciprocal scale factor mapping `[-127, 127]` back to `[-1.0, 1.0]`.
pub const I8_INV_SCALE: f32 = 1.0 / 127.0;

/// Fixed 16-bit quantization scale factor mapping `[-1.0, 1.0]` to `[-32767, 32767]`.
pub const I16_SCALE: f32 = 32_767.0;

/// Reciprocal 16-bit scale factor mapping `[-32767, 32767]` back to `[-1.0, 1.0]`.
pub const I16_INV_SCALE: f32 = 1.0 / 32_767.0;

/// Quantizes a single finite `f32` value into `[-32767, 32767]` (`Q_16`).
#[inline]
pub fn quantize_i16(value: f32) -> Result<i16> {
    if !value.is_finite() {
        return Err(AxonError::new(ErrorCode::InvalidQuantizationInput));
    }
    let scaled = (value * I16_SCALE).round().clamp(-I16_SCALE, I16_SCALE);
    Ok(scaled as i16)
}

/// Dequantizes a signed 16-bit integer into `[-1.0, 1.0]`.
#[inline]
pub fn dequantize_i16(q: i16) -> f32 {
    let clamped = q.max(-32_767);
    f32::from(clamped) * I16_INV_SCALE
}

/// Quantizes a contiguous `f32` slice into a pre-allocated `i16` slice.
pub fn quantize_slice_i16(src: &[f32], dst: &mut [i16]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }
    for (&v, out) in src.iter().zip(dst.iter_mut()) {
        *out = quantize_i16(v)?;
    }
    Ok(())
}

/// Dequantizes a contiguous `i16` slice into a pre-allocated `f32` slice in `[-1.0, 1.0]`.
pub fn dequantize_slice_i16(src: &[i16], dst: &mut [f32]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }
    for (&q, out) in src.iter().zip(dst.iter_mut()) {
        *out = dequantize_i16(q);
    }
    Ok(())
}

/// Quantizes a single finite `f32` value into `[-127, 127]` via `Q_8(v) = clip(round(127 * v), -127, 127)`.
///
/// Returns [`ErrorCode::InvalidQuantizationInput`] if `value` is `NaN` or infinite.
#[inline]
pub fn quantize_i8(value: f32) -> Result<i8> {
    if !value.is_finite() {
        return Err(AxonError::new(ErrorCode::InvalidQuantizationInput));
    }

    let scaled = (value * I8_SCALE).round().clamp(-I8_SCALE, I8_SCALE);
    Ok(scaled as i8)
}

/// Dequantizes a signed 8-bit integer into `[-1.0, 1.0]` via `Q_8^-1(q) = q / 127`.
///
/// Clamps `-128` to `-127` so the returned float is strictly bounded within `[-1.0, 1.0]`.
#[inline]
pub fn dequantize_i8(q: i8) -> f32 {
    let clamped = q.max(-127);
    f32::from(clamped) * I8_INV_SCALE
}

/// Quantizes a contiguous `f32` slice into a pre-allocated `i8` slice.
///
/// Returns [`ErrorCode::DimensionMismatch`] if slice lengths differ, or
/// [`ErrorCode::InvalidQuantizationInput`] if any input value is non-finite.
pub fn quantize_slice_i8(src: &[f32], dst: &mut [i8]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }

    for (&v, out) in src.iter().zip(dst.iter_mut()) {
        *out = quantize_i8(v)?;
    }

    Ok(())
}

/// Dequantizes a contiguous `i8` slice into a pre-allocated `f32` slice in `[-1.0, 1.0]`.
///
/// Returns [`ErrorCode::DimensionMismatch`] if slice lengths differ.
pub fn dequantize_slice_i8(src: &[i8], dst: &mut [f32]) -> Result<()> {
    if src.len() != dst.len() {
        return Err(AxonError::new(ErrorCode::DimensionMismatch));
    }

    for (&q, out) in src.iter().zip(dst.iter_mut()) {
        *out = dequantize_i8(q);
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantize_and_dequantize_stay_bounded_and_symmetric() {
        assert_eq!(quantize_i8(0.0), Ok(0));
        assert_eq!(quantize_i8(1.0), Ok(127));
        assert_eq!(quantize_i8(-1.0), Ok(-127));
        assert_eq!(quantize_i8(5.0), Ok(127));
        assert_eq!(quantize_i8(-5.0), Ok(-127));

        assert!((dequantize_i8(127) - 1.0).abs() < 1e-6);
        assert!((dequantize_i8(-127) + 1.0).abs() < 1e-6);
        assert!((dequantize_i8(-128) + 1.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_non_finite_and_mismatched_slices() {
        assert_eq!(
            quantize_i8(f32::NAN),
            Err(AxonError::new(ErrorCode::InvalidQuantizationInput))
        );
        assert_eq!(
            quantize_i8(f32::INFINITY),
            Err(AxonError::new(ErrorCode::InvalidQuantizationInput))
        );

        let mut dst = [0i8; 2];
        assert_eq!(
            quantize_slice_i8(&[0.1, 0.2, 0.3], &mut dst),
            Err(AxonError::new(ErrorCode::DimensionMismatch))
        );
    }
}
