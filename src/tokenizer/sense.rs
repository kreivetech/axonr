//! Compact 16-byte semantic sense coordinates and the hybrid CPU proximity metric.
//!
//! Implements Sections 1.5 and 1.6 of the `axonr` mathematical specification:
//!
//! ```text
//! e = (c, s, r, b) in C x S x [0, 1) x {0, 1}^64
//! ```
//!
//! Four `SenseCoord` values fit exactly into a single 64-byte CPU L1 cache line.

use crate::error::{AxonError, ErrorCode, Result};

/// Fixed 16-byte hybrid semantic coordinate emitted by Phase 1 tokenization.
///
/// Layout is `#[repr(C)]` to guarantee deterministic size and cache-line packing:
/// - `category` (`u16`): macro category index in the dynamic set `C`
/// - `subcategory` (`u16`): subcategory index in the dynamic set `S`
/// - `coord` (`f32`): fine intra-subcategory coordinate `r` in `[0, 1)`
/// - `bitmask` (`u64`): 64-bit semantic trait signature for fast cross-subcategory proximity
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SenseCoord {
    /// Macro category identifier `c` in `C`.
    pub category: u16,
    /// Subcategory identifier `s` in `S`.
    pub subcategory: u16,
    /// Fine intra-subcategory continuous coordinate `r` in `[0.0, 1.0)`.
    pub coord: f32,
    /// 64-bit semantic signature `b` used for `AND + POPCNT` cross-proximity.
    pub bitmask: u64,
}

const _: () = assert!(std::mem::size_of::<SenseCoord>() == 16);

impl SenseCoord {
    /// Constructs a validated 16-byte `SenseCoord`.
    ///
    /// Returns [`ErrorCode::InvalidHyperparameter`] if `coord` is non-finite or outside `[0.0, 1.0)`.
    pub fn new(category: u16, subcategory: u16, coord: f32, bitmask: u64) -> Result<Self> {
        if !coord.is_finite() || !(0.0..1.0).contains(&coord) {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }

        Ok(Self {
            category,
            subcategory,
            coord,
            bitmask,
        })
    }
}

/// A candidate sense `(e^(j), alpha^(j))` stored in the lexicon prior to disambiguation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SenseCandidate {
    /// Semantic coordinate `e^(j)`.
    pub coord: SenseCoord,
    /// Prior weight `alpha^(j) > 0` for this sense in a given language.
    pub prior: f32,
}

impl SenseCandidate {
    /// Constructs a validated `SenseCandidate` with strictly positive finite prior weight.
    pub fn new(coord: SenseCoord, prior: f32) -> Result<Self> {
        if !prior.is_finite() || prior <= 0.0 {
            return Err(AxonError::new(ErrorCode::InvalidHyperparameter));
        }

        Ok(Self { coord, prior })
    }
}

/// Top-1 collapsed output token emitted by Phase 1 disambiguation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolvedToken {
    /// Winning semantic coordinate `e_t^*`.
    pub coord: SenseCoord,
    /// Normalized contextual confidence `alpha_tilde_t^*` in `(0.0, 1.0]`.
    pub confidence: f32,
    /// Structural single-space flag (`true` when preceded by a single space, `false` when
    /// attached directly to the previous token or at sequence start).
    ///
    /// Kept outside [`SenseCoord`] so `"water"` and `" water"` always share the exact same
    /// category, subcategory, bitmask, fine coordinate `r`, and cached `h_t`.
    pub leading_space: bool,
    /// Causal contextual signature in `[0.0, 1.0)` computed from preceding tokens
    /// and joint proximity to the active context window. `0.0` at sequence start or when unspecified.
    pub context_id: f32,
    /// 64-bit causal SimHash topic signature accumulated from preceding tokens (`0` at start or unspecified).
    pub context_mask: u64,
    /// Contextual modulation weight applied in Phase 2 (`0.20` default, higher for
    /// short generalist tokens like `"the"`, `"a"`, `"in"`, `"and"`).
    pub context_weight: f32,
}

/// Computes the hybrid CPU proximity metric `Prox(a, b)` in `[0.0, 1.0]`.
///
/// Implements the strict scale-separation formula from Section 1.6:
/// - Same subcategory (`a.subcategory == b.subcategory`):
///   `lambda + (1 - lambda) * (1 - |r_a - r_b|)` in `[lambda, 1.0]`
/// - Disjoint bitmasks (`(b_a & b_b) == 0`):
///   returns `0.0` immediately (1-cycle CPU short-circuit)
/// - Related distinct subcategories:
///   `lambda * popcnt(b_a & b_b) / popcnt(b_a | b_b)` in `(0.0, lambda]`
///
/// Guarantees symmetry `Prox(a, b) == Prox(b, a)` and identity `Prox(a, a) == 1.0`.
#[inline]
pub fn proximity(a: &SenseCoord, b: &SenseCoord, lambda: f32) -> f32 {
    if a.subcategory == b.subcategory {
        let fine = (1.0 - (a.coord - b.coord).abs()).clamp(0.0, 1.0);
        return lambda + (1.0 - lambda) * fine;
    }

    let inter = a.bitmask & b.bitmask;
    if inter == 0 {
        return 0.0;
    }

    let union = a.bitmask | b.bitmask;
    lambda * (inter.count_ones() as f32 / union.count_ones() as f32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sense_coord_is_exactly_sixteen_bytes() {
        assert_eq!(std::mem::size_of::<SenseCoord>(), 16);
    }

    #[test]
    fn rejects_out_of_range_fine_coordinate() {
        assert_eq!(
            SenseCoord::new(1, 1, 1.0, 0b101),
            Err(AxonError::new(ErrorCode::InvalidHyperparameter))
        );
        assert_eq!(
            SenseCoord::new(1, 1, -0.01, 0b101),
            Err(AxonError::new(ErrorCode::InvalidHyperparameter))
        );
        assert_eq!(
            SenseCoord::new(1, 1, f32::NAN, 0b101),
            Err(AxonError::new(ErrorCode::InvalidHyperparameter))
        );
    }

    #[test]
    fn hybrid_proximity_preserves_scale_separation_and_symmetry() {
        let lambda = 0.75;
        let a = SenseCoord::new(1, 10, 0.2, 0b1110).unwrap_or(SenseCoord {
            category: 0,
            subcategory: 0,
            coord: 0.0,
            bitmask: 0,
        });
        let b_same = SenseCoord::new(1, 10, 0.4, 0b1110).unwrap_or(a);
        let c_rel = SenseCoord::new(2, 20, 0.9, 0b1101).unwrap_or(a);
        let d_disjoint = SenseCoord::new(3, 30, 0.1, 0b10000).unwrap_or(a);

        assert!((proximity(&a, &a, lambda) - 1.0).abs() < 1e-6);

        let same_score = proximity(&a, &b_same, lambda);
        assert!(same_score >= lambda && same_score <= 1.0);
        assert!((same_score - proximity(&b_same, &a, lambda)).abs() < 1e-6);

        let rel_score = proximity(&a, &c_rel, lambda);
        let expected_rel = lambda * (2.0 / 4.0);
        assert!((rel_score - expected_rel).abs() < 1e-6);
        assert!(rel_score <= lambda && rel_score > 0.0);
        assert!((rel_score - proximity(&c_rel, &a, lambda)).abs() < 1e-6);

        assert_eq!(proximity(&a, &d_disjoint, lambda), 0.0);
    }
}
