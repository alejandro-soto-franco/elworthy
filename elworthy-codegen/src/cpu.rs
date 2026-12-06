//! Runtime CPU-feature detection.
//!
//! The SIMD backend uses it to choose a vector width. The scalar and
//! F64X2 paths exist on every x86-64 and aarch64 target. F64X4 needs AVX2
//! on x86-64.

/// Return `true` if the running CPU supports AVX2.
///
/// Non-x86 targets always return `false`. On x86-64 the function calls
/// `std::arch::is_x86_feature_detected`.
pub fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Return the preferred SIMD lane count for `f64` on this host.
///
/// Returns 4 lanes when AVX2 is available and 2 lanes (SSE2) otherwise.
pub fn preferred_f64_lanes() -> usize {
    if has_avx2() {
        4
    } else {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_count_matches_flag() {
        let lanes = preferred_f64_lanes();
        if has_avx2() {
            assert_eq!(lanes, 4);
        } else {
            assert_eq!(lanes, 2);
        }
    }
}
