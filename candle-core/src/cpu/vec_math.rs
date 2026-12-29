//! Portable vectorized `f32` math for hot CPU kernels.
//!
//! The kernels are plain Rust written so that LLVM can vectorize them. On x86-64 they are
//! compiled a second time with AVX2 and FMA enabled and that version is selected at runtime.

/// `exp(x)` with a maximum error of about 1 ulp for normal results.
///
/// Results below the smallest normal number are flushed to zero; `-inf` gives `0` and NaN
/// propagates. There are no branches or table lookups so that loops over it vectorize.
#[inline(always)]
fn exp_f32<const FMA: bool>(x: f32) -> f32 {
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const ROUND: f32 = 12_582_912.0; // 1.5 * 2^23
    let clamped = if x > 88.8 { 88.8 } else { x };
    let clamped = if clamped < -87.4 { -87.4 } else { clamped };
    let shifted = mul_add::<FMA>(clamped, std::f32::consts::LOG2_E, ROUND);
    let n = shifted - ROUND;
    let r = mul_add::<FMA>(n, -LN2_HI, clamped);
    let r = mul_add::<FMA>(n, -LN2_LO, r);
    let mut p = 1.0 / 5040.0;
    p = mul_add::<FMA>(p, r, 1.0 / 720.0);
    p = mul_add::<FMA>(p, r, 1.0 / 120.0);
    p = mul_add::<FMA>(p, r, 1.0 / 24.0);
    p = mul_add::<FMA>(p, r, 1.0 / 6.0);
    p = mul_add::<FMA>(p, r, 0.5);
    p = mul_add::<FMA>(p, r, 1.0);
    p = mul_add::<FMA>(p, r, 1.0);
    // Scale by 2^n in two steps so that n = 128 does not overflow the exponent field early.
    let n = shifted.to_bits().wrapping_sub(ROUND.to_bits()) as i32;
    let half = n >> 1;
    let s1 = f32::from_bits(((half + 127) as u32) << 23);
    let s2 = f32::from_bits(((n - half + 127) as u32) << 23);
    let y = p * s1 * s2;
    let y = if x < -87.336_54 { 0.0 } else { y };
    let y = if x > 88.722_84 { f32::INFINITY } else { y };
    if x.is_nan() {
        x
    } else {
        y
    }
}

/// `erf(x)`, maximum error about 1 ulp (after N. Juffa's `my_erff`).
#[inline(always)]
fn erf_f32<const FMA: bool>(a: f32) -> f32 {
    let t = a.abs();
    let s = a * a;
    let r = mul_add::<FMA>(-1.728_534_7e-5, t, 3.831_971_3e-4);
    let u = mul_add::<FMA>(-3.883_964_4e-3, t, 2.425_462_2e-2);
    let r = mul_add::<FMA>(r, s, u);
    let r = mul_add::<FMA>(r, t, -1.067_778_8e-1);
    let r = mul_add::<FMA>(r, t, -6.348_468_7e-1);
    let r = mul_add::<FMA>(r, t, -1.287_175_1e-1);
    let r = mul_add::<FMA>(r, t, -t);
    let large = (1.0 - exp_f32::<FMA>(r)).copysign(a);
    let r = mul_add::<FMA>(-5.967_617e-4, s, 4.991_194_2e-3);
    let r = mul_add::<FMA>(r, s, -2.676_813_5e-2);
    let r = mul_add::<FMA>(r, s, 1.128_199_2e-1);
    let r = mul_add::<FMA>(r, s, -3.761_253_4e-1);
    let r = mul_add::<FMA>(r, s, 1.283_791_7e-1);
    let small = mul_add::<FMA>(r, a, a);
    // Beyond 10 erf is exactly +-1 and the polynomial would eventually overflow.
    if t > 10.0 {
        1f32.copysign(a)
    } else if t > 0.927_734_4 {
        large
    } else {
        small
    }
}

#[inline(always)]
fn mul_add<const FMA: bool>(a: f32, b: f32, c: f32) -> f32 {
    if FMA {
        a.mul_add(b, c)
    } else {
        a * b + c
    }
}

#[inline(always)]
fn gelu_erf_impl<const FMA: bool>(xs: &[f32], ys: &mut [f32]) {
    for (&x, y) in xs.iter().zip(ys) {
        *y = (erf_f32::<FMA>(x * std::f32::consts::FRAC_1_SQRT_2) + 1.) * 0.5 * x;
    }
}

#[inline(always)]
fn softmax_impl<const FMA: bool>(xs: &[f32], ys: &mut [f32]) {
    const LANES: usize = 16;
    let mut maxs = [f32::NEG_INFINITY; LANES];
    let chunks = xs.chunks_exact(LANES);
    let mut max = f32::NEG_INFINITY;
    for &x in chunks.remainder() {
        max = if x > max { x } else { max };
    }
    for chunk in chunks {
        for (m, &x) in maxs.iter_mut().zip(chunk) {
            *m = if x > *m { x } else { *m };
        }
    }
    for m in maxs {
        max = if m > max { m } else { max };
    }
    for (&x, y) in xs.iter().zip(ys.iter_mut()) {
        *y = exp_f32::<FMA>(x - max);
    }
    let mut sums = [0f32; LANES];
    let chunks = ys.chunks_exact(LANES);
    let mut sum = chunks.remainder().iter().sum::<f32>();
    for chunk in chunks {
        for (s, &y) in sums.iter_mut().zip(chunk) {
            *s += y;
        }
    }
    sum += sums.iter().sum::<f32>();
    for y in ys {
        *y /= sum;
    }
}

macro_rules! dispatch {
    ($(#[$doc:meta])* $name:ident, $imp:ident, $avx:ident) => {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn $avx(xs: &[f32], ys: &mut [f32]) {
            $imp::<true>(xs, ys)
        }

        $(#[$doc])*
        pub fn $name(xs: &[f32], ys: &mut [f32]) {
            assert_eq!(xs.len(), ys.len());
            #[cfg(target_arch = "x86_64")]
            if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
                // SAFETY: the required CPU features were just detected.
                return unsafe { $avx(xs, ys) };
            }
            // Fused multiply-add is part of the aarch64 baseline.
            $imp::<{ cfg!(target_arch = "aarch64") }>(xs, ys)
        }
    };
}

dispatch!(
    /// Exact (erf based) GELU of `xs` into `ys`, on the calling thread.
    gelu_erf_f32,
    gelu_erf_impl,
    gelu_erf_f32_avx2
);
dispatch!(
    /// Softmax of the single row `xs` into `ys`, on the calling thread.
    softmax_f32,
    softmax_impl,
    softmax_f32_avx2
);

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f32, b: f32) -> u32 {
        if a == b || (a.is_nan() && b.is_nan()) {
            0
        } else {
            (a.to_bits() as i32).abs_diff(b.to_bits() as i32)
        }
    }

    fn sweep() -> impl Iterator<Item = f32> {
        (0..=u32::MAX).step_by(997).map(f32::from_bits)
    }

    #[test]
    fn exp_matches_libm() {
        for x in sweep() {
            for y in [exp_f32::<true>(x), exp_f32::<false>(x)] {
                let e = libm::expf(x);
                let e = if e < f32::MIN_POSITIVE { 0. } else { e };
                let near_zero = y < 2. * f32::MIN_POSITIVE && e < 2. * f32::MIN_POSITIVE;
                assert!(ulps(y, e) <= 2 || near_zero, "{x} {y} {e}");
            }
        }
        assert_eq!(exp_f32::<true>(f32::NEG_INFINITY), 0.);
        assert_eq!(exp_f32::<true>(0.), 1.);
    }

    #[test]
    fn erf_matches_libm() {
        for x in sweep() {
            let e = libm::erff(x);
            assert!(
                ulps(erf_f32::<true>(x), e) <= 2,
                "{x} {} {e}",
                erf_f32::<true>(x)
            );
            assert!(
                ulps(erf_f32::<false>(x), e) <= 4,
                "{x} {} {e}",
                erf_f32::<false>(x)
            );
        }
    }

    #[test]
    fn gelu_matches_scalar() {
        let xs: Vec<f32> = (-120_000..120_000).map(|i| i as f32 * 1e-4).collect();
        let mut ys = vec![0.; xs.len()];
        gelu_erf_f32(&xs, &mut ys);
        for (&x, &y) in xs.iter().zip(&ys) {
            let e = (libm::erff(x * std::f32::consts::FRAC_1_SQRT_2) + 1.) * 0.5 * x;
            assert!((y - e).abs() <= 3e-7 * x.abs().max(1.), "{x} {y} {e}");
        }
    }

    #[test]
    fn softmax_handles_all_lengths_and_masks() {
        for n in 1..70 {
            let mut xs: Vec<f32> = (0..n).map(|i| ((i * 37 % 23) as f32 - 11.) / 3.).collect();
            if n > 2 {
                xs[1] = f32::NEG_INFINITY;
            }
            let mut ys = vec![7.; n];
            softmax_f32(&xs, &mut ys);
            let max = xs.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let sum: f64 = xs.iter().map(|&x| (x as f64 - max).exp()).sum();
            for (&x, &y) in xs.iter().zip(&ys) {
                assert!((y as f64 - (x as f64 - max).exp() / sum).abs() < 2e-7);
            }
        }
        let mut ys = [0.; 3];
        softmax_f32(&[1., f32::NAN, 2.], &mut ys);
        assert!(ys.iter().all(|y| y.is_nan()));
        softmax_f32(&[f32::NEG_INFINITY; 3], &mut ys);
        assert!(ys.iter().all(|y| y.is_nan()));
    }
}
