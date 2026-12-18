//! Mixed-radix complex FFT for the MDCT when `spectrograms` is off.
//!
//! Recursive decimation in time, laid out like kiss_fft: split the size into
//! factors of 4, 2, 3 and 5 (then whatever primes are left), recurse with a
//! wider input stride, and combine each level with a radix-p butterfly. The
//! CELT sizes 480, 240, 120 and 60 only need radices 2 to 5.

use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
use crate::float::FloatExt;

type Complex = (f32, f32);

#[derive(Debug, Clone)]
pub(crate) struct FftPlan {
    // (radix, length of each sub-transform), outermost stage first.
    stages: Vec<(usize, usize)>,
    // e^(-2πik/n) for the forward transform, and the conjugates.
    forward: Vec<Complex>,
    inverse: Vec<Complex>,
}

impl FftPlan {
    pub(crate) fn new(n: usize) -> Self {
        let n = n.max(1);
        let forward: Vec<Complex> = (0..n)
            .map(|k| {
                let (sin, cos) = (-2.0 * core::f64::consts::PI * k as f64 / n as f64).sin_cos();
                (cos as f32, sin as f32)
            })
            .collect();
        let inverse = forward.iter().map(|&(re, im)| (re, -im)).collect();
        Self { stages: factorize(n), forward, inverse }
    }

    /// Unscaled forward transform. Both slices hold at least the plan size.
    pub(crate) fn forward(&self, input: &[Complex], output: &mut [Complex]) {
        let n = self.forward.len();
        transform(&mut output[..n], &input[..n], 1, &self.stages, &self.forward);
    }

    /// Unscaled inverse transform.
    pub(crate) fn inverse(&self, input: &[Complex], output: &mut [Complex]) {
        let n = self.inverse.len();
        transform(&mut output[..n], &input[..n], 1, &self.stages, &self.inverse);
    }
}

fn factorize(mut n: usize) -> Vec<(usize, usize)> {
    if n == 1 {
        return alloc::vec![(1, 1)];
    }
    let mut stages = Vec::new();
    let mut p = 4;
    while n > 1 {
        while n % p != 0 {
            p = match p {
                4 => 2,
                2 => 3,
                _ => p + 2,
            };
            if p * p > n {
                p = n;
            }
        }
        n /= p;
        stages.push((p, n));
    }
    stages
}

fn transform(out: &mut [Complex], input: &[Complex], stride: usize, stages: &[(usize, usize)], tw: &[Complex]) {
    let Some((&(p, m), rest)) = stages.split_first() else {
        return;
    };
    if m == 1 {
        for (j, o) in out.iter_mut().enumerate() {
            *o = input[j * stride];
        }
    } else {
        for (j, block) in out.chunks_exact_mut(m).enumerate() {
            transform(block, &input[j * stride..], stride * p, rest, tw);
        }
    }
    // stride * p * m is the plan size, so tw[k * stride] is the twiddle for
    // this level and tw[stride * m] the first p-th root of unity.
    match p {
        1 => {}
        2 => radix2(out, stride, tw, m),
        4 => radix4(out, stride, tw, m),
        3 | 5 => radix_any(out, stride, tw, m, &mut [(0.0, 0.0); 5][..p]),
        _ => radix_any(out, stride, tw, m, &mut alloc::vec![(0.0, 0.0); p]),
    }
}

fn radix2(out: &mut [Complex], stride: usize, tw: &[Complex], m: usize) {
    for k in 0..m {
        let a = out[k];
        let b = mul(out[k + m], tw[k * stride]);
        out[k] = add(a, b);
        out[k + m] = sub(a, b);
    }
}

fn radix4(out: &mut [Complex], stride: usize, tw: &[Complex], m: usize) {
    // -i for the forward table, +i for the inverse one.
    let j = tw[stride * m];
    for k in 0..m {
        let x0 = out[k];
        let x1 = mul(out[k + m], tw[k * stride]);
        let x2 = mul(out[k + 2 * m], tw[2 * k * stride]);
        let x3 = mul(out[k + 3 * m], tw[3 * k * stride]);
        let s02 = add(x0, x2);
        let d02 = sub(x0, x2);
        let s13 = add(x1, x3);
        let d13 = mul(sub(x1, x3), j);
        out[k] = add(s02, s13);
        out[k + m] = add(d02, d13);
        out[k + 2 * m] = sub(s02, s13);
        out[k + 3 * m] = sub(d02, d13);
    }
}

fn radix_any(out: &mut [Complex], stride: usize, tw: &[Complex], m: usize, x: &mut [Complex]) {
    let p = x.len();
    for k in 0..m {
        for (q, xq) in x.iter_mut().enumerate() {
            *xq = mul(out[k + q * m], tw[q * k * stride]);
        }
        for r in 0..p {
            let mut sum = x[0];
            for q in 1..p {
                sum = add(sum, mul(x[q], tw[(q * r % p) * stride * m]));
            }
            out[k + r * m] = sum;
        }
    }
}

fn mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

fn add(a: Complex, b: Complex) -> Complex {
    (a.0 + b.0, a.1 + b.1)
}

fn sub(a: Complex, b: Complex) -> Complex {
    (a.0 - b.0, a.1 - b.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dft(x: &[Complex], sign: f64) -> Vec<Complex> {
        let n = x.len();
        (0..n)
            .map(|k| {
                let (mut re, mut im) = (0.0f64, 0.0f64);
                for (j, &(xr, xi)) in x.iter().enumerate() {
                    let (s, c) = (sign * 2.0 * core::f64::consts::PI * (k * j % n) as f64 / n as f64).sin_cos();
                    re += f64::from(xr) * c - f64::from(xi) * s;
                    im += f64::from(xr) * s + f64::from(xi) * c;
                }
                (re as f32, im as f32)
            })
            .collect()
    }

    // xorshift32, scaled to [-1, 1)
    fn noise(n: usize, seed: u32) -> Vec<Complex> {
        let mut s = seed.max(1);
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            (s >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        (0..n).map(|_| (next(), next())).collect()
    }

    fn max_diff(a: &[Complex], b: &[Complex]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x.0 - y.0).abs().max((x.1 - y.1).abs())).fold(0.0, f32::max)
    }

    #[test]
    fn matches_dft() {
        for n in [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 15, 16, 25, 30, 49, 60, 64, 77, 120, 240, 480] {
            let plan = FftPlan::new(n);
            let x = noise(n, n as u32);
            let mut y = alloc::vec![(0.0, 0.0); n];
            let tol = 1e-5 * n as f32;
            plan.forward(&x, &mut y);
            assert!(max_diff(&y, &dft(&x, -1.0)) < tol, "forward, n = {n}");
            plan.inverse(&x, &mut y);
            assert!(max_diff(&y, &dft(&x, 1.0)) < tol, "inverse, n = {n}");
        }
    }

    #[test]
    fn round_trip() {
        let plan = FftPlan::new(480);
        let x = noise(480, 7);
        let mut y = alloc::vec![(0.0, 0.0); 480];
        let mut z = alloc::vec![(0.0, 0.0); 480];
        plan.forward(&x, &mut y);
        plan.inverse(&y, &mut z);
        let z: Vec<Complex> = z.iter().map(|&(re, im)| (re / 480.0, im / 480.0)).collect();
        assert!(max_diff(&z, &x) < 1e-5);
    }

    #[test]
    fn factors() {
        assert_eq!(factorize(480), [(4, 120), (4, 30), (2, 15), (3, 5), (5, 1)]);
        assert_eq!(factorize(97), [(97, 1)]);
        assert_eq!(factorize(1), [(1, 1)]);
    }
}
