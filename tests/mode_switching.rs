//! Every mode has the same end-to-end delay, CELT's 120 samples at 48 kHz,
//! so a stream that switches modes keeps its timing.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on failure"
)]

use ruopus::{Bandwidth, OpusDecoder, OpusEncoder};

const RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// A voiced, syllable-like signal below 3.4 kHz (so every input rate
/// carries it): a harmonic series on a gliding pitch, plus a little noise.
fn voiced(fs: u32, frames: usize) -> Vec<f32> {
    let mut seed = 11u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0 - 0.5
    };
    (0..frames)
        .map(|i| {
            let t = i as f32 / fs as f32;
            let f0 = 150.0 + 40.0 * (core::f32::consts::TAU * 2.0 * t).sin();
            let mut v = 0.0;
            for h in 1..23 {
                let f = f0 * h as f32;
                if f < 3400.0 {
                    v += (core::f32::consts::TAU * f * t).sin() / h as f32;
                }
            }
            0.2 * v + 0.01 * noise()
        })
        .collect()
}

/// The lag in `lo..hi` at which `out` best matches `input` over `range`
/// (in `input`'s samples): the one with the least squared error.
fn best_lag(input: &[f32], out: &[f32], range: core::ops::Range<usize>, lo: usize, hi: usize) -> usize {
    let mut best = (lo, f32::MIN);
    for d in lo..hi {
        let (mut xy, mut yy) = (0.0f32, 0.0f32);
        for i in range.clone() {
            let y = out.get(i + d).copied().unwrap_or(0.0);
            xy += input[i] * y;
            yy += y * y;
        }
        // Squared error is xx - 2xy + yy; xx does not depend on the lag.
        let score = 2.0 * xy - yy;
        if score > best.1 {
            best = (d, score);
        }
    }
    best.0
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Celt,
    Silk,
    Hybrid,
}

/// Encodes `pcm` (mono) in 20 ms frames, frame `i` in `mode(i)`, and decodes
/// it at the input rate.
fn round_trip(fs: u32, pcm: &[f32], mode: impl Fn(usize) -> Mode) -> Vec<f32> {
    let mut enc = OpusEncoder::try_with_rate(fs, 1).unwrap();
    enc.set_bitrate(Some(64_000));
    let mut dec = OpusDecoder::try_with_rate(fs, 1).unwrap();
    let mut out = Vec::with_capacity(pcm.len());
    for (i, frame) in pcm.chunks_exact(fs as usize / 50).enumerate() {
        let m = mode(i);
        enc.set_bandwidth(match m {
            Mode::Silk => Bandwidth::WideBand,
            _ => Bandwidth::FullBand,
        });
        let packet = match m {
            Mode::Celt => enc.encode(frame, 1275),
            Mode::Silk => enc.encode_silk(frame, 1275),
            Mode::Hybrid => enc.encode_hybrid(frame, 1275),
        }
        .unwrap();
        out.extend(dec.decode_packet(&packet).unwrap());
    }
    out
}

/// The modes each input rate can code (hybrid needs 24 kHz or more).
fn modes(fs: u32) -> Vec<Mode> {
    if fs >= 24_000 {
        vec![Mode::Celt, Mode::Silk, Mode::Hybrid]
    } else {
        vec![Mode::Celt, Mode::Silk]
    }
}

#[test]
fn every_mode_has_celts_delay_at_every_rate() {
    for fs in RATES {
        let up = (48_000 / fs) as usize;
        let delay = 120 / up;
        let pcm = voiced(fs, fs as usize);
        for m in modes(fs) {
            let out = round_trip(fs, &pcm, |_| m);
            let measured = best_lag(&pcm, &out, fs as usize / 5..pcm.len() - 2 * delay, 0, 3 * delay);
            assert!(
                measured.abs_diff(delay) <= 1,
                "fs={fs} {m:?}: delay {measured} samples, expected {delay}"
            );
        }
    }
}

#[test]
fn switching_modes_keeps_the_timing() {
    for fs in RATES {
        let up = (48_000 / fs) as usize;
        let delay = 120 / up;
        let frame = fs as usize / 50;
        let pcm = voiced(fs, fs as usize * 2);
        let all = modes(fs);
        for &a in &all {
            for &b in &all {
                if a == b {
                    continue;
                }
                // Ten frames of `a`, ten of `b`, and so on.
                let out = round_trip(fs, &pcm, |i| if (i / 10) % 2 == 0 { a } else { b });
                // Each run of one mode, from its third frame on, has the
                // same delay.
                for run in 1..9 {
                    let start = (run * 10 + 2) * frame;
                    let lag = best_lag(&pcm, &out, start..start + 8 * frame, 0, 3 * delay);
                    assert!(
                        lag.abs_diff(delay) <= 1,
                        "fs={fs} {a:?}/{b:?}: run {run} has delay {lag}, expected {delay}"
                    );
                }
            }
        }
    }
}
