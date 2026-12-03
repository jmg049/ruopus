//! Every mode has the same end-to-end delay, CELT's 120 samples at 48 kHz,
//! so a stream that switches modes keeps its timing. Switches between CELT
//! and SILK or hybrid carry a redundant CELT frame, so there is no gap at the
//! switch either.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on failure"
)]

use ruopus::{Application, Bandwidth, OpusDecoder, OpusEncoder, Signal};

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

/// The SNR in dB of `out` against `input` delayed by `delay`, over `range`.
fn snr_db(input: &[f32], out: &[f32], delay: usize, range: core::ops::Range<usize>) -> f32 {
    let (mut sig, mut err) = (1e-12f32, 1e-12f32);
    for i in range {
        let y = out.get(i + delay).copied().unwrap_or(0.0);
        sig += input[i] * input[i];
        err += (input[i] - y) * (input[i] - y);
    }
    10.0 * (sig / err).log10()
}

/// The frames where the mode letter in `modes` (one per 20 ms frame)
/// changes, split into switches to CELT (`C`) and switches away from it.
fn switches(modes: &[u8]) -> (Vec<usize>, Vec<usize>) {
    let all = (1..modes.len()).filter(|&f| modes[f] != modes[f - 1]);
    all.partition(|&f| modes[f] == b'C')
}

/// Compares the 5 ms pieces near the switches in `check` with the pieces
/// near no switch at all (`all`), from the sixth frame on. Returns the worst
/// SNR near a checked switch, the frame of that piece, and the 10th
/// percentile SNR of the pieces away from every switch.
fn switch_vs_rest(
    input: &[f32],
    out: &[f32],
    delay: usize,
    frame: usize,
    check: &[usize],
    all: &[usize],
) -> (f32, f32, f32) {
    let piece = frame / 4;
    let near_any = |f: usize, list: &[usize]| list.iter().any(|&s| f + 1 >= s && f <= s);
    let mut near = (f32::MAX, 0.0);
    let mut rest = Vec::new();
    for start in (5 * frame..input.len() - piece).step_by(piece) {
        let snr = snr_db(input, out, delay, start..start + piece);
        let f = start / frame;
        if near_any(f, check) {
            if snr < near.0 {
                near = (snr, start as f32 / frame as f32);
            }
        } else if !near_any(f, all) {
            rest.push(snr);
        }
    }
    rest.sort_by(f32::total_cmp);
    (near.0, near.1, rest[rest.len() / 10])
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
        assert_eq!(dec.final_range(), enc.final_range(), "fs={fs} frame {i} ({m:?})");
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

/// Switching into SILK or hybrid from CELT carries a redundant CELT frame
/// that bridges the switch. The pieces around it stay within 5 dB of the
/// rest of the stream. They are not quite as good, because a switch from
/// CELT resets SILK, and its first frame starts from nothing. Without the
/// redundant frame they drop 12 dB or more.
#[test]
fn switching_from_celt_has_no_gap() {
    for fs in RATES {
        let delay = 120 / (48_000 / fs) as usize;
        let frame = fs as usize / 50;
        let pcm = voiced(fs, fs as usize * 2);
        for &b in &modes(fs)[1..] {
            // Ten CELT frames, then ten of `b`. Only the switches from CELT
            // are checked: a direct `encode` call cannot announce a switch
            // to CELT in the packet before it.
            let pattern = |i: usize| if (i / 10) % 2 == 0 { Mode::Celt } else { b };
            let out = round_trip(fs, &pcm, pattern);
            let letters: Vec<u8> = (0..pcm.len() / frame)
                .map(|i| if pattern(i) == Mode::Celt { b'C' } else { b'X' })
                .collect();
            let (to_celt, from_celt) = switches(&letters);
            let all: Vec<usize> = to_celt.iter().chain(&from_celt).copied().collect();
            let (near, at, rest) = switch_vs_rest(&pcm, &out, delay, frame, &from_celt, &all);
            assert!(
                near >= rest - 5.0,
                "fs={fs} Celt/{b:?}: worst 5 ms SNR near a switch {near:.1} dB (frame {at:.2}), 10th percentile elsewhere {rest:.1} dB"
            );
        }
    }
}

/// `encode_auto` switching between CELT (restricted low delay) and SILK or
/// hybrid (a voice hint) puts redundant CELT frames on both sides of each
/// switch. The pieces around a switch stay within 5 dB of the rest of the
/// stream, and every packet decodes to the encoder's final range.
#[test]
fn encode_auto_switches_without_a_gap() {
    let configs = [
        (48_000u32, 32_000u32),
        (48_000, 20_000),
        (24_000, 32_000),
        (16_000, 20_000),
        (8_000, 20_000),
    ];
    for channels in [1usize, 2] {
        for (fs, bitrate) in configs {
            let delay = 120 / (48_000 / fs) as usize;
            let frame = fs as usize / 50;
            let pcm = voiced(fs, fs as usize * 2);
            // Stereo: the right channel is the left one, a little quieter.
            let interleaved: Vec<f32> = pcm
                .iter()
                .flat_map(|&v| [v, 0.8 * v].into_iter().take(channels))
                .collect();
            let mut enc = OpusEncoder::try_with_rate(fs, channels).unwrap();
            enc.set_bitrate(Some(bitrate * channels as u32));
            enc.set_signal(Signal::Voice);
            enc.set_bandwidth(Bandwidth::FullBand);
            let mut dec = OpusDecoder::try_with_rate(fs, channels).unwrap();
            let mut out = Vec::with_capacity(pcm.len());
            let mut modes = Vec::new();
            for (i, f) in interleaved.chunks_exact(frame * channels).enumerate() {
                enc.set_application(if (i / 10) % 2 == 0 {
                    Application::Audio
                } else {
                    Application::RestrictedLowDelay
                });
                let packet = enc.encode_auto(f, 1275).unwrap();
                modes.push(if packet[0] >> 3 >= 16 { b'C' } else { b'S' });
                // Keep the left channel.
                out.extend(dec.decode_packet(&packet).unwrap().into_iter().step_by(channels));
                assert_eq!(
                    dec.final_range(),
                    enc.final_range(),
                    "ch={channels} fs={fs} {bitrate} b/s frame {i}"
                );
            }
            let (to_celt, from_celt) = switches(&modes);
            assert!(
                to_celt.len() + from_celt.len() >= 8,
                "ch={channels} fs={fs} {bitrate} b/s: too few switches"
            );
            let all: Vec<usize> = to_celt.iter().chain(&from_celt).copied().collect();
            let (near, at, rest) = switch_vs_rest(&pcm, &out, delay, frame, &all, &all);
            assert!(
                near >= rest - 5.0,
                "ch={channels} fs={fs} {bitrate} b/s: worst 5 ms SNR near a switch {near:.1} dB (frame {at:.2}), 10th percentile elsewhere {rest:.1} dB"
            );
        }
    }
}
