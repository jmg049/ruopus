//! Hybrid packets at low bitrates stay within their byte budget, so a speech
//! stream keeps one mode instead of falling back to CELT frame by frame.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on failure"
)]

use ruopus::{Bandwidth, OpusEncoder, Signal};

/// Steady tones in the SILK band plus one in the CELT high band. On this
/// signal hybrid frames used to overrun their budget and fall back to CELT.
fn tones(fs: u32, frames: usize, channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let t = i as f32 / fs as f32;
        let mut v =
            0.3 * (core::f32::consts::TAU * 440.0 * t).sin() + 0.1 * (core::f32::consts::TAU * 3000.0 * t).sin();
        if fs == 48_000 {
            v += 0.05 * (core::f32::consts::TAU * 11_000.0 * t).sin();
        }
        for c in 0..channels {
            out.push(if c == 0 { v } else { 0.8 * v });
        }
    }
    out
}

/// A voiced, syllable-like signal: a harmonic series on a gliding pitch with
/// an amplitude envelope and a little noise.
fn voiced(fs: u32, frames: usize, channels: usize) -> Vec<f32> {
    let mut seed = 7u32;
    let mut noise = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as f32 / 16_777_216.0 - 0.5
    };
    let mut out = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let t = i as f32 / fs as f32;
        let f0 = 140.0 + 30.0 * (core::f32::consts::TAU * 3.0 * t).sin();
        let env = (0.5 + 0.5 * (core::f32::consts::TAU * 4.0 * t).sin()).powi(2);
        let mut v = 0.0;
        for h in 1..40 {
            let f = f0 * h as f32;
            if f < fs as f32 * 0.45 {
                v += (core::f32::consts::TAU * f * t).sin() / h as f32;
            }
        }
        let v = env * (0.25 * v + 0.05 * noise());
        for c in 0..channels {
            out.push(if c == 0 { v } else { 0.8 * v + 0.02 * noise() });
        }
    }
    out
}

/// The mode letter of a packet's TOC: `S`ILK, `H`ybrid or `C`ELT.
fn mode(packet: &[u8]) -> char {
    match packet[0] >> 3 {
        0..=11 => 'S',
        12..=15 => 'H',
        _ => 'C',
    }
}

/// Encodes 3 s with `encode_auto` in 20 ms frames and returns the packets.
fn encode(enc: &mut OpusEncoder, pcm: &[f32], channels: usize, max_bytes: usize) -> Vec<Vec<u8>> {
    let frame = enc.sample_rate() as usize / 50 * channels;
    pcm.chunks_exact(frame)
        .map(|f| enc.encode_auto(f, max_bytes).expect("encode_auto"))
        .collect()
}

#[test]
fn low_bitrate_hybrid_never_falls_back_to_celt() {
    for fs in [48_000u32, 24_000] {
        for channels in [1usize, 2] {
            for (name, pcm) in [
                ("tones", tones(fs, fs as usize * 3, channels)),
                ("voiced", voiced(fs, fs as usize * 3, channels)),
            ] {
                for bitrate in [16_000u32, 20_000, 24_000, 32_000, 40_000] {
                    // A loose cap and the bitrate's own budget.
                    for max_bytes in [1275usize, bitrate as usize * 20 / 8000] {
                        let mut enc = OpusEncoder::try_with_rate(fs, channels).unwrap();
                        enc.set_bitrate(Some(bitrate));
                        enc.set_signal(Signal::Voice);
                        enc.set_bandwidth(Bandwidth::FullBand);
                        let packets = encode(&mut enc, &pcm, channels, max_bytes);
                        let modes: String = packets.iter().map(|p| mode(p)).collect();
                        assert!(
                            modes.chars().all(|m| m == 'H'),
                            "{name} fs={fs} ch={channels} {bitrate} b/s max {max_bytes}: {modes}"
                        );
                        // The payload after the TOC byte gets the bitrate's
                        // share; the whole packet stays within `max_bytes`.
                        let budget = (bitrate as usize * 20 / 8000 + 1).min(max_bytes);
                        for (i, p) in packets.iter().enumerate() {
                            assert!(
                                p.len() <= budget,
                                "{name} fs={fs} ch={channels} {bitrate} b/s: packet {i} has {} bytes, budget {budget}",
                                p.len()
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn hybrid_below_15_kbps_codes_wideband_silk() {
    for channels in [1usize, 2] {
        let pcm = voiced(48_000, 48_000, channels);
        for bitrate in [8_000u32, 12_000, 14_000] {
            let mut enc = OpusEncoder::try_new(channels).unwrap();
            enc.set_bitrate(Some(bitrate));
            enc.set_signal(Signal::Voice);
            enc.set_bandwidth(Bandwidth::FullBand);
            // The bitrate's own budget, which stereo SILK must also meet.
            let max_bytes = (bitrate as usize * 20 / 8000).max(20);
            let packets = encode(&mut enc, &pcm, channels, max_bytes);
            for (i, p) in packets.iter().enumerate() {
                assert_eq!(mode(p), 'S', "ch={channels} {bitrate} b/s: packet {i}");
                assert!(p.len() <= max_bytes, "ch={channels} {bitrate} b/s: packet {i}");
            }
        }
    }
}

#[test]
fn a_tiny_budget_codes_celt() {
    let pcm = voiced(48_000, 48_000, 1);
    // Under 6 kb/s for 20 ms frames, 9 kb/s for 10 ms frames.
    for (frame, max_bytes) in [(960usize, 14usize), (480, 11)] {
        let mut enc = OpusEncoder::try_new(1).unwrap();
        enc.set_bitrate(Some(12_000));
        enc.set_signal(Signal::Voice);
        for f in pcm.chunks_exact(frame) {
            let p = enc.encode_auto(f, max_bytes).unwrap();
            assert_eq!(mode(&p), 'C', "frame {frame}, max {max_bytes}");
            assert!(p.len() <= max_bytes);
        }
    }
}
