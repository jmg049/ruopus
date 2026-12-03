//! The encoder takes PCM at 8, 12, 16 and 24 kHz as well as 48 kHz, codes
//! it at its own rate, and caps the audio bandwidth at what the rate can
//! carry.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on failure"
)]

use ruopus::ogg::{OggOpusEncodeOptions, OggOpusReader, OggOpusStreamEncoder, OggStreamError};
use ruopus::{Bandwidth, ConfigError, OpusDecoder, OpusEncoder, Toc, decode_ogg_opus};

const RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];

/// The widest bandwidth each rate carries.
fn cap(fs: u32) -> Bandwidth {
    match fs {
        8_000 => Bandwidth::NarrowBand,
        12_000 => Bandwidth::MediumBand,
        16_000 => Bandwidth::WideBand,
        24_000 => Bandwidth::SuperWideBand,
        _ => Bandwidth::FullBand,
    }
}

/// Tones below 4 kHz, so every rate carries them. The frequencies share no
/// short period, so the delay search below has one clear answer.
const FREQS: [f32; 3] = [313.0, 1171.0, 2711.0];

fn tones(fs: u32, frames: usize, channels: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        let t = i as f32 / fs as f32;
        let v: f32 = FREQS
            .iter()
            .map(|&f| 0.05 * (core::f32::consts::TAU * f * t).sin())
            .sum();
        for c in 0..channels {
            out.push(if c == 0 { v } else { 0.8 * v });
        }
    }
    out
}

/// The SNR in dB of `out` against `reference` (mono) at the delay in
/// `0..max_delay` that fits best, skipping the first `skip` samples.
fn best_snr(reference: &[f32], out: &[f32], max_delay: usize, skip: usize) -> (usize, f64) {
    let mut best = (0, f64::MIN);
    for d in 0..max_delay {
        let n = (out.len() - d).min(reference.len());
        let (mut sig, mut err) = (0.0f64, 0.0f64);
        for i in skip..n {
            let r = f64::from(reference[i]);
            let e = r - f64::from(out[i + d]);
            sig += r * r;
            err += e * e;
        }
        let snr = 10.0 * (sig / err.max(1e-30)).log10();
        if snr > best.1 {
            best = (d, snr);
        }
    }
    best
}

/// Like [`best_snr`], but the output may also be early: the offset is in
/// `-radius..=radius`, positive when the output is late.
fn early_or_late_snr(reference: &[f32], out: &[f32], radius: usize, skip: usize) -> (isize, f64) {
    let (delay, snr) = best_snr(&reference[radius..], out, 2 * radius + 1, skip);
    (delay as isize - radius as isize, snr)
}

/// Goertzel power of `x` at `f` Hz, sample rate `fs`.
fn power(x: &[f32], fs: f32, f: f32) -> f64 {
    let w = core::f64::consts::TAU * f64::from(f) / f64::from(fs);
    let c = 2.0 * w.cos();
    let (mut s1, mut s2) = (0.0f64, 0.0f64);
    for &v in x {
        let s0 = f64::from(v) + c * s1 - s2;
        s2 = s1;
        s1 = s0;
    }
    (s1 * s1 + s2 * s2 - c * s1 * s2) / (x.len() as f64).powi(2)
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Celt,
    Silk,
    Hybrid,
}

/// Encodes 1 s of mono tones at `fs` in `mode`; decodes at 48 kHz and at
/// `fs`. Returns the two decodes and the TOC bytes.
fn round_trip(fs: u32, mode: Mode) -> (Vec<f32>, Vec<f32>, Vec<u8>) {
    let frame = fs as usize / 50;
    let frames = 50;
    let input = tones(fs, frame * frames, 1);
    let mut enc = OpusEncoder::try_with_rate(fs, 1).unwrap();
    match mode {
        Mode::Celt => enc.set_bitrate(Some(64_000)),
        Mode::Silk => {
            enc.set_bandwidth(Bandwidth::WideBand);
            enc.set_bitrate(Some(24_000));
        },
        Mode::Hybrid => {
            enc.set_bandwidth(Bandwidth::SuperWideBand);
            enc.set_bitrate(Some(40_000));
        },
    }
    let mut dec48 = OpusDecoder::try_with_rate(48_000, 1).unwrap();
    let mut dec_fs = OpusDecoder::try_with_rate(fs, 1).unwrap();
    let (mut out48, mut out_fs, mut tocs) = (Vec::new(), Vec::new(), Vec::new());
    for pcm in input.chunks_exact(frame) {
        let packet = match mode {
            Mode::Celt => enc.encode(pcm, 1275),
            Mode::Silk => enc.encode_silk(pcm, 1275),
            Mode::Hybrid => enc.encode_hybrid(pcm, 1275),
        }
        .unwrap_or_else(|e| panic!("fs={fs} {mode:?}: {e}"));
        tocs.push(packet[0]);
        out48.extend(dec48.decode_packet(&packet).unwrap());
        assert_eq!(dec48.final_range(), enc.final_range(), "fs={fs} {mode:?}");
        let decoded = dec_fs.decode_packet(&packet).unwrap();
        // A decoder at the input rate gives back exactly one frame.
        assert_eq!(decoded.len(), frame, "fs={fs} {mode:?}");
        out_fs.extend(decoded);
    }
    (out48, out_fs, tocs)
}

#[test]
fn try_with_rate_takes_the_five_opus_rates_only() {
    for fs in [0, 7_999, 11_025, 22_050, 32_000, 44_100, 96_000] {
        assert_eq!(
            OpusEncoder::try_with_rate(fs, 1).err(),
            Some(ConfigError::InvalidSampleRate),
            "fs={fs}"
        );
    }
    assert_eq!(
        OpusEncoder::try_with_rate(16_000, 3).err(),
        Some(ConfigError::InvalidChannels)
    );
    for fs in RATES {
        let enc = OpusEncoder::try_with_rate(fs, 2).unwrap();
        assert_eq!(enc.sample_rate(), fs);
        assert_eq!(enc.bandwidth(), cap(fs));
        assert_eq!(enc.max_bandwidth(), cap(fs));
    }
    assert_eq!(OpusEncoder::try_new(1).unwrap().sample_rate(), 48_000);
}

#[test]
fn bandwidth_never_exceeds_what_the_rate_carries() {
    for fs in RATES {
        let mut enc = OpusEncoder::try_with_rate(fs, 1).unwrap();
        enc.set_bandwidth(Bandwidth::FullBand);
        assert_eq!(enc.bandwidth(), cap(fs), "fs={fs}");
        enc.set_bandwidth(Bandwidth::NarrowBand);
        assert_eq!(enc.bandwidth(), Bandwidth::NarrowBand);
        enc.set_max_bandwidth(Bandwidth::FullBand);
        assert_eq!(enc.max_bandwidth(), cap(fs), "fs={fs}");

        // Automatic choices stay under the cap at every bitrate and frame
        // size. CELT has no mediumband, so 12 kHz input codes wideband CELT,
        // whose bands above 6 kHz are empty.
        for bitrate in [8_000, 20_000, 32_000, 64_000, 128_000] {
            let mut enc = OpusEncoder::try_with_rate(fs, 1).unwrap();
            enc.set_bitrate(Some(bitrate));
            for ms_x2 in [5, 10, 20, 40, 80, 120] {
                let frame = fs as usize * ms_x2 / 2000;
                let input = tones(fs, frame * 3, 1);
                for pcm in input.chunks_exact(frame) {
                    let packet = enc.encode_auto(pcm, 1275).unwrap();
                    let bw = Toc::new(packet[0]).bandwidth();
                    let allowed = if fs == 12_000 { Bandwidth::WideBand } else { cap(fs) };
                    assert!(bw <= allowed, "fs={fs} br={bitrate} frame={frame}: {bw:?}");
                }
            }
        }
    }
}

#[test]
fn frame_sizes_count_samples_at_the_input_rate() {
    let mut enc = OpusEncoder::try_with_rate(16_000, 1).unwrap();
    // CELT: 2.5, 5, 10, 20 ms.
    for frame in [40, 80, 160, 320] {
        assert!(enc.encode(&vec![0.0; frame], 1275).is_ok(), "frame={frame}");
    }
    // SILK: 10, 20, 40, 60 ms.
    for frame in [160, 320, 640, 960] {
        assert!(enc.encode_silk(&vec![0.0; frame], 1275).is_ok(), "frame={frame}");
    }
    // 48 kHz frame sizes are other durations at 16 kHz.
    for frame in [120, 240, 480] {
        assert!(enc.encode(&vec![0.0; frame], 1275).is_err(), "frame={frame}");
    }
    assert!(enc.encode_silk(&vec![0.0; 1920], 1275).is_err());
}

#[test]
fn hybrid_needs_24_khz_or_more() {
    for fs in [8_000, 12_000, 16_000] {
        let mut enc = OpusEncoder::try_with_rate(fs, 1).unwrap();
        enc.set_bandwidth(Bandwidth::SuperWideBand);
        let frame = fs as usize / 50;
        assert!(enc.encode_hybrid(&vec![0.0; frame], 1275).is_err(), "fs={fs}");
    }
}

/// Each mode at each rate keeps its 48 kHz-path delay, to within one input
/// sample, and comes within 1.5 dB of the 48 kHz path's SNR on the same
/// tones, made at 48 kHz.
#[test]
fn every_mode_round_trips_at_every_rate() {
    let reference48 = tones(48_000, 48_000, 1);
    for mode in [Mode::Celt, Mode::Silk, Mode::Hybrid] {
        let (ref_out, _, _) = round_trip(48_000, mode);
        let (ref_delay, ref_snr) = best_snr(&reference48, &ref_out, 200, 4800);
        for fs in [8_000, 12_000, 16_000, 24_000] {
            if mode == Mode::Hybrid && fs < 24_000 {
                continue;
            }
            let (out48, out_fs, tocs) = round_trip(fs, mode);
            assert_eq!(out48.len(), 48_000);
            assert_eq!(out_fs.len(), fs as usize);
            let toc = Toc::new(tocs[0]);
            let want_mode = match mode {
                Mode::Celt => ruopus::Mode::CeltOnly,
                Mode::Silk => ruopus::Mode::SilkOnly,
                Mode::Hybrid => ruopus::Mode::Hybrid,
            };
            assert_eq!(toc.mode(), want_mode, "fs={fs}");

            let (delay, snr) = best_snr(&reference48, &out48, 200, 4800);
            let up = (48_000 / fs) as usize;
            assert!(
                delay.abs_diff(ref_delay) <= up,
                "fs={fs} {mode:?}: delay {delay}, 48 kHz path {ref_delay}"
            );
            assert!(
                snr >= ref_snr - 1.5,
                "fs={fs} {mode:?}: SNR {snr:.1} dB, 48 kHz path {ref_snr:.1} dB"
            );

            // The decode at the input rate holds the same signal.
            let input = tones(fs, fs as usize, 1);
            let up = (48_000 / fs) as usize;
            let (_, snr_fs) = best_snr(&input, &out_fs, 200 / up, 4800 / up);
            assert!(snr_fs > 9.0, "fs={fs} {mode:?}: SNR at the input rate {snr_fs:.1} dB");
        }
    }
}

/// CELT treats low-rate input as 48 kHz audio with zeros between samples.
/// The images that makes above the input's Nyquist frequency are removed.
#[test]
fn celt_output_has_no_images_above_the_input_nyquist() {
    for fs in [8_000, 12_000, 16_000, 24_000] {
        let (out48, _, _) = round_trip(fs, Mode::Celt);
        let tail = &out48[4800..];
        let tone: f64 = FREQS.iter().map(|&f| power(tail, 48_000.0, f)).sum();
        let mut images = 0.0;
        for k in 1..(48_000 / fs) {
            for &f in &FREQS {
                for g in [(k * fs) as f32 - f, (k * fs) as f32 + f] {
                    if g < 23_500.0 {
                        images += power(tail, 48_000.0, g);
                    }
                }
            }
        }
        let db = 10.0 * (images.max(1e-30) / tone).log10();
        assert!(db < -60.0, "fs={fs}: images at {db:.1} dB");
    }
}

#[test]
fn stereo_round_trips_at_every_rate() {
    for fs in RATES {
        for bitrate in [20_000, 64_000] {
            let frame = fs as usize / 50;
            let input = tones(fs, frame * 20, 2);
            let mut enc = OpusEncoder::try_with_rate(fs, 2).unwrap();
            enc.set_bitrate(Some(bitrate));
            let mut dec = OpusDecoder::try_with_rate(fs, 2).unwrap();
            let mut out = Vec::new();
            for pcm in input.chunks_exact(frame * 2) {
                let packet = enc.encode_auto(pcm, 1275).unwrap();
                out.extend(dec.decode_packet(&packet).unwrap());
                assert_eq!(dec.final_range(), enc.final_range(), "fs={fs} br={bitrate}");
            }
            assert_eq!(out.len(), input.len(), "fs={fs} br={bitrate}");
            let energy: f32 = out[out.len() / 2..].iter().map(|v| v * v).sum();
            assert!(energy > 1.0, "fs={fs} br={bitrate}: output is silent");
        }
    }
}

#[test]
fn ogg_stream_encoder_codes_at_the_input_rate() {
    let reference48 = tones(48_000, 48_000 + 600, 1);
    for fs in RATES {
        for bitrate in [16_000, 32_000, 64_000] {
            let up = (48_000 / fs) as usize;
            // Not a whole number of packets, so the end trim is exercised.
            let frames = fs as usize + 600 / up;
            let input = tones(fs, frames, 1);
            let options = OggOpusEncodeOptions {
                bitrate,
                input_sample_rate: fs,
                ..OggOpusEncodeOptions::default()
            };
            let mut enc = OggOpusStreamEncoder::new(Vec::new(), 1, &options).unwrap();
            for piece in input.chunks(777) {
                enc.write(piece).unwrap();
            }
            assert_eq!(enc.frames_written(), frames as u64);
            let file = enc.finish().unwrap();

            let reader = OggOpusReader::new(&file).unwrap();
            assert_eq!(reader.head().input_sample_rate, fs);
            let pre_skip = u64::from(reader.head().pre_skip);
            let (out, head) = decode_ogg_opus(&file).unwrap();
            assert_eq!(head.input_sample_rate, fs);
            // Granules and pre-skip are 48 kHz samples: the decode at 48 kHz
            // is exactly the input's length in 48 kHz samples.
            assert_eq!(out.len(), frames * up, "fs={fs} br={bitrate}");
            let last_granule = ruopus::ogg::PageReader::new(&file).last().unwrap().granule_position;
            assert_eq!(last_granule, (frames * up) as u64 + pre_skip);

            // Pre-skip removes the encoder delay, so the output lines up with
            // the input to within one input sample. At 24 and 48 kHz and
            // 40 kb/s or less the file is hybrid, which does not follow these
            // quiet tones' waveform closely enough to measure a delay by SNR;
            // `tests/mode_switching.rs` checks the hybrid delay instead.
            if fs <= 16_000 || bitrate > 40_000 {
                let (delay, snr) = early_or_late_snr(&reference48, &out, 8, 4800);
                assert!(
                    delay.unsigned_abs() <= up,
                    "fs={fs} br={bitrate}: off by {delay} samples"
                );
                assert!(snr > 9.0, "fs={fs} br={bitrate}: SNR {snr:.1} dB");
            }
        }
    }
}

#[test]
fn ogg_stream_encoder_rejects_other_rates() {
    for fs in [0, 11_025, 22_050, 44_100, 96_000] {
        let options = OggOpusEncodeOptions {
            input_sample_rate: fs,
            ..OggOpusEncodeOptions::default()
        };
        assert!(
            matches!(
                OggOpusStreamEncoder::new(Vec::new(), 2, &options),
                Err(OggStreamError::InvalidInput(_))
            ),
            "fs={fs}"
        );
    }
}

/// ffmpeg plays the files, with libopus and with its own Opus decoder, and
/// returns the same number of samples as this crate's decoder. Needs
/// `ffmpeg` on the PATH: run with `--include-ignored`.
#[test]
#[ignore = "needs ffmpeg"]
fn ffmpeg_decodes_low_rate_files() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let dir = std::env::temp_dir().join(format!("ruopus-low-rate-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for fs in [8_000, 12_000, 16_000, 24_000, 48_000] {
        for (bitrate, channels) in [(16_000, 1), (32_000, 2), (64_000, 2)] {
            let frames = fs as usize * 2 + 123;
            let input = tones(fs, frames, channels);
            let options = OggOpusEncodeOptions {
                bitrate,
                input_sample_rate: fs,
                ..OggOpusEncodeOptions::default()
            };
            let mut enc = OggOpusStreamEncoder::new(Vec::new(), channels, &options).unwrap();
            enc.write(&input).unwrap();
            let file = enc.finish().unwrap();
            let path = dir.join(format!("{fs}-{bitrate}-{channels}.opus"));
            std::fs::File::create(&path).unwrap().write_all(&file).unwrap();
            let (ours, _) = decode_ogg_opus(&file).unwrap();
            for decoder in ["opus", "libopus"] {
                let output = Command::new("ffmpeg")
                    .args(["-v", "error", "-c:a", decoder, "-i"])
                    .arg(&path)
                    .args(["-f", "f32le", "-ar", "48000", "-"])
                    .stdout(Stdio::piped())
                    .output()
                    .expect("run ffmpeg");
                assert!(
                    output.status.success(),
                    "{decoder} {path:?}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                let theirs: Vec<f32> = output
                    .stdout
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                    .collect();
                assert_eq!(theirs.len(), ours.len(), "{decoder} {path:?}");
                let (mut num, mut den) = (0.0f64, 0.0f64);
                for (a, b) in ours.iter().zip(&theirs) {
                    num += f64::from(a - b).powi(2);
                    den += f64::from(*a).powi(2);
                }
                let snr = 10.0 * (den / num.max(1e-30)).log10();
                // libopus and this crate decode alike. ffmpeg's own decoder
                // resamples SILK its own way, so it matches only on CELT-only
                // files; it differs on SILK and hybrid files at 48 kHz too.
                let celt_only = bitrate > 40_000 || (fs <= 16_000 && bitrate > 24_000);
                if decoder == "libopus" || celt_only {
                    assert!(
                        snr > 60.0,
                        "{decoder} {path:?}: ours and ffmpeg's differ, SNR {snr:.1} dB"
                    );
                }
            }
        }
    }
    std::fs::remove_dir_all(&dir).ok();
}
