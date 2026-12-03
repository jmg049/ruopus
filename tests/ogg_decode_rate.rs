//! Ogg Opus decoding at 24, 16, 12 and 8 kHz as well as 48 kHz: a file the
//! encoder wrote from PCM at some rate decodes at that rate to exactly the
//! frames written, lined up with the input.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on failure"
)]

use std::io::Cursor;

use ruopus::decode_ogg_opus;
use ruopus::ogg::{
    OggOpusEncodeOptions, OggOpusStreamDecoder, OggOpusStreamEncoder, OggStreamError, decode_ogg_opus_at_rate,
};

const RATES: [u32; 5] = [8_000, 12_000, 16_000, 24_000, 48_000];
const SURROUND_FILE: &[u8] = include_bytes!("fixtures/surround_51.opus");
const FFMPEG_FILE: &[u8] = include_bytes!("fixtures/sine_mono.opus");

/// Tones below 3.4 kHz, so every rate carries them.
fn tones(fs: u32, frames: usize) -> Vec<f32> {
    (0..frames)
        .map(|i| {
            let t = i as f32 / fs as f32;
            [313.0f32, 1171.0, 2711.0]
                .iter()
                .map(|&f| 0.1 * (core::f32::consts::TAU * f * t).sin())
                .sum()
        })
        .collect()
}

/// An Ogg Opus file of `pcm` (mono, at `fs`), at a bitrate that codes CELT.
fn encode(pcm: &[f32], fs: u32) -> Vec<u8> {
    let options = OggOpusEncodeOptions {
        bitrate: 64_000,
        input_sample_rate: fs,
        ..OggOpusEncodeOptions::default()
    };
    let mut enc = OggOpusStreamEncoder::new(Vec::new(), 1, &options).unwrap();
    enc.write(pcm).unwrap();
    enc.finish().unwrap()
}

/// Reads every frame left in `dec`, `chunk` frames at a time.
fn read_all(dec: &mut OggOpusStreamDecoder<Cursor<&[u8]>>, chunk: usize) -> Vec<f32> {
    let ch = dec.channels();
    let mut out = Vec::new();
    let mut buf = vec![0.0f32; chunk * ch];
    loop {
        let n = dec.read_frames(&mut buf).unwrap();
        if n == 0 {
            return out;
        }
        out.extend_from_slice(&buf[..n * ch]);
    }
}

/// The offset in `-radius..=radius` (positive when `out` is late) at which
/// `out` best matches `input`, by least squared error.
fn offset(input: &[f32], out: &[f32], radius: usize) -> isize {
    let mut best = (0isize, f32::MAX);
    for d in -(radius as isize)..=radius as isize {
        let mut err = 0.0f32;
        for i in radius + input.len() / 10..input.len() - radius {
            let y = out[(i as isize + d) as usize];
            err += (input[i] - y) * (input[i] - y);
        }
        if err < best.1 {
            best = (d, err);
        }
    }
    best.0
}

#[test]
fn a_file_decodes_at_its_input_rate_to_the_frames_written() {
    for fs in RATES {
        // Not a whole number of 20 ms packets, so the end trim is exercised.
        let frames = fs as usize + 7 * fs as usize / 1000;
        let input = tones(fs, frames);
        let file = encode(&input, fs);

        let mut dec = OggOpusStreamDecoder::at_input_rate(Cursor::new(&file[..])).unwrap();
        assert_eq!(dec.sample_rate(), fs);
        assert_eq!(dec.duration().unwrap(), Some(frames as u64), "fs={fs}");
        let out = read_all(&mut dec, 777);
        assert_eq!(out.len(), frames, "fs={fs}");
        assert_eq!(dec.position(), frames as u64);
        assert_eq!(
            offset(&input, &out, 4),
            0,
            "fs={fs}: output is not lined up with the input"
        );

        // The whole-buffer form gives the same samples.
        let (whole, head) = decode_ogg_opus_at_rate(&file, fs).unwrap();
        assert_eq!(head.input_sample_rate, fs);
        assert_eq!(whole, out, "fs={fs}");

        // And at 48 kHz, the length scales with the rate.
        let (at48, _) = decode_ogg_opus(&file).unwrap();
        assert_eq!(at48.len(), frames * (48_000 / fs) as usize, "fs={fs}");
    }
}

#[test]
fn every_rate_decodes_any_file() {
    let file = encode(&tones(48_000, 48_000), 48_000);
    for fs in RATES {
        let mut dec = OggOpusStreamDecoder::try_with_rate(Cursor::new(&file[..]), fs).unwrap();
        assert_eq!(dec.sample_rate(), fs);
        let want = 48_000 / (48_000 / fs as usize);
        assert_eq!(dec.duration().unwrap(), Some(want as u64), "fs={fs}");
        assert_eq!(read_all(&mut dec, 1000).len(), want, "fs={fs}");
    }
    // A multistream (5.1) file at 16 kHz: a third of the 48 kHz frames.
    let (at48, _) = decode_ogg_opus(SURROUND_FILE).unwrap();
    let (at16, head) = decode_ogg_opus_at_rate(SURROUND_FILE, 16_000).unwrap();
    let ch = usize::from(head.channel_count);
    assert_eq!(at16.len() / ch, (at48.len() / ch).div_ceil(3));
}

#[test]
fn seeking_counts_frames_at_the_output_rate() {
    for fs in [8_000u32, 16_000, 24_000] {
        let frames = 2 * fs as usize;
        let file = encode(&tones(fs, frames), fs);
        let full = {
            let mut dec = OggOpusStreamDecoder::try_with_rate(Cursor::new(&file[..]), fs).unwrap();
            read_all(&mut dec, 4096)
        };
        let mut dec = OggOpusStreamDecoder::try_with_rate(Cursor::new(&file[..]), fs).unwrap();
        for target in [0u64, 1, 333, fs as u64 / 2 + 7, frames as u64 - 5] {
            // Decoding from the start makes the seek exact.
            dec.seek_with_preroll(target, u64::MAX).unwrap();
            assert_eq!(dec.position(), target);
            let mut buf = vec![0.0f32; 5];
            let n = dec.read_frames(&mut buf).unwrap();
            assert_eq!(
                &buf[..n],
                &full[target as usize..target as usize + n],
                "fs={fs} target={target}"
            );
        }
        // The default pre-roll lands on the right frame too.
        dec.seek(fs as u64).unwrap();
        assert_eq!(dec.position(), fs as u64);
        assert!(matches!(
            dec.seek(frames as u64 + 1),
            Err(OggStreamError::SeekOutOfRange { .. })
        ));
    }
}

#[test]
fn other_rates_are_an_error_and_unknown_input_rates_decode_at_48_khz() {
    for fs in [0u32, 11_025, 44_100, 96_000] {
        assert!(matches!(
            OggOpusStreamDecoder::try_with_rate(Cursor::new(FFMPEG_FILE), fs),
            Err(OggStreamError::InvalidInput(_))
        ));
        assert!(matches!(
            decode_ogg_opus_at_rate(FFMPEG_FILE, fs),
            Err(OggStreamError::InvalidInput(_))
        ));
    }
    // The ffmpeg file's header names a rate an Opus decoder cannot produce
    // (or 48 kHz): `at_input_rate` decodes it at 48 kHz.
    let dec = OggOpusStreamDecoder::at_input_rate(Cursor::new(FFMPEG_FILE)).unwrap();
    let rate = dec.head().input_sample_rate;
    let want = if [8_000, 12_000, 16_000, 24_000].contains(&rate) {
        rate
    } else {
        48_000
    };
    assert_eq!(dec.sample_rate(), want);
}
