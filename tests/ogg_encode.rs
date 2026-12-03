//! Ogg Opus encoding: a file decodes back to exactly the input length, with
//! granule positions counted from zero and the end trimmed (RFC 7845 §4).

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
    OggOpusEncodeOptions, OggOpusReader, OggOpusStreamDecoder, OggOpusStreamEncoder, OggOpusStreamReader,
    OggStreamError, OpusTags,
};
use ruopus::try_encode_ogg_opus;

/// A deterministic tone with a little noise, `channels` interleaved.
fn signal(frames: usize, channels: usize) -> Vec<f32> {
    let mut seed = 0x2468_ace1u32;
    let mut out = Vec::with_capacity(frames * channels);
    for i in 0..frames {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = (seed >> 9) as f32 / (1u32 << 23) as f32 - 0.5;
        let t = i as f32 / 48_000.0;
        for c in 0..channels {
            let f = 440.0 + 220.0 * c as f32;
            out.push(0.4 * (2.0 * std::f32::consts::PI * f * t).sin() + 0.02 * noise);
        }
    }
    out
}

/// Input lengths in frames: empty, shorter than the encoder delay, shorter
/// than one packet, exact multiples of the 960-frame packet, and others.
const LENGTHS: &[usize] = &[
    0,
    1,
    100,
    959,
    960,
    961,
    1800,
    1920,
    24_000,
    960 * 25,
    960 * 25 + 1,
    144_123,
];

/// Bit rates that pick each mode: CELT (pre-skip 120) and hybrid (69).
const BITRATES: &[u32] = &[64_000, 32_000];

fn stream_decode(file: &[u8]) -> Vec<f32> {
    let mut dec = OggOpusStreamDecoder::new(Cursor::new(file)).expect("open");
    let mut buf = vec![0.0f32; 1000 * dec.channels()];
    let mut out = Vec::new();
    loop {
        let n = dec.read_frames(&mut buf).expect("read");
        if n == 0 {
            return out;
        }
        out.extend_from_slice(&buf[..n * dec.channels()]);
    }
}

/// Correlation of the last `n` frames of channel 0.
fn tail_correlation(input: &[f32], output: &[f32], channels: usize, n: usize) -> f64 {
    let frames = input.len() / channels;
    let (mut dot, mut ea, mut eb) = (0.0f64, 0.0f64, 0.0f64);
    for i in frames - n..frames {
        let a = f64::from(input[i * channels]);
        let b = f64::from(output[i * channels]);
        dot += a * b;
        ea += a * a;
        eb += b * b;
    }
    dot / (ea * eb).sqrt()
}

#[test]
fn encoded_file_decodes_to_exactly_the_input_length() {
    for &bitrate in BITRATES {
        for channels in [1usize, 2] {
            for &frames in LENGTHS {
                let pcm = signal(frames, channels);
                let file = try_encode_ogg_opus(&pcm, channels, bitrate).unwrap();
                let (whole, _) = decode_ogg_opus(&file).expect("decode");
                assert_eq!(
                    whole.len(),
                    pcm.len(),
                    "decode_ogg_opus: br={bitrate} ch={channels} frames={frames}"
                );
                let streamed = stream_decode(&file);
                assert_eq!(
                    streamed.len(),
                    pcm.len(),
                    "stream decoder: br={bitrate} ch={channels} frames={frames}"
                );
                let mut dec = OggOpusStreamDecoder::new(Cursor::new(&file)).expect("open");
                let duration = dec.duration().expect("duration");
                if frames > 0 {
                    assert_eq!(
                        duration,
                        Some(frames as u64),
                        "br={bitrate} ch={channels} frames={frames}"
                    );
                }
            }
        }
    }
}

#[test]
fn granule_positions_count_from_zero_and_end_at_the_input_length() {
    for &bitrate in BITRATES {
        for &frames in &[960usize, 961, 144_123] {
            let pcm = signal(frames, 2);
            let file = try_encode_ogg_opus(&pcm, 2, bitrate).unwrap();
            let mut reader = OggOpusStreamReader::new(Cursor::new(&file)).expect("open");
            assert_eq!(reader.start_granule(), 0, "br={bitrate} frames={frames}");
            let pre_skip = u64::from(reader.head().pre_skip);
            assert_eq!(
                reader.last_granule().expect("read"),
                Some(frames as u64 + pre_skip),
                "br={bitrate} frames={frames}"
            );
        }
    }
}

#[test]
fn the_last_samples_survive() {
    // A whole number of packets used to lose its last pre-skip samples. The
    // last 20 ms must match the input as well as the 20 ms before the final
    // 100 ms do.
    for &bitrate in BITRATES {
        for channels in [1usize, 2] {
            let frames = 960 * 25;
            let pcm = signal(frames, channels);
            let file = try_encode_ogg_opus(&pcm, channels, bitrate).unwrap();
            let (out, _) = decode_ogg_opus(&file).expect("decode");
            let tail = tail_correlation(&pcm, &out, channels, 960);
            let k = (frames - 4800) * channels;
            let middle = tail_correlation(&pcm[..k], &out[..k], channels, 960);
            assert!(
                tail > 0.5 && tail > 0.9 * middle,
                "br={bitrate} ch={channels}: tail correlation {tail}, middle {middle}"
            );
        }
    }
}

#[test]
fn stream_encoder_matches_encode_ogg_opus_for_any_chunk_size() {
    for channels in [1usize, 2] {
        for &frames in &[0usize, 959, 960, 24_000, 144_123] {
            let pcm = signal(frames, channels);
            let whole = try_encode_ogg_opus(&pcm, channels, 64_000).unwrap();
            for chunk in [1usize, 7, 960, 1000, 50_000] {
                let mut enc =
                    OggOpusStreamEncoder::new(Vec::new(), channels, &OggOpusEncodeOptions::default()).expect("new");
                for piece in pcm.chunks(chunk * channels) {
                    enc.write(piece).expect("write");
                }
                assert_eq!(enc.frames_written(), frames as u64);
                let file = enc.finish().expect("finish");
                assert_eq!(file, whole, "ch={channels} frames={frames} chunk={chunk}");
            }
        }
    }
}

#[test]
fn stream_encoder_writes_its_options() {
    let mut tags = OpusTags {
        vendor: b"test vendor".to_vec(),
        comments: Vec::new(),
    };
    tags.push("TITLE", "Streamed");
    let options = OggOpusEncodeOptions {
        bitrate: 32_000,
        tags,
        serial: 0xBEEF,
        input_sample_rate: 24_000,
    };
    let pcm = signal(10_000, 2);
    let mut enc = OggOpusStreamEncoder::new(Vec::new(), 2, &options).expect("new");
    assert_eq!(enc.head().pre_skip, 120);
    enc.write(&pcm).expect("write");
    let file = enc.finish().expect("finish");

    let reader = OggOpusReader::new(&file).expect("read");
    assert_eq!(reader.serial(), 0xBEEF);
    assert_eq!(reader.head().input_sample_rate, 24_000);
    assert_eq!(reader.tags().vendor, b"test vendor");
    assert_eq!(reader.tags().get("title").as_deref(), Some("Streamed"));
    // 24 kHz input decodes at 48 kHz to twice the frames.
    assert_eq!(decode_ogg_opus(&file).expect("decode").0.len(), 2 * pcm.len());
}

#[test]
fn stream_encoder_rejects_bad_input() {
    let options = OggOpusEncodeOptions::default();
    for channels in [0usize, 3] {
        assert!(matches!(
            OggOpusStreamEncoder::new(Vec::new(), channels, &options),
            Err(OggStreamError::InvalidInput(_))
        ));
    }
    let mut enc = OggOpusStreamEncoder::new(Vec::new(), 2, &options).expect("new");
    assert!(matches!(enc.write(&[0.0; 3]), Err(OggStreamError::InvalidInput(_))));
    assert_eq!(enc.frames_written(), 0, "a rejected buffer is not taken");
    enc.write(&[0.0; 4]).expect("write");
    let file = enc.finish().expect("finish");
    assert_eq!(decode_ogg_opus(&file).expect("decode").0.len(), 4);
}

/// A writer that fails after `budget` bytes.
struct FailingWriter {
    budget: usize,
}

impl std::io::Write for FailingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if buf.len() > self.budget {
            return Err(std::io::Error::other("full"));
        }
        self.budget -= buf.len();
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn stream_encoder_returns_write_errors() {
    let options = OggOpusEncodeOptions::default();
    assert!(matches!(
        OggOpusStreamEncoder::new(FailingWriter { budget: 10 }, 1, &options),
        Err(OggStreamError::Io(_))
    ));
    let mut enc = OggOpusStreamEncoder::new(FailingWriter { budget: 200 }, 1, &options).expect("headers fit");
    enc.write(&signal(4800, 1)).expect("no page is full yet");
    assert!(matches!(enc.finish(), Err(OggStreamError::Io(_))));
}

/// The granule positions of the audio pages (all pages after the two
/// header pages).
fn audio_page_granules(file: &[u8]) -> Vec<u64> {
    ruopus::ogg::PageReader::new(file)
        .skip(2)
        .map(|p| p.granule_position)
        .collect()
}

#[test]
fn audio_pages_hold_about_one_second() {
    let pcm = signal(48_000 * 5 + 12_345, 2);
    let whole = try_encode_ogg_opus(&pcm, 2, 64_000).unwrap();
    let granules = audio_page_granules(&whole);
    // 5.26 s of audio plus pre-skip: five full 1 s pages and a short last one.
    assert_eq!(granules.len(), 6, "{granules:?}");
    let mut previous = 0;
    for (i, &g) in granules.iter().enumerate() {
        let span = g - previous;
        if i + 1 < granules.len() {
            assert_eq!(span, 48_000, "page {i}: {granules:?}");
        } else {
            assert!(span <= 48_000, "last page: {granules:?}");
        }
        previous = g;
    }

    // The streamed form writes the same pages.
    let mut enc = OggOpusStreamEncoder::new(Vec::new(), 2, &OggOpusEncodeOptions::default()).unwrap();
    for piece in pcm.chunks(2 * 1234) {
        enc.write(piece).unwrap();
    }
    assert_eq!(enc.finish().unwrap(), whole);
}

/// A writer that keeps what it is given, counts `flush` calls, and can fail
/// one write after `fail_after` bytes.
#[derive(Default)]
struct RecordingWriter {
    data: Vec<u8>,
    flushes: usize,
    fail_after: Option<usize>,
}

impl std::io::Write for RecordingWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Some(limit) = self.fail_after {
            let room = limit.saturating_sub(self.data.len());
            if room == 0 {
                self.fail_after = None;
                return Err(std::io::Error::other("full"));
            }
            let n = room.min(buf.len());
            self.data.extend_from_slice(&buf[..n]);
            return Ok(n);
        }
        self.data.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.flushes += 1;
        Ok(())
    }
}

/// The byte offsets where each Ogg page ends.
fn page_ends(file: &[u8]) -> Vec<usize> {
    let mut ends = Vec::new();
    let mut at = 0;
    while at + 27 <= file.len() {
        let segments = usize::from(file[at + 26]);
        let body: usize = file[at + 27..at + 27 + segments].iter().map(|&s| usize::from(s)).sum();
        at += 27 + segments + body;
        ends.push(at);
    }
    ends
}

#[test]
fn stream_encoder_flush_writes_full_pages_and_flushes_the_writer() {
    let pcm = signal(48_000 * 3 + 777, 2);
    let whole = try_encode_ogg_opus(&pcm, 2, 64_000).unwrap();

    let mut enc = OggOpusStreamEncoder::new(RecordingWriter::default(), 2, &OggOpusEncodeOptions::default()).unwrap();
    enc.write(&pcm[..2 * 48_000 * 2]).unwrap();
    enc.flush().unwrap();
    assert_eq!(enc.get_ref().flushes, 1);
    let flushed = enc.get_ref().data.clone();
    // What is written so far is the start of the final file and ends on a
    // page boundary: the two header pages and two full 1 s audio pages.
    assert_eq!(&whole[..flushed.len()], &flushed[..]);
    assert_eq!(page_ends(&flushed).last(), Some(&flushed.len()));
    assert_eq!(page_ends(&flushed).len(), 4);

    // Flushing does not change the file.
    enc.write(&pcm[2 * 48_000 * 2..]).unwrap();
    enc.flush().unwrap();
    assert_eq!(enc.finish().unwrap().data, whole);
}

#[test]
fn stream_encoder_flush_writes_bytes_left_by_a_failed_write() {
    let pcm = signal(48_000 * 3, 1);
    let whole = try_encode_ogg_opus(&pcm, 1, 64_000).unwrap();
    // Fail partway through the first audio page.
    let headers = page_ends(&whole)[1];
    let writer = RecordingWriter {
        fail_after: Some(headers + 100),
        ..RecordingWriter::default()
    };
    let mut enc = OggOpusStreamEncoder::new(writer, 1, &OggOpusEncodeOptions::default()).unwrap();
    assert!(matches!(enc.write(&pcm), Err(OggStreamError::Io(_))));
    // The writer works again: flush writes the rest of the page, with no
    // bytes repeated or lost.
    enc.flush().unwrap();
    let flushed = enc.get_ref().data.clone();
    assert_eq!(&whole[..flushed.len()], &flushed[..]);
    assert_eq!(page_ends(&flushed).last(), Some(&flushed.len()));
}

#[test]
fn stream_encoder_get_mut_reaches_the_writer() {
    let mut enc = OggOpusStreamEncoder::new(RecordingWriter::default(), 1, &OggOpusEncodeOptions::default()).unwrap();
    enc.get_mut().flushes = 10;
    assert_eq!(enc.get_ref().flushes, 10);
}
