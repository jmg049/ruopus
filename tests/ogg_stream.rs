//! Streaming Ogg Opus: the streamed reader and decoder against the
//! whole-buffer ones, granule seeking, the streaming writer, and bad input.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on failure"
)]

use std::io::{Cursor, Read, Seek, SeekFrom};

use ruopus::ogg::{
    OggOpusReader, OggOpusStreamDecoder, OggOpusStreamReader, OggOpusStreamWriter, OggOpusWriter, OggStreamError,
    OpusHead, OpusTags, PageWriter,
};
use ruopus::{Bandwidth, OpusEncoder, decode_ogg_opus, try_encode_ogg_opus};

const FFMPEG_FILE: &[u8] = include_bytes!("fixtures/sine_mono.opus");
const SURROUND_FILE: &[u8] = include_bytes!("fixtures/surround_51.opus");

/// A reader that returns at most a few bytes per call, so every buffer
/// boundary in the page stream is hit.
struct Chunky<R> {
    inner: R,
    step: usize,
    n: usize,
}

impl<R> Chunky<R> {
    fn new(inner: R) -> Self {
        Chunky { inner, step: 0, n: 0 }
    }
}

impl<R: Read> Read for Chunky<R> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.step = self.step.wrapping_mul(1_103_515_245).wrapping_add(12_345);
        self.n += 1;
        let max = 1 + (self.step >> 16) % 7;
        let len = buf.len().min(max);
        self.inner.read(&mut buf[..len])
    }
}

impl<R: Seek> Seek for Chunky<R> {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

/// A deterministic stereo test signal: two tones plus a little noise.
fn test_signal(frames: usize) -> Vec<f32> {
    let mut seed = 0x1234_5678u32;
    let mut out = Vec::with_capacity(frames * 2);
    for i in 0..frames {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let noise = (seed >> 9) as f32 / (1u32 << 23) as f32 - 0.5;
        let t = i as f32 / 48_000.0;
        let l = 0.3 * (2.0 * std::f32::consts::PI * 440.0 * t).sin() + 0.05 * noise;
        let r = 0.3 * (2.0 * std::f32::consts::PI * 660.0 * t).sin() - 0.05 * noise;
        out.push(l);
        out.push(r);
    }
    out
}

/// An Ogg Opus file laid out the way libopus tools write one: granule
/// positions count decoded samples from zero, a page every `per_page`
/// packets, and the final page trimmed to the input length.
fn small_page_file(pcm: &[f32], per_page: usize) -> Vec<u8> {
    const FRAME: usize = 960;
    let pre_skip = 120u16;
    let head = OpusHead::try_family0(2, pre_skip, 48_000).unwrap();
    let tags = OpusTags::default();
    let mut out = Vec::new();
    let mut pages = PageWriter::new(77);
    pages.push(&mut out, &head.to_bytes(), 0, false);
    pages.flush(&mut out);
    pages.push(&mut out, &tags.to_bytes(), 0, false);
    pages.flush(&mut out);

    let mut enc = OpusEncoder::try_new(2).unwrap();
    enc.set_bandwidth(Bandwidth::FullBand);
    enc.set_bitrate(Some(96_000));
    let frames = pcm.len() / 2;
    let n_packets = (frames + usize::from(pre_skip)).div_ceil(FRAME);
    let end_granule = (frames + usize::from(pre_skip)) as u64;
    for p in 0..n_packets {
        let mut frame = vec![0.0f32; FRAME * 2];
        let start = p * FRAME * 2;
        if start < pcm.len() {
            let end = (start + FRAME * 2).min(pcm.len());
            frame[..end - start].copy_from_slice(&pcm[start..end]);
        }
        let packet = enc.encode_auto(&frame, 1275).expect("encode");
        let last = p + 1 == n_packets;
        let granule = if last { end_granule } else { ((p + 1) * FRAME) as u64 };
        pages.push(&mut out, &packet, granule, last);
        if !last && (p + 1) % per_page == 0 {
            pages.flush(&mut out);
        }
    }
    out
}

/// Decodes the whole stream through `read_frames` with buffers of
/// `buf_frames` frames.
fn stream_decode<R: Read>(dec: &mut OggOpusStreamDecoder<R>, buf_frames: usize) -> Result<Vec<f32>, OggStreamError> {
    let ch = dec.channels();
    let mut buf = vec![0.0f32; buf_frames * ch];
    let mut out = Vec::new();
    loop {
        let n = dec.read_frames(&mut buf)?;
        if n == 0 {
            return Ok(out);
        }
        out.extend_from_slice(&buf[..n * ch]);
    }
}

/// The test files: name and bytes.
fn files() -> Vec<(&'static str, Vec<u8>)> {
    let pcm = test_signal(48_000 * 3 + 123);
    vec![
        ("ffmpeg mono", FFMPEG_FILE.to_vec()),
        ("5.1 surround", SURROUND_FILE.to_vec()),
        ("ruopus CELT", try_encode_ogg_opus(&pcm, 2, 64_000).unwrap()),
        ("ruopus hybrid", try_encode_ogg_opus(&pcm, 2, 32_000).unwrap()),
        ("small pages", small_page_file(&pcm, 7)),
    ]
}

#[test]
fn streamed_packets_match_whole_buffer_packets() {
    for (name, file) in files() {
        let mut whole = OggOpusReader::new(&file).expect("whole reader");
        let mut stream = OggOpusStreamReader::new(Chunky::new(file.as_slice())).expect("stream reader");
        assert_eq!(stream.head(), whole.head(), "{name}");
        assert_eq!(stream.tags(), whole.tags(), "{name}");
        loop {
            let a = whole.next();
            let b = stream.next_packet().expect("no read error");
            assert_eq!(a, b, "{name}");
            if a.is_none() {
                break;
            }
        }
    }
}

#[test]
fn streamed_decode_matches_whole_buffer_decode() {
    for (name, file) in files() {
        let (whole, head) = decode_ogg_opus(&file).expect("whole decode");
        for buf_frames in [1, 333, 4096] {
            let mut dec = OggOpusStreamDecoder::new(Chunky::new(file.as_slice())).expect("open");
            assert_eq!(dec.head(), &head);
            let streamed = stream_decode(&mut dec, buf_frames).expect("stream decode");
            assert_eq!(streamed.len(), whole.len(), "{name}, {buf_frames}-frame buffer");
            assert!(streamed == whole, "{name}, {buf_frames}-frame buffer: samples differ");
            assert_eq!(dec.position() as usize, whole.len() / dec.channels(), "{name}");
        }
    }
}

#[test]
fn duration_matches_whole_buffer_length() {
    for (name, file) in files() {
        let (whole, head) = decode_ogg_opus(&file).expect("whole decode");
        let mut dec = OggOpusStreamDecoder::new(Cursor::new(file.as_slice())).expect("open");
        let frames = (whole.len() / usize::from(head.channel_count)) as u64;
        assert_eq!(dec.duration().expect("duration"), Some(frames), "{name}");
        // Asking for the duration does not move the read position.
        let streamed = stream_decode(&mut dec, 1000).expect("decode");
        assert!(streamed == whole, "{name}");
    }
}

/// Seek targets spread over a stream of `frames` frames, including both ends.
fn seek_targets(frames: u64) -> Vec<u64> {
    let mut t = vec![
        0,
        1,
        119,
        959,
        960,
        3839,
        3840,
        3841,
        5000,
        frames / 3,
        frames / 2 + 7,
        frames - 1,
        frames,
    ];
    t.retain(|&f| f <= frames);
    t
}

#[test]
fn exact_seek_matches_slice_of_full_decode() {
    for (name, file) in files() {
        let (whole, head) = decode_ogg_opus(&file).expect("whole decode");
        let ch = usize::from(head.channel_count);
        let frames = (whole.len() / ch) as u64;
        let mut dec = OggOpusStreamDecoder::new(Cursor::new(file.as_slice())).expect("open");
        for target in seek_targets(frames) {
            dec.seek_with_preroll(target, u64::MAX).expect("seek");
            assert_eq!(dec.position(), target);
            let rest = stream_decode(&mut dec, 500).expect("decode after seek");
            assert!(
                rest == whole[target as usize * ch..],
                "{name}: seek to {target} differs"
            );
        }
    }
}

#[test]
fn seek_with_preroll_lands_on_the_right_frame() {
    for (name, file) in files() {
        let (whole, head) = decode_ogg_opus(&file).expect("whole decode");
        let ch = usize::from(head.channel_count);
        let frames = (whole.len() / ch) as u64;
        let mut dec = OggOpusStreamDecoder::new(Cursor::new(file.as_slice())).expect("open");
        // Seek backward and forward in turn.
        let mut targets = seek_targets(frames);
        targets.reverse();
        targets.extend(seek_targets(frames));
        for target in targets {
            dec.seek(target).expect("seek");
            assert_eq!(dec.position(), target);
            let mut buf = vec![0.0f32; 2400 * ch];
            let n = dec.read_frames(&mut buf).expect("read");
            let expect_n = (frames - target).min(2400) as usize;
            assert_eq!(n, expect_n, "{name}: frames after seek to {target}");
            let want = &whole[target as usize * ch..(target as usize + n) * ch];
            let got = &buf[..n * ch];
            // The decoder starts fresh before the pre-roll, so its output
            // converges on the full decode rather than matching it at once:
            // the error is small from the first frame and keeps falling.
            let half = (n / 2) * ch;
            assert!(
                relative_error(want, got) <= 1e-2,
                "{name}: seek to {target}: {:e}",
                relative_error(want, got)
            );
            assert!(
                relative_error(&want[half..], &got[half..]) <= 1e-3,
                "{name}: seek to {target}, second half: {:e}",
                relative_error(&want[half..], &got[half..])
            );

            // A 400 ms pre-roll is as good as a decode from the start for
            // CELT. The SILK layer of hybrid packets keeps integer filter
            // state that has not fully settled after 400 ms, so a small error
            // remains there.
            dec.seek_with_preroll(target, 19_200).expect("seek");
            let n = dec.read_frames(&mut buf).expect("read");
            let tolerance = if name.contains("hybrid") { 1e-3 } else { 1e-9 };
            assert!(
                relative_error(want, &buf[..n * ch]) <= tolerance,
                "{name}: long pre-roll, seek to {target}: {:e}",
                relative_error(want, &buf[..n * ch])
            );
        }
    }
}

/// Error energy over signal energy.
fn relative_error(want: &[f32], got: &[f32]) -> f64 {
    let signal: f64 = want.iter().map(|&v| f64::from(v).powi(2)).sum();
    let error: f64 = want
        .iter()
        .zip(got)
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
        .sum();
    if signal == 0.0 { error } else { error / signal }
}

#[test]
fn seek_past_the_end_is_an_error() {
    let pcm = test_signal(48_000);
    let file = try_encode_ogg_opus(&pcm, 2, 64_000).unwrap();
    let mut dec = OggOpusStreamDecoder::new(Cursor::new(file)).expect("open");
    let d = dec.duration().expect("duration").expect("known");
    assert!(dec.seek(d).is_ok());
    assert!(matches!(
        dec.seek(d + 1),
        Err(OggStreamError::SeekOutOfRange { requested, duration }) if requested == d + 1 && duration == d
    ));
}

#[test]
fn seek_granule_bisects_to_the_last_page_at_or_before_the_target() {
    // Long enough (about 240 KB) that the search bisects before it scans.
    let pcm = test_signal(48_000 * 20);
    let file = small_page_file(&pcm, 3);
    assert!(file.len() > 200_000);
    let mut reader = OggOpusStreamReader::new(Cursor::new(file)).expect("open");
    // Pages end every 3 × 960 granules; the last one ending at or before
    // the target is where reading resumes.
    for target in [2880u64, 2881, 5759, 5760, 100_000, 500_000, 911_000, 2880 * 330] {
        let resume = reader.seek_granule(target).expect("seek");
        assert_eq!(resume, target / 2880 * 2880, "target {target}");
        let pkt = reader.next_packet().expect("read").expect("packet");
        assert_eq!(pkt.granule_position, resume + 960);
    }
    // Before the first audio page ends: back to the start.
    assert_eq!(reader.seek_granule(100).expect("seek"), 0);
    assert_eq!(
        reader.next_packet().expect("read").expect("packet").granule_position,
        960
    );
}

#[test]
fn streaming_writer_matches_whole_buffer_writer() {
    let pcm = test_signal(48_000 * 7);
    let file = try_encode_ogg_opus(&pcm, 2, 64_000).unwrap();
    let mut reader = OggOpusReader::new(&file).expect("read");
    let mut packets = Vec::new();
    while let Some(p) = reader.next() {
        packets.push(p.data);
    }
    let head = reader.head().clone();
    let tags = reader.tags().clone();

    for close_with_last in [true, false] {
        let mut whole = OggOpusWriter::new(&head, &tags, 99);
        let mut stream = OggOpusStreamWriter::new(Vec::new(), &head, &tags, 99).expect("write");
        for (i, p) in packets.iter().enumerate() {
            let last = close_with_last && i + 1 == packets.len();
            whole.try_push(p, last).unwrap();
            stream.push(p, last).expect("write");
        }
        if close_with_last {
            assert!(stream.push(&packets[0], false).is_err(), "push after the last packet");
        }
        assert_eq!(stream.finish().expect("finish"), whole.finish());
    }

    // Closing with an explicit end granule.
    let mut whole = OggOpusWriter::new(&head, &tags, 99);
    let mut stream = OggOpusStreamWriter::new(Vec::new(), &head, &tags, 99).expect("write");
    let (last, rest) = packets.split_last().expect("packets");
    for p in rest {
        whole.try_push(p, false).unwrap();
        stream.push(p, false).expect("write");
    }
    let end = rest.len() as u64 * 960 + 100;
    assert!(
        stream.push_final(last, end + 960).is_err(),
        "granule past the final packet"
    );
    whole.push_final(last, end).expect("granule");
    stream.push_final(last, end).expect("granule");
    assert!(stream.push_final(last, end).is_err(), "push after the last packet");
    assert_eq!(stream.finish().expect("finish"), whole.finish());
}

#[test]
fn reader_does_not_hold_the_whole_file() {
    let pcm = test_signal(48_000 * 10);
    let file = small_page_file(&pcm, 5);
    let mut dec = OggOpusStreamDecoder::new(Cursor::new(file.as_slice())).expect("open");
    let mut buf = vec![0.0f32; 960 * 2];
    dec.read_frames(&mut buf).expect("read");
    let consumed = dec.reader().get_ref().position() as usize;
    assert!(
        consumed < file.len() / 4,
        "read {consumed} of {} bytes for the first 20 ms",
        file.len()
    );
}

#[test]
fn truncated_input_returns_an_error_after_the_frames_it_has() {
    let pcm = test_signal(48_000 * 2);
    let file = small_page_file(&pcm, 5);
    let (whole, _) = decode_ogg_opus(&file).expect("whole decode");

    // Find where each page starts, to cut inside pages.
    let mut page_starts = Vec::new();
    let mut at = 0;
    while let Ok((page, len)) = ruopus::ogg::Page::parse(&file[at..]) {
        page_starts.push(at);
        at += len;
        let _ = page;
    }
    let audio_page = page_starts[4];
    let cut = audio_page + 40;
    let mut dec = OggOpusStreamDecoder::new(Cursor::new(&file[..cut])).expect("headers are whole");
    let mut out = Vec::new();
    let mut buf = vec![0.0f32; 700 * 2];
    let err = loop {
        match dec.read_frames(&mut buf) {
            Ok(0) => panic!("cut stream ended without an error"),
            Ok(n) => out.extend_from_slice(&buf[..n * 2]),
            Err(e) => break e,
        }
    };
    assert!(matches!(err, OggStreamError::Truncated), "got {err:?}");
    assert!(!out.is_empty());
    assert!(out == whole[..out.len()], "frames before the cut match the full decode");

    // Cut inside the header pages.
    assert!(matches!(
        OggOpusStreamDecoder::new(Cursor::new(&file[..page_starts[1] + 10])),
        Err(OggStreamError::Truncated)
    ));

    // Every cut point: never a panic, and a seekable stream stays usable.
    for cut in (0..file.len()).step_by(97) {
        if let Ok(mut dec) = OggOpusStreamDecoder::new(Cursor::new(&file[..cut])) {
            let _ = stream_decode(&mut dec, 512);
            let _ = dec.duration();
            let _ = dec.seek(4000);
            let _ = stream_decode(&mut dec, 512);
        }
    }
}

#[test]
fn bad_packet_is_a_packet_error() {
    let head = OpusHead::try_family0(1, 0, 48_000).unwrap();
    let mut writer = OggOpusWriter::new(&head, &OpusTags::default(), 1);
    // Code 3 with a frame count of zero is invalid (RFC 6716 §3.2.5).
    writer.try_push(&[0x0B, 0x00], true).unwrap();
    let file = writer.finish();
    assert!(decode_ogg_opus(&file).is_err());
    let mut dec = OggOpusStreamDecoder::new(file.as_slice()).expect("headers are fine");
    let mut buf = [0.0f32; 960];
    assert!(matches!(dec.read_frames(&mut buf), Err(OggStreamError::Packet(_))));
}

#[test]
fn not_an_opus_stream_is_a_container_error() {
    let garbage = vec![0xA5u8; 10_000];
    assert!(matches!(
        OggOpusStreamDecoder::new(garbage.as_slice()),
        Err(OggStreamError::Container(ruopus::ogg::OggOpusError::NoOpusStream))
    ));
    assert!(matches!(
        OggOpusStreamDecoder::new(&[][..]),
        Err(OggStreamError::Container(ruopus::ogg::OggOpusError::NoOpusStream))
    ));

    // A corrupt ID header with a valid page checksum.
    let mut head = OpusHead::try_family0(1, 0, 48_000).unwrap().to_bytes();
    head[9] = 0; // zero channels
    let mut file = Vec::new();
    let mut pages = PageWriter::new(4);
    pages.push(&mut file, &head, 0, false);
    pages.flush(&mut file);
    pages.push(&mut file, &OpusTags::default().to_bytes(), 0, true);
    assert!(matches!(
        OggOpusStreamDecoder::new(file.as_slice()),
        Err(OggStreamError::Container(ruopus::ogg::OggOpusError::InvalidIdHeader))
    ));
}

#[test]
fn corrupt_bytes_never_panic() {
    let pcm = test_signal(48_000);
    let file = small_page_file(&pcm, 4);
    let (whole, _) = decode_ogg_opus(&file).expect("whole decode");
    let mut seed = 0xC0FF_EE11u32;
    for _ in 0..60 {
        let mut bad = file.clone();
        for _ in 0..8 {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let at = (seed as usize >> 4) % bad.len();
            bad[at] ^= (seed >> 24) as u8 | 1;
        }
        let Ok(mut dec) = OggOpusStreamDecoder::new(Chunky::new(Cursor::new(bad.as_slice()))) else {
            continue;
        };
        // Pages with a bad checksum are skipped exactly as the whole-buffer
        // decoder skips them.
        let streamed = stream_decode(&mut dec, 900);
        if let (Ok(s), Ok((w, _))) = (&streamed, decode_ogg_opus(&bad)) {
            assert!(*s == w, "streamed and whole-buffer decodes of the same bad file differ");
        }
        let _ = dec.duration();
        for target in [0, 5000, 30_000] {
            if dec.seek(target).is_ok() {
                let _ = stream_decode(&mut dec, 900);
            }
        }
    }
    assert!(!whole.is_empty());
}
