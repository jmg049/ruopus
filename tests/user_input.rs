//! Public entry points return errors for bad arguments instead of panicking.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    reason = "tests may panic on failure"
)]

use ruopus::ogg::OggStreamError;
use ruopus::{ConfigError, MultistreamDecoder, OpusDecoder, OpusEncoder, PacketError, try_encode_ogg_opus};

fn tone(frames: usize, channels: usize) -> Vec<f32> {
    (0..frames * channels).map(|i| 0.4 * (i as f32 * 0.03).sin()).collect()
}

#[test]
fn try_encode_ogg_opus_rejects_bad_channel_counts() {
    for channels in [0, 3, 8] {
        let err = try_encode_ogg_opus(&tone(960, 1), channels, 64_000).unwrap_err();
        assert!(
            matches!(err, OggStreamError::InvalidInput(_)),
            "channels={channels}: {err:?}"
        );
    }
}

#[test]
fn try_encode_ogg_opus_rejects_partial_frames() {
    let err = try_encode_ogg_opus(&tone(960, 2)[..1919], 2, 64_000).unwrap_err();
    assert!(matches!(err, OggStreamError::InvalidInput(_)), "{err:?}");
}

#[test]
fn try_encode_ogg_opus_encodes_valid_input() {
    let pcm = tone(4800, 2);
    let file = try_encode_ogg_opus(&pcm, 2, 64_000).unwrap();
    let (out, head) = ruopus::decode_ogg_opus(&file).unwrap();
    assert_eq!(head.channel_count, 2);
    assert_eq!(out.len(), pcm.len());
}

#[test]
fn encoder_try_new_rejects_bad_channel_counts() {
    for channels in [0, 3] {
        assert_eq!(OpusEncoder::try_new(channels).err(), Some(ConfigError::InvalidChannels));
    }
    assert_eq!(OpusEncoder::try_new(2).unwrap().channels(), 2);
}

/// A bitrate target with a byte budget too small for the frame used to
/// reach a `clamp` whose minimum was above its maximum.
#[test]
fn small_budgets_with_a_bitrate_do_not_panic() {
    for channels in [1, 2] {
        for spf in [120, 240, 480, 960] {
            for max_bytes in [3, 4, 10, 19] {
                let pcm = tone(spf, channels);
                let mut enc = OpusEncoder::try_new(channels).unwrap();
                enc.set_bitrate(Some(64_000));
                for _ in 0..3 {
                    let _ = enc.encode(&pcm, max_bytes);
                    let _ = enc.encode_auto(&pcm, max_bytes);
                    let _ = enc.encode_hybrid(&pcm, max_bytes);
                    let _ = enc.encode_silk(&pcm, max_bytes);
                }
            }
        }
    }
}

#[test]
fn decoder_try_with_rate_rejects_bad_arguments() {
    assert_eq!(
        OpusDecoder::try_with_rate(48_000, 3).err(),
        Some(ConfigError::InvalidChannels)
    );
    assert_eq!(
        OpusDecoder::try_with_rate(48_000, 0).err(),
        Some(ConfigError::InvalidChannels)
    );
    assert_eq!(
        OpusDecoder::try_with_rate(44_100, 1).err(),
        Some(ConfigError::InvalidSampleRate)
    );
    assert!(OpusDecoder::try_with_rate(16_000, 2).is_ok());
}

#[test]
fn multistream_try_with_rate_rejects_bad_layouts() {
    assert_eq!(
        MultistreamDecoder::try_with_rate(48_000, 0, 0, &[0]).err(),
        Some(ConfigError::InvalidMapping)
    );
    assert_eq!(
        MultistreamDecoder::try_with_rate(48_000, 1, 2, &[0]).err(),
        Some(ConfigError::InvalidMapping)
    );
    assert_eq!(
        MultistreamDecoder::try_with_rate(48_000, 1, 0, &[1]).err(),
        Some(ConfigError::InvalidMapping)
    );
    assert_eq!(
        MultistreamDecoder::try_with_rate(44_100, 1, 0, &[0]).err(),
        Some(ConfigError::InvalidSampleRate)
    );
    assert_eq!(
        MultistreamDecoder::try_with_rate(48_000, 2, 1, &[0, 1, 2])
            .unwrap()
            .channels(),
        3
    );
}

/// A decoder that has just decoded a 20 ms CELT packet at `rate`.
fn decoder_after_celt(rate: u32) -> (OpusDecoder, Vec<u8>) {
    let mut enc = OpusEncoder::try_new(1).unwrap();
    let packet = enc.encode(&tone(960, 1), 200).unwrap();
    let mut dec = OpusDecoder::try_with_rate(rate, 1).unwrap();
    dec.decode_packet(&packet).unwrap();
    (dec, packet)
}

#[test]
fn try_decode_lost_rejects_sizes_that_are_not_whole_2_5_ms_steps() {
    for (rate, frame_size) in [(48_000, 1), (48_000, 100), (48_000, 1000), (16_000, 7), (8_000, 121)] {
        let (mut dec, _) = decoder_after_celt(rate);
        assert_eq!(
            dec.try_decode_lost(frame_size).unwrap_err(),
            PacketError::InvalidFrameSize,
            "rate={rate} frame_size={frame_size}"
        );
    }
}

#[test]
fn try_decode_lost_rejects_sizes_over_120_ms() {
    let (mut dec, _) = decoder_after_celt(48_000);
    assert_eq!(
        dec.try_decode_lost(5760 + 120).unwrap_err(),
        PacketError::InvalidFrameSize
    );
}

#[test]
fn try_decode_lost_conceals_valid_sizes() {
    for (rate, frame_size) in [
        (48_000, 0),
        (48_000, 120),
        (48_000, 960),
        (48_000, 5760),
        (8_000, 20),
        (16_000, 320),
    ] {
        let (mut dec, _) = decoder_after_celt(rate);
        assert_eq!(
            dec.try_decode_lost(frame_size).unwrap().len(),
            frame_size,
            "rate={rate}"
        );
    }
}

#[test]
fn decode_fec_rejects_bad_frame_sizes() {
    for frame_size in [1, 100, 961] {
        let (mut dec, packet) = decoder_after_celt(48_000);
        assert_eq!(
            dec.decode_fec(&packet, frame_size).unwrap_err(),
            PacketError::InvalidFrameSize,
            "frame_size={frame_size}"
        );
    }
}

#[test]
fn try_set_force_channels_rejects_bad_counts() {
    let mut enc = OpusEncoder::try_new(2).unwrap();
    for bad in [0, 3, 255] {
        assert_eq!(enc.try_set_force_channels(Some(bad)), Err(ConfigError::InvalidChannels));
    }
    // A rejected value leaves the setting alone.
    assert_eq!(enc.force_channels(), None);
    enc.try_set_force_channels(Some(1)).unwrap();
    assert_eq!(enc.force_channels(), Some(1));
    enc.try_set_force_channels(None).unwrap();
    assert_eq!(enc.force_channels(), None);
}

#[test]
fn opus_head_try_family0_rejects_bad_counts() {
    for bad in [0, 3, 8] {
        assert_eq!(
            ruopus::ogg::OpusHead::try_family0(bad, 312, 48_000).err(),
            Some(ConfigError::InvalidChannels)
        );
    }
    let head = ruopus::ogg::OpusHead::try_family0(2, 312, 48_000).unwrap();
    assert_eq!((head.channel_count, head.pre_skip), (2, 312));
}

#[test]
fn toc_try_from_parts_rejects_out_of_range_fields() {
    assert_eq!(ruopus::Toc::try_from_parts(32, false, 0), Err(ConfigError::InvalidToc));
    assert_eq!(ruopus::Toc::try_from_parts(0, false, 4), Err(ConfigError::InvalidToc));
    let toc = ruopus::Toc::try_from_parts(31, true, 3).unwrap();
    assert_eq!((toc.config(), toc.stereo(), toc.byte() & 3), (31, true, 3));
}

/// One 20 ms SILK frame at 16 kHz.
const SILK_FRAME: usize = 320;

fn silk_pcm(len: usize) -> Vec<i16> {
    (0..len).map(|i| ((i as f32 * 0.05).sin() * 8000.0) as i16).collect()
}

#[test]
fn silk_encoder_try_encode_rejects_bad_lengths() {
    use ruopus::{EncodeError, SilkEncoder};
    // Empty, not whole frames, and more than three 20 ms frames (60 ms is the
    // longest SILK packet).
    for len in [0, SILK_FRAME - 1, SILK_FRAME * 4, SILK_FRAME * 10] {
        let mut enc = SilkEncoder::try_new(16, 4).unwrap();
        enc.set_inband_fec(true);
        assert_eq!(
            enc.try_encode(&silk_pcm(len)),
            Err(EncodeError::InvalidFrameSize),
            "len={len}"
        );
        assert_eq!(
            enc.try_encode_capped(&silk_pcm(len), 200),
            Err(EncodeError::InvalidFrameSize),
            "len={len}"
        );
        let mut rc = ruopus::RangeEncoder::new(1275);
        assert_eq!(
            enc.try_encode_into(&mut rc, &silk_pcm(len), None),
            Err(EncodeError::InvalidFrameSize),
            "len={len}"
        );
    }
    // A 10 ms packet holds one frame.
    let mut enc = SilkEncoder::try_new(16, 2).unwrap();
    assert_eq!(enc.try_encode(&silk_pcm(320)), Err(EncodeError::InvalidFrameSize));
    assert!(enc.try_encode(&silk_pcm(160)).is_ok());

    let mut enc = SilkEncoder::try_new(16, 4).unwrap();
    for frames in 1..=3 {
        assert!(
            enc.try_encode(&silk_pcm(SILK_FRAME * frames)).is_ok(),
            "frames={frames}"
        );
    }
    assert!(enc.try_encode_capped(&silk_pcm(SILK_FRAME), 200).is_ok());
}

#[test]
fn silk_stereo_encoder_try_encode_rejects_bad_lengths() {
    use ruopus::{EncodeError, SilkStereoEncoder};
    let mut enc = SilkStereoEncoder::try_new(16, 4).unwrap();
    enc.set_inband_fec(true);
    let one = silk_pcm(SILK_FRAME);
    let two = silk_pcm(SILK_FRAME * 2);
    assert_eq!(enc.try_encode(&one, &two), Err(EncodeError::InvalidFrameSize));
    for len in [0, SILK_FRAME + 1, SILK_FRAME * 4] {
        let x = silk_pcm(len);
        assert_eq!(enc.try_encode(&x, &x), Err(EncodeError::InvalidFrameSize), "len={len}");
        let mut rc = ruopus::RangeEncoder::new(1275);
        assert_eq!(
            enc.try_encode_into(&mut rc, &x, &x, None),
            Err(EncodeError::InvalidFrameSize),
            "len={len}"
        );
    }
    assert!(enc.try_encode(&two, &two).is_ok());
}

#[test]
fn ogg_opus_writer_rejects_packets_after_the_last() {
    use ruopus::ogg::{OggOpusError, OggOpusWriter, OpusHead, OpusTags};
    // A 20 ms CELT packet.
    let packet = [0xF8u8, 0x00, 0x00];
    let head = OpusHead::try_family0(1, 0, 48_000).unwrap();
    let mut closed = OggOpusWriter::new(&head, &OpusTags::default(), 1);
    closed.try_push(&packet, true).unwrap();
    assert_eq!(closed.try_push(&packet, false), Err(OggOpusError::StreamFinished));
    assert_eq!(closed.try_push(&packet, true), Err(OggOpusError::StreamFinished));
    assert_eq!(closed.push_final(&packet, 960), Err(OggOpusError::StreamFinished));

    let mut reference = OggOpusWriter::new(&head, &OpusTags::default(), 1);
    reference.try_push(&packet, true).unwrap();
    // Nothing was written after the end-of-stream page.
    assert_eq!(closed.finish(), reference.finish());

    let mut trimmed = OggOpusWriter::new(&head, &OpusTags::default(), 1);
    trimmed.push_final(&packet, 500).unwrap();
    assert_eq!(trimmed.try_push(&packet, false), Err(OggOpusError::StreamFinished));
}

#[test]
fn silk_encoder_try_new_rejects_bad_settings() {
    use ruopus::{ConfigError, SilkEncoder, SilkStereoEncoder};
    for (fs_khz, nb_subfr) in [
        (24, 4),
        (48, 4),
        (0, 4),
        (-8, 4),
        (i32::MIN, 4),
        (16, 0),
        (16, 1),
        (16, 3),
        (16, 6),
    ] {
        assert_eq!(
            SilkEncoder::try_new(fs_khz, nb_subfr).err(),
            Some(ConfigError::InvalidSilkConfig),
            "fs_khz={fs_khz} nb_subfr={nb_subfr}"
        );
        assert_eq!(
            SilkStereoEncoder::try_new(fs_khz, nb_subfr).err(),
            Some(ConfigError::InvalidSilkConfig),
            "fs_khz={fs_khz} nb_subfr={nb_subfr}"
        );
    }
    for fs_khz in [8, 12, 16] {
        for nb_subfr in [2, 4] {
            let len = nb_subfr * 5 * fs_khz as usize;
            let mut enc = SilkEncoder::try_new(fs_khz, nb_subfr).unwrap();
            assert!(
                enc.try_encode(&silk_pcm(len)).is_ok(),
                "fs_khz={fs_khz} nb_subfr={nb_subfr}"
            );
            let mut enc = SilkStereoEncoder::try_new(fs_khz, nb_subfr).unwrap();
            let x = silk_pcm(len);
            assert!(enc.try_encode(&x, &x).is_ok(), "fs_khz={fs_khz} nb_subfr={nb_subfr}");
        }
    }
}

fn silk_ctl(channels_internal: usize) -> ruopus::silk::api::DecControl {
    ruopus::silk::api::DecControl {
        channels_internal,
        channels_api: 2,
        internal_sample_rate: 16_000,
        api_sample_rate: 48_000,
        payload_size_ms: 40,
    }
}

#[test]
fn silk_decoder_rejects_bad_controls() {
    use ruopus::silk::api::{DecControl, SilkDecoder};
    let good = silk_ctl(1);
    let bad = [
        DecControl {
            channels_internal: 3,
            ..good
        },
        DecControl {
            channels_api: 0,
            ..good
        },
        DecControl {
            internal_sample_rate: 48_000,
            ..good
        },
        DecControl {
            api_sample_rate: 44_100,
            ..good
        },
        DecControl {
            payload_size_ms: 30,
            ..good
        },
    ];
    let payload = [0x55u8; 40];
    for ctl in bad {
        let mut dec = SilkDecoder::new();
        let mut out = Vec::new();
        let mut rd = ruopus::RangeDecoder::new(&payload);
        assert_eq!(
            dec.try_decode(&mut rd, &ctl, true, &mut out),
            Err(ConfigError::InvalidSilkDecControl),
            "{ctl:?}"
        );
        assert_eq!(
            dec.try_decode_fec(&mut rd, &ctl, true, &mut out),
            Err(ConfigError::InvalidSilkDecControl),
            "{ctl:?}"
        );
        assert_eq!(
            dec.try_decode_lost(&ctl, &mut out),
            Err(ConfigError::InvalidSilkDecControl),
            "{ctl:?}"
        );
        assert!(out.is_empty(), "{ctl:?}");
    }
}

#[test]
fn silk_decoder_rejects_a_second_channel_within_a_packet() {
    use ruopus::silk::api::SilkDecoder;
    let payload = [0x55u8; 40];
    let mut rd = ruopus::RangeDecoder::new(&payload);
    let mut dec = SilkDecoder::new();
    let mut out = Vec::new();
    // First 20 ms frame of a 40 ms mono packet, then a stereo second frame.
    dec.try_decode(&mut rd, &silk_ctl(1), true, &mut out).unwrap();
    assert_eq!(
        dec.try_decode(&mut rd, &silk_ctl(2), false, &mut out),
        Err(ConfigError::InvalidSilkDecControl)
    );
}

#[test]
fn silk_decoder_conceals_before_any_packet() {
    use ruopus::silk::api::SilkDecoder;
    let mut dec = SilkDecoder::new();
    let mut out = Vec::new();
    let ctl = ruopus::silk::api::DecControl {
        payload_size_ms: 20,
        ..silk_ctl(2)
    };
    dec.try_decode_lost(&ctl, &mut out).unwrap();
    assert_eq!(out.len(), 960 * 2);
}

#[test]
fn celt_encoder_rejects_bad_arguments() {
    use ruopus::EncodeError;
    use ruopus::celt::encoder::CeltEncoder;
    assert_eq!(
        CeltEncoder::try_with_channels(3).err(),
        Some(ConfigError::InvalidChannels)
    );
    let mut enc = CeltEncoder::try_with_channels(2).unwrap();
    let frame = tone(960, 2);
    assert_eq!(
        enc.try_encode_frame(&frame[..1000], 100),
        Err(EncodeError::InvalidFrameSize)
    );
    assert_eq!(
        enc.try_encode_frame(&frame[..1001], 100),
        Err(EncodeError::InvalidFrameSize)
    );
    assert_eq!(enc.try_encode_frame(&frame, 1), Err(EncodeError::InvalidBudget));
    assert_eq!(enc.try_encode_frame(&frame, 1276), Err(EncodeError::InvalidBudget));
    for end in [0, 22] {
        assert_eq!(
            enc.try_encode_frame_bw(&frame, 100, end),
            Err(EncodeError::InvalidBandRange)
        );
    }
    // A failed call leaves the state as it was: the next frame matches a
    // fresh encoder's.
    let mut fresh = CeltEncoder::try_with_channels(2).unwrap();
    assert_eq!(
        enc.try_encode_frame(&frame, 100).unwrap(),
        fresh.try_encode_frame(&frame, 100).unwrap()
    );
}

#[test]
fn celt_decoder_rejects_bad_arguments() {
    use ruopus::celt::decoder::CeltDecoder;
    assert_eq!(
        CeltDecoder::try_with_rate(0, 48_000).err(),
        Some(ConfigError::InvalidChannels)
    );
    assert_eq!(
        CeltDecoder::try_with_rate(1, 44_100).err(),
        Some(ConfigError::InvalidSampleRate)
    );
    let mut dec = CeltDecoder::try_with_rate(1, 48_000).unwrap();
    let data = [0x12u8; 50];
    let mut rd = ruopus::RangeDecoder::new(&data);
    assert_eq!(
        dec.try_decode_frame(&mut rd, data.len(), 100, 1, 0, 21),
        Err(PacketError::InvalidFrameSize)
    );
    assert_eq!(dec.try_decode_lost(100, 0, 21), Err(PacketError::InvalidFrameSize));
    assert_eq!(dec.try_decode_lost(960, 0, 21).unwrap().len(), 960);
}

#[test]
fn range_encoder_try_shrink_rejects_bad_sizes() {
    let mut enc = ruopus::RangeEncoder::new(40);
    for i in 0..200 {
        enc.encode_bit_logp(i % 3 == 0, 1);
    }
    // About 25 bytes are written. Larger than the buffer, then smaller than
    // what is written.
    assert_eq!(enc.try_shrink(41), Err(ruopus::RangeEncoderError));
    assert_eq!(enc.try_shrink(2), Err(ruopus::RangeEncoderError));
    assert_eq!(enc.try_shrink(32), Ok(()));
    assert_eq!(enc.finalize().unwrap().len(), 32);
}

#[test]
fn range_decoder_try_shrink_storage_rejects_bad_lengths() {
    let data = [0x5Au8; 16];
    let mut dec = ruopus::RangeDecoder::new(&data);
    assert_eq!(dec.try_shrink_storage(17), Err(ruopus::RangeDecoderError));
    assert_eq!(dec.try_shrink_storage(8), Ok(()));
    let _ = dec.decode_raw_bits(4);
    assert_eq!(dec.try_shrink_storage(4), Err(ruopus::RangeDecoderError));
}
