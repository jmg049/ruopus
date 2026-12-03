//! Streaming Ogg Opus encoding: PCM in, a complete Ogg Opus file out to any
//! [`Write`].

use std::io::Write;
use std::vec::Vec;

use super::opus::{OpusHead, OpusTags};
use super::stream::{OggOpusStreamWriter, OggStreamError};
use crate::{Bandwidth, OpusEncoder};

/// Packet length in 48 kHz samples: 20 ms.
const FRAME_48K: u64 = 960;

/// Settings for [`OggOpusStreamEncoder`].
///
/// ```
/// use ruopus::ogg::OggOpusEncodeOptions;
///
/// let options = OggOpusEncodeOptions {
///     bitrate: 96_000,
///     ..OggOpusEncodeOptions::default()
/// };
/// assert_eq!(options.serial, 1);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OggOpusEncodeOptions {
    /// Target bit rate in bits/s. Above 40 000 the encoder codes CELT, at or
    /// below it hybrid (see [`OpusEncoder::encode_auto`]).
    pub bitrate: u32,
    /// The comment header: vendor string and `TAG=value` comments.
    pub tags: OpusTags,
    /// Serial number of the Ogg logical bitstream.
    pub serial: u32,
    /// Sample rate of the PCM given to the encoder, in Hz: 48 000, 24 000,
    /// 16 000, 12 000 or 8 000. It is also written to `OpusHead`. Below
    /// 48 kHz the input is coded at its own rate, with the audio bandwidth
    /// capped at what that rate can carry (see
    /// [`OpusEncoder::try_with_rate`]). Pre-skip and granule positions are in
    /// 48 kHz samples whatever the input rate, as RFC 7845 requires.
    pub input_sample_rate: u32,
}

impl Default for OggOpusEncodeOptions {
    /// 64 kb/s, vendor `ruopus` with no comments, serial 1, input rate
    /// 48 000 Hz.
    fn default() -> Self {
        OggOpusEncodeOptions {
            bitrate: 64_000,
            tags: OpusTags {
                vendor: b"ruopus".to_vec(),
                comments: Vec::new(),
            },
            serial: 1,
            input_sample_rate: 48_000,
        }
    }
}

/// The pre-skip, in 48 kHz samples, for the mode [`OpusEncoder::encode_auto`]
/// picks at `bitrate` for input at `fs_hz` with the widest bandwidth that rate
/// carries.
///
/// At 24 and 48 kHz the encoder codes hybrid at or below 40 kb/s (pre-skip
/// 69) and CELT above (120, the CELT window overlap). At 16 kHz and below it
/// codes SILK at or below 24 kb/s and CELT above. The SILK delay depends on
/// its internal rate, which the input rate fixes here: measured at the
/// 48 kHz output, it is 70 samples for narrowband (8 kHz input), 67 for
/// mediumband (12 kHz) and 68 for wideband (16 kHz), the same as for 48 kHz
/// input at those bandwidths.
pub(crate) const fn pre_skip_for(bitrate: u32, fs_hz: u32) -> u16 {
    if fs_hz >= 24_000 {
        return if bitrate > 40_000 { 120 } else { 69 };
    }
    if bitrate > 24_000 {
        return 120;
    }
    match fs_hz {
        8_000 => 70,
        12_000 => 67,
        _ => 68,
    }
}

/// Encodes PCM at 48, 24, 16, 12 or 8 kHz, given a piece at a time, into an
/// Ogg Opus file written to any [`Write`] (RFC 7845).
///
/// [`new`](Self::new) writes the two header pages. [`write`](Self::write)
/// takes interleaved `f32` samples in `[-1, 1]` in pieces of any length,
/// codes each full 20 ms frame as one fullband packet, and writes each page
/// as soon as it is full. [`finish`](Self::finish) codes the rest, adds
/// enough silence to cover the encoder delay, and writes the last page.
///
/// The file decodes back to exactly the number of frames written: pre-skip
/// removes the encoder delay at the start, and the last page's granule
/// position trims the padding at the end. A decoder at 48 kHz returns
/// `48 000 / input_sample_rate` times as many frames as were written.
///
/// Dropping the encoder without calling [`finish`](Self::finish) leaves the
/// file without its last frames and its end-of-stream page.
///
/// ```
/// use ruopus::ogg::{OggOpusEncodeOptions, OggOpusStreamEncoder};
///
/// let mut enc = OggOpusStreamEncoder::new(Vec::new(), 2, &OggOpusEncodeOptions::default())?;
/// let chunk = vec![0.0f32; 2 * 500]; // 500 stereo frames
/// for _ in 0..10 {
///     enc.write(&chunk)?;
/// }
/// let file: Vec<u8> = enc.finish()?;
/// let (pcm, _) = ruopus::decode_ogg_opus(&file)?;
/// assert_eq!(pcm.len(), 2 * 5000);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct OggOpusStreamEncoder<W: Write> {
    writer: OggOpusStreamWriter<W>,
    encoder: OpusEncoder,
    head: OpusHead,
    channels: usize,
    /// Samples per channel in a 20 ms frame at the input rate.
    frame_len: usize,
    /// 48 kHz over the input rate.
    upsample: u64,
    /// Interleaved samples of the frame being filled.
    frame: Vec<f32>,
    /// Frames passed to `write` so far.
    frames_in: u64,
    /// Packets written so far.
    packets: u64,
}

impl<W: Write> core::fmt::Debug for OggOpusStreamEncoder<W> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OggOpusStreamEncoder")
            .field("head", &self.head)
            .field("frames_written", &self.frames_in)
            .finish_non_exhaustive()
    }
}

impl<W: Write> OggOpusStreamEncoder<W> {
    /// Sets up an encoder for `channels` (1 or 2) and writes the header
    /// pages to `writer`.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::InvalidInput`] when `channels` is not 1 or 2, or
    /// `options.input_sample_rate` is not 48 000, 24 000, 16 000, 12 000 or
    /// 8 000; [`OggStreamError::Io`] when writing fails.
    pub fn new(writer: W, channels: usize, options: &OggOpusEncodeOptions) -> Result<Self, OggStreamError> {
        let fs_hz = options.input_sample_rate;
        let mut encoder = OpusEncoder::try_with_rate(fs_hz, channels).map_err(|e| match e {
            crate::ConfigError::InvalidSampleRate => {
                OggStreamError::InvalidInput("input_sample_rate must be 48000, 24000, 16000, 12000 or 8000")
            },
            _ => OggStreamError::InvalidInput("channels must be 1 or 2"),
        })?;
        // The widest bandwidth the input rate carries.
        encoder.set_bandwidth(Bandwidth::FullBand);
        encoder.set_bitrate(Some(options.bitrate));
        let head = OpusHead::try_family0(channels as u8, pre_skip_for(options.bitrate, fs_hz), fs_hz)
            .map_err(|_| OggStreamError::InvalidInput("channels must be 1 or 2"))?;
        let writer = OggOpusStreamWriter::new(writer, &head, &options.tags, options.serial)?;
        let frame_len = fs_hz as usize / 50;
        Ok(OggOpusStreamEncoder {
            writer,
            encoder,
            head,
            channels,
            frame_len,
            upsample: u64::from(48_000 / fs_hz),
            frame: Vec::with_capacity(frame_len * channels),
            frames_in: 0,
            packets: 0,
        })
    }

    /// The identification header written at the start of the file.
    #[must_use]
    pub const fn head(&self) -> &OpusHead {
        &self.head
    }

    /// The number of interleaved channels.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// The number of frames passed to [`write`](Self::write) so far, at the
    /// input rate.
    #[must_use]
    pub const fn frames_written(&self) -> u64 {
        self.frames_in
    }

    /// The underlying writer.
    #[must_use]
    pub const fn get_ref(&self) -> &W {
        self.writer.get_ref()
    }

    /// The underlying writer, for changes that do not write to it, such as
    /// a setting on a socket. Bytes written through it land between pages
    /// and break the file.
    pub const fn get_mut(&mut self) -> &mut W {
        self.writer.get_mut()
    }

    /// Writes every finished page, then flushes the underlying writer.
    ///
    /// After a flush, the underlying writer holds the start of the final
    /// file, ending on a page boundary. Two things stay buffered until more
    /// audio arrives or [`finish`](Self::finish) is called:
    ///
    /// - the page being filled, up to about one second of coded audio. Pages end once they hold about one second (RFC
    ///   7845 §6); a flush does not end one early, so the pages are the same whether or not flushes are made.
    /// - the samples of an incomplete 20 ms frame. Coding them now would need padding, and only the last page can trim
    ///   padding.
    ///
    /// Pages are written as soon as they fill, so a flush only has page
    /// bytes to write when an earlier write failed partway; it writes the
    /// rest, with no byte repeated or lost.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Io`] when writing or flushing fails.
    pub fn flush(&mut self) -> Result<(), OggStreamError> {
        Ok(self.writer.flush()?)
    }

    /// Takes interleaved samples at the input rate, `channels()` per frame.
    /// Each full 20 ms frame is coded and written; the rest waits for the
    /// next call or for [`finish`](Self::finish).
    ///
    /// # Errors
    ///
    /// [`OggStreamError::InvalidInput`] when `pcm.len()` is not a multiple of
    /// `channels()` (nothing is taken then); [`OggStreamError::Encode`] when
    /// a frame cannot be coded; [`OggStreamError::Io`] when writing fails.
    pub fn write(&mut self, pcm: &[f32]) -> Result<(), OggStreamError> {
        if pcm.len() % self.channels != 0 {
            return Err(OggStreamError::InvalidInput(
                "PCM length must be a whole number of frames",
            ));
        }
        let full = self.frame_len * self.channels;
        let mut rest = pcm;
        while !rest.is_empty() {
            let take = rest.len().min(full - self.frame.len());
            self.frame.extend_from_slice(&rest[..take]);
            rest = &rest[take..];
            if self.frame.len() == full {
                let packet = self.encode_frame()?;
                self.writer.push(&packet, false)?;
            }
        }
        self.frames_in += (pcm.len() / self.channels) as u64;
        Ok(())
    }

    /// Codes the remaining samples, pads with silence to cover the encoder
    /// delay, writes the last page with the end-of-stream flag and the
    /// granule position that trims the padding, flushes, and returns the
    /// writer.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Encode`] when a frame cannot be coded;
    /// [`OggStreamError::Io`] when writing or flushing fails.
    pub fn finish(mut self) -> Result<W, OggStreamError> {
        if self.frames_in > 0 {
            // The decoder drops the first `pre_skip` samples, so the packets
            // must decode to at least `pre_skip + frames_in` samples, counted
            // at 48 kHz.
            let end = self.frames_in * self.upsample + u64::from(self.head.pre_skip);
            let needed = end.div_ceil(FRAME_48K);
            let full = self.frame_len * self.channels;
            while self.packets < needed {
                self.frame.resize(full, 0.0);
                let packet = self.encode_frame()?;
                if self.packets == needed {
                    self.writer.push_final(&packet, end)?;
                } else {
                    self.writer.push(&packet, false)?;
                }
            }
        }
        Ok(self.writer.finish()?)
    }

    /// Codes the full frame buffer as one packet and empties it.
    fn encode_frame(&mut self) -> Result<Vec<u8>, OggStreamError> {
        let packet = self
            .encoder
            .encode_auto(&self.frame, 1275)
            .map_err(OggStreamError::Encode)?;
        self.frame.clear();
        self.packets += 1;
        Ok(packet)
    }
}
