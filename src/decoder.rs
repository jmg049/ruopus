//! The Opus decoder (RFC 6716 §4): TOC
//! dispatch over the SILK and CELT decoders, hybrid operation, embedded
//! redundancy, and mode-transition smoothing.
//!
//! Output is 48 kHz interleaved f32 (the float build's native form);
//! [`OpusDecoder::decode_packet_i16`] converts to s16. Packet-loss concealment
//! is implemented for SILK, CELT and hybrid (see [`OpusDecoder::try_decode_lost`]);
//! the one part still missing is the brief inter-mode concealment cross-fade, so
//! a SILK/CELT mode switch across a lost packet fades from silence over 2.5 ms
//! at the boundary, which never affects the entropy stream.

use alloc::vec;
use alloc::vec::Vec;

use crate::celt::decoder::CeltDecoder;
use crate::celt::tables::WINDOW120;
#[cfg(not(feature = "std"))]
use crate::float::FloatExt;
use crate::packet::{Bandwidth, Mode, Packet, PacketError};
use crate::range::RangeDecoder;
use crate::silk::api::{DecControl, SilkDecoder};

/// Frame sizes at 48 kHz.
const F2_5: usize = 120;
const F5: usize = 240;
const F20: usize = 960;

/// The CELT end band per bandwidth.
const fn end_band(bw: Bandwidth) -> usize {
    match bw {
        Bandwidth::NarrowBand => 13,
        Bandwidth::MediumBand | Bandwidth::WideBand => 17,
        Bandwidth::SuperWideBand => 19,
        Bandwidth::FullBand => 21,
    }
}

/// `smooth_fade`: crossfade `in1` → `in2` over 2.5 ms using the squared
/// CELT window.
fn smooth_fade(in1: &[f32], in2: &[f32], out: &mut [f32], overlap: usize, channels: usize, inc: usize) {
    for c in 0..channels {
        for i in 0..overlap {
            let w = WINDOW120[i * inc] * WINDOW120[i * inc];
            out[i * channels + c] = w * in2[i * channels + c] + (1.0 - w) * in1[i * channels + c];
        }
    }
}

/// The Opus decoder for one stream at 48 kHz output.
pub struct OpusDecoder {
    channels: usize,
    /// Output rate in Hz (48/24/16/12/8 kHz).
    fs: u32,
    /// 48000 / fs.
    ds: usize,
    silk: SilkDecoder,
    celt: CeltDecoder,
    stream_channels: usize,
    prev_mode: Option<Mode>,
    prev_redundancy: bool,
    /// The CELT end band of the previous frame (for concealment).
    prev_end: usize,
    /// Frame duration of the last good packet, capping each concealment
    /// chunk.
    last_frame_size: usize,
    /// The SILK control of the last good SILK/hybrid packet, reused for
    /// concealment.
    last_silk_ctl: Option<DecControl>,
    /// The range state of the most recent packet: main coder XOR redundant
    /// coder.
    final_range: u32,
}

/// Why a setting or argument was rejected: a decoder or encoder setting, or
/// a field of a header or TOC byte being built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// The channel count is not 1 or 2.
    InvalidChannels,
    /// The sample rate is not 48, 24, 16, 12 or 8 kHz.
    InvalidSampleRate,
    /// A multistream layout breaks the RFC 7845 §5.1.1 limits: no streams,
    /// more coupled streams than streams, more than 255 decoded channels, or
    /// a mapping entry that is neither 255 nor a decoded channel index.
    InvalidMapping,
    /// A TOC field is out of range: the configuration is over 31 or the
    /// frame count code is over 3.
    InvalidToc,
    /// A SILK encoder setting is out of range: the internal rate is not 8,
    /// 12 or 16 kHz, or the subframe count is not 2 (10 ms) or 4 (20 ms).
    InvalidSilkConfig,
    /// A SILK decoder control is out of range: a channel count is not 1 or
    /// 2, the internal rate is not 8, 12 or 16 kHz, the output rate is not
    /// one of the five Opus rates, or the packet duration is not 10, 20, 40
    /// or 60 ms. Also returned when the controls ask for a second coded
    /// channel in the middle of a packet.
    InvalidSilkDecControl,
}

impl core::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            ConfigError::InvalidChannels => "channel count must be 1 or 2",
            ConfigError::InvalidSampleRate => "sample rate must be 48000, 24000, 16000, 12000 or 8000 Hz",
            ConfigError::InvalidMapping => "invalid multistream layout",
            ConfigError::InvalidToc => "TOC configuration must be 0..=31 and frame count code 0..=3",
            ConfigError::InvalidSilkConfig => {
                "SILK internal rate must be 8, 12 or 16 kHz and subframe count 2 (10 ms) or 4 (20 ms)"
            },
            ConfigError::InvalidSilkDecControl => "SILK decoder controls are out of range or changed within a packet",
        })
    }
}

#[cfg(feature = "std")]
impl std::error::Error for ConfigError {}

/// Whether `fs_hz` is one of the five Opus output rates.
pub(crate) const fn is_opus_rate(fs_hz: u32) -> bool {
    matches!(fs_hz, 48_000 | 24_000 | 16_000 | 12_000 | 8_000)
}

/// The longest concealment request, in 48 kHz samples: 120 ms, the longest
/// Opus packet.
const MAX_LOST_48K: usize = 5760;

impl OpusDecoder {
    /// Creates a decoder producing `channels` (1 or 2) at `fs_hz`
    /// (48/24/16/12/8 kHz).
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidChannels`] unless `channels` is 1 or 2;
    /// [`ConfigError::InvalidSampleRate`] for any other rate.
    pub fn try_with_rate(fs_hz: u32, channels: usize) -> Result<Self, ConfigError> {
        if channels != 1 && channels != 2 {
            return Err(ConfigError::InvalidChannels);
        }
        if !is_opus_rate(fs_hz) {
            return Err(ConfigError::InvalidSampleRate);
        }
        Ok(OpusDecoder {
            channels,
            fs: fs_hz,
            ds: (48_000 / fs_hz) as usize,
            silk: SilkDecoder::new(),
            celt: CeltDecoder::try_with_rate(channels, fs_hz)?,
            stream_channels: channels,
            prev_mode: None,
            prev_redundancy: false,
            prev_end: 21,
            last_frame_size: 120,
            last_silk_ctl: None,
            final_range: 0,
        })
    }

    /// The bit-exactness oracle.
    #[must_use]
    pub const fn final_range(&self) -> u32 {
        self.final_range
    }

    /// Decodes one Opus packet to interleaved 48 kHz f32
    /// (`channels * duration` samples).
    ///
    /// # Errors
    ///
    /// Returns the packet-layer error for malformed packets.
    pub fn decode_packet(&mut self, data: &[u8]) -> Result<Vec<f32>, PacketError> {
        // Payloads of 0 or 1 bytes (TOC only) signal DTX: conceal one
        // frame of the last good packet's duration (comfort noise after
        // the concealment fades out).
        if data.len() <= 1 {
            return self.conceal(self.last_frame_size / self.ds);
        }
        let packet = Packet::parse(data)?;
        self.decode_parsed(&packet)
    }

    /// Decodes an already-parsed packet (the multistream layer parses
    /// self-delimited packets itself).
    ///
    /// # Errors
    ///
    /// [`PacketError::InvalidFrameSize`] if a CELT frame size taken from the
    /// TOC is not one CELT codes. Every valid TOC gives one, so this does not
    /// happen in practice.
    pub(crate) fn decode_parsed(&mut self, packet: &Packet) -> Result<Vec<f32>, PacketError> {
        let toc = packet.toc();
        self.stream_channels = usize::from(toc.channels());

        let mut out = Vec::new();
        for frame in packet.frames() {
            let pcm = self.decode_frame(
                frame,
                toc.mode(),
                toc.bandwidth(),
                toc.frame_size().samples_per_channel_48k(),
            )?;
            out.extend_from_slice(&pcm);
        }
        Ok(out)
    }

    /// Like [`decode_packet`](Self::decode_packet) but converting to s16
    /// (scale, saturate, round ties to even).
    ///
    /// # Errors
    ///
    /// Returns the packet-layer error for malformed packets.
    pub fn decode_packet_i16(&mut self, data: &[u8]) -> Result<Vec<i16>, PacketError> {
        Ok(self
            .decode_packet(data)?
            .into_iter()
            .map(|x| (x * 32768.0).clamp(-32768.0, 32767.0).round_ties_even() as i16)
            .collect())
    }

    /// Conceals one lost packet of `frame_size` samples per channel at the
    /// output rate. CELT concealment extrapolates the last pitch period; SILK
    /// and hybrid concealment extrapolate the previous frame's LTP/LPC model
    /// over a decaying excitation. The final range of a concealed packet is 0.
    ///
    /// # Errors
    ///
    /// [`PacketError::InvalidFrameSize`] unless `frame_size` is a whole
    /// number of 2.5 ms steps at the output rate (120 samples at 48 kHz, 20 at
    /// 8 kHz) and at most 120 ms. Nothing is decoded then.
    pub fn try_decode_lost(&mut self, frame_size: usize) -> Result<Vec<f32>, PacketError> {
        let frame_size_48k = self.frame_size_48k(frame_size)?;
        self.conceal(frame_size_48k / self.ds)
    }

    /// `frame_size` samples per channel at the output rate, converted to
    /// 48 kHz samples, if it is a whole number of 2.5 ms steps up to 120 ms.
    fn frame_size_48k(&self, frame_size: usize) -> Result<usize, PacketError> {
        match frame_size.checked_mul(self.ds) {
            Some(n) if n % F2_5 == 0 && n <= MAX_LOST_48K => Ok(n),
            _ => Err(PacketError::InvalidFrameSize),
        }
    }

    /// Concealment for `frame_size` samples per channel at the output rate,
    /// which must be a whole number of 2.5 ms steps.
    ///
    /// # Errors
    ///
    /// [`PacketError::InvalidFrameSize`] if a CELT concealment chunk is not a
    /// size CELT codes. The chunks are quantised to such sizes, so this does
    /// not happen in practice.
    fn conceal(&mut self, frame_size: usize) -> Result<Vec<f32>, PacketError> {
        let channels = self.channels;
        let ds = self.ds;
        // Work in 48 kHz units internally (the TOC's units).
        let frame_size = frame_size * ds;
        let mut out = vec![0.0f32; frame_size / ds * channels];
        let mode = if self.prev_redundancy {
            Some(Mode::CeltOnly)
        } else {
            self.prev_mode
        };
        // SILK and hybrid concealment (the SILK half).
        if let (Some(Mode::SilkOnly | Mode::Hybrid), Some(base_ctl)) = (mode, self.last_silk_ctl) {
            let mut done = 0usize;
            while done < frame_size {
                let mut n = (frame_size - done).min(self.last_frame_size);
                if n > F20 {
                    n = F20;
                } else if n < F20 {
                    if n > 480 {
                        n = 480;
                    } else if n > F5 && n < 480 {
                        n = F5;
                    }
                }
                let mut silk_out: Vec<i16> = Vec::new();
                let ctl = DecControl {
                    payload_size_ms: 10.max(1000 * n / 48000),
                    ..base_ctl
                };
                // The controls come from the TOC and the decoder's own rate and
                // channels, so they are always in range and this cannot fail.
                let _ = self.silk.try_decode_lost(&ctl, &mut silk_out);
                for (o, &s) in out[done / ds * channels..].iter_mut().zip(silk_out.iter()) {
                    *o += f32::from(s) / 32768.0;
                }
                done += n;
            }
        }
        // CELT concealment: CELT-only entirely, hybrid the 8+ kHz half.
        if mode == Some(Mode::CeltOnly) {
            let mut done = 0usize;
            while done < frame_size {
                // Each chunk is capped by the last good packet's frame
                // duration, then quantised to a runnable size (the PLC
                // sizing).
                let mut n = (frame_size - done).min(self.last_frame_size);
                if n > F20 {
                    n = F20;
                } else if n < F20 {
                    if n > 480 {
                        n = 480;
                    } else if n > F5 && n < 480 {
                        n = F5;
                    }
                }
                let pcm = self.celt.try_decode_lost(n, 0, self.prev_end)?;
                out[done / ds * channels..(done + n) / ds * channels].copy_from_slice(&pcm);
                done += n;
            }
        } else if mode == Some(Mode::Hybrid) {
            let mut done = 0usize;
            while done < frame_size {
                let n = (frame_size - done).min(F20);
                let pcm = self.celt.try_decode_lost(n, 17, self.prev_end)?;
                for (o, &v) in out[done / ds * channels..].iter_mut().zip(pcm.iter()) {
                    *o += v;
                }
                done += n;
            }
        }
        self.final_range = 0;
        Ok(out)
    }

    /// Decodes the in-band FEC (LBRR) data of `data` to recover a lost
    /// packet of `frame_size` samples per channel: everything except the
    /// FEC'd duration is concealed, then the LBRR frame completes it. Falls back
    /// to plain concealment when the packet cannot carry FEC (CELT-only
    /// modes or a shorter request).
    ///
    /// # Errors
    ///
    /// Returns the packet-layer error for malformed packets, and
    /// [`PacketError::InvalidFrameSize`] when `frame_size` is not a whole
    /// number of 2.5 ms steps at the output rate up to 120 ms (see
    /// [`try_decode_lost`](Self::try_decode_lost)).
    pub fn decode_fec(&mut self, data: &[u8], frame_size: usize) -> Result<Vec<f32>, PacketError> {
        let frame_size = self.frame_size_48k(frame_size)?;
        let packet = Packet::parse(data)?;
        let toc = packet.toc();
        let ds = self.ds;
        let packet_frame_size = toc.frame_size().samples_per_channel_48k();

        // No FEC possible: run plain concealment.
        if frame_size < packet_frame_size || toc.mode() == Mode::CeltOnly || self.prev_mode == Some(Mode::CeltOnly) {
            return self.conceal(frame_size / ds);
        }

        // Conceal everything except the FEC'd duration.
        let mut out = self.conceal((frame_size - packet_frame_size) / ds)?;

        // Decode the LBRR data of the first frame.
        self.stream_channels = usize::from(toc.channels());
        let channels = self.channels;
        let mode = toc.mode();
        let mut dec = RangeDecoder::new(packet.frames()[0]);
        let payload_size_ms = 10.max(1000 * packet_frame_size / 48000);
        let ctl = DecControl {
            channels_internal: self.stream_channels,
            channels_api: channels,
            internal_sample_rate: if mode == Mode::SilkOnly {
                match toc.bandwidth() {
                    Bandwidth::NarrowBand => 8000,
                    Bandwidth::MediumBand => 12000,
                    _ => 16000,
                }
            } else {
                16000
            },
            api_sample_rate: self.fs as i32,
            payload_size_ms,
        };
        let mut silk_out: Vec<i16> = Vec::new();
        // The controls come from the TOC and the decoder's own rate and
        // channels, so they are always in range and this cannot fail.
        let _ = self.silk.try_decode_fec(&mut dec, &ctl, true, &mut silk_out);
        self.last_silk_ctl = Some(ctl);

        let base = out.len();
        out.resize(base + packet_frame_size / ds * channels, 0.0);
        for (o, &s) in out[base..].iter_mut().zip(silk_out.iter()) {
            *o = f32::from(s) / 32768.0;
        }
        // The CELT half of a hybrid frame has no FEC: conceal it.
        if mode == Mode::Hybrid {
            let celt_end = end_band(toc.bandwidth());
            let pcm = self.celt.try_decode_lost(packet_frame_size, 17, celt_end)?;
            for (o, &v) in out[base..].iter_mut().zip(pcm.iter()) {
                *o += v;
            }
        }

        self.final_range = dec.range_size();
        self.prev_mode = Some(mode);
        self.prev_redundancy = false;
        self.prev_end = end_band(toc.bandwidth());
        self.last_frame_size = packet_frame_size;
        Ok(out)
    }

    /// Decodes one frame, normal path (no FEC, no loss).
    #[allow(clippy::too_many_lines, reason = "the full frame decode sequence")]
    /// # Errors
    ///
    /// [`PacketError::InvalidFrameSize`] if a CELT frame size is not one CELT
    /// codes, which a TOC cannot produce.
    fn decode_frame(
        &mut self,
        data: &[u8],
        mode: Mode,
        bandwidth: Bandwidth,
        frame_size: usize,
    ) -> Result<Vec<f32>, PacketError> {
        let channels = self.channels;
        let ds = self.ds;
        let n_fs = frame_size / ds;
        let f2_5 = F2_5 / ds;
        let f5 = F5 / ds;
        let mut len = data.len();
        let audiosize = frame_size;
        let mut pcm = vec![0.0f32; n_fs * channels];

        // Transition detection (mode switch involving CELT-only).
        let transition = self.prev_mode.is_some_and(|prev| {
            (mode == Mode::CeltOnly && prev != Mode::CeltOnly && !self.prev_redundancy)
                || (mode != Mode::CeltOnly && prev == Mode::CeltOnly)
        });
        // Transition audio comes from concealment in the previous mode.
        let mut pcm_transition = vec![0.0f32; f5 * channels];
        if transition && mode == Mode::CeltOnly {
            let n = F5.min(frame_size);
            let t = self.conceal(n / ds)?;
            pcm_transition[..n / ds * channels].copy_from_slice(&t);
        }

        let mut dec = RangeDecoder::new(data);

        // SILK half (SILK-only and hybrid).
        let mut pcm_silk = vec![0i16; (frame_size.max(480) / ds) * channels];
        if mode != Mode::CeltOnly {
            if self.prev_mode == Some(Mode::CeltOnly) {
                self.silk = SilkDecoder::new();
            }
            let payload_size_ms = 10.max(1000 * audiosize / 48000);
            let ctl = DecControl {
                channels_internal: self.stream_channels,
                channels_api: channels,
                internal_sample_rate: if mode == Mode::SilkOnly {
                    match bandwidth {
                        Bandwidth::NarrowBand => 8000,
                        Bandwidth::MediumBand => 12000,
                        _ => 16000,
                    }
                } else {
                    16000
                },
                api_sample_rate: self.fs as i32,
                payload_size_ms,
            };
            let mut silk_out: Vec<i16> = Vec::new();
            let n_calls = payload_size_ms.div_ceil(20).max(1);
            for call in 0..n_calls {
                // The controls come from the TOC and the decoder's own rate and
                // channels, so they are always in range and this cannot fail.
                let _ = self.silk.try_decode(&mut dec, &ctl, call == 0, &mut silk_out);
            }
            self.last_silk_ctl = Some(ctl);
            debug_assert_eq!(silk_out.len(), n_fs * channels);
            pcm_silk[..silk_out.len()].copy_from_slice(&silk_out);
        }

        // Embedded redundancy.
        let mut redundancy = false;
        let mut celt_to_silk = false;
        let mut redundancy_bytes = 0usize;
        if mode != Mode::CeltOnly && dec.tell() as usize + 17 + 20 * usize::from(mode == Mode::Hybrid) <= 8 * len {
            redundancy = if mode == Mode::Hybrid {
                dec.decode_bit_logp(12)
            } else {
                true
            };
            if redundancy {
                celt_to_silk = dec.decode_bit_logp(1);
                // Signed arithmetic: a corrupt
                // `redundancy_bytes > len` drives `len` negative, which the
                // sanity check below catches - so compute in i64, never
                // underflowing the `usize`.
                let rb = if mode == Mode::Hybrid {
                    i64::from(dec.decode_uint(256).unwrap_or(0)) + 2
                } else {
                    len as i64 - ((dec.tell() as i64 + 7) >> 3)
                };
                let len_after = len as i64 - rb;
                // Sanity check (non-normative behaviour for bad packets).
                if len_after * 8 < dec.tell() as i64 {
                    len = 0;
                    redundancy_bytes = 0;
                    redundancy = false;
                } else if dec.try_shrink_storage(len_after as usize).is_ok() {
                    // CELT's raw bits now stay out of the redundant tail.
                    len = len_after as usize;
                    redundancy_bytes = rb as usize;
                } else {
                    // Not reached: `len_after` is at most `len` and CELT has
                    // read no raw bits yet. Treated like the check above.
                    len = 0;
                    redundancy_bytes = 0;
                    redundancy = false;
                }
            }
        }
        // Redundancy supersedes the transition fade - the redundant frame
        // provides the smoothing.
        let transition = transition && !redundancy;
        if transition && mode != Mode::CeltOnly && self.prev_mode == Some(Mode::CeltOnly) {
            let n = F5.min(frame_size);
            let pcm = self.celt.try_decode_lost(n, 0, self.prev_end)?;
            pcm_transition[..n / ds * channels].copy_from_slice(&pcm);
        }
        let start_band = if mode == Mode::CeltOnly { 0 } else { 17 };

        let celt_end = end_band(bandwidth);
        let mut redundant_audio = vec![0.0f32; f5 * channels];
        let mut redundant_rng = 0u32;

        // 5 ms redundant frame for CELT → SILK (decoded with the carried
        // CELT state, before the main frame).
        if redundancy && celt_to_silk {
            let tail = &data[data.len() - redundancy_bytes..];
            let mut rdec = RangeDecoder::new(tail);
            redundant_audio =
                self.celt
                    .try_decode_frame(&mut rdec, redundancy_bytes, F5, self.stream_channels, 0, celt_end)?;
            redundant_rng = rdec.range_size();
        }

        if mode != Mode::SilkOnly {
            let celt_frame_size = F20.min(frame_size);
            // Discard stale CELT state on a mode change.
            if self.prev_mode.is_some_and(|prev| prev != mode) && !self.prev_redundancy {
                self.celt.reset();
            }
            pcm = self.celt.try_decode_frame(
                &mut dec,
                len,
                celt_frame_size,
                self.stream_channels,
                start_band,
                celt_end,
            )?;
            if celt_frame_size < frame_size {
                pcm.resize(n_fs * channels, 0.0);
            }
        } else {
            // For hybrid → SILK transitions the CELT MDCT fades out by
            // decoding a silence frame.
            if self.prev_mode == Some(Mode::Hybrid) && !(redundancy && celt_to_silk && self.prev_redundancy) {
                let silence = [0xFF, 0xFF];
                let mut sdec = RangeDecoder::new(&silence);
                let fade = self
                    .celt
                    .try_decode_frame(&mut sdec, 2, F2_5, self.stream_channels, 0, celt_end)?;
                pcm[..f2_5 * channels].copy_from_slice(&fade);
            }
        }

        // Add the SILK contribution.
        if mode != Mode::CeltOnly {
            for (p, &s) in pcm.iter_mut().zip(pcm_silk.iter()) {
                *p += f32::from(s) / 32768.0;
            }
        }

        // 5 ms redundant frame for SILK → CELT (fresh CELT state), faded
        // in over the last 2.5 ms of the frame.
        if redundancy && !celt_to_silk {
            self.celt.reset();
            let tail = &data[data.len() - redundancy_bytes..];
            let mut rdec = RangeDecoder::new(tail);
            redundant_audio =
                self.celt
                    .try_decode_frame(&mut rdec, redundancy_bytes, F5, self.stream_channels, 0, celt_end)?;
            redundant_rng = rdec.range_size();
            let off = channels * (n_fs - f2_5);
            let faded: Vec<f32> = {
                let in1 = &pcm[off..];
                let in2 = &redundant_audio[channels * f2_5..];
                let mut out = vec![0.0f32; f2_5 * channels];
                smooth_fade(in1, in2, &mut out, f2_5, channels, ds);
                out
            };
            pcm[off..].copy_from_slice(&faded);
        }

        // CELT → SILK redundancy: the first 2.5 ms is the redundant audio,
        // fading into the SILK output (skipped if the CELT state was stale).
        if redundancy && celt_to_silk && (self.prev_mode != Some(Mode::SilkOnly) || self.prev_redundancy) {
            pcm[..f2_5 * channels].copy_from_slice(&redundant_audio[..f2_5 * channels]);
            let faded: Vec<f32> = {
                let in1 = &redundant_audio[channels * f2_5..];
                let in2 = &pcm[channels * f2_5..];
                let mut out = vec![0.0f32; f2_5 * channels];
                smooth_fade(in1, in2, &mut out, f2_5, channels, ds);
                out
            };
            pcm[channels * f2_5..channels * 2 * f2_5].copy_from_slice(&faded);
        }

        // Mode-transition fade (from the concealment placeholder).
        if transition {
            if audiosize >= F5 {
                pcm[..channels * f2_5].copy_from_slice(&pcm_transition[..channels * f2_5]);
                let faded: Vec<f32> = {
                    let in1 = &pcm_transition[channels * f2_5..];
                    let in2 = &pcm[channels * f2_5..];
                    let mut out = vec![0.0f32; f2_5 * channels];
                    smooth_fade(in1, in2, &mut out, f2_5, channels, ds);
                    out
                };
                pcm[channels * f2_5..channels * 2 * f2_5].copy_from_slice(&faded);
            } else {
                let faded: Vec<f32> = {
                    let mut out = vec![0.0f32; f2_5 * channels];
                    smooth_fade(&pcm_transition, &pcm, &mut out, f2_5, channels, ds);
                    out
                };
                pcm[..channels * f2_5].copy_from_slice(&faded);
            }
        }

        self.final_range = dec.range_size() ^ redundant_rng;
        self.prev_mode = Some(mode);
        self.prev_end = celt_end;
        self.last_frame_size = frame_size;
        self.prev_redundancy = redundancy && !celt_to_silk;
        Ok(pcm)
    }
}

/// Errors from [`decode_ogg_opus`].
#[derive(Debug)]
pub enum OggDecodeError {
    /// The container or headers are malformed.
    Container(crate::ogg::OggOpusError),
    /// An audio packet violates RFC 6716 framing.
    Packet(PacketError),
    /// The header describes a channel layout that no decoder can be built for.
    UnsupportedMapping,
}

impl core::fmt::Display for OggDecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            OggDecodeError::Container(e) => write!(f, "Ogg Opus container error: {e}"),
            OggDecodeError::Packet(e) => write!(f, "Opus packet error: {e}"),
            OggDecodeError::UnsupportedMapping => {
                write!(f, "unsupported channel layout")
            },
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for OggDecodeError {}

/// Decodes an in-memory Ogg Opus file end to end (RFC 7845 §4):
/// pre-skip removal, end trimming from the final granule position, and the
/// `OpusHead` output gain. Returns interleaved 48 kHz f32 and the parsed
/// header.
///
/// To decode a file without holding all of it in memory, or to seek in it,
/// use [`OggOpusStreamDecoder`](crate::ogg::OggOpusStreamDecoder).
///
/// # Errors
///
/// See [`OggDecodeError`].
pub fn decode_ogg_opus(data: &[u8]) -> Result<(Vec<f32>, crate::ogg::OpusHead), OggDecodeError> {
    use crate::ogg::OggOpusReader;

    let mut reader = OggOpusReader::new(data).map_err(OggDecodeError::Container)?;
    let head = reader.head().clone();
    let channels = usize::from(head.channel_count);

    let mut decoder =
        OggChannelDecoder::try_with_rate(&head, 48_000).map_err(|_| OggDecodeError::UnsupportedMapping)?;

    let mut pcm: Vec<f32> = Vec::new();
    let mut final_granule = 0u64;
    while let Some(pkt) = reader.next() {
        pcm.extend(decoder.decode_packet(&pkt.data).map_err(OggDecodeError::Packet)?);
        final_granule = pkt.granule_position;
    }

    // Pre-skip at the front; end trimming against the final granule.
    let pre_skip = usize::from(head.pre_skip);
    let total = (final_granule.saturating_sub(u64::from(head.pre_skip))) as usize;
    let mut pcm: Vec<f32> = pcm.into_iter().skip(pre_skip * channels).collect();
    pcm.truncate(total * channels);

    // Output gain, Q7.8 dB.
    if let Some(gain) = output_gain(&head) {
        for v in &mut pcm {
            *v *= gain;
        }
    }
    Ok((pcm, head))
}

/// The decoder an Ogg Opus stream needs: a plain decoder for channel mapping
/// family 0, a multistream decoder otherwise.
pub(crate) enum OggChannelDecoder {
    /// Family 0: mono or stereo.
    Single(alloc::boxed::Box<OpusDecoder>),
    /// Any family with a mapping table.
    Multi(crate::multistream::MultistreamDecoder),
}

impl OggChannelDecoder {
    /// A fresh decoder for the stream `head` describes, with output at
    /// `fs_hz`: 48, 24, 16, 12 or 8 kHz.
    pub(crate) fn try_with_rate(head: &crate::ogg::OpusHead, fs_hz: u32) -> Result<Self, ConfigError> {
        Ok(match &head.channel_mapping {
            crate::ogg::ChannelMapping::Family0 => Self::Single(alloc::boxed::Box::new(OpusDecoder::try_with_rate(
                fs_hz,
                usize::from(head.channel_count),
            )?)),
            crate::ogg::ChannelMapping::Table {
                stream_count,
                coupled_count,
                mapping,
                ..
            } => Self::Multi(crate::multistream::MultistreamDecoder::try_with_rate(
                fs_hz,
                usize::from(*stream_count),
                usize::from(*coupled_count),
                mapping,
            )?),
        })
    }

    /// Decodes one packet to interleaved f32 at the output rate.
    pub(crate) fn decode_packet(&mut self, data: &[u8]) -> Result<Vec<f32>, PacketError> {
        match self {
            Self::Single(d) => d.decode_packet(data),
            Self::Multi(d) => d.decode_packet(data),
        }
    }
}

/// The linear factor for the `OpusHead` output gain (Q7.8 dB), or `None` when
/// the gain is zero.
pub(crate) fn output_gain(head: &crate::ogg::OpusHead) -> Option<f32> {
    (head.output_gain_q8 != 0).then(|| libm_exp10(f64::from(head.output_gain_q8) / (20.0 * 256.0)) as f32)
}

/// `10^x`.
fn libm_exp10(x: f64) -> f64 {
    (x * core::f64::consts::LN_10).exp()
}
