//! Streaming Ogg Opus (RFC 7845) over `std::io`.
//!
//! - [`OggOpusStreamReader`] reads pages from any [`Read`] a chunk at a time and returns audio packets with their
//!   granule positions. Over [`Read`] + [`Seek`] it can also jump to a granule position.
//! - [`OggOpusStreamDecoder`] decodes those packets to 48 kHz PCM with pre-skip, end trimming and output gain applied,
//!   and seeks to any PCM frame with decoder pre-roll.
//! - [`OggOpusStreamWriter`] writes each page to any [`Write`] as soon as it is full.
//!
//! Only one page of input, and the packets on it, is held in memory at a
//! time.

use std::collections::VecDeque;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::vec::Vec;

use super::opus::{
    AudioPacket, ChannelMapping, OPUS_HEAD_MAGIC, OggOpusError, OpusHead, OpusTags, PAGE_DURATION_48K,
    check_final_granule, packet_samples_48k, resolve_group,
};
use super::page::{NO_GRANULE, OggError, OggPacket, PacketAssembler, Page, PageWriter, find_capture};
use crate::decoder::{OggChannelDecoder, output_gain};
use crate::packet::PacketError;

/// The largest possible Ogg page: 27-byte header, 255 lacing values and
/// 255 × 255 body bytes.
const MAX_PAGE_LEN: usize = 27 + 255 + 255 * 255;

/// Bytes requested from the underlying reader per read.
const READ_CHUNK: usize = 16 * 1024;

/// Byte range below which a seek stops bisecting and scans pages in order.
const BISECT_STOP: u64 = 2 * MAX_PAGE_LEN as u64;

/// The decoder pre-roll RFC 7845 §4.6 recommends before a seek target:
/// 80 ms at 48 kHz.
pub const DEFAULT_PREROLL_48K: u64 = 3840;

/// Why a streaming Ogg Opus operation failed.
#[derive(Debug)]
#[non_exhaustive]
pub enum OggStreamError {
    /// The underlying reader, writer or seek failed.
    Io(io::Error),
    /// The container or headers are malformed.
    Container(OggOpusError),
    /// An audio packet violates RFC 6716 framing.
    Packet(PacketError),
    /// The input ended partway through a page.
    Truncated,
    /// A seek asked for a frame past the end of the stream.
    SeekOutOfRange {
        /// The PCM frame asked for.
        requested: u64,
        /// The stream's length in PCM frames.
        duration: u64,
    },
    /// The encoder rejected a frame.
    Encode(crate::EncodeError),
    /// An argument is out of range: the channel count, a PCM buffer that is
    /// not a whole number of frames, or a write after the stream finished.
    InvalidInput(&'static str),
}

impl core::fmt::Display for OggStreamError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Container(e) => write!(f, "Ogg Opus container error: {e}"),
            Self::Packet(e) => write!(f, "Opus packet error: {e}"),
            Self::Truncated => f.write_str("Ogg stream ends partway through a page"),
            Self::SeekOutOfRange { requested, duration } => {
                write!(
                    f,
                    "seek to frame {requested} is past the end of the stream ({duration} frames)"
                )
            },
            Self::Encode(e) => write!(f, "Opus encode error: {e}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
        }
    }
}

impl std::error::Error for OggStreamError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Container(e) => Some(e),
            Self::Packet(e) => Some(e),
            Self::Encode(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for OggStreamError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<OggOpusError> for OggStreamError {
    fn from(e: OggOpusError) -> Self {
        Self::Container(e)
    }
}

// ---- Page stream -------------------------------------------------------------

/// Reads Ogg pages from a [`Read`] through a buffer that holds at most a page
/// or so of input.
///
/// Like [`PageReader`](super::PageReader), it skips bytes that do not form a
/// valid page (bad checksum, garbage between pages) and resynchronizes on the
/// next `OggS` capture pattern.
#[derive(Debug)]
struct PageStream<R> {
    reader: R,
    buf: Vec<u8>,
    /// Index in `buf` of the first byte not yet parsed.
    start: usize,
    /// Stream offset of `buf[0]`.
    base: u64,
    /// The reader has returned end of input.
    eof: bool,
}

impl<R: Read> PageStream<R> {
    fn new(reader: R) -> Self {
        PageStream {
            reader,
            buf: Vec::new(),
            start: 0,
            base: 0,
            eof: false,
        }
    }

    /// Stream offset of the next byte to parse.
    fn position(&self) -> u64 {
        self.base + self.start as u64
    }

    /// Reads more input into the buffer. Returns `false` at end of input.
    fn fill(&mut self) -> io::Result<bool> {
        if self.eof {
            return Ok(false);
        }
        if self.start > 0 && self.start >= self.buf.len() / 2 {
            self.buf.drain(..self.start);
            self.base += self.start as u64;
            self.start = 0;
        }
        let old = self.buf.len();
        self.buf.resize(old + READ_CHUNK, 0);
        let n = loop {
            match self.reader.read(&mut self.buf[old..]) {
                Ok(n) => break n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {},
                Err(e) => {
                    self.buf.truncate(old);
                    return Err(e);
                },
            }
        };
        self.buf.truncate(old + n);
        if n == 0 {
            self.eof = true;
        }
        Ok(n > 0)
    }

    /// Returns the next valid page and its stream offset.
    ///
    /// `Ok(None)` at the end of input. [`OggStreamError::Truncated`] when the
    /// input ends partway through a page.
    fn next_page(&mut self) -> Result<Option<(u64, Page<'_>)>, OggStreamError> {
        let len = loop {
            match Page::parse(&self.buf[self.start..]) {
                Ok((_, len)) => break len,
                Err(OggError::Truncated) => {
                    if !self.fill()? {
                        return if self.start == self.buf.len() {
                            Ok(None)
                        } else {
                            Err(OggStreamError::Truncated)
                        };
                    }
                },
                Err(_) => {
                    let from = self.start + 1;
                    if let Some(off) = find_capture(&self.buf[from..]) {
                        self.start = from + off;
                    } else {
                        // Keep the last three bytes: they may begin `OggS`.
                        self.start = self.buf.len().saturating_sub(3).max(from.min(self.buf.len()));
                        if !self.fill()? {
                            self.start = self.buf.len();
                            return Ok(None);
                        }
                    }
                },
            }
        };
        let at = self.start;
        self.start += len;
        let offset = self.base + at as u64;
        Ok(Some((offset, Page::from_valid_bytes(&self.buf[at..at + len]))))
    }
}

impl<R: Read + Seek> PageStream<R> {
    /// Moves to stream offset `offset`, dropping buffered input.
    fn seek_to(&mut self, offset: u64) -> io::Result<()> {
        self.reader.seek(SeekFrom::Start(offset))?;
        self.buf.clear();
        self.start = 0;
        self.base = offset;
        self.eof = false;
        Ok(())
    }

    /// The total length of the stream in bytes. Leaves the reading position
    /// where it was.
    fn stream_len(&mut self) -> io::Result<u64> {
        let end = self.reader.seek(SeekFrom::End(0))?;
        self.reader.seek(SeekFrom::Start(self.base + self.buf.len() as u64))?;
        Ok(end)
    }
}

// ---- Packet reader -----------------------------------------------------------

/// Reads one Ogg Opus logical bitstream from any [`Read`], one page at a
/// time.
///
/// It finds the first logical bitstream whose first page carries an
/// `OpusHead`, parses both headers, and then returns audio packets with
/// their granule positions, worked out the same way as
/// [`OggOpusReader`](super::OggOpusReader). Packets of other logical
/// bitstreams in the same file are skipped.
///
/// With `R: Read + Seek`, [`seek_granule`](Self::seek_granule),
/// [`last_granule`](Self::last_granule) and [`rewind`](Self::rewind) are
/// also available.
#[derive(Debug)]
pub struct OggOpusStreamReader<R> {
    pages: PageStream<R>,
    head: OpusHead,
    tags: OpusTags,
    serial: u32,
    assembler: PacketAssembler,
    /// Packets completed on pages read so far, not yet grouped.
    ready: VecDeque<OggPacket>,
    /// Packets with granule positions, not yet returned.
    queue: VecDeque<AudioPacket>,
    /// End granule position of the last packet returned.
    last_position: u64,
    /// An error met while reading ahead, returned once `queue` is empty.
    pending_error: Option<OggStreamError>,
    /// Stream offset of the first page after the header pages.
    audio_start: u64,
    /// Granule position at which the first audio packet starts.
    start_granule: u64,
}

impl<R: Read> OggOpusStreamReader<R> {
    /// Reads the headers of the first Opus logical bitstream in `reader`.
    ///
    /// This also reads the first audio page, to find where the stream's
    /// granule positions start.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Container`] with [`OggOpusError::NoOpusStream`] when
    /// no first page carries an `OpusHead` packet, or with a header error
    /// from [`OpusHead::parse`] or [`OpusTags::parse`];
    /// [`OggStreamError::Truncated`] when the input ends partway through a
    /// header page; [`OggStreamError::Io`] when reading fails.
    pub fn new(reader: R) -> Result<Self, OggStreamError> {
        let mut pages = PageStream::new(reader);
        let mut assembler = PacketAssembler::default();
        let mut ready = VecDeque::new();
        // The first page of the Opus stream holds the ID header. Other
        // streams' pages before it are skipped.
        let serial = loop {
            match pages.next_page()? {
                None => return Err(OggOpusError::NoOpusStream.into()),
                Some((_, page)) if page.bos && page.body.starts_with(&OPUS_HEAD_MAGIC) => {
                    assembler.ingest(&page, &mut ready);
                    break page.serial;
                },
                Some(_) => {},
            }
        };
        let mut reader = OggOpusStreamReader {
            pages,
            // A placeholder until the real header is read below.
            head: OpusHead {
                version: 1,
                channel_count: 1,
                pre_skip: 0,
                input_sample_rate: 0,
                output_gain_q8: 0,
                channel_mapping: ChannelMapping::Family0,
            },
            tags: OpusTags::default(),
            serial,
            assembler,
            ready,
            queue: VecDeque::new(),
            last_position: 0,
            pending_error: None,
            audio_start: 0,
            start_granule: 0,
        };
        reader.read_headers()?;
        reader.find_start_granule()?;
        Ok(reader)
    }

    /// The identification header.
    #[must_use]
    pub const fn head(&self) -> &OpusHead {
        &self.head
    }

    /// The comment header.
    #[must_use]
    pub const fn tags(&self) -> &OpusTags {
        &self.tags
    }

    /// The serial number of the Opus logical bitstream.
    #[must_use]
    pub const fn serial(&self) -> u32 {
        self.serial
    }

    /// The granule position at which the first audio packet starts.
    ///
    /// Zero for most files. A stream cut from the middle of a longer one
    /// (RFC 7845 §4.5) starts later; PCM positions count from here.
    #[must_use]
    pub const fn start_granule(&self) -> u64 {
        self.start_granule
    }

    /// The underlying reader.
    #[must_use]
    pub const fn get_ref(&self) -> &R {
        &self.pages.reader
    }

    /// Returns the underlying reader. Input already buffered is lost.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.pages.reader
    }

    /// Returns the next audio packet, or `Ok(None)` at the end of the stream.
    ///
    /// Packets completed before a read error are returned first; the error
    /// comes after them.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Truncated`] when the input ends partway through a
    /// page; [`OggStreamError::Io`] when reading fails.
    pub fn next_packet(&mut self) -> Result<Option<AudioPacket>, OggStreamError> {
        self.fill_queue();
        if let Some(pkt) = self.queue.pop_front() {
            self.last_position = pkt.granule_position;
            return Ok(Some(pkt));
        }
        match self.pending_error.take() {
            Some(e) => Err(e),
            None => Ok(None),
        }
    }

    /// Returns the packet [`next_packet`](Self::next_packet) would return,
    /// without consuming it.
    ///
    /// # Errors
    ///
    /// As [`next_packet`](Self::next_packet). The error is returned once.
    pub fn peek_packet(&mut self) -> Result<Option<&AudioPacket>, OggStreamError> {
        self.fill_queue();
        if self.queue.is_empty() {
            if let Some(e) = self.pending_error.take() {
                return Err(e);
            }
        }
        Ok(self.queue.front())
    }

    /// Reads the two header packets of the Opus stream, starting from the
    /// stream's first page.
    fn read_headers(&mut self) -> Result<(), OggStreamError> {
        let head = self
            .next_raw_packet()?
            .ok_or(OggStreamError::Container(OggOpusError::NoOpusStream))?;
        self.head = OpusHead::parse(&head.data)?;
        let tags = self
            .next_raw_packet()?
            .ok_or(OggStreamError::Container(OggOpusError::InvalidCommentHeader))?;
        self.tags = OpusTags::parse(&tags.data)?;
        self.audio_start = self.pages.position();
        Ok(())
    }

    /// Works out [`start_granule`](Self::start_granule) from the first audio
    /// packet: its end position minus its duration. When the first page's
    /// granule position is less than the length of its packets, the page is
    /// end-trimmed (RFC 7845 §4.4, §4.5) and the stream starts at zero.
    fn find_start_granule(&mut self) -> Result<(), OggStreamError> {
        self.fill_queue();
        self.start_granule = self.queue.front().map_or(0, |p| {
            p.granule_position
                .saturating_sub(packet_samples_48k(&p.data).unwrap_or(0))
        });
        Ok(())
    }

    /// Returns the next packet of the Opus stream as it comes off the pages.
    fn next_raw_packet(&mut self) -> Result<Option<OggPacket>, OggStreamError> {
        loop {
            if let Some(pkt) = self.ready.pop_front() {
                return Ok(Some(pkt));
            }
            match self.pages.next_page()? {
                None => return Ok(None),
                Some((_, page)) if page.serial == self.serial => self.assembler.ingest(&page, &mut self.ready),
                Some(_) => {},
            }
        }
    }

    /// Fills `queue` with the packets up to the next page that has a granule
    /// position, unless it already holds packets or an error is pending.
    fn fill_queue(&mut self) {
        if !self.queue.is_empty() || self.pending_error.is_some() {
            return;
        }
        let mut group = Vec::new();
        let result = loop {
            match self.next_raw_packet() {
                Ok(Some(pkt)) => {
                    let anchored = pkt.granule_position != NO_GRANULE;
                    group.push(pkt);
                    if anchored {
                        break Ok(());
                    }
                },
                Ok(None) => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        if !group.is_empty() {
            resolve_group(group, self.last_position, &mut self.queue);
        }
        if let Err(e) = result {
            self.pending_error = Some(e);
        }
    }

    /// Drops all reading state, as after the underlying reader moved.
    fn clear_state(&mut self, last_position: u64) {
        self.assembler.reset();
        self.ready.clear();
        self.queue.clear();
        self.pending_error = None;
        self.last_position = last_position;
    }
}

impl<R: Read + Seek> OggOpusStreamReader<R> {
    /// Moves back to the first audio packet.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Io`] when seeking or reading fails; any error the
    /// header pages raise on the second read.
    pub fn rewind(&mut self) -> Result<(), OggStreamError> {
        self.pages.seek_to(0)?;
        self.clear_state(0);
        // Read the header packets again rather than jumping to
        // `audio_start`, so audio packets sharing the comment header's page
        // are not lost.
        let head = self.head.clone();
        let tags = self.tags.clone();
        let result = self.read_headers();
        self.head = head;
        self.tags = tags;
        result
    }

    /// Moves to the end of the last page of the Opus stream whose granule
    /// position is at most `target`, so that the next packet is the first
    /// one to start after that page.
    ///
    /// Returns the granule position at which that next packet starts. When
    /// no audio page ends at or before `target`, this rewinds to the first
    /// audio packet and returns [`start_granule`](Self::start_granule).
    ///
    /// The page is found by bisecting the file on byte offsets, so a seek
    /// reads a few pages rather than the whole file. A decoder must be reset
    /// after a seek, and needs pre-roll before its output is accurate (see
    /// [`OggOpusStreamDecoder::seek`]).
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Io`] when seeking or reading fails.
    pub fn seek_granule(&mut self, target: u64) -> Result<u64, OggStreamError> {
        let Some((end, granule)) = self.find_page(target)? else {
            self.rewind()?;
            return Ok(self.start_granule);
        };
        self.pages.seek_to(end)?;
        self.clear_state(granule);

        // Read the next page of the stream. When it carries on a packet that
        // began on an earlier page, that packet is dropped and the first
        // whole packet starts later than `granule`.
        let continued = loop {
            match self.pages.next_page() {
                Ok(None) => return Ok(granule),
                Ok(Some((_, page))) if page.serial == self.serial => {
                    let continued = page.continued;
                    self.assembler.ingest(&page, &mut self.ready);
                    break continued;
                },
                Ok(Some(_)) => {},
                Err(e) => {
                    self.pending_error = Some(e);
                    return Ok(granule);
                },
            }
        };
        if !continued {
            return Ok(granule);
        }
        self.fill_queue();
        Ok(self.queue.front().map_or(granule, |p| {
            p.granule_position
                .saturating_sub(packet_samples_48k(&p.data).unwrap_or(0))
                .max(granule)
        }))
    }

    /// The granule position of the last page of the Opus stream that has
    /// one, or `None` when no audio page has one.
    ///
    /// Reads backward from the end of the file, then returns to where
    /// reading was.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Io`] when seeking or reading fails.
    pub fn last_granule(&mut self) -> Result<Option<u64>, OggStreamError> {
        let resume = self.pages.position();
        let len = self.pages.stream_len()?;
        let mut window_end = len;
        let mut found = None;
        while window_end > self.audio_start {
            let from = window_end.saturating_sub(BISECT_STOP).max(self.audio_start);
            self.pages.seek_to(from)?;
            loop {
                match self.pages.next_page() {
                    Ok(Some((offset, page))) => {
                        if offset >= window_end {
                            break;
                        }
                        if page.serial == self.serial && page.granule_position != NO_GRANULE {
                            found = Some(page.granule_position);
                        }
                    },
                    Ok(None) | Err(OggStreamError::Truncated) => break,
                    Err(e) => return Err(e),
                }
            }
            if found.is_some() {
                break;
            }
            window_end = from;
        }
        self.pages.seek_to(resume)?;
        Ok(found)
    }

    /// Finds the last audio page with a granule position at most `target`.
    /// Returns the stream offset just past it and its granule position.
    fn find_page(&mut self, target: u64) -> Result<Option<(u64, u64)>, OggStreamError> {
        let mut lo = self.audio_start;
        let mut hi = self.pages.stream_len()?;
        let mut best = None;
        while lo < hi && hi - lo > BISECT_STOP {
            let mid = lo + (hi - lo) / 2;
            match self.granule_page_from(mid, hi)? {
                Some((end, granule)) if granule <= target => {
                    best = Some((end, granule));
                    lo = end;
                },
                _ => hi = mid,
            }
        }
        self.pages.seek_to(lo)?;
        loop {
            match self.pages.next_page() {
                Ok(Some((offset, page))) => {
                    if page.serial == self.serial && page.granule_position != NO_GRANULE {
                        if page.granule_position > target {
                            break;
                        }
                        best = Some((offset + page.byte_len() as u64, page.granule_position));
                    }
                },
                Ok(None) | Err(OggStreamError::Truncated) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(best)
    }

    /// The first page of the Opus stream with a granule position that starts
    /// at or after `from` and before `before`: its end offset and granule.
    fn granule_page_from(&mut self, from: u64, before: u64) -> Result<Option<(u64, u64)>, OggStreamError> {
        self.pages.seek_to(from)?;
        loop {
            match self.pages.next_page() {
                Ok(Some((offset, page))) => {
                    if offset >= before {
                        return Ok(None);
                    }
                    if page.serial == self.serial && page.granule_position != NO_GRANULE {
                        return Ok(Some((offset + page.byte_len() as u64, page.granule_position)));
                    }
                },
                Ok(None) | Err(OggStreamError::Truncated) => return Ok(None),
                Err(e) => return Err(e),
            }
        }
    }
}

// ---- PCM decoder -------------------------------------------------------------

/// Decodes an Ogg Opus stream from any [`Read`] to interleaved `f32`, one
/// packet at a time, at 48 kHz or at another Opus rate.
///
/// The output is the same, sample for sample, as
/// [`decode_ogg_opus`](crate::decode_ogg_opus) on the whole file: pre-skip
/// removed, the end trimmed to the final granule position, and the
/// `OpusHead` output gain applied. All channel mapping families are
/// supported.
///
/// [`new`](Self::new) decodes at 48 kHz. [`try_with_rate`](Self::try_with_rate)
/// decodes at 24, 16, 12 or 8 kHz instead, and
/// [`at_input_rate`](Self::at_input_rate) at the rate the header says the
/// audio had before it was encoded. Frame counts and positions are then in
/// frames at that rate. A file this crate's encoder wrote from PCM at
/// `fs_hz` decodes at `fs_hz` to exactly the frames written.
///
/// With `R: Read + Seek`, [`duration`](Self::duration) and
/// [`seek`](Self::seek) are also available.
///
/// PCM frame `n` here is frame `n` of the whole-file decode: frame 0 is the
/// first frame after the pre-skip.
pub struct OggOpusStreamDecoder<R> {
    reader: OggOpusStreamReader<R>,
    decoder: OggChannelDecoder,
    channels: usize,
    /// The output rate in Hz.
    sample_rate: u32,
    /// 48 kHz over the output rate: the stream's positions (granules,
    /// pre-skip) are in 48 kHz samples, and one output frame is this many.
    ds: u64,
    gain: Option<f32>,
    /// Decoded, trimmed PCM not yet returned.
    pending: Vec<f32>,
    /// Index in `pending` of the next sample to return.
    pending_pos: usize,
    /// Decoded-sample index (48 kHz samples since the stream start, pre-skip
    /// included) of the next frame the decoder produces. Always a whole
    /// number of output frames.
    decoded_pos: u64,
    /// Decoded frames before this index (in 48 kHz samples) are dropped
    /// (pre-skip, or the pre-roll before a seek target).
    skip_until: u64,
    /// Decoded frames from this index (in 48 kHz samples) on are dropped
    /// (end trimming).
    limit: Option<u64>,
    /// PCM frame index, at the output rate, of the next frame `read_frames`
    /// returns.
    next_frame: u64,
    /// An error met after some frames were returned, kept for the next call.
    deferred: Option<OggStreamError>,
    /// The packets have run out.
    done: bool,
    /// Cached result of `duration`.
    duration: Option<Option<u64>>,
}

impl<R> core::fmt::Debug for OggOpusStreamDecoder<R> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("OggOpusStreamDecoder")
            .field("head", &self.reader.head)
            .field("next_frame", &self.next_frame)
            .finish_non_exhaustive()
    }
}

impl<R: Read> OggOpusStreamDecoder<R> {
    /// Reads the stream headers and sets up a decoder with output at
    /// 48 kHz.
    ///
    /// # Errors
    ///
    /// As [`OggOpusStreamReader::new`].
    pub fn new(reader: R) -> Result<Self, OggStreamError> {
        Self::from_reader(OggOpusStreamReader::new(reader)?, 48_000)
    }

    /// Reads the stream headers and sets up a decoder with output at
    /// `fs_hz`: 48, 24, 16, 12 or 8 kHz.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::InvalidInput`] for any other rate; otherwise as
    /// [`OggOpusStreamReader::new`].
    pub fn try_with_rate(reader: R, fs_hz: u32) -> Result<Self, OggStreamError> {
        if !crate::decoder::is_opus_rate(fs_hz) {
            return Err(OggStreamError::InvalidInput(
                "output sample rate must be 48000, 24000, 16000, 12000 or 8000 Hz",
            ));
        }
        Self::from_reader(OggOpusStreamReader::new(reader)?, fs_hz)
    }

    /// Reads the stream headers and sets up a decoder with output at the
    /// header's `input_sample_rate`, the rate of the audio before encoding,
    /// when that is 24, 16, 12 or 8 kHz; otherwise at 48 kHz (an Opus
    /// decoder cannot produce other rates, and 0 means the rate is unknown).
    ///
    /// # Errors
    ///
    /// As [`OggOpusStreamReader::new`].
    pub fn at_input_rate(reader: R) -> Result<Self, OggStreamError> {
        let reader = OggOpusStreamReader::new(reader)?;
        let rate = reader.head().input_sample_rate;
        let fs_hz = if crate::decoder::is_opus_rate(rate) {
            rate
        } else {
            48_000
        };
        Self::from_reader(reader, fs_hz)
    }

    /// A decoder at `fs_hz` (one of the Opus rates) over `reader`, whose
    /// headers are already read.
    fn from_reader(reader: OggOpusStreamReader<R>, fs_hz: u32) -> Result<Self, OggStreamError> {
        let head = reader.head();
        let decoder = OggChannelDecoder::try_with_rate(head, fs_hz)
            .map_err(|_| OggStreamError::InvalidInput("unsupported output sample rate or channel layout"))?;
        let channels = usize::from(head.channel_count);
        let gain = output_gain(head);
        let skip_until = u64::from(head.pre_skip);
        Ok(OggOpusStreamDecoder {
            reader,
            decoder,
            channels,
            sample_rate: fs_hz,
            ds: u64::from(48_000 / fs_hz),
            gain,
            pending: Vec::new(),
            pending_pos: 0,
            decoded_pos: 0,
            skip_until,
            limit: None,
            next_frame: 0,
            deferred: None,
            done: false,
            duration: None,
        })
    }

    /// The identification header.
    #[must_use]
    pub const fn head(&self) -> &OpusHead {
        self.reader.head()
    }

    /// The comment header.
    #[must_use]
    pub const fn tags(&self) -> &OpusTags {
        self.reader.tags()
    }

    /// The number of interleaved output channels.
    #[must_use]
    pub const fn channels(&self) -> usize {
        self.channels
    }

    /// The output sample rate in Hz: 48 000 unless the decoder was made
    /// with [`try_with_rate`](Self::try_with_rate) or
    /// [`at_input_rate`](Self::at_input_rate).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// `pos` (48 kHz samples) in output frames, rounded to the nearest.
    const fn to_output(&self, pos: u64) -> u64 {
        pos.saturating_add(self.ds / 2) / self.ds
    }

    /// The PCM frame index, at the output rate, of the next frame
    /// [`read_frames`](Self::read_frames) returns.
    #[must_use]
    pub const fn position(&self) -> u64 {
        self.next_frame
    }

    /// The packet reader underneath.
    #[must_use]
    pub const fn reader(&self) -> &OggOpusStreamReader<R> {
        &self.reader
    }

    /// Returns the underlying reader. Input already buffered is lost.
    #[must_use]
    pub fn into_inner(self) -> R {
        self.reader.into_inner()
    }

    /// Fills `out` with interleaved frames and returns how many frames it
    /// wrote.
    ///
    /// Writes `out.len() / channels()` frames unless the stream ends first.
    /// Returns `Ok(0)` only at the end of the stream, or when `out` holds
    /// less than one frame.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Packet`] for a malformed audio packet;
    /// [`OggStreamError::Truncated`] when the input ends partway through a
    /// page; [`OggStreamError::Io`] when reading fails. When frames were
    /// written before the error, they are returned first and the error comes
    /// on the next call.
    pub fn read_frames(&mut self, out: &mut [f32]) -> Result<usize, OggStreamError> {
        let ch = self.channels;
        let want = out.len() / ch;
        let mut written = 0;
        while written < want {
            if self.pending_pos == self.pending.len() {
                match self.decode_next() {
                    Ok(true) => continue,
                    Ok(false) => break,
                    Err(e) if written > 0 => {
                        self.deferred = Some(e);
                        break;
                    },
                    Err(e) => return Err(e),
                }
            }
            let avail = (self.pending.len() - self.pending_pos) / ch;
            let take = avail.min(want - written);
            out[written * ch..(written + take) * ch]
                .copy_from_slice(&self.pending[self.pending_pos..self.pending_pos + take * ch]);
            self.pending_pos += take * ch;
            written += take;
        }
        self.next_frame += written as u64;
        Ok(written)
    }

    /// Decodes the next packet into `pending`. Returns `false` at the end of
    /// the stream.
    fn decode_next(&mut self) -> Result<bool, OggStreamError> {
        if let Some(e) = self.deferred.take() {
            return Err(e);
        }
        if self.done {
            return Ok(false);
        }
        let Some(pkt) = self.reader.next_packet()? else {
            self.done = true;
            return Ok(false);
        };
        let pcm = self.decoder.decode_packet(&pkt.data).map_err(OggStreamError::Packet)?;
        // The packet's length in 48 kHz samples.
        let n = (pcm.len() / self.channels) as u64 * self.ds;

        // The last packet's granule position marks the end of the stream
        // (RFC 7845 §4.4).
        match self.reader.peek_packet() {
            Ok(None) => self.limit = Some(pkt.granule_position.saturating_sub(self.reader.start_granule)),
            Ok(Some(_)) => {},
            Err(e) => self.deferred = Some(e),
        }

        let begin = self.decoded_pos.max(self.skip_until);
        let end = self.decoded_pos.saturating_add(n).min(self.limit.unwrap_or(u64::MAX));
        if end > begin {
            // `decoded_pos` is a whole number of output frames, so the cut
            // points round the same way in every packet.
            let first = self.to_output(self.decoded_pos);
            let frames = pcm.len() / self.channels;
            let a = ((self.to_output(begin) - first) as usize).min(frames) * self.channels;
            let b = ((self.to_output(end) - first) as usize).min(frames) * self.channels;
            if self.pending_pos == self.pending.len() {
                self.pending.clear();
                self.pending_pos = 0;
            }
            let from = self.pending.len();
            self.pending.extend_from_slice(&pcm[a..b]);
            if let Some(gain) = self.gain {
                for v in &mut self.pending[from..] {
                    *v *= gain;
                }
            }
        }
        self.decoded_pos = self.decoded_pos.saturating_add(n);
        Ok(true)
    }
}

impl<R: Read + Seek> OggOpusStreamDecoder<R> {
    /// The stream's length in PCM frames at the output rate, from the last
    /// page's granule position; `None` when no audio page has one.
    ///
    /// The first call reads the end of the file; later calls return the
    /// cached value.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::Io`] when seeking or reading fails.
    pub fn duration(&mut self) -> Result<Option<u64>, OggStreamError> {
        if let Some(d) = self.duration {
            return Ok(d);
        }
        let start = self.reader.start_granule;
        let pre_skip = u64::from(self.reader.head.pre_skip);
        let d = self.reader.last_granule()?.map(|g| {
            self.to_output(g.saturating_sub(start))
                .saturating_sub(self.to_output(pre_skip))
        });
        self.duration = Some(d);
        Ok(d)
    }

    /// Moves to PCM frame `frame` (at the output rate) with the default 80 ms
    /// of decoder pre-roll
    /// ([`DEFAULT_PREROLL_48K`]).
    ///
    /// After a seek the decoder starts fresh at a page boundary at least the
    /// pre-roll before `frame`, decodes up to `frame` and drops that output.
    /// Positions are exact. The samples are close to, but not always bit for
    /// bit the same as, a decode from the start, because the decoder's state
    /// before the pre-roll is lost. Use [`seek_with_preroll`](Self::seek_with_preroll)
    /// with a longer pre-roll to get closer, or `u64::MAX` to decode from the
    /// start and match exactly.
    ///
    /// # Errors
    ///
    /// [`OggStreamError::SeekOutOfRange`] when `frame` is past
    /// [`duration`](Self::duration); [`OggStreamError::Io`] when seeking or
    /// reading fails.
    pub fn seek(&mut self, frame: u64) -> Result<(), OggStreamError> {
        self.seek_with_preroll(frame, DEFAULT_PREROLL_48K)
    }

    /// Moves to PCM frame `frame`, decoding at least `preroll` frames
    /// (48 kHz) before it. See [`seek`](Self::seek).
    ///
    /// # Errors
    ///
    /// As [`seek`](Self::seek).
    pub fn seek_with_preroll(&mut self, frame: u64, preroll: u64) -> Result<(), OggStreamError> {
        if let Some(duration) = self.duration()?.filter(|&d| frame > d) {
            return Err(OggStreamError::SeekOutOfRange {
                requested: frame,
                duration,
            });
        }
        let start = self.reader.start_granule;
        // Decoded-sample index (48 kHz) of the first frame to return: a whole
        // number of output frames, so it lands on output frame `frame`.
        let pre_skip = self.to_output(u64::from(self.reader.head.pre_skip));
        let target = pre_skip.saturating_add(frame).saturating_mul(self.ds);
        let resume = match target.checked_sub(preroll) {
            Some(t) if t > 0 => self.reader.seek_granule(t.saturating_add(start))?.saturating_sub(start),
            _ => {
                self.reader.rewind()?;
                0
            },
        };
        let resume = if resume > target {
            // A packet dropped at the resume point pushed the start past the
            // target: decode from the beginning instead.
            self.reader.rewind()?;
            0
        } else {
            resume
        };
        self.decoder = OggChannelDecoder::try_with_rate(&self.reader.head, self.sample_rate)
            .map_err(|_| OggStreamError::InvalidInput("unsupported output sample rate or channel layout"))?;
        self.pending.clear();
        self.pending_pos = 0;
        self.decoded_pos = resume;
        self.skip_until = target;
        self.limit = None;
        self.next_frame = frame;
        self.deferred = None;
        self.done = false;
        Ok(())
    }
}

/// Decodes a whole in-memory Ogg Opus file at `fs_hz` (48, 24, 16, 12 or
/// 8 kHz): the same as [`decode_ogg_opus`](crate::decode_ogg_opus), which
/// always decodes at 48 kHz, but at the rate you choose. Pass the header's
/// `input_sample_rate` to get the rate the audio was encoded from; a file
/// this crate's encoder wrote from PCM at `fs_hz` then decodes to exactly
/// the frames written. Returns interleaved `f32` and the header.
///
/// # Errors
///
/// [`OggStreamError::InvalidInput`] for any other rate;
/// [`OggStreamError::Container`] or [`OggStreamError::Truncated`] for a
/// malformed file; [`OggStreamError::Packet`] for a malformed audio packet.
pub fn decode_ogg_opus_at_rate(data: &[u8], fs_hz: u32) -> Result<(Vec<f32>, OpusHead), OggStreamError> {
    let mut decoder = OggOpusStreamDecoder::try_with_rate(data, fs_hz)?;
    let channels = decoder.channels();
    let mut pcm = Vec::new();
    let mut chunk = vec![0.0f32; 4096 * channels];
    loop {
        let n = decoder.read_frames(&mut chunk)?;
        if n == 0 {
            break;
        }
        pcm.extend_from_slice(&chunk[..n * channels]);
    }
    Ok((pcm, decoder.head().clone()))
}

// ---- Writer ------------------------------------------------------------------

/// Writes a single-logical-stream Ogg Opus file to any [`Write`], one page at
/// a time.
///
/// The output is byte for byte what [`OggOpusWriter`](super::OggOpusWriter)
/// builds in memory for the same packets. Call [`finish`](Self::finish) at
/// the end: it writes the last page, which holds the end-of-stream flag.
/// Dropping the writer without calling it leaves the file without its last
/// page.
#[derive(Debug)]
pub struct OggOpusStreamWriter<W: Write> {
    writer: W,
    pages: PageWriter,
    /// Bytes of finished pages not yet written out.
    scratch: Vec<u8>,
    granule: u64,
    finished: bool,
}

impl<W: Write> OggOpusStreamWriter<W> {
    /// Begins a stream: writes the ID and comment header pages.
    ///
    /// # Errors
    ///
    /// Any error from writing to `writer`.
    pub fn new(writer: W, head: &OpusHead, tags: &OpusTags, serial: u32) -> io::Result<Self> {
        let mut w = OggOpusStreamWriter {
            writer,
            pages: PageWriter::new(serial),
            scratch: Vec::new(),
            granule: 0,
            finished: false,
        };
        w.pages.set_page_duration(Some(PAGE_DURATION_48K));
        // Granule position must be zero on both header pages (RFC 7845 §4).
        w.pages.push(&mut w.scratch, &head.to_bytes(), 0, false);
        w.pages.flush(&mut w.scratch);
        w.pages.push(&mut w.scratch, &tags.to_bytes(), 0, false);
        w.pages.flush(&mut w.scratch);
        w.write_scratch()?;
        Ok(w)
    }

    /// Appends one Opus packet, as [`OggOpusWriter::try_push`](super::OggOpusWriter::try_push)
    /// does, and writes any page it completes.
    ///
    /// `last` marks the final packet and closes the stream with the EOS flag.
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::InvalidInput`] when the stream is already closed;
    /// otherwise any error from writing.
    pub fn push(&mut self, packet: &[u8], last: bool) -> io::Result<()> {
        if self.finished {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Ogg Opus stream already finished",
            ));
        }
        self.granule = self.granule.saturating_add(packet_samples_48k(packet).unwrap_or(0));
        self.pages.push(&mut self.scratch, packet, self.granule, last);
        if last {
            self.finished = true;
        }
        self.write_scratch()
    }

    /// Appends the final packet with an explicit granule position, as
    /// [`OggOpusWriter::push_final`](super::OggOpusWriter::push_final) does,
    /// and writes the last page.
    ///
    /// `granule_position` is `pre_skip` plus the number of input frames; a
    /// decoder drops the decoded samples past it (RFC 7845 §4.4).
    ///
    /// # Errors
    ///
    /// [`io::ErrorKind::InvalidInput`] when the stream is already closed, or
    /// when `granule_position` is before the end of the previous packet or
    /// after the end of this one; otherwise any error from writing.
    pub fn push_final(&mut self, packet: &[u8], granule_position: u64) -> io::Result<()> {
        if self.finished {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Ogg Opus stream already finished",
            ));
        }
        let end = check_final_granule(self.granule, packet, granule_position)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidInput, e))?;
        self.granule = end;
        self.pages.push(&mut self.scratch, packet, end, true);
        self.finished = true;
        self.write_scratch()
    }

    /// Finishes the stream (writing an empty EOS page if no packet was marked
    /// `last`), flushes, and returns the writer.
    ///
    /// # Errors
    ///
    /// Any error from writing or flushing.
    pub fn finish(mut self) -> io::Result<W> {
        if !self.finished {
            self.pages.push(&mut self.scratch, &[], self.granule, true);
            self.finished = true;
        }
        self.write_scratch()?;
        self.writer.flush()?;
        Ok(self.writer)
    }

    /// The underlying writer.
    #[must_use]
    pub const fn get_ref(&self) -> &W {
        &self.writer
    }

    /// The underlying writer, for changes that do not write to it, such as
    /// a setting on a socket. Bytes written through it land between pages
    /// and break the file.
    pub const fn get_mut(&mut self) -> &mut W {
        &mut self.writer
    }

    /// Writes every finished page, then flushes the underlying writer.
    ///
    /// Pages are written as soon as they fill, so a flush only has page
    /// bytes to write when an earlier write failed partway; it writes the
    /// rest, with no byte repeated or lost. The page being filled is not
    /// ended early: pages keep the same layout as when no flush is made.
    /// After a flush, the underlying writer holds the start of the final
    /// file up to the last full page.
    ///
    /// # Errors
    ///
    /// Any error from writing or flushing.
    pub fn flush(&mut self) -> io::Result<()> {
        self.write_scratch()?;
        self.writer.flush()
    }

    /// Writes the bytes of finished pages. On an error, the bytes already
    /// written are dropped and the rest are kept for the next try.
    fn write_scratch(&mut self) -> io::Result<()> {
        let mut done = 0;
        while done < self.scratch.len() {
            match self.writer.write(&self.scratch[done..]) {
                Ok(0) => {
                    self.scratch.drain(..done);
                    return Err(io::ErrorKind::WriteZero.into());
                },
                Ok(n) => done += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {},
                Err(e) => {
                    self.scratch.drain(..done);
                    return Err(e);
                },
            }
        }
        self.scratch.clear();
        Ok(())
    }
}
