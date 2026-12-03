//! Streaming Ogg Opus bindings: `OggOpusStreamDecoder` reads a file, bytes or
//! binary file object a chunk at a time; `OggOpusStreamEncoder` writes PCM to
//! a file, a binary file object or memory as it arrives.

use std::fs::File;
use std::io::{self, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::PathBuf;

use numpy::{PyArray2, PyReadonlyArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::{PyByteArray, PyBytes, PyDict, PyMemoryView};

use super::errors::{EncodeError, OggError};
use super::numpy_io::{borrow_interleaved_f32, interleaved_f32_to_numpy};
use super::ogg::OpusHead;
use crate::ogg::{OggOpusEncodeOptions, OggStreamError, OpusTags};

/// Frames decoded per step when `read()` is asked for everything.
const READ_ALL_CHUNK: usize = 48_000;

impl From<OggStreamError> for PyErr {
    fn from(e: OggStreamError) -> Self {
        match e {
            OggStreamError::Io(e) => e.into(),
            OggStreamError::Encode(e) => EncodeError::new_err(e.to_string()),
            e @ (OggStreamError::SeekOutOfRange { .. } | OggStreamError::InvalidInput(_)) => {
                PyValueError::new_err(e.to_string())
            },
            e => OggError::new_err(e.to_string()),
        }
    }
}

/// Turns the Python exception raised by a file object into an `io::Error`.
fn py_io_error(e: &PyErr) -> io::Error {
    io::Error::other(e.to_string())
}

// ---- Input -------------------------------------------------------------------

/// Where a decoder reads from.
enum Source {
    File(File),
    Memory(Cursor<Vec<u8>>),
    /// A Python binary file object: `read(n)`, and `seek(offset, whence)`
    /// when it is seekable.
    Python(Py<PyAny>),
}

impl Source {
    fn open(obj: &Bound<'_, PyAny>) -> PyResult<Self> {
        if obj.is_instance_of::<PyBytes>() || obj.is_instance_of::<PyByteArray>() {
            let data: PyBackedBytes = obj.extract()?;
            return Ok(Source::Memory(Cursor::new(data.to_vec())));
        }
        if obj.is_instance_of::<PyMemoryView>() {
            let data: Vec<u8> = obj.call_method0("tobytes")?.extract::<PyBackedBytes>()?.to_vec();
            return Ok(Source::Memory(Cursor::new(data)));
        }
        if obj.hasattr("read")? {
            return Ok(Source::Python(obj.clone().unbind()));
        }
        let path: PathBuf = obj.extract()?;
        Ok(Source::File(File::open(path)?))
    }
}

impl Read for Source {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            Source::File(f) => f.read(buf),
            Source::Memory(c) => c.read(buf),
            Source::Python(obj) => Python::attach(|py| {
                let data = obj
                    .bind(py)
                    .call_method1("read", (buf.len(),))
                    .and_then(|d| Ok(d.extract::<PyBackedBytes>()?))
                    .map_err(|e| py_io_error(&e))?;
                let n = data.len().min(buf.len());
                buf[..n].copy_from_slice(&data[..n]);
                Ok(n)
            }),
        }
    }
}

impl Seek for Source {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        match self {
            Source::File(f) => f.seek(pos),
            Source::Memory(c) => c.seek(pos),
            Source::Python(obj) => Python::attach(|py| {
                let obj = obj.bind(py);
                let seekable = obj.hasattr("seek").map_err(|e| py_io_error(&e))?
                    && match obj.getattr("seekable") {
                        Ok(f) => f.call0().and_then(|v| v.is_truthy()).map_err(|e| py_io_error(&e))?,
                        Err(_) => true,
                    };
                if !seekable {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        "the file object is not seekable",
                    ));
                }
                let (offset, whence) = match pos {
                    SeekFrom::Start(n) => (n as i64, 0),
                    SeekFrom::Current(n) => (n, 1),
                    SeekFrom::End(n) => (n, 2),
                };
                obj.call_method1("seek", (offset, whence))
                    .and_then(|v| v.extract::<u64>())
                    .map_err(|e| py_io_error(&e))
            }),
        }
    }
}

// ---- Decoder -----------------------------------------------------------------

/// Decodes an Ogg Opus file a chunk at a time, without reading it all into
/// memory.
///
/// The output matches :func:`decode_ogg_opus` sample for sample: pre-skip
/// removed, the end trimmed to the final granule position, and the
/// ``OpusHead`` output gain applied. Every channel mapping family is
/// supported. Output is ``float32`` shaped ``(frames, channels)``, at 48 kHz
/// unless ``sample_rate`` says otherwise.
///
/// Use it as a context manager, or call :meth:`close`, to close a file it
/// opened from a path.
///
/// Parameters
/// ----------
/// source : str, os.PathLike, bytes, bytearray, memoryview, or file object
///     A path to open, the whole file in memory, or a binary file object with
///     ``read(n)``. :meth:`seek` and :attr:`duration` also need the file
///     object to be seekable.
/// sample_rate : int or None, optional
///     Output rate: 48000 (the default), 24000, 16000, 12000 or 8000.
///     ``None`` uses the header's ``input_sample_rate`` (the rate the audio
///     had before encoding) when it is one of those, and 48000 otherwise. A
///     file this package wrote from PCM at some rate decodes at that rate to
///     exactly the frames written. Frame counts and positions are in frames
///     at this rate.
///
/// Raises
/// ------
/// OggError
///     When the headers are missing or malformed.
/// ValueError
///     When ``sample_rate`` is not one of the rates above.
/// OSError
///     When opening or reading fails.
///
/// Examples
/// --------
/// >>> import ruopus
/// >>> with ruopus.OggOpusStreamDecoder("speech.opus") as dec:
/// ...     while (chunk := dec.read(4800)).shape[0] > 0:
/// ...         process(chunk)
#[pyclass(module = "ruopus", name = "OggOpusStreamDecoder")]
pub struct OggOpusStreamDecoder {
    inner: Option<crate::ogg::OggOpusStreamDecoder<Source>>,
    /// An error met after a read returned some frames, raised by the next
    /// read.
    deferred: Option<OggStreamError>,
}

impl OggOpusStreamDecoder {
    fn get(&mut self) -> PyResult<&mut crate::ogg::OggOpusStreamDecoder<Source>> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("the decoder is closed"))
    }

    fn get_ref(&self) -> PyResult<&crate::ogg::OggOpusStreamDecoder<Source>> {
        self.inner
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("the decoder is closed"))
    }
}

/// Fills `out` from `dec` until it is full or the stream ends, and returns
/// the frames written. An error after some frames were written is kept in
/// `deferred` for the next read, so those frames are not lost.
fn fill(
    dec: &mut crate::ogg::OggOpusStreamDecoder<Source>,
    deferred: &mut Option<OggStreamError>,
    out: &mut [f32],
) -> Result<usize, OggStreamError> {
    if let Some(e) = deferred.take() {
        return Err(e);
    }
    let ch = dec.channels();
    let mut frames = 0;
    while frames * ch < out.len() {
        match dec.read_frames(&mut out[frames * ch..]) {
            Ok(0) => break,
            Ok(n) => frames += n,
            Err(e) if frames > 0 => {
                *deferred = Some(e);
                break;
            },
            Err(e) => return Err(e),
        }
    }
    Ok(frames)
}

#[pymethods]
impl OggOpusStreamDecoder {
    #[new]
    #[pyo3(signature = (
        source: "str | os.PathLike[str] | bytes | bytearray | memoryview | typing.BinaryIO",
        sample_rate: "int | None" = Some(48_000),
    ))]
    fn new(py: Python<'_>, source: &Bound<'_, PyAny>, sample_rate: Option<u32>) -> PyResult<Self> {
        let source = Source::open(source)?;
        let inner = py.detach(|| match sample_rate {
            Some(fs_hz) => crate::ogg::OggOpusStreamDecoder::try_with_rate(source, fs_hz),
            None => crate::ogg::OggOpusStreamDecoder::at_input_rate(source),
        })?;
        Ok(Self {
            inner: Some(inner),
            deferred: None,
        })
    }

    /// Number of output channels.
    #[getter]
    fn channels(&self) -> PyResult<usize> {
        Ok(self.get_ref()?.channels())
    }

    /// Output sample rate in Hz.
    #[getter]
    fn sample_rate(&self) -> PyResult<u32> {
        Ok(self.get_ref()?.sample_rate())
    }

    /// The identification header.
    #[getter]
    fn head(&self) -> PyResult<OpusHead> {
        Ok(OpusHead::from(self.get_ref()?.head().clone()))
    }

    /// The vendor string from the comment header, decoded as UTF-8 with
    /// invalid bytes replaced.
    #[getter]
    fn vendor(&self) -> PyResult<String> {
        Ok(String::from_utf8_lossy(&self.get_ref()?.tags().vendor).into_owned())
    }

    /// The user comments as ``(tag, value)`` pairs, in file order. A comment
    /// with no ``=`` has an empty value.
    #[getter]
    fn tags(&self) -> PyResult<Vec<(String, String)>> {
        Ok(self
            .get_ref()?
            .tags()
            .comments_lossy()
            .map(|c| match c.split_once('=') {
                Some((tag, value)) => (tag.to_owned(), value.to_owned()),
                None => (c, String::new()),
            })
            .collect())
    }

    /// The value of the first comment named ``tag`` (case-insensitive), or
    /// ``None``.
    #[pyo3(signature = (tag) -> "str | None")]
    fn get_tag(&self, tag: &str) -> PyResult<Option<String>> {
        Ok(self.get_ref()?.tags().get(tag))
    }

    /// The frame index, at :attr:`sample_rate`, the next :meth:`read`
    /// starts at.
    #[getter]
    fn position(&self) -> PyResult<u64> {
        Ok(self.get_ref()?.position())
    }

    /// The length in frames at :attr:`sample_rate`, from the last page's
    /// granule position, or ``None`` when no audio page has one.
    ///
    /// The first access reads the end of the file.
    ///
    /// Raises
    /// ------
    /// OSError
    ///     When the source cannot seek, or reading fails.
    #[getter]
    fn duration(&mut self, py: Python<'_>) -> PyResult<Option<u64>> {
        let dec = self.get()?;
        Ok(py.detach(|| dec.duration())?)
    }

    /// Reads up to ``frames`` frames, or all that remain when ``frames`` is
    /// ``None``.
    ///
    /// Returns fewer frames only at the end of the stream, and an array with
    /// zero rows once the stream has ended.
    ///
    /// Parameters
    /// ----------
    /// frames : int or None, optional
    ///     Frames to read. Defaults to ``None``.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     ``float32`` PCM shaped ``(frames, channels)``.
    ///
    /// Raises
    /// ------
    /// OggError
    ///     For a malformed packet, or a file that ends partway through a page.
    ///     Frames decoded before the problem are returned first; the error
    ///     comes on the next call.
    /// OSError
    ///     When reading fails.
    #[pyo3(signature = (frames = None) -> "numpy.typing.NDArray[numpy.float32]")]
    fn read<'py>(&mut self, py: Python<'py>, frames: Option<usize>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let dec = self
            .inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("the decoder is closed"))?;
        let deferred = &mut self.deferred;
        let ch = dec.channels();
        let pcm = py.detach(|| -> Result<Vec<f32>, OggStreamError> {
            match frames {
                Some(n) => {
                    let len = n
                        .checked_mul(ch)
                        .ok_or(OggStreamError::InvalidInput("frames is too large"))?;
                    let mut out = vec![0.0f32; len];
                    let got = fill(dec, deferred, &mut out)?;
                    out.truncate(got * ch);
                    Ok(out)
                },
                None => {
                    let mut out = Vec::new();
                    loop {
                        let start = out.len();
                        out.resize(start + READ_ALL_CHUNK * ch, 0.0);
                        let got = match fill(dec, deferred, &mut out[start..]) {
                            Ok(got) => got,
                            Err(e) if start > 0 => {
                                *deferred = Some(e);
                                0
                            },
                            Err(e) => return Err(e),
                        };
                        out.truncate(start + got * ch);
                        if got < READ_ALL_CHUNK {
                            return Ok(out);
                        }
                    }
                },
            }
        })?;
        interleaved_f32_to_numpy(py, pcm, ch)
    }

    /// Moves to frame ``frame``, so the next :meth:`read` starts there.
    ///
    /// Positions are exact. The decoder restarts at least ``preroll`` frames
    /// before ``frame`` and drops that output, so the samples are close to,
    /// but not always bit for bit the same as, a decode from the start. A
    /// ``preroll`` at least as long as the file makes them match exactly.
    ///
    /// Parameters
    /// ----------
    /// frame : int
    ///     Frame index from the start of the audio, at :attr:`sample_rate`, at
    ///     most :attr:`duration`.
    /// preroll : int, optional
    ///     Frames (48 kHz) to decode before ``frame``. Defaults to 3840
    ///     (80 ms).
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     When ``frame`` is past :attr:`duration`.
    /// OSError
    ///     When the source cannot seek, or reading fails.
    #[pyo3(signature = (frame, preroll = crate::ogg::DEFAULT_PREROLL_48K))]
    fn seek(&mut self, py: Python<'_>, frame: u64, preroll: u64) -> PyResult<()> {
        let dec = self.get()?;
        py.detach(|| dec.seek_with_preroll(frame, preroll))?;
        self.deferred = None;
        Ok(())
    }

    /// Closes the source. A file opened from a path is closed; a file object
    /// passed in is left open. Later calls raise ``ValueError``.
    fn close(&mut self) {
        self.inner = None;
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    #[pyo3(signature = (_exc_type = None, _exc_value = None, _traceback = None))]
    fn __exit__(
        &mut self,
        _exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) {
        self.close();
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Some(d) => format!(
                "OggOpusStreamDecoder(channels={}, sample_rate={}, position={})",
                d.channels(),
                d.sample_rate(),
                d.position()
            ),
            None => "OggOpusStreamDecoder(closed)".to_owned(),
        }
    }
}

// ---- Output ------------------------------------------------------------------

/// Where an encoder writes to.
enum Sink {
    File(BufWriter<File>),
    Memory(Vec<u8>),
    /// A Python binary file object with `write(b)`.
    Python(Py<PyAny>),
}

impl Write for Sink {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            Sink::File(f) => f.write(buf),
            Sink::Memory(v) => v.write(buf),
            Sink::Python(obj) => Python::attach(|py| {
                let written = obj
                    .bind(py)
                    .call_method1("write", (PyBytes::new(py, buf),))
                    .map_err(|e| py_io_error(&e))?;
                // Raw files may write less and say how much; buffered ones
                // write everything and may return None.
                Ok(written.extract::<usize>().unwrap_or(buf.len()).min(buf.len()))
            }),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            Sink::File(f) => f.flush(),
            Sink::Memory(_) => Ok(()),
            Sink::Python(obj) => Python::attach(|py| {
                let obj = obj.bind(py);
                if obj.hasattr("flush").map_err(|e| py_io_error(&e))? {
                    obj.call_method0("flush").map_err(|e| py_io_error(&e))?;
                }
                Ok(())
            }),
        }
    }
}

/// Encodes PCM at 48, 24, 16, 12 or 8 kHz, given a piece at a time, into an
/// Ogg Opus file.
///
/// Each full 20 ms frame is coded as one fullband packet, and each page is
/// written as soon as it is full. :meth:`finish` codes the rest, pads to
/// cover the encoder delay, and writes the last page, so the file decodes
/// back to exactly the number of frames written.
///
/// Use it as a context manager to call :meth:`finish` on leaving the block.
/// Without :meth:`finish` the file has no end and is not valid.
///
/// Parameters
/// ----------
/// dest : str, os.PathLike, file object, or None
///     A path to create (an existing file is replaced), a binary file object
///     with ``write(b)``, or ``None`` to build the file in memory and return
///     it from :meth:`finish`.
/// channels : int
///     1 (mono) or 2 (stereo).
/// bitrate : int, optional
///     Target bit rate in bits/s. Above 40 000 the encoder codes CELT, at or
///     below it hybrid. Defaults to 64 000.
/// tags : dict[str, str] or list[tuple[str, str]], optional
///     User comments, such as ``{"TITLE": "Song"}``. Defaults to none.
/// vendor : str, optional
///     Vendor string for the comment header. Defaults to ``"ruopus"``.
/// serial : int, optional
///     Serial number of the Ogg stream. Defaults to 1.
/// input_sample_rate : int, optional
///     Sample rate of the PCM passed to :meth:`write`: 48000, 24000, 16000,
///     12000 or 8000. It is also stored in the header. Below 48 kHz the
///     audio is coded at its own rate, with the bandwidth capped at what the
///     rate carries. A decoder at 48 kHz returns ``48000 //
///     input_sample_rate`` times as many frames as were written. Defaults to
///     48 000.
///
/// Raises
/// ------
/// ValueError
///     When ``channels`` is not 1 or 2, or ``input_sample_rate`` is not one
///     of the five rates.
/// OSError
///     When creating or writing the file fails.
///
/// Examples
/// --------
/// >>> import numpy as np, ruopus
/// >>> with ruopus.OggOpusStreamEncoder("out.opus", 2, bitrate=96_000) as enc:
/// ...     for _ in range(10):
/// ...         enc.write(np.zeros((4800, 2), dtype=np.float32))
#[pyclass(module = "ruopus", name = "OggOpusStreamEncoder")]
pub struct OggOpusStreamEncoder {
    inner: Option<crate::ogg::OggOpusStreamEncoder<Sink>>,
    channels: usize,
}

impl OggOpusStreamEncoder {
    fn get(&mut self) -> PyResult<&mut crate::ogg::OggOpusStreamEncoder<Sink>> {
        self.inner
            .as_mut()
            .ok_or_else(|| PyValueError::new_err("the encoder is finished"))
    }
}

/// Reads `tags` as a dict or a sequence of `(tag, value)` pairs.
fn extract_tags(tags: &Bound<'_, PyAny>) -> PyResult<Vec<(String, String)>> {
    if let Ok(dict) = tags.cast::<PyDict>() {
        dict.iter().map(|(k, v)| Ok((k.extract()?, v.extract()?))).collect()
    } else {
        tags.extract()
    }
}

#[pymethods]
impl OggOpusStreamEncoder {
    #[new]
    #[pyo3(signature = (
        dest: "str | os.PathLike[str] | typing.BinaryIO | None",
        channels,
        *,
        bitrate = 64_000,
        tags: "dict[str, str] | list[tuple[str, str]] | None" = None,
        vendor = "ruopus",
        serial = 1,
        input_sample_rate = 48_000,
    ))]
    #[allow(clippy::too_many_arguments, reason = "keyword-only Python constructor")]
    fn new(
        py: Python<'_>,
        dest: Option<&Bound<'_, PyAny>>,
        channels: usize,
        bitrate: u32,
        tags: Option<&Bound<'_, PyAny>>,
        vendor: &str,
        serial: u32,
        input_sample_rate: u32,
    ) -> PyResult<Self> {
        let mut opus_tags = OpusTags {
            vendor: vendor.as_bytes().to_vec(),
            comments: Vec::new(),
        };
        if let Some(tags) = tags {
            for (tag, value) in extract_tags(tags)? {
                opus_tags.push(&tag, &value);
            }
        }
        let options = OggOpusEncodeOptions {
            bitrate,
            tags: opus_tags,
            serial,
            input_sample_rate,
        };
        if channels != 1 && channels != 2 {
            return Err(PyValueError::new_err("channels must be 1 or 2"));
        }
        let sink = match dest {
            None => Sink::Memory(Vec::new()),
            Some(obj) if obj.hasattr("write")? => Sink::Python(obj.clone().unbind()),
            Some(obj) => Sink::File(BufWriter::new(File::create(obj.extract::<PathBuf>()?)?)),
        };
        let inner = py.detach(|| crate::ogg::OggOpusStreamEncoder::new(sink, channels, &options))?;
        Ok(Self {
            inner: Some(inner),
            channels,
        })
    }

    /// Number of input channels.
    #[getter]
    fn channels(&self) -> usize {
        self.channels
    }

    /// The identification header written at the start of the file.
    #[getter]
    fn head(&self) -> PyResult<OpusHead> {
        let enc = self
            .inner
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("the encoder is finished"))?;
        Ok(OpusHead::from(enc.head().clone()))
    }

    /// Frames passed to :meth:`write` so far.
    #[getter]
    fn frames_written(&self) -> PyResult<u64> {
        let enc = self
            .inner
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("the encoder is finished"))?;
        Ok(enc.frames_written())
    }

    /// The encoder has been finished.
    #[getter]
    fn finished(&self) -> bool {
        self.inner.is_none()
    }

    /// Adds PCM at ``input_sample_rate``. Each full 20 ms frame is coded and
    /// written; the rest waits for the next call or for :meth:`finish`.
    ///
    /// Parameters
    /// ----------
    /// pcm : numpy.ndarray
    ///     ``float32`` PCM in ``[-1, 1]``: 1-D interleaved, or 2-D
    ///     ``(frames, channels)``. Any number of frames.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     When the shape does not match :attr:`channels`, or the encoder is
    ///     finished.
    /// EncodeError
    ///     When a frame cannot be coded.
    /// OSError
    ///     When writing fails.
    #[pyo3(signature = (pcm: "numpy.typing.NDArray[numpy.float32]"))]
    fn write(&mut self, py: Python<'_>, pcm: PyReadonlyArrayDyn<'_, f32>) -> PyResult<()> {
        let channels = self.channels;
        let enc = self.get()?;
        let pcm = borrow_interleaved_f32(&pcm, channels)?;
        Ok(py.detach(|| enc.write(&pcm))?)
    }

    /// Writes every finished page, then flushes the destination.
    ///
    /// Afterwards the destination holds the start of the final file, ending
    /// on a page boundary. Up to about one second of coded audio (the page
    /// being filled) and any samples short of a full 20 ms frame stay
    /// buffered until more audio arrives or :meth:`finish` is called. A
    /// flush does not change the bytes of the file.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     When the encoder is finished.
    /// OSError
    ///     When writing or flushing fails.
    fn flush(&mut self, py: Python<'_>) -> PyResult<()> {
        let enc = self.get()?;
        Ok(py.detach(|| enc.flush())?)
    }

    /// Codes the remaining samples, writes the last page and flushes.
    ///
    /// Returns
    /// -------
    /// bytes or None
    ///     The whole file when ``dest`` was ``None``; otherwise ``None``. A
    ///     file opened from a path is closed; a file object passed in is
    ///     flushed and left open.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     When the encoder is already finished.
    /// EncodeError
    ///     When a frame cannot be coded.
    /// OSError
    ///     When writing fails.
    #[pyo3(signature = () -> "bytes | None")]
    fn finish<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyBytes>>> {
        let enc = self
            .inner
            .take()
            .ok_or_else(|| PyValueError::new_err("the encoder is finished"))?;
        let sink = py.detach(|| enc.finish())?;
        match sink {
            Sink::Memory(v) => Ok(Some(PyBytes::new(py, &v))),
            Sink::File(f) => {
                // Flushes the buffer; dropping the file closes it.
                f.into_inner().map_err(|e| PyErr::from(e.into_error()))?;
                Ok(None)
            },
            Sink::Python(_) => Ok(None),
        }
    }

    fn __enter__(slf: Py<Self>) -> Py<Self> {
        slf
    }

    /// Calls :meth:`finish` when the block ends normally. When it ends with
    /// an exception, the file is left unfinished and the exception goes on.
    #[pyo3(signature = (exc_type = None, _exc_value = None, _traceback = None))]
    fn __exit__(
        &mut self,
        py: Python<'_>,
        exc_type: Option<&Bound<'_, PyAny>>,
        _exc_value: Option<&Bound<'_, PyAny>>,
        _traceback: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        if exc_type.is_some_and(|t| !t.is_none()) {
            self.inner = None;
            return Ok(());
        }
        if self.inner.is_some() {
            self.finish(py)?;
        }
        Ok(())
    }

    fn __repr__(&self) -> String {
        match &self.inner {
            Some(e) => format!(
                "OggOpusStreamEncoder(channels={}, pre_skip={}, frames_written={})",
                self.channels,
                e.head().pre_skip,
                e.frames_written()
            ),
            None => format!("OggOpusStreamEncoder(channels={}, finished)", self.channels),
        }
    }
}
