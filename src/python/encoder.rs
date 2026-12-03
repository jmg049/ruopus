//! The Opus encoder, exposed to Python as `ruopus.OpusEncoder`.

use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use super::enums::{Application, Bandwidth, Signal};
use super::numpy_io::borrow_interleaved_f32;

/// An Opus encoder for a single stream at 48, 24, 16, 12 or 8 kHz.
///
/// Encodes one frame of interleaved ``float32`` PCM at :attr:`sample_rate`
/// (a 1-D interleaved array, or a 2-D ``(frames, channels)`` array) into an
/// Opus packet returned as ``bytes``. Frame lengths are counted at
/// :attr:`sample_rate`: 20 ms is ``sample_rate // 50`` frames.
///
/// Below 48 kHz the input is coded at its own rate, not resampled to
/// 48 kHz first, and the audio bandwidth is capped at what the rate can
/// carry: narrowband at 8 kHz, mediumband at 12 kHz, wideband at 16 kHz,
/// super-wideband at 24 kHz. :attr:`bandwidth` and :attr:`max_bandwidth`
/// are lowered to that cap. Hybrid packets need 24 kHz or more. Configuration is exposed as properties
/// (:attr:`complexity`, :attr:`bitrate`, :attr:`dtx`, :attr:`bandwidth`, :attr:`signal`,
/// :attr:`application`, :attr:`max_bandwidth`); the encoder is stateful, so
/// feed it consecutive frames from one stream.
///
/// Parameters
/// ----------
/// channels : int
///     1 (mono) or 2 (stereo).
/// sample_rate : int, optional
///     Input sample rate in Hz: 48000, 24000, 16000, 12000 or 8000.
///     Defaults to 48000.
/// complexity : int, optional
///     Encode complexity 0-10 (higher is better quality and slower).
///     Defaults to 10.
/// bitrate : int or None, optional
///     Target bitrate in bits/s, or ``None`` for the per-mode default
///     (CBR filling ``max_bytes``). Defaults to ``None``.
/// dtx : bool, optional
///     Enable discontinuous transmission. Defaults to ``False``.
/// bandwidth : Bandwidth, optional
///     Coded audio bandwidth, lowered to what ``sample_rate`` carries.
///     Defaults to :attr:`Bandwidth.FullBand`.
///
/// Raises
/// ------
/// ValueError
///     When ``channels`` is not 1 or 2, or ``sample_rate`` is not one of the
///     five rates.
///
/// Examples
/// --------
/// >>> import numpy as np, ruopus
/// >>> enc = ruopus.OpusEncoder(2, bitrate=64000)
/// >>> frame = np.zeros((960, 2), dtype=np.float32)   # 20 ms stereo at 48 kHz
/// >>> packet = enc.encode(frame)
#[pyclass(module = "ruopus", name = "OpusEncoder")]
pub struct OpusEncoder {
    inner: crate::encoder::OpusEncoder,
    channels: usize,
    complexity: u8,
    bitrate: Option<u32>,
    dtx: bool,
    bandwidth: Bandwidth,
    bandwidth_forced: bool,
    vbr: bool,
    force_channels: Option<usize>,
    signal: Signal,
    application: Application,
    max_bandwidth: Bandwidth,
    inband_fec: bool,
    packet_loss_perc: u8,
}

/// One of the Rust encoder's `encode*` methods.
type EncodeFn = fn(&mut crate::encoder::OpusEncoder, &[f32], usize) -> Result<Vec<u8>, crate::encoder::EncodeError>;

impl OpusEncoder {
    fn encode_with<'py>(
        &mut self,
        py: Python<'py>,
        pcm: &PyReadonlyArrayDyn<'_, f32>,
        max_bytes: usize,
        f: EncodeFn,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let pcm = borrow_interleaved_f32(pcm, self.channels)?;
        let packet = py.detach(|| f(&mut self.inner, &pcm, max_bytes))?;
        Ok(PyBytes::new(py, &packet))
    }
}

#[pymethods]
impl OpusEncoder {
    #[new]
    #[pyo3(signature = (
        channels,
        *,
        sample_rate = 48_000,
        complexity = 10,
        bitrate = None,
        dtx = false,
        bandwidth = Bandwidth::FullBand,
        signal = Signal::Auto,
        application = Application::Audio,
        max_bandwidth = Bandwidth::FullBand,
        inband_fec = false,
        packet_loss_perc = 0,
    ))]
    #[allow(clippy::too_many_arguments, reason = "mirrors the Opus encoder control surface")]
    fn new(
        channels: usize,
        sample_rate: u32,
        complexity: u8,
        bitrate: Option<u32>,
        dtx: bool,
        bandwidth: Bandwidth,
        signal: Signal,
        application: Application,
        max_bandwidth: Bandwidth,
        inband_fec: bool,
        packet_loss_perc: u8,
    ) -> PyResult<Self> {
        let mut inner = crate::encoder::OpusEncoder::try_with_rate(sample_rate, channels)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        inner.set_complexity(complexity);
        inner.set_bitrate(bitrate);
        inner.set_dtx(dtx);
        inner.set_signal(signal.into());
        inner.set_application(application.into());
        inner.set_max_bandwidth(max_bandwidth.into());
        inner.set_bandwidth(bandwidth.into());
        inner.set_inband_fec(inband_fec);
        inner.set_packet_loss_perc(packet_loss_perc);
        // The encoder lowers both bandwidths to what the rate carries.
        let bandwidth = inner.bandwidth().into();
        let max_bandwidth = inner.max_bandwidth().into();
        Ok(Self {
            inner,
            channels,
            complexity: complexity.min(10),
            bitrate,
            dtx,
            bandwidth,
            bandwidth_forced: true,
            vbr: true,
            force_channels: None,
            signal,
            application,
            max_bandwidth,
            inband_fec,
            packet_loss_perc: packet_loss_perc.min(100),
        })
    }

    /// Number of channels (1 or 2).
    #[getter]
    fn channels(&self) -> usize {
        self.channels
    }

    /// Input sample rate in Hz (48000, 24000, 16000, 12000 or 8000).
    #[getter]
    fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    /// Encode complexity 0-10 (``OPUS_SET_COMPLEXITY``); higher is better
    /// quality and slower. Values above 10 are clamped.
    #[getter]
    fn get_complexity(&self) -> u8 {
        self.complexity
    }

    #[setter]
    fn set_complexity(&mut self, complexity: u8) {
        self.inner.set_complexity(complexity);
        self.complexity = complexity.min(10);
    }

    /// Target bitrate in bits/s, or ``None`` for the per-mode default
    /// (``OPUS_SET_BITRATE``). For CELT this selects VBR with ``max_bytes`` as a
    /// ceiling; ``None`` restores CBR.
    #[getter]
    fn get_bitrate(&self) -> Option<u32> {
        self.bitrate
    }

    #[setter]
    fn set_bitrate(&mut self, bitrate: Option<u32>) {
        self.inner.set_bitrate(bitrate);
        self.bitrate = bitrate;
    }

    /// Whether discontinuous transmission is enabled (``OPUS_SET_DTX``).
    #[getter]
    fn get_dtx(&self) -> bool {
        self.dtx
    }

    #[setter]
    fn set_dtx(&mut self, on: bool) {
        self.inner.set_dtx(on);
        self.dtx = on;
    }

    /// In-band forward error correction (``OPUS_SET_INBAND_FEC``). When enabled,
    /// SILK-mode packets carry a redundant LBRR copy of the previous packet's
    /// frame(s), so a lost packet can be recovered from its successor via
    /// :meth:`OpusDecoder.decode_fec`.
    #[getter]
    fn get_inband_fec(&self) -> bool {
        self.inband_fec
    }

    #[setter]
    fn set_inband_fec(&mut self, on: bool) {
        self.inner.set_inband_fec(on);
        self.inband_fec = on;
    }

    /// Expected packet-loss percentage 0-100 (``OPUS_SET_PACKET_LOSS_PERC``),
    /// clamped. Biases the encoder toward loss-robust coding.
    #[getter]
    fn get_packet_loss_perc(&self) -> u8 {
        self.packet_loss_perc
    }

    #[setter]
    fn set_packet_loss_perc(&mut self, perc: u8) {
        self.inner.set_packet_loss_perc(perc);
        self.packet_loss_perc = perc.min(100);
    }

    /// Variable bitrate (``OPUS_SET_VBR``). ``True`` (default) makes a set
    /// bitrate a VBR target; ``False`` codes constant bitrate (a fixed byte
    /// count per CELT frame at the target rate).
    #[getter]
    fn get_vbr(&self) -> bool {
        self.vbr
    }

    #[setter]
    fn set_vbr(&mut self, vbr: bool) {
        self.inner.set_vbr(vbr);
        self.vbr = vbr;
    }

    /// Forced coded audio bandwidth (``OPUS_SET_BANDWIDTH``). Setting this pins
    /// the bandwidth so :meth:`encode_auto` uses it instead of choosing one
    /// from the signal; call :meth:`set_auto_bandwidth` to restore automatic
    /// selection.
    #[getter]
    fn get_bandwidth(&self) -> Bandwidth {
        self.bandwidth
    }

    #[setter]
    fn set_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.inner.set_bandwidth(bandwidth.into());
        self.bandwidth = self.inner.bandwidth().into();
        self.bandwidth_forced = true;
    }

    /// Restore automatic bandwidth selection (``OPUS_SET_BANDWIDTH`` with
    /// ``OPUS_AUTO``): :meth:`encode_auto` picks the bandwidth from the signal's
    /// spectral content and the bitrate, capped by :attr:`max_bandwidth`.
    fn set_auto_bandwidth(&mut self) {
        self.inner.set_auto_bandwidth();
        self.bandwidth_forced = false;
    }

    /// Whether a bandwidth has been forced (vs automatic selection).
    #[getter]
    fn get_bandwidth_forced(&self) -> bool {
        self.bandwidth_forced
    }

    /// Signal-content hint (``OPUS_SET_SIGNAL``): :attr:`Signal.Voice` biases
    /// the automatic mode decision toward SILK / hybrid, :attr:`Signal.Music`
    /// toward CELT, and :attr:`Signal.Auto` (default) lets the analysis decide.
    #[getter]
    fn get_signal(&self) -> Signal {
        self.signal
    }

    #[setter]
    fn set_signal(&mut self, signal: Signal) {
        self.inner.set_signal(signal.into());
        self.signal = signal;
    }

    /// Coding application / latency profile (``OPUS_SET_APPLICATION``).
    /// :attr:`Application.RestrictedLowDelay` forces CELT-only coding;
    /// :attr:`Application.Voip` biases toward speech; :attr:`Application.Audio`
    /// (default) is the balanced general profile.
    #[getter]
    fn get_application(&self) -> Application {
        self.application
    }

    #[setter]
    fn set_application(&mut self, application: Application) {
        self.inner.set_application(application.into());
        self.application = application;
    }

    /// Ceiling on automatic bandwidth selection (``OPUS_SET_MAX_BANDWIDTH``).
    /// Has no effect while a bandwidth is forced via :attr:`bandwidth`.
    #[getter]
    fn get_max_bandwidth(&self) -> Bandwidth {
        self.max_bandwidth
    }

    #[setter]
    fn set_max_bandwidth(&mut self, bandwidth: Bandwidth) {
        self.inner.set_max_bandwidth(bandwidth.into());
        self.max_bandwidth = self.inner.max_bandwidth().into();
    }

    /// Force the coded channel count (``OPUS_SET_FORCE_CHANNELS``).
    ///
    /// ``None`` (``OPUS_AUTO``, the default) codes the configured channels.
    /// ``1`` on a stereo encoder downmixes the stereo input to mono (the
    /// ``(l + r) / 2`` average) and codes mono packets; the configured channel
    /// count and the input layout are unchanged. ``2`` on a mono encoder is a
    /// no-op. Switching the coded count rebuilds the coders.
    ///
    /// Raises
    /// ------
    /// ValueError
    ///     If set to a value other than ``None``, 1, or 2.
    #[getter]
    fn get_force_channels(&self) -> Option<usize> {
        self.force_channels
    }

    #[setter]
    fn set_force_channels(&mut self, force: Option<usize>) -> PyResult<()> {
        self.inner
            .try_set_force_channels(force)
            .map_err(|_| PyValueError::new_err("force_channels must be None, 1, or 2"))?;
        self.force_channels = force;
        Ok(())
    }

    /// The encoder's algorithmic delay in samples at 48 kHz
    /// (``OPUS_GET_LOOKAHEAD``).
    ///
    /// The number of leading output samples to skip (``pre_skip``) to align the
    /// decoded output with the input: 120 in every mode. CELT's delay is its
    /// MDCT overlap, and SILK and hybrid frames are held back to match it.
    #[getter]
    fn lookahead(&self) -> u32 {
        self.inner.lookahead()
    }

    /// The range coder state after the last packet (``OPUS_GET_FINAL_RANGE``).
    ///
    /// A conformant decoder finishes the same packet with this exact value.
    #[getter]
    fn final_range(&self) -> u32 {
        self.inner.final_range()
    }

    /// Reset the encoder to its freshly-created state (``OPUS_RESET_STATE``).
    ///
    /// Keeps the configuration (channels, complexity, bitrate, bandwidth, DTX)
    /// but drops all cross-frame history, so the next packet is coded as if it
    /// were the first.
    fn reset(&mut self) {
        self.inner.reset();
    }

    /// Encode one frame, automatically choosing SILK, hybrid, or CELT.
    ///
    /// The mode is chosen per frame from a signal analysis (speech-vs-music and
    /// spectral extent) together with the :attr:`signal` hint, the
    /// :attr:`application` profile and the target bitrate, with cross-frame
    /// hysteresis. When no bandwidth is forced, the coded bandwidth is selected
    /// automatically and capped by :attr:`max_bandwidth`.
    ///
    /// Parameters
    /// ----------
    /// pcm : numpy.ndarray
    ///     Interleaved ``float32`` PCM in ``[-1, 1]`` at :attr:`sample_rate`:
    ///     a 1-D array or a 2-D ``(frames, channels)`` array. The frame must
    ///     be 2.5, 5, 10, 20, 40 or 60 ms (at 48 kHz: 120, 240, 480, 960,
    ///     1920 or 2880 frames).
    /// max_bytes : int, optional
    ///     Output budget in bytes, ``3..=1275``. Defaults to 1275.
    ///
    /// Returns
    /// -------
    /// bytes
    ///     The encoded Opus packet (including its TOC byte).
    ///
    /// Raises
    /// ------
    /// EncodeError
    ///     For an unsupported frame size or an unusable budget.
    #[pyo3(signature = (pcm: "numpy.typing.NDArray[numpy.float32]", max_bytes = 1275))]
    fn encode_auto<'py>(
        &mut self,
        py: Python<'py>,
        pcm: PyReadonlyArrayDyn<'_, f32>,
        max_bytes: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.encode_with(py, &pcm, max_bytes, crate::encoder::OpusEncoder::encode_auto)
    }

    /// Encode one frame as CELT-only.
    ///
    /// Parameters
    /// ----------
    /// pcm : numpy.ndarray
    ///     Interleaved ``float32`` PCM at :attr:`sample_rate`; 2.5, 5, 10 or
    ///     20 ms (at 48 kHz: 120, 240, 480 or 960 frames).
    /// max_bytes : int, optional
    ///     Output budget in bytes, ``3..=1275``. Defaults to 1275.
    ///
    /// Returns
    /// -------
    /// bytes
    ///     The encoded Opus packet.
    ///
    /// Raises
    /// ------
    /// EncodeError
    ///     For an unsupported frame size or an unusable budget.
    #[pyo3(signature = (pcm: "numpy.typing.NDArray[numpy.float32]", max_bytes = 1275))]
    fn encode<'py>(
        &mut self,
        py: Python<'py>,
        pcm: PyReadonlyArrayDyn<'_, f32>,
        max_bytes: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.encode_with(py, &pcm, max_bytes, crate::encoder::OpusEncoder::encode)
    }

    /// Encode one frame as SILK-only (speech).
    ///
    /// Parameters
    /// ----------
    /// pcm : numpy.ndarray
    ///     Interleaved ``float32`` PCM at :attr:`sample_rate`; 10, 20, 40 or
    ///     60 ms (at 48 kHz: 480, 960, 1920 or 2880 frames).
    /// max_bytes : int, optional
    ///     Output budget in bytes, ``3..=1275``. Defaults to 1275.
    ///
    /// Returns
    /// -------
    /// bytes
    ///     The encoded Opus packet.
    ///
    /// Raises
    /// ------
    /// EncodeError
    ///     For an unsupported frame size or an unusable budget.
    #[pyo3(signature = (pcm: "numpy.typing.NDArray[numpy.float32]", max_bytes = 1275))]
    fn encode_silk<'py>(
        &mut self,
        py: Python<'py>,
        pcm: PyReadonlyArrayDyn<'_, f32>,
        max_bytes: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.encode_with(py, &pcm, max_bytes, crate::encoder::OpusEncoder::encode_silk)
    }

    /// Encode one frame as hybrid (SILK low band + CELT high band).
    ///
    /// Parameters
    /// ----------
    /// pcm : numpy.ndarray
    ///     Interleaved ``float32`` PCM at :attr:`sample_rate` (24 or 48 kHz);
    ///     10 or 20 ms (at 48 kHz: 480 or 960 frames).
    /// max_bytes : int, optional
    ///     Output budget in bytes, ``3..=1275``. Defaults to 1275.
    ///
    /// Returns
    /// -------
    /// bytes
    ///     The encoded Opus packet.
    ///
    /// Raises
    /// ------
    /// EncodeError
    ///     For an unsupported frame size or an unusable budget.
    #[pyo3(signature = (pcm: "numpy.typing.NDArray[numpy.float32]", max_bytes = 1275))]
    fn encode_hybrid<'py>(
        &mut self,
        py: Python<'py>,
        pcm: PyReadonlyArrayDyn<'_, f32>,
        max_bytes: usize,
    ) -> PyResult<Bound<'py, PyBytes>> {
        self.encode_with(py, &pcm, max_bytes, crate::encoder::OpusEncoder::encode_hybrid)
    }

    fn __repr__(&self) -> String {
        format!(
            "OpusEncoder(channels={}, sample_rate={}, complexity={}, bitrate={}, dtx={})",
            self.channels,
            self.inner.sample_rate(),
            self.complexity,
            self.bitrate.map_or_else(|| "None".to_string(), |b| b.to_string()),
            if self.dtx { "True" } else { "False" },
        )
    }
}
