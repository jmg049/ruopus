"""Streaming Ogg Opus bindings: OggOpusStreamDecoder and OggOpusStreamEncoder."""

import io
from pathlib import Path

import numpy as np
import pytest

from ruopus import (
    OggError,
    OggOpusStreamDecoder,
    OggOpusStreamEncoder,
    OpusHead,
    decode_ogg_opus,
    encode_ogg_opus,
)

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"


def _signal(frames: int, channels: int) -> np.ndarray:
    t = np.arange(frames) / 48000.0
    cols = [0.3 * np.sin(2 * np.pi * (440.0 + 220.0 * c) * t) for c in range(channels)]
    return np.stack(cols, axis=1).astype(np.float32)


def _file(frames: int = 48000 + 123, channels: int = 2) -> tuple[np.ndarray, bytes]:
    pcm = _signal(frames, channels)
    return pcm, encode_ogg_opus(pcm, channels, 64000)


class NoSeek(io.RawIOBase):
    """A readable binary stream that cannot seek."""

    def __init__(self, data: bytes):
        self._inner = io.BytesIO(data)

    def readable(self):
        return True

    def readinto(self, b):
        return self._inner.readinto(b)


# ---- Decoder -------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["bytes", "bytearray", "memoryview", "file", "path", "str"])
def test_every_source_matches_decode_ogg_opus(kind, tmp_path):
    _, data = _file()
    want, _ = decode_ogg_opus(data)
    path = tmp_path / "a.opus"
    path.write_bytes(data)
    source = {
        "bytes": data,
        "bytearray": bytearray(data),
        "memoryview": memoryview(data),
        "file": io.BytesIO(data),
        "path": path,
        "str": str(path),
    }[kind]
    with OggOpusStreamDecoder(source) as dec:
        got = dec.read()
    assert got.dtype == np.float32
    assert got.shape == want.shape
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("chunk", [1, 100, 960, 4800, 100000])
def test_chunked_reads_join_to_the_whole_decode(chunk):
    _, data = _file()
    want, _ = decode_ogg_opus(data)
    dec = OggOpusStreamDecoder(data)
    parts = []
    while True:
        part = dec.read(chunk)
        assert part.shape[1] == 2
        if part.shape[0] == 0:
            break
        assert part.shape[0] <= chunk
        parts.append(part)
    np.testing.assert_array_equal(np.concatenate(parts), want)
    assert dec.position == want.shape[0]
    assert dec.read(10).shape == (0, 2)


def test_properties_of_a_real_file():
    data = (FIXTURES / "sine_mono.opus").read_bytes()
    want, head = decode_ogg_opus(data)
    dec = OggOpusStreamDecoder(data)
    assert dec.channels == 1
    assert dec.sample_rate == 48000
    assert isinstance(dec.head, OpusHead)
    assert dec.head.pre_skip == head.pre_skip == 312
    assert dec.duration == want.shape[0]
    assert isinstance(dec.vendor, str)
    assert "OggOpusStreamDecoder" in repr(dec)


def test_surround_file_decodes():
    data = (FIXTURES / "surround_51.opus").read_bytes()
    want, _ = decode_ogg_opus(data)
    dec = OggOpusStreamDecoder(io.BytesIO(data))
    assert dec.channels == 6
    np.testing.assert_array_equal(dec.read(), want)


def test_seek_lands_on_the_right_frame():
    _, data = _file()
    want, _ = decode_ogg_opus(data)
    dec = OggOpusStreamDecoder(io.BytesIO(data))
    for frame in [0, 1, 960, 20000, want.shape[0] - 5]:
        # A pre-roll as long as the file decodes from the start: exact.
        dec.seek(frame, preroll=10**9)
        assert dec.position == frame
        np.testing.assert_array_equal(dec.read(5), want[frame : frame + 5])
    dec.seek(20000)  # default 80 ms pre-roll: close, not always exact
    got = dec.read(480)
    assert dec.position == 20480
    err = np.sqrt(np.mean((got - want[20000:20480]) ** 2))
    assert err < 0.05
    dec.seek(want.shape[0])
    assert dec.read().shape == (0, 2)


def test_seek_past_the_end_is_a_value_error():
    _, data = _file()
    dec = OggOpusStreamDecoder(data)
    with pytest.raises(ValueError):
        dec.seek(dec.duration + 1)


def test_unseekable_source_reads_but_cannot_seek():
    _, data = _file()
    want, _ = decode_ogg_opus(data)
    dec = OggOpusStreamDecoder(NoSeek(data))
    np.testing.assert_array_equal(dec.read(1000), want[:1000])
    with pytest.raises(OSError):
        dec.seek(0)
    with pytest.raises(OSError):
        _ = dec.duration
    np.testing.assert_array_equal(dec.read(), want[1000:])


def test_not_an_opus_file_is_an_ogg_error():
    with pytest.raises(OggError):
        OggOpusStreamDecoder(b"not an ogg file at all" * 10)


def test_truncated_file_returns_frames_then_raises():
    # 20 s spans several pages; cut partway through one in the middle.
    _, data = _file(48000 * 20)
    dec = OggOpusStreamDecoder(data[: len(data) // 2 + 100])
    got = dec.read()
    assert got.shape[0] > 0
    with pytest.raises(OggError):
        dec.read()

    dec = OggOpusStreamDecoder(data[: len(data) // 2 + 100])
    total = 0
    with pytest.raises(OggError):
        while True:
            n = dec.read(1000).shape[0]
            assert n > 0
            total += n
    assert total == got.shape[0]


def test_missing_path_is_an_os_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        OggOpusStreamDecoder(tmp_path / "missing.opus")


def test_closed_decoder_raises():
    _, data = _file()
    dec = OggOpusStreamDecoder(data)
    dec.close()
    with pytest.raises(ValueError):
        dec.read(10)
    assert "closed" in repr(dec)


# ---- Encoder -------------------------------------------------------------------


@pytest.mark.parametrize("channels", [1, 2])
@pytest.mark.parametrize("frames", [0, 1, 959, 960, 961, 48000, 48000 + 123])
def test_encoder_in_memory_matches_encode_ogg_opus(channels, frames):
    pcm = _signal(frames, channels)
    enc = OggOpusStreamEncoder(None, channels)
    for start in range(0, frames, 700):
        enc.write(pcm[start : start + 700])
    assert enc.frames_written == frames
    data = enc.finish()
    assert enc.finished
    assert data == encode_ogg_opus(pcm, channels, 64000)
    out, _ = decode_ogg_opus(data)
    assert out.shape == (frames, channels)


def test_encoder_accepts_interleaved_1d_input():
    pcm = _signal(5000, 2)
    enc = OggOpusStreamEncoder(None, 2)
    enc.write(pcm.ravel())
    assert enc.finish() == encode_ogg_opus(pcm, 2, 64000)


def test_encoder_writes_a_path_and_a_file_object(tmp_path):
    pcm = _signal(30000, 2)
    path = tmp_path / "out.opus"
    with OggOpusStreamEncoder(path, 2, bitrate=96000) as enc:
        enc.write(pcm)
    buf = io.BytesIO()
    with OggOpusStreamEncoder(buf, 2, bitrate=96000) as enc:
        enc.write(pcm)
    assert enc.finished
    assert not buf.closed
    assert path.read_bytes() == buf.getvalue()
    out, _ = decode_ogg_opus(buf.getvalue())
    assert out.shape == pcm.shape


def test_encoder_flush_writes_full_pages_and_flushes_the_file_object():
    class Recorder(io.BytesIO):
        flushes = 0

        def flush(self):
            self.flushes += 1
            super().flush()

    pcm = _signal(3 * 48000 + 77, 2)
    buf = Recorder()
    enc = OggOpusStreamEncoder(buf, 2)
    enc.write(pcm[: 2 * 48000])
    enc.flush()
    assert buf.flushes == 1
    whole = encode_ogg_opus(pcm, 2, 64000)
    # The bytes so far start the final file; a flush does not change it.
    assert whole.startswith(buf.getvalue())
    assert len(buf.getvalue()) > 1000
    enc.write(pcm[2 * 48000 :])
    enc.finish()
    assert buf.getvalue() == whole
    with pytest.raises(ValueError):
        enc.flush()


def test_encoder_options_round_trip():
    pcm = _signal(10000, 1)
    enc = OggOpusStreamEncoder(
        None,
        1,
        bitrate=32000,
        tags={"TITLE": "Streamed", "ARTIST": "ruopus"},
        vendor="test vendor",
        serial=1234,
        input_sample_rate=24000,
    )
    assert enc.head.pre_skip == 120
    enc.write(pcm)
    data = enc.finish()
    dec = OggOpusStreamDecoder(data)
    assert dec.vendor == "test vendor"
    assert dec.tags == [("TITLE", "Streamed"), ("ARTIST", "ruopus")]
    assert dec.get_tag("title") == "Streamed"
    assert dec.get_tag("missing") is None
    assert dec.head.input_sample_rate == 24000
    # 24 kHz input decodes at 48 kHz to twice the frames.
    assert dec.read().shape == (20000, 1)

    enc = OggOpusStreamEncoder(None, 1, tags=[("A", "1"), ("A", "2")])
    assert OggOpusStreamDecoder(enc.finish()).tags == [("A", "1"), ("A", "2")]


@pytest.mark.parametrize("rate", [8000, 12000, 16000, 24000])
def test_encoder_codes_low_rate_input(rate):
    frames = rate + 77
    t = np.arange(frames) / rate
    pcm = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)
    enc = OggOpusStreamEncoder(None, 1, input_sample_rate=rate)
    enc.write(pcm)
    assert enc.frames_written == frames
    data = enc.finish()
    dec = OggOpusStreamDecoder(data)
    assert dec.head.input_sample_rate == rate
    # The decoder runs at 48 kHz: the same length, in 48 kHz frames.
    assert dec.read().shape == (frames * (48000 // rate), 1)


def test_encoder_rejects_bad_input():
    with pytest.raises(ValueError):
        OggOpusStreamEncoder(None, 3)
    with pytest.raises(ValueError):
        OggOpusStreamEncoder(None, 2, input_sample_rate=44100)
    enc = OggOpusStreamEncoder(None, 2)
    with pytest.raises(ValueError):
        enc.write(np.zeros((10, 1), dtype=np.float32))
    with pytest.raises(ValueError):
        enc.write(np.zeros(3, dtype=np.float32))
    assert enc.frames_written == 0
    enc.finish()
    with pytest.raises(ValueError):
        enc.finish()
    with pytest.raises(ValueError):
        enc.write(np.zeros((10, 2), dtype=np.float32))


def test_encoder_left_by_an_exception_is_not_finished():
    buf = io.BytesIO()
    with pytest.raises(RuntimeError):
        with OggOpusStreamEncoder(buf, 1) as enc:
            enc.write(_signal(2000, 1))
            raise RuntimeError("stop")
    assert enc.finished
    # Without finish, the buffered frames and the last page are never written.
    assert OggOpusStreamDecoder(buf.getvalue()).read().shape[0] < 2000


def _low_rate_file(rate: int, frames: int) -> bytes:
    t = np.arange(frames) / rate
    pcm = (0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32).reshape(-1, 1)
    out = io.BytesIO()
    with OggOpusStreamEncoder(out, 1, input_sample_rate=rate) as enc:
        enc.write(pcm)
    return out.getvalue()


@pytest.mark.parametrize("rate", [8000, 12000, 16000, 24000])
def test_decoder_at_the_input_rate_returns_the_frames_written(rate):
    frames = rate + 77
    data = _low_rate_file(rate, frames)
    with OggOpusStreamDecoder(data, sample_rate=None) as dec:
        assert dec.sample_rate == rate
        assert dec.duration == frames
        out = dec.read()
        assert out.shape == (frames, 1)
        assert dec.position == frames
        dec.seek(rate // 2)
        assert dec.position == rate // 2
    with OggOpusStreamDecoder(data, sample_rate=rate) as dec:
        assert dec.sample_rate == rate
        np.testing.assert_array_equal(dec.read(), out)
    pcm, head = decode_ogg_opus(data, sample_rate=None)
    assert head.input_sample_rate == rate
    np.testing.assert_array_equal(pcm, out)
    # The default stays 48 kHz.
    pcm48, _ = decode_ogg_opus(data)
    assert pcm48.shape[0] == frames * (48000 // rate)
    with OggOpusStreamDecoder(data) as dec:
        assert dec.sample_rate == 48000


def test_decoder_rejects_other_output_rates():
    _, data = _file()
    for rate in (0, 44100, 96000):
        with pytest.raises(ValueError):
            OggOpusStreamDecoder(data, sample_rate=rate)
        with pytest.raises(ValueError):
            decode_ogg_opus(data, sample_rate=rate)
