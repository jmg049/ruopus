# ruopus

[![Crates.io](https://img.shields.io/crates/v/ruopus.svg)](https://crates.io/crates/ruopus)
[![docs.rs](https://img.shields.io/docsrs/ruopus)](https://docs.rs/ruopus)
[![PyPI](https://img.shields.io/pypi/v/ruopus.svg)](https://pypi.org/project/ruopus/)
[![MSRV](https://img.shields.io/badge/rustc-1.85%2B-orange.svg)](https://blog.rust-lang.org/2025/02/20/Rust-1.85.0.html)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A pure-Rust implementation of the [Opus audio codec](https://opus-codec.org/)
([RFC 6716](https://www.rfc-editor.org/rfc/rfc6716)): decoder and encoder, with
no C and no FFI.

**Pure Rust. `unsafe` only in a few SIMD kernels, every one checked under
[Miri](https://github.com/rust-lang/miri). Runs on stable Rust**

> The decoder passes the official Opus conformance vectors, and the encoder produces standard Opus that libopus and ffmpeg decode.

Python bindings are available on [PyPI](https://pypi.org/project/ruopus/).


## Overview

`ruopus` is a from-scratch Rust implementation of Opus. It links no
`libopus`, needs no C toolchain, and exposes plain `&[u8]`/`&[i16]`/`&[f32]`
interfaces, so it embeds under any audio stack.

- Pure Rust, no FFI. Builds on `wasm32`. The decoder is `no_std` + `alloc`
  (build with `default-features = false, features = ["libm"]`); the encoder
  currently needs `std`.
- `unsafe` is denied by default. The only exceptions are a few `std::arch` SIMD
  hot loops, each carrying a `// SAFETY:` note ([`docs/unsafe.md`](docs/unsafe.md))
  and checked for undefined behaviour by Miri on both the SSE2 and AVX2 paths
  (`tools/miri.sh`). No `portable_simd`, no inline asm.
- Zero required dependencies. The default build adds one optional FFT crate for
  faster decoding; `default-features = false` is fully dependency-free.
- Needs Rust 1.85 or newer. The default `spectrograms` feature (and the Python
  bindings, which use it) need Rust 1.95, because the `spectrograms` crate does.

## Use

```toml
[dependencies]
ruopus = "0.2"
```

```rust
use ruopus::{OpusDecoder, OpusEncoder};

// Encode 48 kHz PCM (one 20 ms frame is 960 samples per channel, interleaved).
let mut enc = OpusEncoder::try_new(1)?; // channels
enc.set_bitrate(Some(24_000));
let pcm_960 = vec![0.0f32; 960];
let packet = enc.encode_auto(&pcm_960, 1275)?; // max_bytes: 3..=1275

// Decode Opus packets to interleaved f32 PCM.
let mut dec = OpusDecoder::try_with_rate(48_000, 1)?; // rate, channels
let pcm = dec.decode_packet(&packet)?;
```

The encoder also takes 8, 12, 16 and 24 kHz PCM: `OpusEncoder::try_with_rate(16_000, 1)` counts frames at 16 kHz (320 samples for 20 ms) and caps the audio bandwidth at what that rate carries. The Ogg stream encoder takes the same rates through `OggOpusEncodeOptions::input_sample_rate`.

```rust
// Whole Ogg Opus files.
let (pcm, head) = ruopus::decode_ogg_opus(&bytes)?;
let ogg = ruopus::try_encode_ogg_opus(&pcm, 2, 96_000)?;
```

```rust
// Stream an Ogg Opus file one page at a time, and seek in it.
use ruopus::ogg::OggOpusStreamDecoder;

let file = std::io::BufReader::new(std::fs::File::open("speech.opus")?);
let mut dec = OggOpusStreamDecoder::new(file)?;
dec.seek(48_000)?; // PCM frame 48 000: one second in
let mut buf = vec![0.0f32; 4800 * dec.channels()];
while dec.read_frames(&mut buf)? > 0 {
    // buf holds interleaved 48 kHz f32
}
```

`OggOpusStreamDecoder::new` decodes at 48 kHz. `try_with_rate` decodes at
24, 16, 12 or 8 kHz instead, and `at_input_rate` at the rate the header
records for the original audio. A file written from 16 kHz PCM then comes
back at 16 kHz with exactly the frames written.
`ruopus::ogg::decode_ogg_opus_at_rate` does the same for a whole file in
memory.

`OggOpusStreamEncoder` takes PCM a piece at a time and writes a complete
Ogg Opus file to any `std::io::Write`. `OggOpusStreamReader` gives packets
instead of PCM, and `OggOpusStreamWriter` writes packets as pages fill.

## Python

Install from [PyPI](https://pypi.org/project/ruopus/):

```sh
pip install ruopus
```

The bindings wrap `OpusDecoder` and `OpusEncoder` with NumPy interop: decoded
PCM is returned as a `(frames, channels) float32` array; the encoder accepts the
same shape or a flat interleaved array.

```python
import numpy as np
import ruopus

# Decode
dec = ruopus.OpusDecoder(channels=2, sample_rate=48_000)
pcm = dec.decode_packet(packet)          # ndarray (frames, 2), float32

# Encode
enc = ruopus.OpusEncoder(channels=2, bitrate=64_000)
frame = np.zeros((960, 2), dtype=np.float32)   # 20 ms at 48 kHz
packet = enc.encode(frame)               # bytes
```

## Performance

Measured against libopus 1.6.1 (SIMD-enabled C) on identical data, one core,
pinned to a single performance core: `cargo bench --bench vs_libopus --features
std`. Figures are x realtime; "ratio" is ruopus divided by libopus.

**Decode**

| Mode | ruopus | libopus | ratio |
|------|-------------|---------|-------|
| SILK wideband 16 kb/s | 2095x | 1171x | 1.79x |
| hybrid fullband 32 kb/s | 1199x | 850x | 1.41x |
| CELT fullband 64 kb/s | 1389x | 1566x | 0.89x |

Speech decode (SILK, hybrid) is faster than SIMD libopus. CELT trails on the
MDCT, where libopus's SIMD wins.

**Encode** (matched complexity: both at complexity 0)

| Mode | ruopus | libopus | ratio |
|------|-------------|---------|-------|
| SILK wideband 16 kb/s | 734x | 740x | 0.99x |
| hybrid fullband 32 kb/s | 560x | 562x | 1.00x |
| CELT fullband 64 kb/s | 1088x | 1092x | 1.00x |

At matched complexity, encode is at parity with libopus across all modes (it
does not yet spend cycles on delayed-decision NSQ or warped noise shaping,
which is most of the remaining gap at higher complexity settings). libopus's
default complexity is 10; ruopus has no complexity-dependent slowdown, so at
libopus's default it pulls ahead:

**Encode** (ruopus vs. libopus at libopus's default complexity 10)

| Mode | ruopus | libopus | ratio |
|------|-------------|---------|-------|
| SILK wideband 16 kb/s | 703x | 221x | 3.18x |
| hybrid fullband 32 kb/s | 424x | 193x | 2.20x |
| CELT fullband 64 kb/s | 693x | 432x | 1.60x |

## Conformance

Passes the official Opus conformance criterion: all twelve
[RFC 8251 test vectors](https://opus-codec.org/testvectors/) score 99.2 to 100%
on opus_compare, with per-packet final ranges bit-exact. Fetch the vectors with
`tools/fetch-testvectors.sh` (about 121 MB, not committed); the conformance
tests skip cleanly without them.

## License

MIT, see [LICENSE](LICENSE). The Opus format is royalty-free; see the
[Opus IPR statements](https://datatracker.ietf.org/ipr/search/?rfc=6716&submit=rfc).
