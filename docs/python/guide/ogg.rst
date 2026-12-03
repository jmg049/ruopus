Ogg Opus Files
==============

Ogg Opus (`RFC 7845 <https://www.rfc-editor.org/rfc/rfc7845>`_) is the
standard container for Opus audio. ruopus provides two convenience functions,
:func:`~ruopus.encode_ogg_opus` and :func:`~ruopus.decode_ogg_opus`, that
handle the full container round-trip in a single call, plus the
:class:`~ruopus.OpusHead` identification-header object returned by the decoder.
To work a chunk at a time, see `Streaming`_.

Encoding to Ogg Opus
--------------------

:func:`~ruopus.encode_ogg_opus` takes raw 48 kHz float32 PCM and returns a
complete Ogg Opus file as ``bytes``:

.. code-block:: python

   import numpy as np
   import ruopus

   # Generate 3 seconds of stereo audio
   sr = 48_000
   t  = np.linspace(0, 3, sr * 3, dtype=np.float32)
   pcm = np.column_stack([
       np.sin(2 * np.pi * 440 * t),   # left:  A4
       np.sin(2 * np.pi * 880 * t),   # right: A5
   ])   # shape (144000, 2)

   ogg = ruopus.encode_ogg_opus(pcm, channels=2, bitrate=128_000)

   with open("output.opus", "wb") as f:
       f.write(ogg)

   print(f"Ogg Opus file: {len(ogg) / 1024:.1f} KB")

Input can also be a 1-D interleaved array (samples interleaved L, R, L, R, …):

.. code-block:: python

   flat_pcm = pcm.ravel()    # shape (288000,)
   ogg = ruopus.encode_ogg_opus(flat_pcm, channels=2, bitrate=128_000)

Decoding from Ogg Opus
-----------------------

:func:`~ruopus.decode_ogg_opus` handles the complete demuxing pipeline:

- Reads the ``OpusHead`` identification header
- Applies the :attr:`~ruopus.OpusHead.pre_skip` (discards leading silence)
- Trims trailing granule padding
- Applies the :attr:`~ruopus.OpusHead.output_gain_q8` to the decoded PCM

.. code-block:: python

   with open("input.opus", "rb") as f:
       data = f.read()

   pcm, head = ruopus.decode_ogg_opus(data)

   print(f"Channels:    {head.channel_count}")
   print(f"Input rate:  {head.input_sample_rate} Hz")
   print(f"Pre-skip:    {head.pre_skip} samples")
   print(f"Output gain: {head.output_gain_q8} (Q7.8 dB)")
   print(f"Decoded PCM: {pcm.shape}, dtype={pcm.dtype}")

The output is always ``float32`` at 48 kHz, shaped ``(frames, channels)``.

Reading the OpusHead
--------------------

The :class:`~ruopus.OpusHead` object exposes every field of the RFC 7845
identification header:

.. code-block:: python

   pcm, head = ruopus.decode_ogg_opus(data)

   print(repr(head))
   # OpusHead(version=1, channel_count=2, pre_skip=312,
   #          input_sample_rate=44100, mapping_family=0)

   # Round-trip the header back to bytes (e.g. for remuxing):
   header_bytes = head.to_bytes()

:func:`~ruopus.decode_ogg_opus` decodes every channel mapping family,
including surround files. To decode surround packets yourself, see
:doc:`multistream`.

Round-Trip Fidelity
-------------------

A full encode → decode round-trip gives back exactly as many frames as went
in, lined up with the input. The pre-skip removes the encoder delay at the
start, and the last page's granule position trims the padding at the end. The
only difference is the codec's lossy compression:

.. code-block:: python

   import numpy as np
   import ruopus

   original = np.random.randn(48_000).astype(np.float32)
   ogg      = ruopus.encode_ogg_opus(original, channels=1, bitrate=256_000)
   decoded, head = ruopus.decode_ogg_opus(ogg)

   assert decoded.shape == (len(original), 1)
   rms_err = np.sqrt(np.mean((original - decoded[:, 0]) ** 2))
   print(f"RMS error vs original: {rms_err:.6f}")

Streaming
---------

:class:`~ruopus.OggOpusStreamEncoder` and :class:`~ruopus.OggOpusStreamDecoder`
work a chunk at a time, so a long file never has to fit in memory.

The encoder takes PCM pieces of any length and writes each Ogg page as soon as
it is full. The destination is a path, a binary file object, or ``None`` to
build the file in memory. Leaving the ``with`` block calls
:meth:`~ruopus.OggOpusStreamEncoder.finish`, which writes the end of the file:

.. code-block:: python

   import numpy as np
   import ruopus

   with ruopus.OggOpusStreamEncoder(
       "speech.opus", 1, bitrate=48_000, tags={"TITLE": "Speech"}
   ) as enc:
       for chunk in microphone_chunks():      # float32, shape (n, 1)
           enc.write(chunk)

   # In memory: finish() returns the file as bytes.
   enc = ruopus.OggOpusStreamEncoder(None, 2)
   enc.write(np.zeros((48_000, 2), dtype=np.float32))
   data = enc.finish()

The encoder takes 48 kHz PCM unless you pass ``input_sample_rate``. With
``8000``, ``12000``, ``16000`` or ``24000`` it codes the audio at that rate,
with the bandwidth capped at what the rate carries, and stores the rate in the
header. The decoders always return 48 kHz, so a 16 kHz file decodes to three
times as many frames as were written:

.. code-block:: python

   enc = ruopus.OggOpusStreamEncoder(None, 1, input_sample_rate=16_000)
   enc.write(np.zeros((16_000, 1), dtype=np.float32))   # 1 s at 16 kHz
   pcm, head = ruopus.decode_ogg_opus(enc.finish())
   assert pcm.shape == (48_000, 1) and head.input_sample_rate == 16_000

The decoder reads a path, ``bytes``, or a binary file object. Its output
matches :func:`~ruopus.decode_ogg_opus` sample for sample:

.. code-block:: python

   with ruopus.OggOpusStreamDecoder("speech.opus") as dec:
       print(dec.channels, dec.duration, dec.get_tag("title"))
       while (chunk := dec.read(4800)).shape[0] > 0:   # 100 ms at a time
           process(chunk)

       dec.seek(48_000)            # jump to one second in
       second = dec.read(48_000)   # the next second

Output is 48 kHz by default. Pass ``sample_rate`` to decode at 24000, 16000,
12000 or 8000 instead, or ``sample_rate=None`` for the rate the header records
for the original audio. A file written from 16 kHz PCM then comes back at
16 kHz, with exactly the frames written. Frame counts, positions and seeks
are then in frames at that rate. :func:`~ruopus.decode_ogg_opus` takes the
same ``sample_rate``:

.. code-block:: python

   with ruopus.OggOpusStreamDecoder("speech.opus", sample_rate=None) as dec:
       print(dec.sample_rate)      # e.g. 16000 for a file made from 16 kHz audio

   pcm, head = ruopus.decode_ogg_opus(data, sample_rate=16000)

``read()`` with no argument returns everything left. :attr:`~ruopus.OggOpusStreamDecoder.duration`
and :meth:`~ruopus.OggOpusStreamDecoder.seek` need a source that can seek: a
path, ``bytes``, or a seekable file object.

A seek lands on the exact frame. To get there, the decoder restarts 80 ms
before the target and throws that output away, so the samples after a seek can
differ very slightly from a decode that started at the beginning. Pass a
longer ``preroll`` to get closer; one at least as long as the file matches
exactly.

Saving Decoded Audio
--------------------

The decoded float32 PCM can be saved with `audio_samples
<https://pypi.org/project/audio-samples/>`_:

.. code-block:: python

   import numpy as np
   import audio_samples as aus

   pcm, head = ruopus.decode_ogg_opus(data)
   samples = aus.AudioSamples.new_mono(pcm, 48_000)
   aus.io.save("decoded.wav", samples, as_type=np.float32)
