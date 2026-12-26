"""Synthetic WAV intake fixtures; no real recordings or optional servers."""

import io
import struct
import wave
from uuid import UUID

import pytest

from groovemirror_ml import phase5_upload as upload


def _wav(*, rate=8000, frames=200, width=2, channels=1):
    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((channels, width, rate, 0, "NONE", "not compressed"))
        writer.writeframes(b"\x01" * (frames * channels * width))
    return io.BytesIO(stream.getvalue())


def _validate(source, filename="recording.wav", mime="audio/wav"):
    upload.validate_wav(source, filename=filename, content_type=mime)


@pytest.mark.parametrize("width,channels", [(1, 1), (2, 1), (3, 2), (4, 2)])
def test_integer_pcm_width_and_channels(width, channels):
    source = _wav(width=width, channels=channels)
    _validate(source, "UPPERCASE.WAV", "audio/x-wav")
    assert source.tell() == 0


@pytest.mark.parametrize("name,mime", [("test.mp3", "audio/wav"), ("test.wav", "audio/mp3"),
                                       ("test.wav", None)])
def test_extension_and_mime_are_both_required(name, mime):
    with pytest.raises(upload.UploadError, match="WAV|wav") as err:
        _validate(_wav(), name, mime)
    assert (err.value.code, err.value.status_code) == ("unsupported_audio", 415)


def test_duration_and_size_boundaries(monkeypatch):
    source = _wav(frames=8000 * 30)
    monkeypatch.setattr(upload, "MAX_AUDIO_BYTES", len(source.getbuffer()))
    _validate(source)
    with pytest.raises(upload.UploadError) as err:
        _validate(_wav(frames=8000 * 30 + 1))
    assert err.value.code == "audio_too_large"
    monkeypatch.setattr(upload, "MAX_AUDIO_BYTES", 10 * 1024**2)
    with pytest.raises(upload.UploadError) as err:
        _validate(_wav(frames=8000 * 30 + 1))
    assert err.value.code == "audio_too_long"


@pytest.mark.parametrize("case", ["empty", "fake", "truncated", "data_overrun", "not_aligned",
                                  "float_encoding", "bad_block_align", "many_channels"])
def test_rejects_invalid_pcm_or_container_headers(case):
    original = bytearray(_wav().getvalue())
    if case == "empty":
        original = bytearray(_wav(frames=0).getvalue())
    elif case == "fake":
        original[:4] = b"OggS"
    elif case == "truncated":
        del original[-12:]
    elif case == "data_overrun":
        struct.pack_into("<I", original, 40, 402)
    elif case == "not_aligned":
        struct.pack_into("<I", original, 40, 399)
    elif case == "float_encoding":
        struct.pack_into("<H", original, 20, 3)
    elif case == "bad_block_align":
        struct.pack_into("<H", original, 32, 1)
    else:
        original = bytearray(_wav(channels=3).getvalue())
    with pytest.raises(upload.UploadError) as err:
        _validate(io.BytesIO(original))
    assert err.value.code == "invalid_wav"


def test_decode_must_read_entire_payload(monkeypatch):
    class ShortDecoder:
        format, subtype, channels, samplerate, frames = "WAV", "PCM_16", 1, 8000, 10000

        def __enter__(self):
            self.reads = 0
            return self

        def __exit__(self, *_):
            pass

        def read(self, frames, **kwargs):
            self.reads += 1
            return type("Block", (), {"shape": (frames - (self.reads == 2), 1)})()

    monkeypatch.setattr(upload.sf, "SoundFile", lambda stream: ShortDecoder())
    with pytest.raises(upload.UploadError, match="complete"):
        _validate(_wav(frames=10000))


def test_saved_audio_uses_generated_exclusive_key(tmp_path):
    source = _wav()
    analysis_id = UUID("01234567-89ab-cdef-0123-456789abcdef")
    root = tmp_path / "private"
    key = upload.save_wav(source, root, analysis_id)
    assert key == "01234567-89ab-cdef-0123-456789abcdef.wav"
    assert (root / key).read_bytes() == source.getvalue()
    with pytest.raises(FileExistsError):
        upload.save_wav(io.BytesIO(b"different"), root, analysis_id)
    assert (root / key).read_bytes() == source.getvalue()


def test_partial_write_is_removed(tmp_path):
    class BrokenSource(io.BytesIO):
        def read(self, size):
            if self.tell():
                raise OSError("synthetic read error")
            return super().read(size)

    analysis_id = UUID("01234567-89ab-cdef-0123-456789abcdef")
    with pytest.raises(OSError):
        upload.save_wav(BrokenSource(b"test"), tmp_path, analysis_id)
    assert list(tmp_path.iterdir()) == []
