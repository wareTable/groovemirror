"""Validate a bounded integer PCM WAV before saving its original bytes privately."""

import os
import struct
from pathlib import Path
from typing import BinaryIO
from uuid import UUID

import soundfile as sf

MAX_AUDIO_BYTES = 10 * 1024**2
MAX_REQUEST_BYTES = MAX_AUDIO_BYTES + 64 * 1024
MAX_DURATION_SECONDS = 30
WAV_MIME_TYPES = {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}
_SUBTYPES = {8: "PCM_U8", 16: "PCM_16", 24: "PCM_24", 32: "PCM_32"}
_PCM_GUID = bytes.fromhex("0100000000001000800000aa00389b71")
_COPY_BYTES = 64 * 1024


class UploadError(ValueError):
    def __init__(self, code: str, message: str, status_code: int = 422):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


def _invalid_wav() -> UploadError:
    return UploadError("invalid_wav", "Upload a complete, nonempty integer PCM WAV recording.")


def _wav_header(source: BinaryIO, length: int) -> tuple[int, int, int, str]:
    # Some decoders silently shorten malformed or truncated RIFF data. Check the declared
    # bounds independently before opening the decoder, including chunks past the audio.
    header = source.read(12)
    if len(header) != 12 or header[:4] != b"RIFF" or header[8:] != b"WAVE":
        raise _invalid_wav()
    if struct.unpack_from("<I", header, 4)[0] != length - 8:
        raise _invalid_wav()

    config = None
    data_size = None
    pos = 12
    while pos < length:
        source.seek(pos)
        chunk_header = source.read(8)
        if len(chunk_header) != 8:
            raise _invalid_wav()
        kind, size = struct.unpack("<4sI", chunk_header)
        start = pos + 8
        pos = start + size + (size % 2)
        if pos > length:
            raise _invalid_wav()
        if kind == b"fmt ":
            if config is not None or size < 16:
                raise _invalid_wav()
            fmt = source.read(min(40, size))
            encoding, channels, rate, byte_rate, align, bits = struct.unpack_from("<HHIIHH", fmt)
            if encoding == 0xFFFE and size >= 40:
                extension_size, valid_bits = struct.unpack_from("<HH", fmt, 16)
                if not (22 <= extension_size <= size - 18 and 1 <= valid_bits <= bits
                        and fmt[24:40] == _PCM_GUID):
                    raise _invalid_wav()
            elif encoding != 1:
                raise _invalid_wav()
            if (channels not in {1, 2} or not rate or bits not in _SUBTYPES
                    or align != channels * (bits // 8) or byte_rate != rate * align):
                raise _invalid_wav()
            config = (channels, rate, align, _SUBTYPES[bits])
        elif kind == b"data":
            if config is None or data_size is not None or not size:
                raise _invalid_wav()
            data_size = size

    if config is None or data_size is None:
        raise _invalid_wav()
    channels, rate, align, subtype = config
    frames, remainder = divmod(data_size, align)
    if not frames or remainder:
        raise _invalid_wav()
    if frames > MAX_DURATION_SECONDS * rate:
        raise UploadError("audio_too_long", "WAV duration must not exceed 30 seconds.")
    return channels, rate, frames, subtype


def validate_wav(source: BinaryIO, *, filename: str | None, content_type: str | None) -> None:
    if not filename or not filename.lower().endswith(".wav"):
        raise UploadError("unsupported_audio", "Upload a .wav file.", 415)
    mime = (content_type or "").partition(";")[0].strip().lower()
    if mime not in WAV_MIME_TYPES:
        raise UploadError("unsupported_audio", "Use a WAV audio media type.", 415)

    try:
        length = source.seek(0, 2)
        if length > MAX_AUDIO_BYTES:
            raise UploadError("audio_too_large", "WAV file must not exceed 10 MiB.", 413)
        source.seek(0)
        channels, rate, frames, subtype = _wav_header(source, length)
        source.seek(0)
        with sf.SoundFile(source) as stream:
            if (stream.format not in {"WAV", "WAVEX"}
                    or (stream.channels, stream.samplerate, stream.frames, stream.subtype)
                    != (channels, rate, frames, subtype)):
                raise _invalid_wav()
            remaining = frames
            while remaining:
                batch = min(remaining, 8192)
                if stream.read(batch, dtype="int32", always_2d=True).shape != (batch, channels):
                    raise _invalid_wav()
                remaining -= batch
    except UploadError:
        raise
    except (OSError, RuntimeError, ValueError, struct.error) as exc:
        raise _invalid_wav() from exc
    finally:
        source.seek(0)


def save_wav(source: BinaryIO, audio_root: Path, analysis_id: UUID) -> str:
    """Save validated bytes under an exclusive generated key; drop partial writes."""
    audio_root = Path(audio_root)
    audio_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    key = f"{analysis_id}.wav"
    destination = audio_root / key
    source.seek(0)
    # Restrict the file on POSIX even when audio_root already existed; Windows inherits
    # the access controls of the configured private directory.
    output = open(destination, "xb", opener=lambda path, flags: os.open(path, flags, 0o600))
    try:
        with output:
            while chunk := source.read(_COPY_BYTES):
                output.write(chunk)
    except BaseException:
        destination.unlink(missing_ok=True)
        raise
    return key
