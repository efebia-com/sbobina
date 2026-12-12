# Audio made up for the tests: tones, silences and the containers they travel in.

import io
import wave
from pathlib import Path

import av
import numpy as np


RATE = 16000


# 16-bit mono samples of a 440 Hz tone, loud enough to count as speech.
def tone(seconds: float, rate: int = RATE) -> np.ndarray:
    steps = np.arange(int(seconds * rate))
    return (8000 * np.sin(2 * np.pi * 440 * steps / rate)).astype(np.int16)


def silence(seconds: float, rate: int = RATE) -> np.ndarray:
    return np.zeros(int(seconds * rate), dtype=np.int16)


def wav_bytes(samples: np.ndarray, rate: int = RATE, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(samples.tobytes())
    return buffer.getvalue()


def write_wav(path: Path, samples: np.ndarray) -> Path:
    path.write_bytes(wav_bytes(samples))
    return path


# What a program writing Matroska into a pipe can do: write, and never go back.
class _WriteOnly:
    def __init__(self) -> None:
        self.data = bytearray()

    def write(self, chunk: bytes) -> int:
        self.data += chunk
        return len(chunk)


def matroska_bytes(samples: np.ndarray, rate: int = RATE, title: str = "") -> bytes:
    sink = _WriteOnly()
    with av.open(sink, mode="w", format="matroska") as out:
        out.metadata["title"] = title
        stream = out.add_stream("pcm_s16le", rate=rate, layout="mono")
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = rate
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return bytes(sink.data)


# `samples` compressed by `codec` in `container`: audio that can be damaged, as PCM cannot.
def encoded(samples: np.ndarray, codec: str, container: str) -> bytes:
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format=container) as out:
        stream = out.add_stream(codec, rate=RATE, layout="mono")
        assert isinstance(stream, av.AudioStream)
        frame = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = RATE
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buffer.getvalue()


# `data` with a stretch in the middle, a tenth of it, overwritten by noise.
def damaged(data: bytes) -> bytes:
    start, length = len(data) // 2, len(data) // 10
    noise = np.random.default_rng(1).integers(0, 256, length, dtype=np.uint8).tobytes()
    return data[:start] + noise + data[start + length :]


# AAC frames with their headers whole and nothing but zeros inside: a stream that opens and
# of which no packet can be decoded.
def hollow_aac(samples: np.ndarray) -> bytes:
    data = bytearray(encoded(samples, "aac", "adts"))
    position = 0
    while position + 7 <= len(data):
        length = ((data[position + 3] & 3) << 11) | (data[position + 4] << 3) | (data[position + 5] >> 5)
        data[position + 7 : position + length] = bytes(length - 7)
        position += length
    return bytes(data)
