# Audio in, as it arrives. PyAV decodes any container to 16 kHz mono 16-bit blocks and the
# Chunker cuts them into stretches of about five minutes, at a quiet moment.
#
# Nothing is written anywhere, and memory holds one stretch at a time however long the audio
# is. faster-whisper's own decode_audio is not used for that reason: it decodes the whole file
# into memory first. The sample rate, the format and the scale are the ones it uses.

import contextlib
import gc
import sys
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

import av
import numpy as np

from errors import BadAudioError, NoAudioStreamError, reason


RATE = 16000
# The file argument that means standard input.
STDIN = Path("-")

TARGET_S = 300.0
# How far on either side of the target a quiet moment is looked for: a cut in the middle of a
# word is turned by Whisper into another word.
MARGIN_S = 20.0
_WINDOW_S = 0.25
_STRIDE_S = 0.0625
# A rest shorter than this at the end is not worth a call to the model.
MIN_CHUNK_S = 0.5
# A stretch this quiet all through, as the model would get it, has nothing to say and Whisper
# would fill it with words.
SILENCE_DBFS = -60.0


# What PyAV reads. It has no `name` on purpose: PyAV puts a file's name in the message of
# every error, and from there it would reach the log.
class _Nameless:
    def __init__(self, stream: BinaryIO) -> None:
        self._stream = stream
        # read1 hands over what a pipe has now instead of waiting for a full buffer.
        self._read = getattr(stream, "read1", stream.read)

    def read(self, size: int, /) -> bytes:
        return self._read(size)

    # PyAV asks this before it seeks: a pipe says no and is read as it comes.
    def seekable(self) -> bool:
        return self._stream.seekable()

    def seek(self, offset: int, whence: int = 0, /) -> int:
        return self._stream.seek(offset, whence)

    def tell(self) -> int:
        return self._stream.tell()


@contextlib.contextmanager
def open_input(path: Path) -> Generator[BinaryIO]:
    if path == STDIN:
        yield sys.stdin.buffer
        return
    try:
        stream = path.open("rb")
    except OSError as exc:
        # From None: the OSError names the file, and this traceback ends up in the log.
        raise BadAudioError(reason(exc)) from None
    with stream:
        yield stream


# The first audio stream of an open container.
class AudioStream:
    def __init__(self, container: av.container.InputContainer) -> None:
        self._container = container
        # What the container says, None when it does not (a stream still being written).
        self.total_s = container.duration / av.time_base if container.duration else None
        # Corrupt packets left out, and where the first of them was.
        self.skipped = 0
        self.skipped_at_s = 0.0
        self._decoded = 0

    def blocks(self) -> Iterator[np.ndarray]:
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        try:
            for frame in self._frames():
                # Timestamps are not trusted: time is counted in samples from the first one.
                frame.pts = None
                for out in resampler.resample(frame):
                    yield self._block(out)
            for out in resampler.resample(None):
                yield self._block(out)
        except av.FFmpegError as exc:
            raise BadAudioError(reason(exc)) from exc
        finally:
            # The resampler's buffers are only freed by a collection (faster-whisper #390).
            del resampler
            gc.collect()
        if self.skipped and not self._decoded:
            message = "no audio in it could be decoded"
            raise BadAudioError(message)

    def _block(self, frame: av.AudioFrame) -> np.ndarray:
        block = frame.to_ndarray().reshape(-1)
        self._decoded += block.size
        return block

    def _skip(self) -> None:
        if not self.skipped:
            self.skipped_at_s = self._decoded / RATE
        self.skipped += 1

    # A corrupt packet costs that packet; a demuxer that cannot go on ends the audio where
    # it is, as a truncated file does.
    def _frames(self) -> Iterator[av.AudioFrame]:
        try:
            for packet in self._container.demux(audio=0):
                try:
                    yield from packet.decode()
                except av.InvalidDataError:
                    self._skip()
        except av.InvalidDataError:
            self._skip()


@contextlib.contextmanager
def decoding(stream: BinaryIO) -> Generator[AudioStream]:
    try:
        container = av.open(_Nameless(stream), mode="r")
    except av.FFmpegError as exc:
        raise BadAudioError(reason(exc)) from exc
    with container:
        if not container.streams.audio:
            message = "there is no audio stream in it"
            raise NoAudioStreamError(message)
        yield AudioStream(container)


# A stretch of 16-bit audio starting `start_s` seconds after the first sample.
@dataclass(frozen=True)
class Chunk:
    start_s: float
    samples: np.ndarray

    @property
    def seconds(self) -> float:
        return self.samples.size / RATE


# The sample, between `low_s` and `high_s`, at the middle of the quietest window there, of
# int16 samples or of floats.
def quietest(samples: np.ndarray, low_s: float, high_s: float) -> int:
    window, stride = int(_WINDOW_S * RATE), int(_STRIDE_S * RATE)
    first = int(low_s * RATE)
    region = samples[first : int(high_s * RATE)].astype(np.float64)
    energy = np.concatenate(([0], np.cumsum(region * region)))
    starts = np.arange(0, max(region.size - window, 0) + 1, stride)
    ends = np.minimum(starts + window, region.size)
    mean = (energy[ends] - energy[starts]) / np.maximum(ends - starts, 1)
    return min(first + int(starts[np.argmin(mean)]) + window // 2, samples.size)


# Whether no window of `samples`, float within -1 and 1, reaches SILENCE_DBFS.
def silent(samples: np.ndarray) -> bool:
    step = int(_WINDOW_S * RATE)
    floor = 10 ** (SILENCE_DBFS / 10)
    return all(
        np.mean(np.square(samples[first : first + step], dtype=np.float64)) < floor
        for first in range(0, samples.size, step)
    )


# Blocks go in as they are decoded, chunks of about `target_s` seconds come out.
#
# One buffer for the whole stream, each block copied into it and let go: holding the blocks to
# join them later keeps thousands of decoded frames alive, and on macOS the memory kept
# growing with the length of the audio.
class Chunker:
    def __init__(self, target_s: float = TARGET_S, margin_s: float = MARGIN_S) -> None:
        self._low_s, self._high_s = target_s - margin_s, target_s + margin_s
        # A cut needs `margin_s` of audio beyond the target to look for quiet in: the buffer
        # is that long, and a chunk is cut off it each time it is full.
        self._buffer = np.empty(int(self._high_s * RATE), dtype=np.int16)
        self._held = 0
        # Samples already handed out, which is where the held ones start in the stream.
        self._given = 0

    def feed(self, block: np.ndarray) -> list[Chunk]:
        chunks = []
        while block.size:
            taken = min(block.size, self._buffer.size - self._held)
            self._buffer[self._held : self._held + taken] = block[:taken]
            self._held += taken
            block = block[taken:]
            if self._held == self._buffer.size:
                chunks.append(self._take(quietest(self._buffer, self._low_s, self._high_s)))
        return chunks

    def finish(self) -> list[Chunk]:
        if self._held < MIN_CHUNK_S * RATE:
            return []
        return [self._take(self._held)]

    def _take(self, count: int) -> Chunk:
        chunk = Chunk(self._given / RATE, self._buffer[:count].copy())
        self._buffer[: self._held - count] = self._buffer[count : self._held]
        self._held -= count
        self._given += count
        return chunk
