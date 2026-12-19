# Qwen3-ASR on an Apple Silicon GPU through mlx-qwen3-asr, with its times from
# Qwen3-ForcedAligner.
#
# The model writes text, punctuated and without times; the aligner then says when each word of
# that text was spoken, without its punctuation. sentences.py makes segments out of the two.
#
# A stretch is handed to the model in pieces of at most 30 s, cut where it is quiet by the
# port's own function, which is how the model was measured. Each piece is aligned as soon as
# it is transcribed, so its segments come out while the rest of the stretch is still to do.
#
# A piece the port stops early on is heard again in halves (recovery.py).
#
# With the VAD the model still hears its pieces whole, pauses included, where it is more
# accurate than on the speech alone (docs/benchmarks.md). The VAD only decides what is kept:
# a segment with no speech under it is dropped, which is where the model invents words.
#
# MLX exists on Apple Silicon only, and the VAD comes with faster_whisper, which loads
# ctranslate2, which comes after cuda_libs.register(): hence the imports inside the functions.

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Protocol, TypedDict

import numpy as np
from huggingface_hub import snapshot_download

import machine
import recovery
from audio import RATE, silent
from config import QWEN_LANGUAGES, Checkpoint
from errors import UnsupportedOptionError
from segments import CutShort, Decode, Heard, Spoken
from sentences import split


_CODES = {name.casefold(): code for code, name in QWEN_LANGUAGES.items()}
# The port's word for a generation that ended by itself. Its others, `repetition` and
# `length`, leave the rest of the piece unsaid.
_COMPLETE = "eos"


@dataclass(frozen=True)
class _Info:
    language: str
    # The model names a language and does not say how sure it is.
    language_probability: float | None = None


# The local folder of `checkpoint`, downloaded if it is not there yet.
def fetch(checkpoint: Checkpoint, model_dir: Path | None) -> str:
    return snapshot_download(checkpoint.repo, revision=checkpoint.revision, cache_dir=model_dir)


# A word the aligner timed, from the start of its piece.
class Word(TypedDict):
    text: str
    start: float
    end: float


# What the port hands back for a piece: the fields read of its TranscriptionResult.
class Said(Protocol):
    @property
    def text(self) -> str: ...
    @property
    def language(self) -> str: ...
    @property
    def segments(self) -> list[Word] | None: ...
    @property
    def finish_reason(self) -> str | None: ...


# The port, loaded: what decoding calls of it.
@dataclass(frozen=True)
class Port:
    # A piece to text, detecting its language.
    listen: Callable[[np.ndarray], Said]
    # A piece in the language named, to text and the time of each of its words.
    transcribe: Callable[..., Said]
    # A stretch into pieces, each with the second of the stretch it starts at.
    split: Callable[[np.ndarray], list[tuple[np.ndarray, float]]]
    # A word into the units the aligner times it by, in the language named.
    tokenize: Callable[[str, str], list[str]]


def _no_times(language: str) -> UnsupportedOptionError:
    covered = ", ".join(QWEN_LANGUAGES)
    message = (
        f"Qwen3-ASR has no times for {language} here (it has them for {covered}): "
        "use a Whisper model, -m large-v3 or -m turbo"
    )
    return UnsupportedOptionError(message)


# The name Qwen takes for the language `code`, or the refusal of one it cannot time.
def language_name(code: str) -> str:
    if code.lower() not in QWEN_LANGUAGES:
        given = f"'{code}'"
        raise _no_times(given)
    return QWEN_LANGUAGES[code.lower()]


# Where the Silero VAD hears speech in `audio`, as (start, end) in seconds. After
# machine.ensure_available(), as everything from faster_whisper.
def _speech_spans(audio: np.ndarray) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    return [(span["start"] / RATE, span["end"] / RATE) for span in get_speech_timestamps(audio, VadOptions())]


def _touches(spans: list[tuple[float, float]], start: float, end: float) -> bool:
    return any(start < last and end > first for first, last in spans)


# The code of the first language the model names with some text to it, None when it writes
# nothing at all.
def _detect(port: Port, pieces: list[tuple[np.ndarray, float]]) -> str | None:
    unnamed = False
    for samples, _offset in pieces:
        said = port.listen(samples)
        if not said.text.strip():
            continue
        name = said.language.casefold()
        if name in ("", "unknown"):
            unnamed = True
            continue
        if name not in _CODES:
            detected = f"the language detected, {said.language},"
            raise _no_times(detected)
        return _CODES[name]
    if unnamed:
        message = "Qwen3-ASR named no language: give it with -l"
        raise UnsupportedOptionError(message)
    return None


# One decode of a piece starting `offset` seconds into the stretch.
def _hear(
    port: Port, name: str, heard: Callable[[float, float], bool] | None, samples: np.ndarray, offset: float
) -> recovery.Take:
    def units(word: str) -> int:
        return len(port.tokenize(word, name))

    said = port.transcribe(samples, language=name)
    words = said.segments or []
    # The aligner counts in steps of 80 ms and can put a word a few of them past the end of
    # its piece, over the start of the next one: no word ends after the audio it was heard in.
    length = samples.size / RATE
    times = [(offset + min(word["start"], length), offset + min(word["end"], length)) for word in words]
    spoken: list[Spoken] = [*split(said.text, units, times, offset, heard)]
    timed = [
        recovery.Timed(word["text"].casefold(), end)
        for word, (start, end) in zip(words, times, strict=True)
        if not heard or heard(start, end)
    ]
    cuts = [] if said.finish_reason == _COMPLETE else [CutShort(said.finish_reason or "unknown", offset)]
    return recovery.Take(spoken, timed, cuts)


def _segments(
    port: Port, pieces: list[tuple[np.ndarray, float]], name: str, heard: Callable[[float, float], bool] | None
) -> Iterator[Spoken | CutShort]:
    # A half of a piece is heard again under the same rule as a piece is.
    def worth(samples: np.ndarray, offset: float) -> bool:
        return not silent(samples) and (not heard or heard(offset, offset + samples.size / RATE))

    hear = partial(_hear, port, name, heard)
    for samples, offset in pieces:
        take = recovery.hear_all(samples, offset, hear=hear, worth=worth)
        yield from take.spoken
        yield from take.cuts


def load_port(path: str, aligner_path: str, *, compute_type: str) -> Port:
    machine.ensure_available()
    import mlx.core as mx
    from mlx_qwen3_asr import ForcedAligner, Session
    from mlx_qwen3_asr.chunking import split_audio_into_chunks
    from mlx_qwen3_asr.forced_aligner import ForcedAlignTextProcessor

    dtype = mx.float16 if compute_type == "float16" else mx.float32
    # Loading leaves gigabytes of freed buffers in MLX's cache: given back after each model, or
    # the next is loaded on top of them and the process peaks several gigabytes higher.
    session = Session(model=path, dtype=dtype)
    mx.clear_cache()
    aligner = ForcedAligner(aligner_path, dtype=dtype)
    # The aligner loads on first use: used once now, so that one that cannot be loaded is a
    # model that cannot be loaded, and the wait is part of loading it.
    aligner.align(np.zeros(RATE, dtype=np.float32), "ready", "English")
    mx.clear_cache()
    return Port(
        listen=session.transcribe,
        transcribe=partial(session.transcribe, return_timestamps=True, forced_aligner=aligner),
        split=split_audio_into_chunks,
        tokenize=ForcedAlignTextProcessor.tokenize_text,
    )


def load(path: str, aligner_path: str, *, compute_type: str, vad: bool) -> Decode:
    port = load_port(path, aligner_path, compute_type=compute_type)

    def decode(audio: np.ndarray, language: str | None) -> tuple[Iterator[Spoken | CutShort], Heard]:
        pieces = [(piece, offset) for piece, offset in port.split(audio) if not silent(piece)]
        heard = None
        if vad:
            heard = partial(_touches, _speech_spans(audio))
            # Nothing of a piece with no speech would be kept: it is not decoded at all.
            pieces = [(piece, offset) for piece, offset in pieces if heard(offset, offset + piece.size / RATE)]
        code = language or _detect(port, pieces)
        if code is None:
            return iter(()), _Info("")
        # A generator: the work happens as the segments are read.
        said = _segments(port, pieces, language_name(code), heard)
        if heard:
            said = (item for item in said if isinstance(item, CutShort) or heard(item.start, item.end))
        return said, _Info(code)

    return decode
