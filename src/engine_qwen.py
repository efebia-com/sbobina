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
from audio import RATE, silent
from config import Checkpoint
from engine_mlx import Timeline, speech_only
from errors import UnsupportedOptionError
from segments import CutShort, Decode, Heard, Spoken
from sentences import split


# The languages the aligner times with no other dependency (Japanese and Korean would need two
# more), by the code sbobina uses and the name Qwen takes.
LANGUAGES = {
    "de": "German",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "pt": "Portuguese",
    "ru": "Russian",
    "yue": "Cantonese",
    "zh": "Chinese",
}
_CODES = {name.casefold(): code for code, name in LANGUAGES.items()}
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
    covered = ", ".join(LANGUAGES)
    message = (
        f"Qwen3-ASR has no times for {language} here (it has them for {covered}): "
        "use a Whisper model, -m large-v3 or -m turbo"
    )
    return UnsupportedOptionError(message)


# The name Qwen takes for the language `code`, or the refusal of one it cannot time.
def language_name(code: str) -> str:
    if code not in LANGUAGES:
        given = f"'{code}'"
        raise _no_times(given)
    return LANGUAGES[code]


# A time span of the speech alone, on the audio the speech was taken from. Both ends go by
# the pause-free stretch the middle of the span is in, as faster-whisper does for words: a
# word ending where the VAD cut must not end after the pause.
def _original(timeline: Timeline | None, start: float, end: float) -> tuple[float, float]:
    if timeline is None:
        return start, end
    index = timeline.get_chunk_index((start + end) / 2)
    return timeline.get_original_time(start, index), timeline.get_original_time(end, index)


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


def _segments(
    port: Port, pieces: list[tuple[np.ndarray, float]], name: str, timeline: Timeline | None
) -> Iterator[Spoken | CutShort]:
    def units(word: str) -> int:
        return len(port.tokenize(word, name))

    for samples, offset in pieces:
        said = port.transcribe(samples, language=name)
        words = said.segments or []
        # The aligner counts in steps of 80 ms and can put a word a few of them past the end of
        # its piece, over the start of the next one: no word ends after the audio it was heard in.
        length = samples.size / RATE
        times = [
            _original(timeline, offset + min(word["start"], length), offset + min(word["end"], length))
            for word in words
        ]
        start = offset if timeline is None else timeline.get_original_time(offset)
        yield from split(said.text, units, times, start)
        if said.finish_reason != _COMPLETE:
            yield CutShort(said.finish_reason or "unknown", start)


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
        speech, timeline = speech_only(audio) if vad else (audio, None)
        pieces = [(piece, offset) for piece, offset in port.split(speech) if not silent(piece)]
        code = language or _detect(port, pieces)
        if code is None:
            return iter(()), _Info("")
        # A generator: the work happens as the segments are read.
        return _segments(port, pieces, language_name(code), timeline), _Info(code)

    return decode
