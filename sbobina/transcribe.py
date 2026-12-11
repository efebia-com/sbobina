"""The engine: an audio or video file in, transcription events out.

It prints nothing, and it is a generator rather than a function that returns at
the end. Whisper decodes one segment at a time and on a long recording minutes
pass before the last one: returning only the final result would leave the CLI
with nothing to show for all that time. This way the CLI receives every segment
as soon as it exists and can draw a real progress bar, anchored to the audio
duration.

Loading the model and transcribing with it are two steps, because they cost
different amounts and some callers want the second without the first. `load()`
returns an Engine holding the model, and the engine transcribes as many files as
it is handed. The one-shot command loads, transcribes one file and exits;
`--serve` loads once and then transcribes a phone call window after window, where
paying the load again for every few seconds of audio would leave the text half a
minute behind the voice.
"""

import os
import time
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeAlias

from sbobina import backend as backend_module
from sbobina import mlx_engine
from sbobina.config import CPU_BATCH_SIZE, DEFAULT_GPU_BATCH_SIZE, DEFAULT_MODEL, MLX_MODELS, MODELS
from sbobina.log import log


@dataclass(frozen=True)
class Segment:
    """A block of speech with its timings, in seconds from the start of the file."""

    index: int
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Started:
    """Emitted as soon as Whisper knows language and duration, before decoding."""

    language: str
    language_probability: float
    duration: float


@dataclass(frozen=True)
class Decoded:
    """A freshly decoded segment."""

    segment: Segment


@dataclass(frozen=True)
class Finished:
    """End of the transcription, with every segment and the time it took."""

    segments: list[Segment]
    elapsed: float


Event: TypeAlias = Started | Decoded | Finished


@dataclass(frozen=True)
class Options:
    """Everything the user can change about *decoding*. One dataclass, not eight parameters.

    Device and compute type deliberately do not live here: they are resolved once
    by `backend.resolve()` and travel as a `Backend`. Keeping a second copy in
    Options would let a caller set `Options(device="cpu")` and be ignored without
    a word, because the engine reads the Backend and nothing else.
    """

    model: str = DEFAULT_MODEL
    language: str | None = None
    batch_size: int | None = None
    vad: bool = True
    model_dir: Path | None = None


class UnknownModelError(ValueError):
    """Unrecognised model alias."""


def resolve_model(name: str, device: str) -> str:
    """From alias ('turbo') to the Hugging Face repo of *device*'s format, letting explicit repos through.

    Anyone wanting their own checkpoint passes it as 'user/repo': the slash is the
    criterion, because none of the aliases contains one. It has to be in the
    format of the device: CTranslate2's, or MLX's on an Apple Silicon GPU.
    """
    if "/" in name:
        return name
    models = MLX_MODELS if device == backend_module.DEVICE_MLX else MODELS
    if name not in models:
        known = ", ".join(models)
        raise UnknownModelError(f"unknown model '{name}'; available: {known}")
    return models[name]


def resolve_batch_size(requested: int | None, device: str, *, vad: bool) -> int:
    """How many windows to decode together.

    `vad` is keyword-only and has no default deliberately: a default is what lets
    a new caller forget the constraint below and bring the crash back, and a
    positional boolean would trip FBT001 under `select = ["ALL"]` anyway.
    """
    # Any batch above 1 sends transcribe() down the BatchedInferencePipeline path,
    # and that pipeline cuts its windows out of the clip_timestamps the VAD
    # produces. With the VAD off there is no other source for them: faster-whisper
    # raises "No clip timestamps found" on any audio longer than its 30 s chunk,
    # which is every real recording. Below 30 s it quietly falls back to one clip
    # covering the whole file, and that is the only reason --no-vad ever looked
    # like it worked — short test samples pass, the meeting recording does not.
    # So this wins over an explicit --batch-size instead of honouring it: the 1 is
    # a hard requirement of the library, not a tuning preference, and honouring
    # the 8 buys the user nothing but a RuntimeError raised after the model has
    # finished loading (82 s on a first run, download included).
    if not vad:
        return 1
    if requested is not None:
        return max(1, requested)
    return DEFAULT_GPU_BATCH_SIZE if device == backend_module.DEVICE_CUDA else CPU_BATCH_SIZE


class _Spoken(Protocol):
    """The three fields of a faster-whisper Segment the engine reads.

    Named structurally because faster-whisper cannot be imported at module level
    (cuda_libs says why), so its own Segment and TranscriptionInfo cannot be named
    here. Properties rather than plain attributes so that a read-only implementation,
    a NamedTuple say, would satisfy them too.
    """

    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def text(self) -> str: ...


class _Heard(Protocol):
    """The three fields of faster-whisper's TranscriptionInfo the engine reads."""

    @property
    def language(self) -> str: ...
    @property
    def language_probability(self) -> float: ...
    @property
    def duration(self) -> float: ...


# One file through a loaded model: faster-whisper's own `transcribe`, with every
# option that stays the same from file to file already bound. Path and language are
# all that is left, because they are all that a file changes.
Decode: TypeAlias = Callable[[str, str | None], tuple[Iterable[_Spoken], _Heard]]


@dataclass(frozen=True)
class Engine:
    """A model already loaded, transcribing as many files as it is handed.

    `repo` is what was loaded, for whoever has to say so: --serve puts it in the line
    that announces it is ready.
    """

    repo: str
    decode: Decode

    def transcribe(self, audio: Path, language: str | None) -> Iterator[Event]:
        """Transcribe *audio*, emitting one event per decoded segment.

        `language` is per file rather than fixed at load: a server transcribing
        several calls in a row cannot assume they are all in one language.
        """
        started_at = time.monotonic()
        segments_iter, info = self.decode(str(audio), language)

        yield Started(
            language=info.language,
            language_probability=info.language_probability,
            duration=info.duration,
        )

        collected: list[Segment] = []
        for raw in segments_iter:
            text = raw.text.strip()
            if not text:
                continue
            segment = Segment(index=len(collected) + 1, start=raw.start, end=raw.end, text=text)
            collected.append(segment)
            yield Decoded(segment)

        elapsed = time.monotonic() - started_at
        log.info("transcription complete", segments=len(collected), seconds=round(elapsed, 1))
        yield Finished(segments=collected, elapsed=elapsed)


def load(options: Options, resolved: backend_module.Backend) -> Engine:
    """Load the model *options* names onto the device *resolved* chose.

    The backend arrives already resolved instead of being computed here: the CLI
    shows it to the user before the model download starts, which on a first run is
    the longest wait of all.
    """
    repo = resolve_model(options.model, resolved.device)
    log.info("loading model", repo=repo, device=resolved.device, compute_type=resolved.compute_type)

    loading_since = time.monotonic()
    if resolved.device == backend_module.DEVICE_MLX:
        decode = mlx_engine.load(repo, resolved.compute_type, vad=options.vad, model_dir=options.model_dir)
    else:
        decode = _load_ctranslate2(repo, options, resolved)
    log.info("model loaded", seconds=round(time.monotonic() - loading_since, 1))

    return Engine(repo=repo, decode=decode)


def _load_ctranslate2(repo: str, options: Options, resolved: backend_module.Backend) -> Decode:
    """faster-whisper on CTranslate2: an NVIDIA GPU, or the CPU."""
    # Deferred import: WhisperModel pulls in ctranslate2, which must only be
    # loaded after cuda_libs.register() (see backend.ensure_available).
    backend_module.ensure_available()
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    batch_size = resolve_batch_size(options.batch_size, resolved.device, vad=options.vad)
    model = WhisperModel(
        repo,
        device=resolved.device,
        compute_type=resolved.compute_type,
        # Every core, where 0 would give CTranslate2's 4 whatever the machine has.
        # Not much on a Mac in float32 (large-v3 went from 1.2x to 1.3x realtime on
        # an M4 Pro, 10/12/2026), where the matrix unit and not the cores is the
        # limit; the MLX backend is the fast path there.
        cpu_threads=os.cpu_count() or 0,
        download_root=str(options.model_dir) if options.model_dir else None,
    )

    def decode(audio: str, language: str | None) -> tuple[Iterable[_Spoken], _Heard]:
        # `condition_on_previous_text=False` is not negotiable: with True, Whisper
        # uses the text it has already produced as context, and on a silence or a
        # patch of dirty audio it enters a loop, repeating the same sentence for
        # minutes. It is the most visible failure the model can produce, and it costs
        # some coherence across long-range references — a trade worth making.
        if batch_size > 1:
            # A pipeline per file rather than one kept beside the model: it is a
            # thin wrapper around the model, and the one piece of state it carries
            # (last_speech_timestamp) belongs to the file being transcribed.
            return BatchedInferencePipeline(model=model).transcribe(
                audio,
                batch_size=batch_size,
                language=language,
                condition_on_previous_text=False,
                vad_filter=options.vad,
            )
        # The same parameters, repeated rather than collected in a dict and
        # unpacked: faster-whisper is typed, and a heterogeneous `**kwargs` makes
        # it lose every check (ty produced 62 false positives on these two calls).
        # Two extra lines are worth the type checking.
        return model.transcribe(
            audio,
            language=language,
            condition_on_previous_text=False,
            vad_filter=options.vad,
        )

    return decode


def transcribe(audio: Path, options: Options, resolved: backend_module.Backend) -> Iterator[Event]:
    """Load the model and transcribe *audio* with it: the one-shot command, whole.

    A generator like the engine's, so that the load itself happens on the first
    `next()` — inside the CLI's progress bar, which says "loading model" for
    exactly that wait.
    """
    yield from load(options, resolved).transcribe(audio, options.language)
