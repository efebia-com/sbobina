"""Whisper on an Apple Silicon GPU through mlx-whisper: what `transcribe.load` builds when the backend is MLX.

faster-whisper runs on CTranslate2, which has no Metal backend, so on a Mac it only
ever had the CPU. Measured on an M4 Pro on 10/12/2026, on a 9-minute phone call and
a 2-minute video: large-v3 in float32 on the CPU went at 1.2x realtime; the same
checkpoint through mlx-whisper on the GPU at 14-15x, and turbo at 28-36x.

faster-whisper keeps what is not the model: decoding the file (PyAV, where
mlx-whisper would run an `ffmpeg` binary a Mac may not have) and the Silero VAD,
with its options and its way of putting the timestamps back on the original
timeline. So `--no-vad` and the times in an SRT mean the same on every backend.

Two differences remain, both mlx-whisper's: it has no beam search, so decoding is
greedy where faster-whisper searches five beams, and it returns a file's segments
all at once, so the progress bar fills only at the end.
"""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

import numpy as np

from sbobina import backend as backend_module


SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Spoken:
    """A segment as the engine reads it (transcribe._Spoken), on the original timeline."""

    start: float
    end: float
    text: str


@dataclass(frozen=True)
class Heard:
    """What the file is, as the engine reads it (transcribe._Heard)."""

    language: str
    language_probability: float
    duration: float


Decode: TypeAlias = Callable[[str, str | None], tuple[Iterable[Spoken], Heard]]


def load(repo: str, compute_type: str, *, vad: bool, model_dir: Path | None) -> Decode:
    """Load *repo* onto the GPU and return what transcribes one file with it."""
    # faster_whisper loads ctranslate2, which comes after cuda_libs.register()
    # everywhere in the package, Mac or not (backend.ensure_available).
    backend_module.ensure_available()
    import mlx.core as mx
    import mlx_whisper
    from faster_whisper.audio import decode_audio
    from faster_whisper.vad import SpeechTimestampsMap, VadOptions, collect_chunks, get_speech_timestamps
    from huggingface_hub import snapshot_download
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.transcribe import ModelHolder

    path = snapshot_download(repo, cache_dir=model_dir)
    fp16 = compute_type == "float16"
    dtype = mx.float16 if fp16 else mx.float32
    # Loaded now, so that the wait is the CLI's "loading model". mlx_whisper.transcribe
    # finds it in the same holder, which keeps one model by path, for every file.
    model = ModelHolder.get_model(path, dtype)

    def detect(audio: np.ndarray) -> tuple[str, float]:
        """The language of the first 30 s and its probability, as mlx_whisper.transcribe detects it.

        Done here rather than left to transcribe(), which detects it too but does
        not say how sure it was: the CLI questions a guess below 50% out loud.
        """
        if not model.is_multilingual:
            return "en", 1.0
        mel = log_mel_spectrogram(audio[:N_SAMPLES], n_mels=model.dims.n_mels)
        _, probabilities = model.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(dtype))
        language = max(probabilities, key=probabilities.get)
        return language, float(probabilities[language])

    def segments(speech: np.ndarray, language: str, timeline: SpeechTimestampsMap | None) -> Iterator[Spoken]:
        # condition_on_previous_text=False for the reason transcribe.py gives.
        result = mlx_whisper.transcribe(
            speech,
            path_or_hf_repo=path,
            language=language,
            condition_on_previous_text=False,
            fp16=fp16,
            verbose=None,
        )
        for raw in result["segments"]:
            start, end = raw["start"], raw["end"]
            if timeline is not None:
                start, end = timeline.get_original_time(start), timeline.get_original_time(end, is_end=True)
            yield Spoken(start=start, end=end, text=raw["text"])

    def decode(audio: str, language: str | None) -> tuple[Iterable[Spoken], Heard]:
        samples = decode_audio(audio, sampling_rate=SAMPLE_RATE)
        speech, timeline = samples, None
        if vad:
            chunks = get_speech_timestamps(samples, VadOptions())
            speech = np.concatenate(collect_chunks(samples, chunks)[0])
            timeline = SpeechTimestampsMap(chunks, SAMPLE_RATE) if chunks else None
        # With no speech left there is nothing to decode, and the language is read
        # from the whole file rather than from nothing.
        language, probability = (language, 1.0) if language else detect(speech if speech.size else samples)
        heard = Heard(language=language, language_probability=probability, duration=samples.size / SAMPLE_RATE)
        # A generator: the work happens as the engine reads it, after it has said
        # Started, so the CLI shows the language and the duration while it waits.
        return (segments(speech, language, timeline) if speech.size else []), heard

    return decode
