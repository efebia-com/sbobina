# Whisper on an Apple Silicon GPU through mlx-whisper.
#
# faster-whisper runs on CTranslate2, which has no Metal backend, so on a Mac it only
# ever had the CPU. Measured on an M4 Pro on 10/12/2026: large-v3 in float32 on the CPU
# went at 1.2x realtime; the same checkpoint through mlx-whisper on the GPU at 14-15x, and
# turbo at 28-36x.
#
# faster-whisper keeps what is not the model: the Silero VAD, with its options and its way of
# putting the timestamps back on the original timeline. So `--no-vad` and the times in an SRT
# mean the same on every backend.
#
# Two differences remain, both mlx-whisper's: it has no beam search, so decoding is greedy
# where faster-whisper searches five beams, and it returns a stretch's segments all at once,
# so progress moves one stretch at a time.
#
# MLX exists on Apple Silicon only, and faster_whisper loads ctranslate2, which comes after
# cuda_libs.register() everywhere, Mac or not: hence the imports inside the functions.

import gc
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
from huggingface_hub import snapshot_download

import machine
from audio import RATE
from segments import Decode, Heard, Spoken


# A segment on the timeline of the audio the engine was handed.
@dataclass(frozen=True)
class _Segment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class _Info:
    language: str
    language_probability: float


# How the times in the speech alone are put back on the audio it was taken from: the two
# methods of faster-whisper's SpeechTimestampsMap the engines call.
class Timeline(Protocol):
    def get_chunk_index(self, time: float) -> int: ...
    def get_original_time(self, time: float, chunk_index: int | None = None, *, is_end: bool = False) -> float: ...


# What the Silero VAD hears as speech in `audio`, joined, and the way back to its times; None
# when it hears none. After machine.ensure_available(), as everything from faster_whisper.
def speech_only(audio: np.ndarray) -> tuple[np.ndarray, Timeline | None]:
    from faster_whisper.vad import SpeechTimestampsMap, VadOptions, collect_chunks, get_speech_timestamps

    chunks = get_speech_timestamps(audio, VadOptions())
    speech = np.concatenate(collect_chunks(audio, chunks)[0])
    return speech, SpeechTimestampsMap(chunks, RATE) if chunks else None


# The local folder of the model in *repo*, downloaded if it is not there yet.
def fetch(repo: str, revision: str | None, model_dir: Path | None) -> str:
    return snapshot_download(repo, revision=revision, cache_dir=model_dir)


# The language of the first 30 s of `speech` and its probability, as mlx_whisper.transcribe
# detects it, by the model in `path`, which stays loaded.
#
# Done here rather than left to transcribe(), which detects it too but does not say how sure
# it was: the CLI questions a guess below 50% out loud.
def _detect(path: str, speech: np.ndarray, compute_type: str) -> tuple[str, float]:
    import mlx.core as mx
    from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from mlx_whisper.transcribe import ModelHolder

    dtype = mx.float16 if compute_type == "float16" else mx.float32
    # transcribe() keeps its model in the same holder, by path.
    model = ModelHolder.get_model(path, dtype)
    if not model.is_multilingual:
        return "en", 1.0
    mel = log_mel_spectrogram(speech[:N_SAMPLES], n_mels=model.dims.n_mels)
    _, probabilities = model.detect_language(pad_or_trim(mel, N_FRAMES, axis=-2).astype(dtype))
    language = max(probabilities, key=probabilities.get)
    return language, float(probabilities[language])


# What the model in `path` hears of the language of `audio`, on its speech alone with the VAD;
# None when there is no speech to hear. The model stays loaded, where load() finds it, until
# release().
def hear(path: str, audio: np.ndarray, *, compute_type: str, vad: bool) -> Heard | None:
    machine.ensure_available()
    speech = speech_only(audio)[0] if vad else audio
    if not speech.size:
        return None
    language, probability = _detect(path, speech, compute_type)
    return _Info(language=language, language_probability=probability)


# Let go of the model mlx-whisper keeps loaded and give its memory back to the system, so
# that the next large model is not loaded beside it.
def release() -> None:
    import mlx.core as mx
    from mlx_whisper.transcribe import ModelHolder

    ModelHolder.model = None
    ModelHolder.model_path = None
    gc.collect()
    mx.clear_cache()


def load(path: str, *, compute_type: str, vad: bool) -> Decode:
    machine.ensure_available()
    import mlx.core as mx
    import mlx_whisper
    from mlx_whisper.transcribe import ModelHolder

    fp16 = compute_type == "float16"
    dtype = mx.float16 if fp16 else mx.float32
    # Loaded now, so that the wait is part of loading the model. mlx_whisper.transcribe
    # finds it in the same holder, which keeps one model by path, for every stretch.
    ModelHolder.get_model(path, dtype)

    def segments(speech: np.ndarray, language: str, timeline: Timeline | None) -> Iterator[Spoken]:
        # condition_on_previous_text=False for the reason engine_ctranslate2 gives.
        result = mlx_whisper.transcribe(
            speech, path_or_hf_repo=path, language=language, condition_on_previous_text=False, fp16=fp16, verbose=None
        )
        for raw in result["segments"]:
            start, end = raw["start"], raw["end"]
            if timeline is not None:
                start, end = timeline.get_original_time(start), timeline.get_original_time(end, is_end=True)
            yield _Segment(start=start, end=end, text=raw["text"])

    def decode(audio: np.ndarray, language: str | None) -> tuple[Iterator[Spoken] | list[Spoken], Heard]:
        speech, timeline = speech_only(audio) if vad else (audio, None)
        # With no speech left there is nothing to decode, and the language is read
        # from the whole stretch rather than from nothing.
        spoken_in, probability = (
            (language, 1.0) if language else _detect(path, speech if speech.size else audio, compute_type)
        )
        heard = _Info(language=spoken_in, language_probability=probability)
        # A generator: the work happens as the segments are read.
        return (segments(speech, spoken_in, timeline) if speech.size else []), heard

    return decode
