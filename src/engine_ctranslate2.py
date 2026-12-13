# Whisper through faster-whisper (CTranslate2), on an NVIDIA GPU or on the processor.
#
# faster_whisper is imported inside the functions: it loads ctranslate2, which must come
# after cuda_libs.register() (machine.ensure_available).

import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np

import machine
from segments import Decode, Heard, Spoken


# The local folder of the model in *repo*, downloaded if it is not there yet.
def fetch(repo: str, revision: str | None, model_dir: Path | None) -> str:
    machine.ensure_available()
    from faster_whisper.utils import download_model

    return download_model(repo, revision=revision, cache_dir=str(model_dir) if model_dir else None)


def load(path: str, *, device: str, compute_type: str, beam_size: int, batch_size: int, vad: bool) -> Decode:
    machine.ensure_available()
    from faster_whisper import BatchedInferencePipeline, WhisperModel

    model = WhisperModel(
        path,
        device=device,
        compute_type=compute_type,
        # Every processor this run may use, where 0 would give CTranslate2's 4 whatever there is.
        # Not much on a Mac in float32 (large-v3 went from 1.2x to 1.3x realtime on
        # an M4 Pro, 10/12/2026), where the matrix unit and not the cores is the
        # limit; the MLX backend is the fast path there.
        cpu_threads=os.process_cpu_count() or 0,
    )

    def decode(audio: np.ndarray, language: str | None) -> tuple[Iterable[Spoken], Heard]:
        # `condition_on_previous_text=False` is not negotiable: with True, Whisper
        # uses the text it has already produced as context, and on a silence or a
        # patch of dirty audio it enters a loop, repeating the same sentence for
        # minutes. It is the most visible failure the model can produce, and it costs
        # some coherence across long-range references — a trade worth making.
        if batch_size > 1:
            # A pipeline per stretch rather than one kept beside the model: it is a
            # thin wrapper around the model, and the one piece of state it carries
            # (last_speech_timestamp) belongs to the audio being transcribed.
            return BatchedInferencePipeline(model=model).transcribe(
                audio,
                batch_size=batch_size,
                beam_size=beam_size,
                language=language,
                condition_on_previous_text=False,
                vad_filter=vad,
            )
        # The same parameters, repeated rather than collected in a dict and
        # unpacked: faster-whisper is typed, and a heterogeneous `**kwargs` makes
        # it lose every check (ty produced 62 false positives on these two calls).
        return model.transcribe(
            audio, beam_size=beam_size, language=language, condition_on_previous_text=False, vad_filter=vad
        )

    return decode
