# The model of a run: what is settled on from the options, and loading it.

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import engine_ctranslate2
import engine_mlx
import engine_qwen
import machine
import planning
from config import QWEN_ALIGNER, QWEN_MODELS, Checkpoint
from errors import ModelUnavailableError, reason
from log import log
from planning import Options
from segments import Decode, Heard


# A model already loaded, transcribing as much audio as it is handed. The other fields are
# what was settled on when loading, for whoever has to say so.
@dataclass(frozen=True)
class Engine:
    repo: str
    # The commit of the downloaded snapshot, None for a local folder.
    revision: str | None
    beam_size: int
    batch_size: int
    vad: bool
    # Whether quiet speech is brought up before `decode` gets the audio (level.py).
    level: bool
    decode: Decode


# A language given for a model that cannot do it is refused before the model is loaded.
def check_language(model: str | None, language: str | None) -> None:
    if model in QWEN_MODELS and language is not None:
        engine_qwen.language_name(language)


type _Fetch = Callable[[str, str | None, Path | None], str]


# The folder holding the model, and the commit it is a snapshot of.
def _snapshot(chosen: planning.Plan, model_dir: Path | None, fetch: _Fetch) -> tuple[str, str | None]:
    if Path(chosen.repo).is_dir():
        return chosen.repo, None
    path = fetch(chosen.repo, chosen.revision, model_dir)
    return path, Path(path).name


# The model and the aligner of Qwen, downloaded and loaded: the decode function and the
# folder of the model.
def _load_qwen(checkpoint: Checkpoint, model_dir: Path | None, *, compute_type: str, vad: bool) -> tuple[str, Decode]:
    path = engine_qwen.fetch(checkpoint, model_dir)
    aligner_path = engine_qwen.fetch(QWEN_ALIGNER, model_dir)
    log.info("aligner", repo=QWEN_ALIGNER.repo, revision=QWEN_ALIGNER.revision)
    return path, engine_qwen.load(path, aligner_path, compute_type=compute_type, vad=vad)


# What `listener`, the plan of the model that takes over (planning.py, `otherwise`), hears of
# the language of `samples`; None when there is no speech to hear. Its model is let go when it
# is not the one that will run.
def hear_language(
    options: Options, resolved: machine.Backend, listener: planning.Plan, samples: np.ndarray
) -> Heard | None:
    try:
        path, _revision = _snapshot(listener, options.model_dir, engine_mlx.fetch)
        heard = engine_mlx.hear(path, samples, compute_type=resolved.compute_type, vad=listener.vad)
    except Exception as exc:
        raise ModelUnavailableError(reason(exc)) from exc
    if heard is None:
        return None
    runs = planning.plan(resolved, options, language=heard.language).model
    log.info("language heard", language=heard.language, probability=heard.language_probability, model=runs)
    if runs != listener.model:
        engine_mlx.release()
    return heard


# Load what the plan for *options* says, on the device *resolved* chose, for the `language`
# given or heard; `serving` is --serve.
def load(options: Options, resolved: machine.Backend, *, language: str | None = None, serving: bool = False) -> Engine:
    chosen = planning.plan(resolved, options, language=language, serving=serving)
    return load_planned(chosen, resolved, options.model_dir)


# Load what `chosen` says, the model downloaded into `model_dir` if it is not there yet.
def load_planned(chosen: planning.Plan, resolved: machine.Backend, model_dir: Path | None) -> Engine:
    vad, beam_size, batch_size = chosen.vad, chosen.beam_size, chosen.batch_size
    for warning in chosen.warnings:
        log.warning("plan", warning=warning)
    log.info("loading model", repo=chosen.repo, device=resolved.device, compute_type=resolved.compute_type)

    loading_since = time.monotonic()
    on_mlx = resolved.device == machine.DEVICE_MLX
    checkpoint = QWEN_MODELS.get(chosen.model)
    try:
        if checkpoint:
            path, decode = _load_qwen(checkpoint, model_dir, compute_type=resolved.compute_type, vad=vad)
            revision = checkpoint.revision
        elif on_mlx:
            path, revision = _snapshot(chosen, model_dir, engine_mlx.fetch)
            decode = engine_mlx.load(path, compute_type=resolved.compute_type, vad=vad)
        else:
            path, revision = _snapshot(chosen, model_dir, engine_ctranslate2.fetch)
            decode = engine_ctranslate2.load(
                path,
                device=resolved.device,
                compute_type=resolved.compute_type,
                beam_size=beam_size,
                batch_size=batch_size,
                vad=vad,
            )
    except Exception as exc:
        # Whatever stops a model from loading (a download, the disk, the card) is one failure
        # to the caller; the cause travels in the message and in the traceback.
        raise ModelUnavailableError(reason(exc)) from exc
    log.info("model loaded", seconds=round(time.monotonic() - loading_since, 1))

    return Engine(
        repo=chosen.repo,
        revision=revision,
        beam_size=beam_size,
        batch_size=batch_size,
        vad=vad,
        level=chosen.level,
        decode=decode,
    )
