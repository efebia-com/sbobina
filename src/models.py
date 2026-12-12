# The model of a run: what is settled on from the options, and loading it.

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import engine_ctranslate2
import engine_mlx
import engine_qwen
import machine
from config import MLX_MODELS, MODELS, QWEN_ALIGNER, QWEN_MODELS, Checkpoint, Settings
from errors import ModelUnavailableError, UnknownModelError, UnsupportedOptionError, reason
from log import log
from segments import Decode


# What the caller asked about decoding; None leaves the choice to sbobina.
#
# Device and compute type deliberately do not live here: they are resolved once
# by `machine.resolve()` and travel as a `Backend`. Keeping a second copy in
# Options would let a caller set `Options(device="cpu")` and be ignored without
# a word, because the engine reads the Backend and nothing else.
@dataclass(frozen=True)
class Options:
    model: str = Settings.model
    batch_size: int | None = None
    beam_size: int | None = None
    vad: bool | None = None
    level: bool | None = None
    model_dir: Path | None = None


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


# From alias ('turbo') to the Hugging Face repo of *device*'s format, letting explicit repos
# through.
#
# Anyone wanting their own checkpoint passes it as 'user/repo': the slash is the
# criterion, because none of the aliases contains one. It has to be in the
# format of the device: CTranslate2's, or MLX's on an Apple Silicon GPU. Qwen is by its
# alias only, and on an Apple Silicon GPU only.
def resolve_model(name: str, device: str) -> str:
    if name in QWEN_MODELS:
        if device != machine.DEVICE_MLX:
            message = f"{name} runs on an Apple Silicon GPU only"
            raise UnsupportedOptionError(message)
        return QWEN_MODELS[name].repo
    if "/" in name:
        return name
    models = MLX_MODELS if device == machine.DEVICE_MLX else MODELS
    if name not in models:
        known = ", ".join([*models, *QWEN_MODELS] if device == machine.DEVICE_MLX else models)
        message = f"unknown model '{name}'; available: {known}"
        raise UnknownModelError(message)
    return models[name]


# A language given for a model that cannot do it is refused before the model is loaded.
def check_language(model: str, language: str | None) -> None:
    if model in QWEN_MODELS and language is not None:
        engine_qwen.language_name(language)


# How many windows to decode together.
#
# `vad` is keyword-only and has no default deliberately: a default is what lets
# a new caller forget the constraint below and bring the crash back, and a
# positional boolean would trip FBT001 under `select = ["ALL"]` anyway.
def resolve_batch_size(requested: int | None, device: str, *, vad: bool) -> int:
    # mlx-whisper decodes one window at a time.
    if device == machine.DEVICE_MLX:
        return 1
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
    return Settings.gpu_batch_size if device == machine.DEVICE_CUDA else Settings.cpu_batch_size


# A beam that cannot be honoured is refused, not ignored.
def resolve_beam_size(requested: int | None, device: str) -> int:
    if device != machine.DEVICE_MLX:
        return Settings.beam_size if requested is None else requested
    if requested not in (None, 1):
        message = "there is no beam search on an Apple Silicon GPU: --beam-size can only be 1"
        raise UnsupportedOptionError(message)
    return 1


# The folder holding the model, and the commit it is a snapshot of.
def _snapshot(repo: str, model_dir: Path | None, fetch: Callable[[str, Path | None], str]) -> tuple[str, str | None]:
    if Path(repo).is_dir():
        return repo, None
    path = fetch(repo, model_dir)
    return path, Path(path).name


# The model and the aligner of Qwen, downloaded and loaded: the decode function and the
# folder of the model.
def _load_qwen(checkpoint: Checkpoint, model_dir: Path | None, *, compute_type: str, vad: bool) -> tuple[str, Decode]:
    path = engine_qwen.fetch(checkpoint, model_dir)
    aligner_path = engine_qwen.fetch(QWEN_ALIGNER, model_dir)
    log.info("aligner", repo=QWEN_ALIGNER.repo, revision=QWEN_ALIGNER.revision)
    return path, engine_qwen.load(path, aligner_path, compute_type=compute_type, vad=vad)


# Load the model *options* names onto the device *resolved* chose.
def load(options: Options, resolved: machine.Backend) -> Engine:
    repo = resolve_model(options.model, resolved.device)
    vad = Settings.vad if options.vad is None else options.vad
    beam_size = resolve_beam_size(options.beam_size, resolved.device)
    batch_size = resolve_batch_size(options.batch_size, resolved.device, vad=vad)
    log.info("loading model", repo=repo, device=resolved.device, compute_type=resolved.compute_type)

    loading_since = time.monotonic()
    on_mlx = resolved.device == machine.DEVICE_MLX
    checkpoint = QWEN_MODELS.get(options.model)
    try:
        if checkpoint:
            path, decode = _load_qwen(checkpoint, options.model_dir, compute_type=resolved.compute_type, vad=vad)
            revision = checkpoint.revision
        elif on_mlx:
            path, revision = _snapshot(repo, options.model_dir, engine_mlx.fetch)
            decode = engine_mlx.load(path, compute_type=resolved.compute_type, vad=vad)
        else:
            path, revision = _snapshot(repo, options.model_dir, engine_ctranslate2.fetch)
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

    level = Settings.level if options.level is None else options.level
    return Engine(
        repo=repo, revision=revision, beam_size=beam_size, batch_size=batch_size, vad=vad, level=level, decode=decode
    )
