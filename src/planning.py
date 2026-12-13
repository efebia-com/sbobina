# What a run uses and why: the default of this kind of machine (config.py), measured as
# docs/benchmarks.md says, with whatever the command line asks for in its place.
#
# Nothing here asks the hardware, the network or the disk: what the machine is comes in as
# a Backend.

from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import machine
from config import (
    APPLE_GPU,
    APPLE_GPU_WHISPER,
    MEMORY_GB,
    MLX_MODELS,
    MODELS,
    NVIDIA_GPU,
    PINNED,
    PROCESSOR,
    QWEN_LANGUAGES,
    QWEN_MEMORY,
    QWEN_MODELS,
    REAL_TIME_MARGIN,
    TURBO_SPEED_PER_CORE,
    Default,
    Settings,
)
from errors import UnknownModelError, UnsupportedOptionError


_GIVEN = "from the command line"
# Processors where two logical processors are one core, by the name the system gives them.
_TWO_THREADS_A_CORE = ("x86_64", "AMD64")


# What the caller asked about decoding; None leaves the choice to sbobina.
#
# Device and compute type deliberately do not live here: they are resolved once
# by `machine.resolve()` and travel as a `Backend`. Keeping a second copy in
# Options would let a caller set `Options(device="cpu")` and be ignored without
# a word, because the engine reads the Backend and nothing else.
@dataclass(frozen=True)
class Options:
    model: str | None = None
    batch_size: int | None = None
    beam_size: int | None = None
    vad: bool | None = None
    level: bool | None = None
    model_dir: Path | None = None


@dataclass(frozen=True)
class Plan:
    # The alias or repo asked for, or the default alias.
    model: str
    repo: str
    # The commit to load, None for the newest of the repo or for a folder.
    revision: str | None
    beam_size: int
    batch_size: int
    vad: bool
    level: bool
    # Times real time, None for a model that was not measured here.
    speed: str | None
    # (what, why), one for each choice.
    reasons: tuple[tuple[str, str], ...]
    warnings: tuple[str, ...]
    # Set while the model waits for the language of the audio: what runs instead of `model`
    # for a language that one has no times for. Its model is also the one that hears the
    # language (models.py).
    otherwise: Plan | None = None


# The measured defaults of a kind of device, the preferred one first.
def _defaults_of(device: str) -> tuple[Default, ...]:
    defaults = {machine.DEVICE_MLX: (APPLE_GPU, APPLE_GPU_WHISPER), machine.DEVICE_CUDA: (NVIDIA_GPU,)}
    return defaults.get(device, (PROCESSOR,))


def _default_of(device: str) -> Default:
    return _defaults_of(device)[0]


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


def _revision(name: str, repo: str) -> str | None:
    if name in QWEN_MODELS:
        return QWEN_MODELS[name].revision
    return None if "/" in name else PINNED.get(repo)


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
    return _default_of(device).batch_size


# A beam that cannot be honoured is refused, not ignored.
def resolve_beam_size(requested: int | None, device: str) -> int:
    if device != machine.DEVICE_MLX:
        return _default_of(device).beam_size if requested is None else requested
    if requested not in (None, 1):
        message = "there is no beam search on an Apple Silicon GPU: --beam-size can only be 1"
        raise UnsupportedOptionError(message)
    return 1


def _device_why(device: str, asked: str) -> str:
    if asked != machine.DEVICE_AUTO:
        return _GIVEN
    found = {machine.DEVICE_MLX: "an Apple Silicon GPU was found", machine.DEVICE_CUDA: "an NVIDIA GPU was found"}
    return found.get(device, "no GPU was found")


def _compute_why(backend: machine.Backend, asked: str) -> str:
    if asked != machine.COMPUTE_AUTO:
        return _GIVEN
    measured = {
        (machine.DEVICE_MLX, "float16"): "float32 was no more accurate and is half as fast (measured)",
        (machine.DEVICE_CUDA, "int8_float32"): "the card has no float16, and this is what was measured",
        (machine.DEVICE_CPU, "int8"): "as measured on a processor",
    }
    unmeasured = "the best this device offers; not measured here"
    return measured.get((backend.device, backend.compute_type), unmeasured)


# Times real time of turbo on a processor: the measured core times the cores, which is
# optimistic, since threads scale worse than one for one. None when the system does not say
# how many processors there are.
def _turbo_speed(backend: machine.Backend) -> float | None:
    if not backend.processors:
        return None
    a_core = 2 if backend.architecture in _TWO_THREADS_A_CORE else 1
    return TURBO_SPEED_PER_CORE * max(1, backend.processors // a_core)


# What may go wrong on this machine with this model, said before loading it.
def _warnings(backend: machine.Backend, repo: str, model: str, speed: float | None) -> tuple[str, ...]:
    warnings = []
    have = backend.free_memory if backend.device == machine.DEVICE_CUDA else backend.memory
    for (device, alias), need in MEMORY_GB.items():
        if device == backend.device and resolve_model(alias, device) == repo and have is not None and have < need * 1e9:
            warnings.append(f"{model} needs about {need} GB of memory and {have / 1e9:.1f} are there: it may not load")
    if speed is not None and speed < REAL_TIME_MARGIN:
        warnings.append(f"this processor may be slower than the audio: about {speed:.1f}x real time estimated")
    return tuple(warnings)


def _short_of_memory(backend: machine.Backend) -> str | None:
    need = f"Qwen3-ASR needs {QWEN_MEMORY / 1e9:.0f} GB"
    if backend.memory is not None and backend.memory < QWEN_MEMORY:
        return f"{need} and Metal recommends {backend.memory / 1e9:.1f} GB at most here"
    if backend.free_memory is not None and backend.free_memory < QWEN_MEMORY:
        return f"{need} and only {backend.free_memory / 1e9:.1f} GB are free now"
    return None


# Why Qwen3-ASR cannot be the default of an Apple Silicon GPU for this request, None when it
# can.
def _why_not_qwen(backend: machine.Backend, language: str | None, *, serving: bool) -> str | None:
    if language is not None and language.lower() not in QWEN_LANGUAGES:
        return f"Qwen3-ASR has no times for '{language}'"
    if serving:
        return "--serve loads before it knows the language of any request, and large-v3 does them all"
    if backend.compute_type != "float16":
        return "Qwen3-ASR was measured in float16 only"
    return _short_of_memory(backend)


# The plan with the values of `default` wherever the command line does not say.
def _build(
    backend: machine.Backend, options: Options, default: Default, why_model: str, *, device: str, compute_type: str
) -> Plan:
    model = default.model if options.model is None else options.model
    repo = resolve_model(model, backend.device)
    vad = default.vad if options.vad is None else options.vad
    level = Settings.level if options.level is None else options.level
    batch_size = resolve_batch_size(options.batch_size, backend.device, vad=vad)

    # Where the batch can only be one, what was asked for it does not decide.
    if backend.device == machine.DEVICE_MLX:
        batch_why = default.why_batch
    elif not vad:
        batch_why = "faster-whisper cannot run several windows at a time without the VAD"
    else:
        batch_why = default.why_batch if options.batch_size is None else _GIVEN
    reasons = (
        ("device", _device_why(backend.device, device)),
        ("model", why_model if options.model is None else _GIVEN),
        ("compute type", _compute_why(backend, compute_type)),
        ("beam", default.why_beam if options.beam_size is None else _GIVEN),
        ("vad", default.why_vad if options.vad is None else _GIVEN),
        ("batch", batch_why),
        ("level", "quiet speech is raised before the VAD and the model" if options.level is None else _GIVEN),
    )

    # Speeds are those of the measured defaults: another model has none to show.
    measured = next(
        (known for known in _defaults_of(backend.device) if resolve_model(known.model, backend.device) == repo), None
    )
    turbo_speed = _turbo_speed(backend) if measured and backend.device == machine.DEVICE_CPU else None
    speed = measured.speed if measured else None
    if turbo_speed is not None:
        speed = f"about {turbo_speed:.1f}x real time, {speed}"

    return Plan(
        model=model,
        repo=repo,
        revision=_revision(model, repo),
        beam_size=resolve_beam_size(options.beam_size, backend.device),
        batch_size=batch_size,
        vad=vad,
        level=level,
        speed=speed,
        reasons=reasons,
        warnings=_warnings(backend, repo, model, turbo_speed),
    )


# `language` is the one given or heard, None when it is not known yet. `serving` is --serve,
# which loads one model for requests that each bring their own language. `device` and
# `compute_type` are what the command line said, to say where each came from.
def plan(
    backend: machine.Backend,
    options: Options,
    *,
    language: str | None = None,
    serving: bool = False,
    device: str = machine.DEVICE_AUTO,
    compute_type: str = machine.COMPUTE_AUTO,
) -> Plan:
    build = partial(_build, backend, options, device=device, compute_type=compute_type)
    # Only the default model of an Apple Silicon GPU depends on the request.
    if backend.device != machine.DEVICE_MLX or options.model is not None:
        default = _default_of(backend.device)
        return build(default, default.why_model)

    refused = _why_not_qwen(backend, language, serving=serving)
    if refused is not None:
        chosen = build(APPLE_GPU_WHISPER, refused)
        # Another model than usual for want of memory is worth saying out loud.
        if refused == _short_of_memory(backend):
            return replace(chosen, warnings=(f"{refused}: {chosen.model} runs instead", *chosen.warnings))
        return chosen
    if language is not None:
        return build(APPLE_GPU, f"{APPLE_GPU.why_model}; it has times for '{language}'")
    chosen = build(APPLE_GPU, f"{APPLE_GPU.why_model}; {APPLE_GPU_WHISPER.model} hears the language first")
    otherwise = build(APPLE_GPU_WHISPER, "Qwen3-ASR has no times for the language heard")
    return replace(chosen, otherwise=otherwise)
