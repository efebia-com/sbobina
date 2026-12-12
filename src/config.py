import os
import sys
from dataclasses import dataclass, field
from pathlib import Path


# Where sbobina keeps its logs, following each OS convention.
#
# A tool that only ever runs on Linux can hardcode ~/.config. Not here: on
# Windows ~/.config is a directory that means nothing to anyone (and that no
# system backup considers), and on macOS the convention is
# ~/Library/Application Support. Picking the wrong directory breaks nothing,
# but it leaves files where the user will never find them again.
def _state_dir() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "sbobina"
        return Path.home() / "AppData" / "Local" / "sbobina"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "sbobina"
    return Path.home() / ".config" / "sbobina"


def _log_dir() -> Path:
    return _state_dir() / "logs"


# The defaults of a run. A command-line option wins over the value here.
@dataclass(frozen=True)
class Settings:
    log_dir: Path = field(default_factory=_log_dir)
    model: str = "turbo"
    vad: bool = True
    # Quiet speech brought up before the VAD and the model (level.py).
    level: bool = True
    # CTranslate2 only: mlx-whisper has no beam search, so on MLX the beam is 1.
    beam_size: int = 5
    # faster-whisper decodes several windows in parallel and on a mid-range GPU that
    # is worth a 3-4x speedup; past 16 the gain flattens out and VRAM starts to
    # matter for real, so 8 is the point where a 3060 is as comfortable as a 4090.
    gpu_batch_size: int = 8
    # On CPU batching does not pay off: there is no massive parallelism to saturate,
    # and the extra copies cost more than they save.
    cpu_batch_size: int = 1


# Checkpoints already converted to the CTranslate2 format. OpenAI's official
# builds cannot be fed to faster-whisper without conversion, so the aliases point
# at the pre-converted repos hosted on Hugging Face.
#
# `turbo` is the default and it is not a compromise: large-v3-turbo has its
# decoder pruned from 32 layers to 4, so it runs ~5x faster than large-v3 with a
# WER difference nobody notices on spoken language. The smaller models stay for
# machines without a GPU, where turbo turns slow.
#
# `large-v3-turbo` and `large-v3` are duplicates on purpose: they are what the
# checkpoints are actually called on Hugging Face and in every tutorial, so they
# are the first thing anyone types. Without them the answer was
# UnknownModelError, which sends someone off to hunt for the list of aliases
# instead of transcribing. The short names stay because they are what you want to
# type twice a day.
MODELS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "large": "Systran/faster-whisper-large-v3",
    "large-v3": "Systran/faster-whisper-large-v3",
}

# The same aliases on an Apple Silicon GPU, where mlx-whisper reads OpenAI's
# checkpoints as mlx-community converted them. Every alias above has its twin here,
# so a command line means the same model on a Mac and on a PC.
MLX_MODELS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "turbo": "mlx-community/whisper-large-v3-turbo",
    "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
    "large": "mlx-community/whisper-large-v3-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
}


# A model repo at one commit of it.
@dataclass(frozen=True)
class Checkpoint:
    repo: str
    revision: str


# Qwen3-ASR, on an Apple Silicon GPU only (engine_qwen.py): the model, and the aligner that
# says when each of its words was spoken. Pinned to the commits that were measured.
QWEN_MODELS = {"qwen3-asr-1.7b": Checkpoint("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5")}
QWEN_ALIGNER = Checkpoint("Qwen/Qwen3-ForcedAligner-0.6B", "c7cbfc2048c462b0d63a45797104fc9db3ad62b7")
