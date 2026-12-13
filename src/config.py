import os
import sys
from dataclasses import dataclass, field, replace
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


# What holds on every machine. A command-line option wins over the value here.
@dataclass(frozen=True)
class Settings:
    log_dir: Path = field(default_factory=_log_dir)
    # Quiet speech brought up before the VAD and the model (level.py).
    level: bool = True


# What one kind of machine runs when the command line does not say, and the line `--check`
# gives for each value. Chosen by the rule of docs/benchmarks.md among what was measured
# there: change a value here only with a measurement there.
@dataclass(frozen=True)
class Default:
    model: str
    beam_size: int
    batch_size: int
    vad: bool
    why_model: str
    why_beam: str
    why_vad: str
    why_batch: str
    # Times real time, on the one machine of this kind it was measured on.
    speed: str


_WHY_VAD = "without it the model invents a phrase every 30 s of silence or noise at the end (measured)"

# What an Apple Silicon GPU runs where Qwen3-ASR cannot be its default (planning.py): large-v3,
# which against turbo, both fp16 with VAD, is 0.36 points of macro WER better on 696 sentences
# (95% CI 0.11 to 0.62) and the same on an hour.
APPLE_GPU_WHISPER = Default(
    model="large-v3",
    # There is no beam search on MLX, and a window is decoded at a time.
    beam_size=1,
    batch_size=1,
    vad=True,
    why_model="turbo had 0.36 points more WER on 696 sentences and the same on an hour (measured)",
    why_beam="there is no beam search on an Apple Silicon GPU",
    why_vad=_WHY_VAD,
    why_batch="one window at a time on an Apple Silicon GPU",
    speed="17 to 19x real time on an M4 Pro (measured); not measured on other chips",
)

# Qwen3-ASR against large-v3, both with VAD: 0.94 points of macro WER better on an hour (95%
# CI 0.41 to 1.58) with no words lost in holes against 42, and 0.30 better on 696 sentences
# (CI -0.01 to 0.61).
APPLE_GPU = replace(
    APPLE_GPU_WHISPER,
    model="qwen3-asr-1.7b",
    why_model="0.94 points less WER than large-v3 on an hour and no words lost in holes (measured)",
    speed="14 to 16x real time on an M4 Pro (measured); not measured on other chips",
)

# The languages Qwen3-ASR has times for with no other dependency (Japanese and Korean would
# need two more), by the code sbobina uses and the name Qwen takes.
QWEN_LANGUAGES = {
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

# What a Mac needs for Qwen3-ASR to be its default, in bytes, both of the memory Metal
# recommends a process keep to and of the memory free when the model is chosen: the measured
# peak of 8.2 GB with its aligner, and room for the rest.
QWEN_MEMORY = 10_000_000_000

# turbo int8 beam 5, one window at a time. Words lost on two hours of audio in holes of 8 or
# more: 42, against 140 for the same with 8 windows at a time and 77 for large-v3 beam 1.
NVIDIA_GPU = Default(
    model="turbo",
    beam_size=5,
    batch_size=1,
    vad=True,
    why_model="large-v3 was better on sentences, but lost more words on long audio and is half as fast (measured)",
    why_beam="beam 1 had 0.34 points more WER on 696 sentences (measured, 8 windows at a time)",
    why_vad=_WHY_VAD,
    why_batch="8 windows at a time skipped whole sentences on long audio (measured)",
    speed="4.4x real time or more on a GTX 1050 Ti (measured); not measured on other cards",
)

# On a processor large-v3 was not significantly more accurate than turbo, and it is slower.
PROCESSOR = Default(
    model="turbo",
    beam_size=5,
    batch_size=1,
    vad=True,
    why_model="large-v3 was not significantly more accurate and is slower (measured on an M4 Pro)",
    why_beam="as on an NVIDIA GPU; not measured apart on a processor",
    why_vad=_WHY_VAD,
    why_batch="one window at a time, as measured; more was not measured on a processor",
    speed="estimated from one core of an i7-8750H; not measured on this processor",
)

# Peak memory measured for a model on a kind of device, in GB.
MEMORY_GB = {
    ("mlx", "large-v3"): 4.1,
    ("mlx", "turbo"): 2.6,
    ("mlx", "qwen3-asr-1.7b"): 8.2,
    ("cuda", "large-v3"): 2.9,
    ("cuda", "turbo"): 1.5,
    ("cpu", "turbo"): 2.1,
}

# Times real time of turbo int8 beam 5 on one core of an i7-8750H over 5 minutes of audio,
# scaled from a run held to a quarter of a logical processor. An estimate under this margin
# is reported as possibly slower than the audio.
TURBO_SPEED_PER_CORE = 0.28
REAL_TIME_MARGIN = 1.5


# Checkpoints already converted to the CTranslate2 format. OpenAI's official
# builds cannot be fed to faster-whisper without conversion, so the aliases point
# at the pre-converted repos hosted on Hugging Face.
#
# large-v3-turbo has large-v3's decoder pruned from 32 layers to 4: faster, and a
# little less accurate. The smaller models stay for whoever asks for them.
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


# The commits of the Whisper repos that were measured. An alias loads them; a repo named in
# full loads whatever is newest there.
PINNED = {
    "deepdml/faster-whisper-large-v3-turbo-ct2": "4df90f75321148c3a29a9e2351b7ddf8f5b115a8",
    "Systran/faster-whisper-large-v3": "edaa852ec7e145841d8ffdb056a99866b5f0a478",
    "mlx-community/whisper-large-v3-mlx": "49e6aa286ad60c14352c404340ded53710378a11",
    "mlx-community/whisper-large-v3-turbo": "a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb",
}


# Qwen3-ASR, on an Apple Silicon GPU only (engine_qwen.py): the model, and the aligner that
# says when each of its words was spoken. Pinned to the commits that were measured.
QWEN_MODELS = {"qwen3-asr-1.7b": Checkpoint("Qwen/Qwen3-ASR-1.7B", "7278e1e70fe206f11671096ffdd38061171dd6e5")}
QWEN_ALIGNER = Checkpoint("Qwen/Qwen3-ForcedAligner-0.6B", "c7cbfc2048c462b0d63a45797104fc9db3ad62b7")
