# Picks device and compute type. The only module that knows what the machine is.
#
# The whole point of this project is that the user passes no flags: the same
# command line must do the right thing on a GTX 1050 Ti, on an RTX 5090, on a
# MacBook and on a laptop with no GPU at all. There are two real decisions, and
# both live here.

import platform
import subprocess
import sys
from dataclasses import dataclass
from types import ModuleType

import cuda_libs
from log import log


DEVICE_AUTO = "auto"
DEVICE_CUDA = "cuda"
# An Apple Silicon GPU, through mlx-whisper (mlx_engine.py): CTranslate2 has no Metal
# backend, so on a Mac faster-whisper only ever had the CPU.
DEVICE_MLX = "mlx"
DEVICE_CPU = "cpu"
DEVICES = (DEVICE_AUTO, DEVICE_CUDA, DEVICE_MLX, DEVICE_CPU)

COMPUTE_AUTO = "auto"

# Preference order on GPU, from fastest to most compatible.
#
# float16 first: on the cards that support it (Turing onwards) it is ~2x faster
# than float32 with a WER drift below one percentage point, which nobody sees in
# a transcript.
#
# The interesting part is what comes next. If float16 is missing, the card is
# Pascal or older, and that is also the only family still running with 4 GB of
# VRAM: there int8_float32 is not a fallback but the right call twice over,
# because it is faster than float32 *and* it fits in memory. That is why float32
# sits at the bottom rather than right after float16: the card that cannot do
# float16 is almost always the card without the VRAM for float32.
CUDA_PREFERENCE = ("float16", "int8_float16", "int8_float32", "int8", "float32")

# On CPU int8 is the only workable choice: float32 is 3-4x slower and on a laptop
# it turns a one-hour meeting into an afternoon. That holds for Apple Silicon
# Macs too, where CTranslate2 uses oneDNN and int8 performs genuinely well.
CPU_PREFERENCE = ("int8", "int8_float32", "float32")

# On MLX float16 first: it is the precision Whisper is trained and published in,
# so it costs nothing in quality, and it halves what the GPU moves. float32 stays
# available to whoever wants to check that by hand.
MLX_PREFERENCE = ("float16", "float32")


@dataclass(frozen=True)
class Backend:
    device: str
    compute_type: str
    gpu_name: str | None
    note: str | None


class UnsupportedComputeTypeError(ValueError):
    pass


# CTranslate2, imported only after the CUDA libraries have been registered.
#
# The order is mandatory, and an early import fails in a way that looks like
# anything but a missing library — differently on each platform. The whole
# story is in the comment at the top of cuda_libs, and it lives there only: a second
# copy of it here is a second copy to keep true.
def _ctranslate2() -> ModuleType:
    cuda_libs.register()
    import ctranslate2

    return ctranslate2


# Guarantee that importing ctranslate2 downstream will find its CUDA libraries.
#
# Separate from `_ctranslate2()` because the callers want different things.
# transcribe.py needs the *ordering guarantee* before it imports faster-whisper,
# not the module itself: handing it a `ModuleType` would be handing it a value
# with no type information, to be discarded on the next line.
def ensure_available() -> None:
    _ctranslate2()


# Resolve `auto` into the best compute type *this* device actually supports.
#
# Deliberately a pure function: touching the hardware happens in `resolve()`, so
# the selection policy can be tested without owning that card — which is exactly
# the situation, given the tool has to run on cards we do not have.
def choose_compute_type(device: str, requested: str, supported: set[str]) -> str:
    if requested != COMPUTE_AUTO:
        if requested not in supported:
            available = ", ".join(sorted(supported)) or "none"
            message = f"compute type '{requested}' is not supported on {device}; available: {available}"
            raise UnsupportedComputeTypeError(message)
        return requested

    preference = {DEVICE_CUDA: CUDA_PREFERENCE, DEVICE_MLX: MLX_PREFERENCE}.get(device, CPU_PREFERENCE)
    for candidate in preference:
        if candidate in supported:
            return candidate

    # This should not happen: CTranslate2 always advertises at least float32. If
    # it does, the install is broken and that needs saying, not working around.
    available = ", ".join(sorted(supported)) or "none"
    message = f"no usable compute type on {device}; available: {available}"
    raise UnsupportedComputeTypeError(message)


def _cuda_device_count(ctranslate2: ModuleType) -> int:
    try:
        return ctranslate2.get_cuda_device_count()
    except Exception as exc:  # noqa: BLE001
        # Without an NVIDIA driver the call may raise instead of answering zero.
        # "I have no GPU" is a legitimate answer, not an error to propagate.
        log.info("cuda device count failed", error=str(exc))
        return 0


# The first GPU's name according to NVML, the library the NVIDIA driver ships, or None.
#
# Only feeds the line sbobina prints and the log. Best-effort in the strict sense: NVML
# may fail to load on a machine whose GPU works, and then we print one line less. It is
# imported here because the wheel is not installed on macOS. It replaces a call to
# nvidia-smi, which needed a subprocess and a binary that may not be on the PATH.
def _gpu_name() -> str | None:
    import pynvml

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return None
    try:
        # NVML hands the name back as bytes.
        return pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(0)).decode()
    except pynvml.NVMLError:
        return None
    finally:
        pynvml.nvmlShutdown()


# Whether mlx-whisper can run here: an Apple Silicon Mac, with MLX installed and Metal answering.
#
# MLX is installed on Apple Silicon only (the marker on the dependency), so
# everywhere else the import fails and the answer is no.
def _apple_gpu() -> bool:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        return False
    try:
        import mlx.core as mx
    except ImportError:
        return False
    return mx.metal.is_available()


# The Mac's chip according to sysctl ("Apple M4 Pro"), or None. Only feeds the printed line, like
# `_gpu_name`.
def _apple_chip() -> str | None:
    try:
        result = subprocess.run(
            ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except OSError, subprocess.SubprocessError:
        return None
    return result.stdout.strip() or None


def resolve(device: str = DEVICE_AUTO, compute_type: str = COMPUTE_AUTO) -> Backend:
    note = None
    if device in (DEVICE_AUTO, DEVICE_MLX) and _apple_gpu():
        resolved_device = DEVICE_MLX
        supported = set(MLX_PREFERENCE)
        gpu_name = _apple_chip()
    else:
        ctranslate2 = _ctranslate2()
        resolved_device = device
        if device == DEVICE_AUTO:
            resolved_device = DEVICE_CUDA if _cuda_device_count(ctranslate2) > 0 else DEVICE_CPU
        elif device == DEVICE_CUDA and _cuda_device_count(ctranslate2) == 0:
            # Someone who typed --device cuda expects the GPU. Falling back silently
            # would let them read a ten-times-slower transcription as if it were
            # normal, so the fallback happens but gets said out loud.
            resolved_device = DEVICE_CPU
            note = "no CUDA GPU detected, running on CPU"
        elif device == DEVICE_MLX:
            # The same reasoning as for --device cuda.
            resolved_device = DEVICE_CPU
            note = "no Apple Silicon GPU for MLX, running on CPU"
        supported = set(ctranslate2.get_supported_compute_types(resolved_device))
        gpu_name = _gpu_name() if resolved_device == DEVICE_CUDA else None

    resolved_compute = choose_compute_type(resolved_device, compute_type, supported)

    backend = Backend(device=resolved_device, compute_type=resolved_compute, gpu_name=gpu_name, note=note)
    log.info(
        "backend resolved",
        device=backend.device,
        compute_type=backend.compute_type,
        gpu=backend.gpu_name,
        supported=sorted(supported),
    )
    return backend
