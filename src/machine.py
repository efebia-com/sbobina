# Picks device and compute type, and says what the machine has. The only module that asks the
# hardware.
#
# The whole point of this project is that the user passes no flags: the same
# command line must do the right thing on a GTX 1050 Ti, on an RTX 5090, on a
# MacBook and on a laptop with no GPU at all. Device and compute type are decided
# here; what runs on them is planning.py's.

import contextlib
import ctypes
import os
import platform
import sys
from dataclasses import dataclass
from types import ModuleType

import cuda_libs
from errors import DeviceUnavailableError, UnsupportedComputeTypeError
from log import log


DEVICE_AUTO = "auto"
DEVICE_CUDA = "cuda"
# An Apple Silicon GPU, through mlx-whisper (engine_mlx.py): CTranslate2 has no Metal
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


# The machine as found. None means unknown, or nothing to say for this device.
@dataclass(frozen=True)
class Backend:
    device: str
    compute_type: str
    gpu_name: str | None
    # Bytes a model can use: the NVIDIA card's memory, or what Metal recommends on a Mac.
    memory: int | None = None
    # Bytes nothing else holds now: of the card's memory, or on a Mac of the whole memory.
    free_memory: int | None = None
    # Logical processors this process may run on, and the kind of processor they are.
    processors: int | None = None
    architecture: str | None = None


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
# The engines need the *ordering guarantee* before they import faster-whisper,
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


# The first GPU's name, memory and free memory according to NVML, the library the NVIDIA
# driver ships; None for each when NVML cannot say.
#
# Only feeds what sbobina says about the machine. Best-effort in the strict sense: NVML may
# fail to load on a machine whose GPU works, and then there is less to say. It is imported
# here because the wheel is not installed on macOS. CUDA_VISIBLE_DEVICES does not apply to
# NVML: on a machine with several cards this may be another card than CTranslate2's.
def _nvidia_card() -> tuple[str | None, int | None, int | None]:
    import pynvml

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return None, None, None
    name = memory = None
    try:
        # A card that tells its name and not its memory is still named.
        with contextlib.suppress(pynvml.NVMLError):
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            name = pynvml.nvmlDeviceGetName(handle)
            memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
    finally:
        pynvml.nvmlShutdown()
    if memory is None:
        return name, None, None
    return name, memory.total, memory.free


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


# What Metal says of the GPU: the chip's name and the memory it recommends a process keep to.
def _apple_device() -> tuple[str, int]:
    import mlx.core as mx

    info = mx.device_info()
    return info["device_name"], info["max_recommended_working_set_size"]


# Bytes macOS could give a process now: its percentage of free memory, the figure
# `memory_pressure` prints, of all there is. None when the system does not say.
def _apple_free_memory() -> int | None:
    system = ctypes.CDLL(None)
    percent, total = ctypes.c_uint32(), ctypes.c_uint64()
    for name, value in ((b"kern.memorystatus_level", percent), (b"hw.memsize", total)):
        size = ctypes.c_size_t(ctypes.sizeof(value))
        if system.sysctlbyname(name, ctypes.byref(value), ctypes.byref(size), None, 0):
            return None
    return total.value * percent.value // 100


# A device asked for by name and not there is an error: going on with another one would
# let a transcription ten times slower pass for a normal one.
def resolve(device: str = DEVICE_AUTO, compute_type: str = COMPUTE_AUTO) -> Backend:
    memory = free_memory = None
    if device in (DEVICE_AUTO, DEVICE_MLX) and _apple_gpu():
        resolved_device = DEVICE_MLX
        supported = set(MLX_PREFERENCE)
        gpu_name, memory = _apple_device()
        free_memory = _apple_free_memory()
    elif device == DEVICE_MLX:
        message = "no Apple Silicon GPU for MLX here (--device mlx)"
        raise DeviceUnavailableError(message)
    else:
        ctranslate2 = _ctranslate2()
        resolved_device = device
        if device != DEVICE_CPU:
            found = _cuda_device_count(ctranslate2) > 0
            if device == DEVICE_CUDA and not found:
                message = "no CUDA GPU detected (--device cuda)"
                raise DeviceUnavailableError(message)
            resolved_device = DEVICE_CUDA if found else DEVICE_CPU
        supported = set(ctranslate2.get_supported_compute_types(resolved_device))
        gpu_name = None
        if resolved_device == DEVICE_CUDA:
            gpu_name, memory, free_memory = _nvidia_card()

    resolved_compute = choose_compute_type(resolved_device, compute_type, supported)

    backend = Backend(
        device=resolved_device,
        compute_type=resolved_compute,
        gpu_name=gpu_name,
        memory=memory,
        free_memory=free_memory,
        processors=os.process_cpu_count(),
        architecture=platform.machine(),
    )
    log.info(
        "backend resolved",
        device=backend.device,
        compute_type=backend.compute_type,
        gpu=backend.gpu_name,
        memory=backend.memory,
        free_memory=backend.free_memory,
        processors=backend.processors,
        supported=sorted(supported),
    )
    return backend
