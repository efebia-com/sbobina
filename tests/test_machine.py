import ctypes

import pytest

import machine
from errors import DeviceUnavailableError, UnsupportedComputeTypeError
from machine import DEVICE_CPU, DEVICE_CUDA, DEVICE_MLX, MLX_PREFERENCE, choose_compute_type


TURING = {"float32", "float16", "int8", "int8_float16", "int8_float32"}
PASCAL = {"float32", "int8", "int8_float32"}
CPU = {"float32", "int8", "int8_float32"}
_MAC_MEMORY = 25_769_803_776


def test_a_card_that_supports_float16_gets_float16() -> None:
    assert choose_compute_type(DEVICE_CUDA, "auto", TURING) == "float16"


# A card without float16 is an old card, and old cards have little VRAM.
#
# This test blocks the temptation to move float32 back up right after float16
# in the preference list: on a 4 GB 1050 Ti that would be slower and would risk
# running out of memory on the large models.
def test_pascal_gets_int8_float32_and_not_float32() -> None:
    assert choose_compute_type(DEVICE_CUDA, "auto", PASCAL) == "int8_float32"


def test_cpu_gets_int8() -> None:
    assert choose_compute_type(DEVICE_CPU, "auto", CPU) == "int8"


def test_a_compute_type_asked_for_by_hand_is_honoured() -> None:
    assert choose_compute_type(DEVICE_CUDA, "float32", TURING) == "float32"


def test_a_compute_type_the_card_does_not_support_raises_and_lists_the_alternatives() -> None:
    with pytest.raises(UnsupportedComputeTypeError, match="int8_float32"):
        choose_compute_type(DEVICE_CUDA, "float16", PASCAL)


def test_with_no_supported_compute_type_at_all_it_raises_instead_of_guessing() -> None:
    with pytest.raises(UnsupportedComputeTypeError):
        choose_compute_type(DEVICE_CUDA, "auto", set())


def test_an_apple_gpu_gets_float16_and_can_be_asked_for_float32() -> None:
    assert choose_compute_type(DEVICE_MLX, "auto", set(MLX_PREFERENCE)) == "float16"
    assert choose_compute_type(DEVICE_MLX, "float32", set(MLX_PREFERENCE)) == "float32"


def test_an_apple_gpu_refuses_the_ctranslate2_only_types() -> None:
    with pytest.raises(UnsupportedComputeTypeError, match="float16"):
        choose_compute_type(DEVICE_MLX, "int8", set(MLX_PREFERENCE))


# ctranslate2 on a machine with no NVIDIA card.
class _FakeCTranslate2:
    @staticmethod
    def get_cuda_device_count() -> int:
        return 0

    @staticmethod
    def get_supported_compute_types(device: str) -> set[str]:
        return CPU if device == DEVICE_CPU else set()


# ctranslate2 on a machine with one Pascal card.
class _FakePascalCtranslate2:
    @staticmethod
    def get_cuda_device_count() -> int:
        return 1

    @staticmethod
    def get_supported_compute_types(device: str) -> set[str]:
        return PASCAL if device == DEVICE_CUDA else CPU


def test_auto_picks_the_apple_gpu_when_there_is_one(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machine, "_apple_gpu", lambda: True)
    monkeypatch.setattr(machine, "_apple_device", lambda: ("Apple M4 Pro", 17_000_000_000))
    monkeypatch.setattr(machine, "_apple_free_memory", lambda: 9_000_000_000)
    resolved = machine.resolve()
    assert (resolved.device, resolved.compute_type, resolved.gpu_name) == (DEVICE_MLX, "float16", "Apple M4 Pro")
    assert (resolved.memory, resolved.free_memory) == (17_000_000_000, 9_000_000_000)


# The C library of a Mac, answering the two questions about its memory or refusing them.
class _System:
    def __init__(self, *, answers: bool) -> None:
        self.answers = answers

    def sysctlbyname(self, name: bytes, value: ctypes.c_void_p, _size: object, _new: None, _length: int) -> int:
        told = {b"kern.memorystatus_level": (ctypes.c_uint32, 69), b"hw.memsize": (ctypes.c_uint64, _MAC_MEMORY)}
        width, number = told[name]
        ctypes.cast(value, ctypes.POINTER(width)).contents.value = number
        return 0 if self.answers else -1


@pytest.mark.parametrize(("answers", "free"), [(True, _MAC_MEMORY * 69 // 100), (False, None)])
def test_the_free_memory_of_a_mac_is_its_free_percentage_of_all_of_it(
    monkeypatch: pytest.MonkeyPatch, *, answers: bool, free: int | None
) -> None:
    monkeypatch.setattr(machine, "_apple_gpu", lambda: True)
    monkeypatch.setattr(machine, "_apple_device", lambda: ("Apple M4 Pro", 17_000_000_000))
    monkeypatch.setattr(ctypes, "CDLL", lambda _name: _System(answers=answers))

    assert machine.resolve().free_memory == free


# A device asked for by name is used or the run stops: a transcription ten times slower must
# not pass for a normal one.
@pytest.mark.parametrize("device", [DEVICE_MLX, DEVICE_CUDA])
def test_a_device_asked_for_by_name_and_not_there_is_an_error(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    monkeypatch.setattr(machine, "_apple_gpu", lambda: False)
    monkeypatch.setattr(machine, "_ctranslate2", lambda: _FakeCTranslate2)
    with pytest.raises(DeviceUnavailableError, match=f"--device {device}"):
        machine.resolve(device)


def test_without_an_apple_gpu_auto_is_what_it_always_was(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(machine, "_apple_gpu", lambda: False)
    monkeypatch.setattr(machine, "_ctranslate2", lambda: _FakeCTranslate2)
    resolved = machine.resolve()
    assert (resolved.device, resolved.compute_type) == (DEVICE_CPU, "int8")


# NVIDIA's own binding, with only the driver's library under it made up: what the binding hands
# back (text, not the bytes of the C call) is then its own doing and not the test's guess. A
# machine whose driver library cannot be loaded raises from the first call.
def _fake_nvml(monkeypatch: pytest.MonkeyPatch, *, loads: bool) -> list[str]:
    pynvml = pytest.importorskip("pynvml")
    calls: list[str] = []

    def init() -> None:
        if not loads:
            raise pynvml.NVMLError(pynvml.NVML_ERROR_LIBRARY_NOT_FOUND)
        calls.append("init")

    def get_handle(_index: object, _device: object) -> int:
        return 0

    def get_name(_handle: object, buffer: ctypes.Array[ctypes.c_char], _length: object) -> int:
        buffer.value = b"NVIDIA GeForce GTX 1050 Ti"
        return 0

    def get_memory(_handle: object, memory: ctypes.c_void_p) -> int:
        card = ctypes.cast(memory, ctypes.POINTER(pynvml.c_nvmlMemory_t)).contents
        card.total, card.free = 4_000_000_000, 3_000_000_000
        return 0

    functions = {
        "nvmlDeviceGetHandleByIndex_v2": get_handle,
        "nvmlDeviceGetName": get_name,
        "nvmlDeviceGetMemoryInfo": get_memory,
    }
    monkeypatch.setattr(pynvml, "nvmlInit", init)
    monkeypatch.setattr(pynvml, "nvmlShutdown", lambda: calls.append("shutdown"))
    monkeypatch.setattr(pynvml, "_nvmlGetFunctionPointer", functions.__getitem__)
    return calls


def test_the_gpu_is_described_by_nvml_and_the_library_is_shut_down_again(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_nvml(monkeypatch, loads=True)
    monkeypatch.setattr(machine, "_apple_gpu", lambda: False)
    monkeypatch.setattr(machine, "_ctranslate2", lambda: _FakePascalCtranslate2)

    resolved = machine.resolve(DEVICE_CUDA)

    assert (resolved.device, resolved.compute_type, resolved.gpu_name) == (
        DEVICE_CUDA,
        "int8_float32",
        "NVIDIA GeForce GTX 1050 Ti",
    )
    assert (resolved.memory, resolved.free_memory) == (4_000_000_000, 3_000_000_000)
    assert calls == ["init", "shutdown"]


def test_a_gpu_whose_nvml_will_not_load_still_runs_and_is_just_not_described(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_nvml(monkeypatch, loads=False)
    monkeypatch.setattr(machine, "_apple_gpu", lambda: False)
    monkeypatch.setattr(machine, "_ctranslate2", lambda: _FakePascalCtranslate2)

    resolved = machine.resolve(DEVICE_CUDA)

    assert (resolved.device, resolved.gpu_name, resolved.memory) == (DEVICE_CUDA, None, None)
    assert calls == []
