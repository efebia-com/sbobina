import sys
from types import SimpleNamespace

import pytest

import backend
from backend import (
    DEVICE_CPU,
    DEVICE_CUDA,
    DEVICE_MLX,
    MLX_PREFERENCE,
    UnsupportedComputeTypeError,
    choose_compute_type,
)


TURING = {"float32", "float16", "int8", "int8_float16", "int8_float32"}
PASCAL = {"float32", "int8", "int8_float32"}
CPU = {"float32", "int8", "int8_float32"}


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
    monkeypatch.setattr(backend, "_apple_gpu", lambda: True)
    monkeypatch.setattr(backend, "_apple_chip", lambda: "Apple M4 Pro")
    resolved = backend.resolve()
    assert (resolved.device, resolved.compute_type, resolved.gpu_name, resolved.note) == (
        DEVICE_MLX,
        "float16",
        "Apple M4 Pro",
        None,
    )


def test_asking_for_mlx_without_an_apple_gpu_runs_on_cpu_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "_apple_gpu", lambda: False)
    monkeypatch.setattr(backend, "_ctranslate2", lambda: _FakeCTranslate2)
    resolved = backend.resolve(DEVICE_MLX)
    assert (resolved.device, resolved.compute_type) == (DEVICE_CPU, "int8")
    assert resolved.note is not None
    assert "MLX" in resolved.note


def test_without_an_apple_gpu_auto_is_what_it_always_was(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(backend, "_apple_gpu", lambda: False)
    monkeypatch.setattr(backend, "_ctranslate2", lambda: _FakeCTranslate2)
    resolved = backend.resolve()
    assert (resolved.device, resolved.compute_type, resolved.note) == (DEVICE_CPU, "int8", None)


# NVML as NVIDIA's Python binding exposes it: the name comes back as bytes, and a machine whose
# driver library cannot be loaded raises NVMLError from the first call.
def _fake_nvml(monkeypatch: pytest.MonkeyPatch, *, loads: bool) -> list[str]:
    calls: list[str] = []

    # Named as in the binding.
    class NVMLError(Exception):
        pass

    def init() -> None:
        if not loads:
            message = "Shared Library Not Found"
            raise NVMLError(message)
        calls.append("init")

    def shutdown() -> None:
        calls.append("shutdown")

    nvml = SimpleNamespace(
        NVMLError=NVMLError,
        nvmlInit=init,
        nvmlShutdown=shutdown,
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetName=lambda _handle: b"NVIDIA GeForce GTX 1050 Ti",
    )
    monkeypatch.setitem(sys.modules, "pynvml", nvml)
    return calls


def test_the_gpu_is_named_by_nvml_as_text_and_the_library_is_shut_down_again(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_nvml(monkeypatch, loads=True)
    monkeypatch.setattr(backend, "_apple_gpu", lambda: False)
    monkeypatch.setattr(backend, "_ctranslate2", lambda: _FakePascalCtranslate2)

    resolved = backend.resolve(DEVICE_CUDA)

    assert (resolved.device, resolved.compute_type, resolved.gpu_name) == (
        DEVICE_CUDA,
        "int8_float32",
        "NVIDIA GeForce GTX 1050 Ti",
    )
    assert calls == ["init", "shutdown"]


def test_a_gpu_whose_nvml_will_not_load_still_runs_and_is_just_not_named(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_nvml(monkeypatch, loads=False)
    monkeypatch.setattr(backend, "_apple_gpu", lambda: False)
    monkeypatch.setattr(backend, "_ctranslate2", lambda: _FakePascalCtranslate2)

    resolved = backend.resolve(DEVICE_CUDA)

    assert (resolved.device, resolved.gpu_name) == (DEVICE_CUDA, None)
    assert calls == []
