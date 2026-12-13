import pytest
from click.testing import CliRunner
from rich.console import Console

import console
import machine
import main as main_module
from config import MLX_MODELS, MODELS, PINNED, QWEN_MODELS
from errors import UnknownModelError, UnsupportedOptionError
from machine import DEVICE_CPU, DEVICE_CUDA, DEVICE_MLX, Backend
from planning import Options, plan


_M4 = Backend(DEVICE_MLX, "float16", "Apple M4 Pro", memory=17_000_000_000, free_memory=17_500_000_000)
_QWEN = "qwen3-asr-1.7b"
_PASCAL = Backend(
    DEVICE_CUDA, "int8_float32", "NVIDIA GeForce GTX 1050 Ti", memory=4_000_000_000, free_memory=3_900_000_000
)
_LAPTOP = Backend(DEVICE_CPU, "int8", None, processors=12, architecture="x86_64")


@pytest.mark.parametrize(
    ("backend", "model", "beam", "repo"),
    [(_PASCAL, "turbo", 5, MODELS["turbo"]), (_LAPTOP, "turbo", 5, MODELS["turbo"])],
)
def test_each_kind_of_machine_has_its_own_default_at_the_measured_commit(
    backend: Backend, model: str, beam: int, repo: str
) -> None:
    chosen = plan(backend, Options())

    assert (chosen.model, chosen.repo, chosen.revision) == (model, repo, PINNED[repo])
    assert (chosen.beam_size, chosen.batch_size, chosen.vad, chosen.level) == (beam, 1, True, True)
    assert chosen.speed is not None
    assert chosen.warnings == ()


@pytest.mark.parametrize("language", ["it", "en", "IT", "yue"])
def test_an_apple_gpu_runs_qwen_for_a_language_it_has_times_for(language: str) -> None:
    chosen = plan(_M4, Options(), language=language)

    assert (chosen.model, chosen.revision, chosen.otherwise) == (_QWEN, QWEN_MODELS[_QWEN].revision, None)
    assert (chosen.beam_size, chosen.batch_size, chosen.vad, chosen.level) == (1, 1, True, True)
    assert chosen.speed is not None
    assert chosen.warnings == ()


# Japanese is a language Qwen knows and cannot time without more dependencies, Ukrainian one it
# does not know.
@pytest.mark.parametrize("language", ["ja", "uk"])
def test_an_apple_gpu_runs_large_v3_for_a_language_qwen_has_no_times_for(language: str) -> None:
    chosen = plan(_M4, Options(), language=language)

    repo = MLX_MODELS["large-v3"]
    assert (chosen.model, chosen.repo, chosen.revision, chosen.otherwise) == ("large-v3", repo, PINNED[repo], None)
    assert f"no times for '{language}'" in dict(chosen.reasons)["model"]
    assert chosen.speed is not None
    assert chosen.warnings == ()


def test_with_no_language_the_model_waits_for_it_and_large_v3_takes_the_others() -> None:
    chosen = plan(_M4, Options())

    assert chosen.model == _QWEN
    assert chosen.otherwise is not None
    repo = MLX_MODELS["large-v3"]
    other = chosen.otherwise
    assert (other.model, other.revision, other.otherwise) == ("large-v3", PINNED[repo], None)
    assert chosen.speed != other.speed


@pytest.mark.parametrize(
    ("memory", "free_memory", "said"),
    [
        # An 8 GB Mac: Metal keeps it under what Qwen needs.
        (5_500_000_000, 5_000_000_000, "Metal recommends 5.5 GB"),
        # A larger one that is busy.
        (17_000_000_000, 6_100_000_000, "only 6.1 GB are free"),
    ],
)
@pytest.mark.parametrize("language", [None, "it"])
def test_short_of_memory_an_apple_gpu_runs_large_v3_and_says_so(
    memory: int, free_memory: int, said: str, language: str | None
) -> None:
    backend = Backend(DEVICE_MLX, "float16", "Apple M4", memory=memory, free_memory=free_memory)

    chosen = plan(backend, Options(), language=language)

    assert (chosen.model, chosen.otherwise) == ("large-v3", None)
    assert said in dict(chosen.reasons)["model"]
    (warning,) = chosen.warnings
    assert said in warning
    assert "large-v3 runs instead" in warning


@pytest.mark.parametrize("model", ["large-v3", "turbo", _QWEN])
def test_a_model_asked_for_runs_whatever_the_memory_and_the_language(model: str) -> None:
    short = Backend(DEVICE_MLX, "float16", "Apple M4", memory=17_000_000_000, free_memory=1_000_000_000)

    for chosen in (plan(_M4, Options(model=model)), plan(short, Options(model=model), language="uk")):
        assert (chosen.model, chosen.otherwise) == (model, None)
        assert dict(chosen.reasons)["model"] == "from the command line"
        # A speed is shown for the two models measured as defaults, and for no other.
        assert (chosen.speed is None) == (model == "turbo")


# --serve loads before any request has said its language, and qwen3 was not measured in float32.
def test_serve_and_float32_run_large_v3() -> None:
    float32 = Backend(DEVICE_MLX, "float32", "Apple M4 Pro", memory=17_000_000_000, free_memory=17_500_000_000)

    for chosen in (plan(_M4, Options(), serving=True), plan(float32, Options())):
        assert (chosen.model, chosen.otherwise, chosen.warnings) == ("large-v3", None, ())
    assert plan(_M4, Options(model=_QWEN), serving=True).model == _QWEN


def test_what_the_command_line_says_wins_and_is_said_to_come_from_it() -> None:
    options = Options(model="small", beam_size=2, batch_size=4, vad=True, level=False)

    chosen = plan(_PASCAL, options, device=DEVICE_CUDA, compute_type="int8_float32")

    assert (chosen.model, chosen.beam_size, chosen.batch_size, chosen.level) == ("small", 2, 4, False)
    assert (chosen.revision, chosen.speed) == (None, None)
    why = dict(chosen.reasons)
    for field in ("device", "model", "compute type", "beam", "vad", "batch", "level"):
        assert why[field] == "from the command line", field


def test_a_batch_the_engine_cannot_run_is_not_blamed_on_the_command_line() -> None:
    for chosen in (plan(_PASCAL, Options(batch_size=8, vad=False)), plan(_M4, Options(batch_size=8))):
        assert chosen.batch_size == 1
        assert dict(chosen.reasons)["batch"] != "from the command line"


# A repo named in full is whatever it holds now: only the aliases are held to what was measured.
def test_a_repo_named_in_full_is_not_held_to_a_commit() -> None:
    assert plan(_PASCAL, Options(model=MODELS["turbo"])).revision is None
    assert plan(_PASCAL, Options(model="large-v3-turbo")).revision == PINNED[MODELS["turbo"]]


def test_qwen_is_planned_at_its_own_commit_and_only_on_an_apple_gpu() -> None:
    chosen = plan(_M4, Options(model="qwen3-asr-1.7b"))
    assert chosen.revision == QWEN_MODELS["qwen3-asr-1.7b"].revision
    with pytest.raises(UnsupportedOptionError, match="Apple Silicon"):
        plan(_PASCAL, Options(model="qwen3-asr-1.7b"))


def test_an_unknown_model_is_refused_before_anything_is_loaded() -> None:
    with pytest.raises(UnknownModelError, match="turbo"):
        plan(_LAPTOP, Options(model="enormous"))


@pytest.mark.parametrize(
    ("backend", "model", "asked"),
    [
        (Backend(DEVICE_CUDA, "int8_float32", None, memory=4_000_000_000, free_memory=800_000_000), "turbo", None),
        (Backend(DEVICE_MLX, "float16", "Apple M1", memory=3_000_000_000), "large-v3", "large-v3"),
    ],
)
def test_a_model_that_does_not_fit_in_the_memory_there_is_said_before_loading(
    backend: Backend, model: str, asked: str | None
) -> None:
    (warning,) = plan(backend, Options(model=asked)).warnings
    assert model in warning
    assert "memory" in warning


def test_memory_that_nothing_is_known_of_is_not_warned_about() -> None:
    assert plan(Backend(DEVICE_CUDA, "int8_float32", None), Options()).warnings == ()


# Two logical processors are one core on x86 and one each on ARM.
@pytest.mark.parametrize(
    ("backend", "slow"),
    [
        (Backend(DEVICE_CPU, "int8", None, processors=4, architecture="x86_64"), True),
        (_LAPTOP, False),
        (Backend(DEVICE_CPU, "int8", None, processors=8, architecture="arm64"), False),
    ],
)
def test_a_processor_estimated_under_real_time_is_said_to_be_slow(backend: Backend, *, slow: bool) -> None:
    chosen = plan(backend, Options())

    assert chosen.speed is not None
    assert "estimated" in chosen.speed
    assert any("slower than the audio" in warning for warning in chosen.warnings) == slow


def test_a_model_not_measured_on_a_processor_gets_no_estimate() -> None:
    chosen = plan(Backend(DEVICE_CPU, "int8", None, processors=2, architecture="x86_64"), Options(model="small"))
    assert (chosen.speed, chosen.warnings) == (None, ())


def test_check_says_the_machine_the_plan_and_why_and_loads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(main_module, "setup_logging", lambda _log_dir: None)
    monkeypatch.setattr(machine, "resolve", lambda _device, _compute_type: _PASCAL)
    # Wide enough that no line folds.
    monkeypatch.setattr(console, "console", Console(stderr=True, width=200))

    result = CliRunner().invoke(main_module.main, ["--check", "--beam-size", "1"])

    assert result.exit_code == 0, result.stderr
    said = " ".join(result.stderr.split())
    assert "machine NVIDIA GeForce GTX 1050 Ti · 4.0 GB for models (3.9 GB free)" in said
    assert f"turbo ({MODELS['turbo']}@{PINNED[MODELS['turbo']][:8]})" in said
    assert "beam 1 · vad on · level on · batch 1" in said
    assert "beam from the command line" in said
    assert dict(plan(_PASCAL, Options()).reasons)["batch"] in said


@pytest.mark.parametrize(
    ("backend", "args", "said"),
    [
        (
            _M4,
            [],
            [
                f"{_QWEN} (Qwen/Qwen3-ASR-1.7B@7278e1e7) for de, en, es, fr, it, pt, ru, yue, zh",
                f"or large-v3 ({MLX_MODELS['large-v3']}@{PINNED[MLX_MODELS['large-v3']][:8]}) for another language",
                "large-v3 hears the language first",
                "17.0 GB for models (17.5 GB free now)",
            ],
        ),
        (_M4, ["-l", "it"], [f"plan {_QWEN} (Qwen/Qwen3-ASR-1.7B@7278e1e7) · float16", "it has times for 'it'"]),
        (_M4, ["-l", "uk"], ["plan large-v3 (", "Qwen3-ASR has no times for 'uk'"]),
        (
            Backend(DEVICE_MLX, "float16", "Apple M4", memory=17_000_000_000, free_memory=6_100_000_000),
            [],
            ["note Qwen3-ASR needs 10 GB and only 6.1 GB are free now: large-v3 runs instead", "plan large-v3 ("],
        ),
    ],
)
def test_check_says_on_a_mac_which_model_would_run_for_which_language(
    monkeypatch: pytest.MonkeyPatch, backend: Backend, args: list[str], said: list[str]
) -> None:
    monkeypatch.setattr(main_module, "setup_logging", lambda _log_dir: None)
    monkeypatch.setattr(machine, "resolve", lambda _device, _compute_type: backend)
    monkeypatch.setattr(console, "console", Console(stderr=True, width=400))

    result = CliRunner().invoke(main_module.main, ["--check", *args])

    assert result.exit_code == 0, result.stderr
    shown = " ".join(result.stderr.split())
    for part in said:
        assert part in shown
