from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import engine_ctranslate2
import session
from audio import RATE
from config import MLX_MODELS, MODELS, Settings
from errors import ModelUnavailableError, UnknownModelError, UnsupportedOptionError, code_of
from machine import DEVICE_CPU, DEVICE_CUDA, DEVICE_MLX, Backend
from models import Engine, Options, load, resolve_batch_size, resolve_beam_size, resolve_model
from segments import Segment, fault
from session import Advanced, Decoded, Discarded, Event, Finished, Language, Skipped
from tests.sounds import silence, tone


_CPU = Backend(device=DEVICE_CPU, compute_type="int8", gpu_name=None)


# Typed loosely on purpose: a model can hand back values of no sense.
@dataclass(frozen=True)
class _Raw:
    start: Any
    end: Any
    text: Any


@dataclass(frozen=True)
class _Info:
    language: str
    language_probability: float


@dataclass
class _Source:
    audio: np.ndarray
    skipped: int = 0
    skipped_at_s: float = 0.0

    def blocks(self) -> Iterator[np.ndarray]:
        for start in range(0, self.audio.size, RATE):
            yield self.audio[start : start + RATE]


def _engine(decode: Callable[[np.ndarray, str | None], tuple[list[_Raw], _Info]], *, level: bool = True) -> Engine:
    return Engine(repo="fake/whisper", revision=None, beam_size=5, batch_size=1, vad=True, level=level, decode=decode)


# An engine that answers its calls in turn, recording the language each one was asked for.
def _answering(answers: list[tuple[list[_Raw], str]]) -> tuple[Engine, list[str | None]]:
    asked: list[str | None] = []

    def decode(_audio: np.ndarray, language: str | None) -> tuple[list[_Raw], _Info]:
        segments, heard = answers[len(asked)]
        asked.append(language)
        return segments, _Info(language or heard, 0.9)

    return _engine(decode), asked


def _events(engine: Engine, audio: np.ndarray, language: str | None = None) -> list[Event]:
    return list(session.transcribe(engine, _Source(audio), language))


def _said(events: list[Event]) -> list[Segment]:
    return [event.segment for event in events if isinstance(event, Decoded)]


# Three stretches of about five minutes.
_THREE_STRETCHES = 800


def test_the_first_stretch_with_speech_settles_the_language_for_the_rest() -> None:
    engine, asked = _answering([([], "xx"), ([_Raw(0.0, 1.0, "ciao")], "it"), ([_Raw(0.0, 1.0, "bye")], "en")])

    events = _events(engine, tone(_THREE_STRETCHES))

    assert asked == [None, None, "it"]
    assert [event for event in events if isinstance(event, Language)] == [Language("it", 0.9, detected=True)]
    assert events.index(Language("it", 0.9, detected=True)) < events.index(Decoded(_said(events)[0]))
    finished = events[-1]
    assert isinstance(finished, Finished)
    assert (finished.language, finished.language_probability, finished.segments) == ("it", 0.9, 2)


def test_a_given_language_is_said_at_once_and_never_detected() -> None:
    engine, asked = _answering([([_Raw(0.0, 1.0, "ciao")], "en")])

    events = _events(engine, tone(3), "it")

    assert events[0] == Language("it", None, detected=False)
    assert asked == ["it"]
    assert sum(isinstance(event, Language) for event in events) == 1


def test_the_times_of_a_later_stretch_count_from_the_first_sample() -> None:
    engine, _asked = _answering([([_Raw(1.0, 2.0, "one")], "en"), ([_Raw(1.0, 2.0, "two")], "en")])

    events = _events(engine, tone(600))

    first_stretch_s = next(event.done_s for event in events if isinstance(event, Advanced))
    assert _said(events) == [
        Segment(1, 1.0, 2.0, "one"),
        Segment(2, first_stretch_s + 1.0, first_stretch_s + 2.0, "two"),
    ]


@pytest.mark.parametrize(("level", "peak"), [(True, 0.1), (False, 80 / 32768)])
def test_the_model_hears_quiet_speech_amplified_unless_told_not_to(*, level: bool, peak: float) -> None:
    heard: list[float] = []

    def decode(audio: np.ndarray, _language: str | None) -> tuple[list[_Raw], _Info]:
        heard.append(float(np.abs(audio).max()))
        return [], _Info("en", 0.9)

    _events(_engine(decode, level=level), tone(3) // 100)

    assert heard == [pytest.approx(peak, rel=0.01)]


# A window of live audio with a voice far from the microphone: under the silence floor as
# recorded, speech once amplified.
@pytest.mark.parametrize(("level", "calls"), [(True, 1), (False, 0)])
def test_speech_the_gain_brings_up_is_not_taken_for_silence(*, level: bool, calls: int) -> None:
    heard: list[int] = []

    def decode(audio: np.ndarray, _language: str | None) -> tuple[list[_Raw], _Info]:
        heard.append(audio.size)
        return [], _Info("en", 0.9)

    _events(_engine(decode, level=level), tone(3) // 400)

    assert len(heard) == calls


def test_a_stretch_with_no_sound_is_not_handed_to_the_model() -> None:
    engine, asked = _answering([([_Raw(0.0, 1.0, "hello")], "en")])
    silent_s, spoken_s = 400, 5

    events = _events(engine, np.concatenate([silence(silent_s), tone(spoken_s)]))

    assert len(asked) == 1
    skipped_to = next(event.done_s for event in events if isinstance(event, Advanced))
    assert _said(events)[0].start == skipped_to
    finished = events[-1]
    assert isinstance(finished, Finished)
    assert finished.audio_s == silent_s + spoken_s


def test_audio_with_nothing_heard_ends_with_no_language_and_no_segments() -> None:
    events = _events(_engine(lambda _audio, _language: ([], _Info("nn", 0.1))), tone(3))

    assert events == [Advanced(3.0), events[-1]]
    finished = events[-1]
    assert isinstance(finished, Finished)
    assert (finished.language, finished.segments) == (None, 0)


# One bad segment must not cost the others, and the numbering has no holes.
def test_a_segment_with_impossible_values_is_left_out_and_said() -> None:
    raw = [
        _Raw(0.0, 1.0, " first "),
        _Raw(float("nan"), 1.0, "nan"),
        _Raw(1.0, float("inf"), "inf"),
        _Raw(-1.0, 1.0, "before the audio"),
        _Raw(2.0, 1.0, "backwards"),
        _Raw(1.0, 2.0, None),
        _Raw(1.0, 2.0, "   "),
        _Raw(2.0, 3.0, "last"),
    ]
    events = _events(_engine(lambda _audio, _language: (raw, _Info("en", 0.9))), tone(5))

    assert _said(events) == [Segment(1, 0.0, 1.0, "first"), Segment(2, 2.0, 3.0, "last")]
    assert [event.reason for event in events if isinstance(event, Discarded)] == [
        "non_finite_time",
        "non_finite_time",
        "negative_time",
        "end_before_start",
        "not_text",
    ]
    finished = events[-1]
    assert isinstance(finished, Finished)
    assert (finished.segments, finished.discarded) == (2, 5)


def test_a_time_is_negative_only_if_it_falls_before_the_first_sample() -> None:
    assert fault(-0.5, 1.0, "a") == "negative_time"
    assert fault(-0.5, 1.0, "a", offset_s=300.0) is None
    assert fault(np.float32(0.0), np.float64(1.0), "a") is None


def test_what_the_audio_had_to_leave_out_is_passed_on() -> None:
    engine = _engine(lambda _audio, _language: ([], _Info("en", 0.9)))
    events = list(session.transcribe(engine, _Source(tone(3), skipped=2, skipped_at_s=1.5), None))
    assert Skipped(2, 1.5) in events


def test_an_alias_becomes_the_matching_converted_repo() -> None:
    assert resolve_model("turbo", DEVICE_CUDA) == "deepdml/faster-whisper-large-v3-turbo-ct2"


def test_an_explicit_repo_passes_through_untouched() -> None:
    assert resolve_model("my-user/my-whisper-ct2", DEVICE_CPU) == "my-user/my-whisper-ct2"


def test_an_unknown_alias_raises_and_lists_the_valid_ones() -> None:
    with pytest.raises(UnknownModelError, match="turbo"):
        resolve_model("enormous", DEVICE_CPU)


def test_the_canonical_upstream_names_resolve_to_the_same_repos_as_the_short_aliases() -> None:
    for device in (DEVICE_CPU, DEVICE_MLX):
        assert resolve_model("large-v3-turbo", device) == resolve_model("turbo", device)
        assert resolve_model("large-v3", device) == resolve_model("large", device)


def test_on_an_apple_gpu_an_alias_becomes_the_mlx_conversion_of_the_same_checkpoint() -> None:
    assert resolve_model("large-v3", DEVICE_MLX) == "mlx-community/whisper-large-v3-mlx"
    assert resolve_model("turbo", DEVICE_MLX) == "mlx-community/whisper-large-v3-turbo"


# A command line that works on a PC has to work on a Mac, and the other way round.
def test_every_alias_names_a_model_on_every_backend() -> None:
    assert set(MLX_MODELS) == set(MODELS)


def test_the_default_batch_is_large_on_gpu_and_one_on_cpu() -> None:
    assert resolve_batch_size(None, DEVICE_CUDA, vad=True) == Settings.gpu_batch_size
    assert resolve_batch_size(None, DEVICE_CPU, vad=True) == Settings.cpu_batch_size


def test_a_zero_or_negative_batch_is_clamped_to_one() -> None:
    assert resolve_batch_size(0, DEVICE_CUDA, vad=True) == 1
    assert resolve_batch_size(-4, DEVICE_CUDA, vad=True) == 1


def test_disabling_the_vad_forces_a_single_window_because_batching_cannot_segment_without_it() -> None:
    # Not a preference: BatchedInferencePipeline takes its windows from the VAD's
    # clip_timestamps, so batch > 1 with the VAD off is a RuntimeError on any
    # audio past 30 s. The explicit request loses to the constraint on purpose.
    assert resolve_batch_size(None, DEVICE_CUDA, vad=False) == 1
    assert resolve_batch_size(8, DEVICE_CUDA, vad=False) == 1


def test_mlx_decodes_one_window_at_a_time_whatever_is_asked() -> None:
    assert resolve_batch_size(8, DEVICE_MLX, vad=True) == 1


def test_the_beam_is_five_unless_asked_and_on_mlx_only_one_can_be() -> None:
    assert resolve_beam_size(None, DEVICE_CUDA) == Settings.beam_size
    asked = 2
    assert resolve_beam_size(asked, DEVICE_CPU) == asked
    assert resolve_beam_size(None, DEVICE_MLX) == 1
    assert resolve_beam_size(1, DEVICE_MLX) == 1
    with pytest.raises(UnsupportedOptionError, match="beam"):
        resolve_beam_size(5, DEVICE_MLX)


# The download and the model replaced, with the calls made of them.
def _fake_ctranslate2(monkeypatch: pytest.MonkeyPatch, snapshot: Path) -> dict[str, object]:
    calls: dict[str, object] = {}

    def fetch(repo: str, _model_dir: Path | None) -> str:
        calls["fetched"] = repo
        return str(snapshot)

    def load(path: str, **settings: object) -> None:
        calls["loaded"] = (path, settings)

    monkeypatch.setattr(engine_ctranslate2, "fetch", fetch)
    monkeypatch.setattr(engine_ctranslate2, "load", load)
    return calls


def test_loading_settles_the_options_and_names_the_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _fake_ctranslate2(monkeypatch, tmp_path / "snapshots" / "0a1b2c")

    engine = load(Options(), _CPU)

    assert (engine.repo, engine.revision) == (MODELS["turbo"], "0a1b2c")
    assert (engine.beam_size, engine.batch_size, engine.vad) == (5, 1, True)
    assert calls["loaded"] == (
        str(tmp_path / "snapshots" / "0a1b2c"),
        {"device": "cpu", "compute_type": "int8", "beam_size": 5, "batch_size": 1, "vad": True},
    )


def test_a_local_folder_is_loaded_as_it_is_and_has_no_revision(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _fake_ctranslate2(monkeypatch, tmp_path / "unused")

    engine = load(Options(model=str(tmp_path), beam_size=2, vad=False), _CPU)

    assert engine.revision is None
    assert "fetched" not in calls
    assert (engine.beam_size, engine.vad) == (2, False)


@pytest.mark.parametrize(
    ("cause", "code"),
    [("Repository not found", "model_unavailable"), ("CUDA failed with error out of memory", "out_of_memory")],
)
def test_a_model_that_cannot_be_loaded_says_so_with_its_cause(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, cause: str, code: str
) -> None:
    def broken(_repo: str, _model_dir: Path | None) -> str:
        raise RuntimeError(cause)

    _fake_ctranslate2(monkeypatch, tmp_path)
    monkeypatch.setattr(engine_ctranslate2, "fetch", broken)

    with pytest.raises(ModelUnavailableError, match=cause) as raised:
        load(Options(), _CPU)
    assert code_of(raised.value) == code
