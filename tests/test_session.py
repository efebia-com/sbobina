from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import engine_ctranslate2
import engine_mlx
import engine_qwen
import models
import session
from audio import RATE
from config import MLX_MODELS, MODELS, NVIDIA_GPU, PINNED, QWEN_ALIGNER, QWEN_MODELS, Checkpoint
from errors import ModelUnavailableError, UnknownModelError, UnsupportedOptionError, code_of
from machine import DEVICE_CPU, DEVICE_CUDA, DEVICE_MLX, Backend
from models import Engine, check_language, load
from planning import Options, resolve_batch_size, resolve_beam_size, resolve_model
from segments import CutShort, Segment, fault
from session import Advanced, Decoded, Discarded, Event, Finished, Language, Loaded, Opened, Skipped
from tests.sounds import silence, tone, write_wav


_CPU = Backend(device=DEVICE_CPU, compute_type="int8", gpu_name=None)
_M4 = Backend(DEVICE_MLX, "float16", "Apple M4 Pro", memory=17_000_000_000, free_memory=17_500_000_000)
_QWEN_REPO = QWEN_MODELS["qwen3-asr-1.7b"].repo
_LARGE_REPO = MLX_MODELS["large-v3"]


# Typed loosely on purpose: a model can hand back values of no sense.
@dataclass(frozen=True)
class _Raw:
    start: Any
    end: Any
    text: Any


@dataclass(frozen=True)
class _Info:
    language: str
    language_probability: float | None


@dataclass
class _Source:
    audio: np.ndarray
    skipped: int = 0
    skipped_at_s: float = 0.0

    def blocks(self) -> Iterator[np.ndarray]:
        for start in range(0, self.audio.size, RATE):
            yield self.audio[start : start + RATE]


def _engine(
    decode: Callable[[np.ndarray, str | None], tuple[Iterable[_Raw | CutShort], _Info]], *, level: bool = True
) -> Engine:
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


# Seen with mlx-whisper: the last segment of a recording ending seconds after the recording.
def test_no_segment_ends_after_the_stretch_it_was_heard_in() -> None:
    engine, _asked = _answering([([_Raw(1.0, 1000.0, "one")], "en"), ([_Raw(1.0, 1000.0, "two")], "en")])

    events = _events(engine, tone(600))

    first_stretch_s = next(event.done_s for event in events if isinstance(event, Advanced))
    assert _said(events) == [Segment(1, 1.0, first_stretch_s, "one"), Segment(2, first_stretch_s + 1.0, 600.0, "two")]


def test_a_segment_placed_wholly_after_the_audio_keeps_its_text() -> None:
    engine, _asked = _answering([([_Raw(31.0, 33.0, "late"), _Raw(35.0, 34.0, "backwards")], "en")])

    events = _events(engine, tone(3))

    assert _said(events) == [Segment(1, 3.0, 3.0, "late")]
    # What the engine said is judged as it said it, before any time is brought back.
    assert [event.reason for event in events if isinstance(event, Discarded)] == ["end_before_start"]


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


def test_a_model_that_gives_no_probability_still_settles_the_language() -> None:
    engine = _engine(lambda _audio, _language: ([_Raw(0.0, 1.0, "ciao")], _Info("it", None)))

    events = _events(engine, tone(3))

    assert events[0] == Language("it", None, detected=True)
    finished = events[-1]
    assert isinstance(finished, Finished)
    assert (finished.language, finished.language_probability) == ("it", None)


# The engine says where in its stretch: the event, where in the recording.
def test_a_place_the_model_stopped_early_is_passed_on_in_the_times_of_the_recording() -> None:
    def decode(_audio: np.ndarray, _language: str | None) -> tuple[list[_Raw | CutShort], _Info]:
        return [_Raw(0.0, 1.0, "ciao"), CutShort("repetition", 2.0)], _Info("it", None)

    events = _events(_engine(decode), tone(600))

    first_stretch_s = next(event.done_s for event in events if isinstance(event, Advanced))
    assert [event for event in events if isinstance(event, CutShort)] == [
        CutShort("repetition", 2.0),
        CutShort("repetition", first_stretch_s + 2.0),
    ]
    finished = events[-1]
    assert isinstance(finished, Finished)
    assert (finished.segments, finished.discarded) == (2, 0)


def test_qwen_is_on_an_apple_gpu_only() -> None:
    assert resolve_model("qwen3-asr-1.7b", DEVICE_MLX) == "Qwen/Qwen3-ASR-1.7B"
    for device in (DEVICE_CUDA, DEVICE_CPU):
        with pytest.raises(UnsupportedOptionError, match="Apple Silicon"):
            resolve_model("qwen3-asr-1.7b", device)


def test_only_on_an_apple_gpu_is_qwen_listed_among_the_models() -> None:
    with pytest.raises(UnknownModelError, match=r"qwen3-asr-1\.7b"):
        resolve_model("enormous", DEVICE_MLX)
    with pytest.raises(UnknownModelError) as raised:
        resolve_model("enormous", DEVICE_CUDA)
    assert "qwen" not in str(raised.value)


def test_a_language_qwen_cannot_time_is_refused_before_anything_is_opened(monkeypatch: pytest.MonkeyPatch) -> None:
    def load_it(*_args: object) -> None:
        pytest.fail("the model was loaded")

    monkeypatch.setattr(models, "load", load_it)
    backend = Backend(device=DEVICE_MLX, compute_type="float16", gpu_name=None)
    run = session.run(Options(model="qwen3-asr-1.7b"), backend, Path("missing.wav"), "nl")

    with pytest.raises(UnsupportedOptionError, match="'nl'"):
        next(run)


def test_a_language_is_checked_only_for_a_model_that_limits_them() -> None:
    check_language("turbo", "nl")
    check_language("qwen3-asr-1.7b", None)
    check_language("qwen3-asr-1.7b", "it")


def test_qwen_loads_with_its_aligner_at_the_pinned_commits(monkeypatch: pytest.MonkeyPatch) -> None:
    fetched: list[Checkpoint] = []
    loaded: dict[str, object] = {}

    def fetch(checkpoint: Checkpoint, _model_dir: Path | None) -> str:
        fetched.append(checkpoint)
        return f"/cache/{checkpoint.revision}"

    def load_it(path: str, aligner_path: str, **settings: object) -> None:
        loaded.update(path=path, aligner_path=aligner_path, **settings)

    monkeypatch.setattr(engine_qwen, "fetch", fetch)
    monkeypatch.setattr(engine_qwen, "load", load_it)

    engine = load(Options(model="qwen3-asr-1.7b"), Backend(DEVICE_MLX, "float16", None))

    model = QWEN_MODELS["qwen3-asr-1.7b"]
    assert fetched == [model, QWEN_ALIGNER]
    assert (engine.repo, engine.revision) == (model.repo, model.revision)
    assert (engine.beam_size, engine.batch_size, engine.vad) == (1, 1, True)
    assert loaded == {
        "path": f"/cache/{model.revision}",
        "aligner_path": f"/cache/{QWEN_ALIGNER.revision}",
        "compute_type": "float16",
        "vad": True,
    }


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


# Several windows at a time skipped whole sentences on long audio (docs/benchmarks.md).
def test_by_default_one_window_is_decoded_at_a_time_on_every_device() -> None:
    for device in (DEVICE_CUDA, DEVICE_CPU, DEVICE_MLX):
        assert resolve_batch_size(None, device, vad=True) == 1
    asked = 8
    assert resolve_batch_size(asked, DEVICE_CUDA, vad=True) == asked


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
    assert resolve_beam_size(None, DEVICE_CUDA) == NVIDIA_GPU.beam_size
    asked = 2
    assert resolve_beam_size(asked, DEVICE_CPU) == asked
    assert resolve_beam_size(None, DEVICE_MLX) == 1
    assert resolve_beam_size(1, DEVICE_MLX) == 1
    with pytest.raises(UnsupportedOptionError, match="beam"):
        resolve_beam_size(5, DEVICE_MLX)


# The download and the model replaced, with the calls made of them.
def _fake_ctranslate2(monkeypatch: pytest.MonkeyPatch, snapshot: Path) -> dict[str, object]:
    calls: dict[str, object] = {}

    def fetch(repo: str, revision: str | None, _model_dir: Path | None) -> str:
        calls["fetched"] = (repo, revision)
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
    assert calls["fetched"] == (MODELS["turbo"], PINNED[MODELS["turbo"]])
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
    def broken(_repo: str, _revision: str | None, _model_dir: Path | None) -> str:
        raise RuntimeError(cause)

    _fake_ctranslate2(monkeypatch, tmp_path)
    monkeypatch.setattr(engine_ctranslate2, "fetch", broken)

    with pytest.raises(ModelUnavailableError, match=cause) as raised:
        load(Options(), _CPU)
    assert code_of(raised.value) == code


# Both models of an Apple Silicon GPU made up, and what was asked of them in turn. large-v3
# hears `languages` in the stretches handed to it one after the other, None for no speech.
def _fake_apple(monkeypatch: pytest.MonkeyPatch, *languages: str | None) -> list[str]:
    calls: list[str] = []
    heard = iter(languages)

    def decoding(model: str) -> Callable[[np.ndarray, str | None], tuple[list[_Raw], _Info]]:
        def decode(_audio: np.ndarray, language: str | None) -> tuple[list[_Raw], _Info]:
            calls.append(f"{model} decodes {language}")
            # An engine told the language does not say how sure it is of it.
            return [_Raw(0.0, 1.0, "hello")], _Info(language or "en", None)

        return decode

    def hear(_path: str, _audio: np.ndarray, **_settings: object) -> _Info | None:
        calls.append("large-v3 hears")
        language = next(heard)
        return None if language is None else _Info(language, 0.9)

    def load_whisper(_path: str, **_settings: object) -> Callable[..., object]:
        calls.append("load large-v3")
        return decoding("large-v3")

    def load_qwen(_path: str, _aligner_path: str, **_settings: object) -> Callable[..., object]:
        calls.append("load qwen")
        return decoding("qwen")

    monkeypatch.setattr(engine_mlx, "fetch", lambda repo, _revision, _model_dir: repo)
    monkeypatch.setattr(engine_mlx, "hear", hear)
    monkeypatch.setattr(engine_mlx, "load", load_whisper)
    monkeypatch.setattr(engine_mlx, "release", lambda: calls.append("release large-v3"))
    monkeypatch.setattr(engine_qwen, "fetch", lambda checkpoint, _model_dir: checkpoint.repo)
    monkeypatch.setattr(engine_qwen, "load", load_qwen)
    return calls


def _run(
    audio: np.ndarray, tmp_path: Path, language: str | None = None, backend: Backend = _M4
) -> tuple[str, list[Event]]:
    events = list(session.run(Options(), backend, write_wav(tmp_path / "a.wav", audio), language))
    loaded = events[0] if isinstance(events[0], Loaded) else events[1]
    assert isinstance(loaded, Loaded)
    return loaded.engine.repo, events


@pytest.mark.parametrize("language", ["it", "en"])
def test_a_language_qwen_has_times_for_is_heard_and_then_qwen_runs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, language: str
) -> None:
    calls = _fake_apple(monkeypatch, language)

    repo, events = _run(tone(3), tmp_path)

    assert repo == _QWEN_REPO
    # large-v3 is let go before the other model is loaded: never two of them at once.
    assert calls == ["large-v3 hears", "release large-v3", "load qwen", f"qwen decodes {language}"]
    _loaded, opened, said, decoded, done, finished = events
    assert isinstance(opened, Opened)
    assert said == Language(language, 0.9, detected=True)
    assert isinstance(decoded, Decoded)
    assert done == Advanced(3.0)
    assert isinstance(finished, Finished)
    assert (finished.language, finished.language_probability, finished.audio_s) == (language, 0.9, 3.0)


@pytest.mark.parametrize("language", ["uk", "ja"])
def test_a_language_qwen_has_no_times_for_is_left_to_large_v3(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, language: str
) -> None:
    calls = _fake_apple(monkeypatch, language)

    repo, events = _run(tone(3), tmp_path)

    assert repo == _LARGE_REPO
    # The model that heard it is the one that runs: nothing is let go.
    assert calls == ["large-v3 hears", "load large-v3", f"large-v3 decodes {language}"]
    assert Language(language, 0.9, detected=True) in events


@pytest.mark.parametrize(("language", "model", "repo"), [("it", "qwen", _QWEN_REPO), ("uk", "large-v3", _LARGE_REPO)])
def test_a_given_language_settles_the_model_at_once(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, language: str, model: str, repo: str
) -> None:
    calls = _fake_apple(monkeypatch)

    loaded, events = _run(tone(3), tmp_path, language)

    assert loaded == repo
    assert calls == [f"load {model}", f"{model} decodes {language}"]
    assert Language(language, None, detected=False) in events


def test_short_of_memory_large_v3_runs_and_hears_as_it_goes(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _fake_apple(monkeypatch)
    busy = Backend(DEVICE_MLX, "float16", "Apple M4", memory=17_000_000_000, free_memory=6_000_000_000)

    repo, _events = _run(tone(3), tmp_path, backend=busy)

    assert repo == _LARGE_REPO
    assert calls == ["load large-v3", "large-v3 decodes None"]


# A recording that opens with noise or silence: the language is that of the first speech, the
# stretches before it are counted as done once the model is loaded, and no model is handed them.
@pytest.mark.parametrize(("opening", "heard"), [(tone(300), (None, "it")), (silence(300), ("it",))])
def test_the_language_is_heard_on_the_first_stretch_with_speech(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, opening: np.ndarray, heard: tuple[str | None, ...]
) -> None:
    calls = _fake_apple(monkeypatch, *heard)

    repo, events = _run(np.concatenate([opening, tone(300)]), tmp_path)

    assert repo == _QWEN_REPO
    assert calls[-3:] == ["release large-v3", "load qwen", "qwen decodes it"]
    assert calls[:-3] == ["large-v3 hears"] * len(heard)
    loaded, opened, skipped, said, decoded, done, finished = events
    assert isinstance(loaded, Loaded)
    assert isinstance(opened, Opened)
    assert isinstance(skipped, Advanced)
    assert said == Language("it", 0.9, detected=True)
    assert isinstance(decoded, Decoded)
    assert decoded.segment.start == skipped.done_s
    assert done == Advanced(600.0)
    assert isinstance(finished, Finished)
    assert finished.audio_s == len(opening) / RATE + 300


# Silence is not even listened to, and noise in which no language is heard is not decoded:
# neither is worth loading Qwen for.
@pytest.mark.parametrize(
    ("audio", "heard"), [(silence(3), ()), (tone(3), (None,))], ids=["silence", "no speech in the noise"]
)
def test_an_audio_with_no_speech_at_all_is_done_without_loading_qwen(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, audio: np.ndarray, heard: tuple[None, ...]
) -> None:
    calls = _fake_apple(monkeypatch, *heard)

    repo, events = _run(audio, tmp_path)

    assert repo == _LARGE_REPO
    assert calls == [*["large-v3 hears"] * len(heard), "load large-v3"]
    assert [type(event) for event in events] == [Loaded, Opened, Advanced, Finished]
    finished = events[-1]
    assert isinstance(finished, Finished)
    assert (finished.language, finished.segments) == (None, 0)
