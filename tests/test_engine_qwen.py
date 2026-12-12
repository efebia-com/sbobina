from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest

import engine_qwen
from audio import RATE
from config import Checkpoint
from errors import UnsupportedOptionError
from segments import CutShort, Decode, Spoken


@dataclass(frozen=True)
class _Said:
    text: str
    language: str = "Italian"
    segments: list[engine_qwen.Word] | None = None
    finish_reason: str | None = "eos"


def _word(start: float, end: float) -> engine_qwen.Word:
    return {"text": "word", "start": start, "end": end}


# Words a second apart from the start of their piece, each half a second long.
def _said(text: str, language: str = "Italian", finish_reason: str = "eos") -> _Said:
    words = [_word(float(index), index + 0.5) for index in range(len(text.split()))]
    return _Said(text, language, words, finish_reason)


# The port replaced. A piece is known by its first sample: what it says is looked up by it.
@dataclass
class _FakePort:
    heard: dict[float, _Said]
    listened: list[float] = field(default_factory=list)
    transcribed: list[tuple[float, str]] = field(default_factory=list)

    def listen(self, samples: np.ndarray) -> _Said:
        self.listened.append(_mark(samples))
        return self.heard[_mark(samples)]

    def transcribe(self, samples: np.ndarray, *, language: str) -> _Said:
        self.transcribed.append((_mark(samples), language))
        return self.heard[_mark(samples)]


# Pieces of ten seconds.
_PIECE_S = 10


def _split(audio: np.ndarray) -> list[tuple[np.ndarray, float]]:
    step = _PIECE_S * RATE
    return [(audio[start : start + step], start / RATE) for start in range(0, audio.size, step)]


def _mark(samples: np.ndarray) -> float:
    return round(float(samples[0]), 1)


# A stretch of one piece per level, each piece at that constant value; 0.0 is a silent one.
def _audio(*levels: float) -> np.ndarray:
    return np.concatenate([np.full(_PIECE_S * RATE, level, dtype=np.float32) for level in levels])


def _decoder(monkeypatch: pytest.MonkeyPatch, port: _FakePort, *, vad: bool = False) -> Decode:
    def load_port(_path: str, _aligner_path: str, *, compute_type: str) -> engine_qwen.Port:
        assert compute_type == "float16"
        return engine_qwen.Port(
            listen=port.listen, transcribe=port.transcribe, split=_split, tokenize=lambda word, _language: [word]
        )

    monkeypatch.setattr(engine_qwen, "load_port", load_port)
    return engine_qwen.load("model", "aligner", compute_type="float16", vad=vad)


def _times(segments: list[Spoken | CutShort]) -> list[tuple[float, float, str]]:
    return [(item.start, item.end, item.text) for item in segments if not isinstance(item, CutShort)]


def test_the_times_of_a_later_piece_count_from_the_start_of_the_stretch(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _FakePort({0.1: _said("Uno."), 0.2: _said("due tre.")})

    spoken, heard = _decoder(monkeypatch, port)(_audio(0.1, 0.2), "it")

    assert _times(list(spoken)) == [(0.0, 0.5, "Uno."), (10.0, 11.5, "due tre.")]
    assert (heard.language, heard.language_probability) == ("it", None)
    assert port.listened == []
    assert port.transcribed == [(0.1, "Italian"), (0.2, "Italian")]


def test_the_language_is_the_first_named_with_text_and_every_piece_is_read_in_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = _FakePort({0.1: _Said("", ""), 0.2: _said("Hallo.", "German"), 0.3: _said("Ciao.", "Italian")})

    spoken, heard = _decoder(monkeypatch, port)(_audio(0.1, 0.2, 0.3), None)
    segments = list(spoken)

    assert heard.language == "de"
    assert port.listened == [0.1, 0.2]
    assert port.transcribed == [(0.1, "German"), (0.2, "German"), (0.3, "German")]
    assert [item[2] for item in _times(segments)] == ["Hallo.", "Ciao."]


def test_a_stretch_the_model_writes_nothing_for_has_no_segments_and_no_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    port = _FakePort({0.1: _Said("", "")})

    spoken, heard = _decoder(monkeypatch, port)(_audio(0.1), None)

    assert (list(spoken), heard.language, port.transcribed) == ([], "", [])


@pytest.mark.parametrize("name", ["Dutch", "Japanese"])
def test_a_language_detected_that_cannot_be_timed_is_refused(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    decode = _decoder(monkeypatch, _FakePort({0.1: _said("x", name)}))

    with pytest.raises(UnsupportedOptionError, match=f"{name}.*-m large-v3"):
        decode(_audio(0.1), None)


def test_text_with_no_language_named_is_not_dropped_in_silence(monkeypatch: pytest.MonkeyPatch) -> None:
    decode = _decoder(monkeypatch, _FakePort({0.1: _said("x", "unknown")}))

    with pytest.raises(UnsupportedOptionError, match="-l"):
        decode(_audio(0.1), None)


def test_a_given_language_that_cannot_be_timed_is_refused_before_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _FakePort({})
    decode = _decoder(monkeypatch, port)

    with pytest.raises(UnsupportedOptionError, match="'nl'"):
        decode(_audio(0.1), "nl")
    assert port.transcribed == []


def test_a_silent_piece_is_not_handed_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    port = _FakePort({0.2: _said("due.")})

    spoken, _heard = _decoder(monkeypatch, port)(_audio(0.0, 0.2), "it")

    assert _times(list(spoken)) == [(10.0, 10.5, "due.")]
    assert port.transcribed == [(0.2, "Italian")]


@pytest.mark.parametrize("reason", ["repetition", "length"])
def test_a_piece_the_model_stops_early_on_is_said_after_its_segments(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    port = _FakePort({0.1: _said("uno."), 0.2: _said("due", finish_reason=reason)})

    spoken, _heard = _decoder(monkeypatch, port)(_audio(0.1, 0.2), "it")
    items = list(spoken)

    assert items[-1] == CutShort(reason, 10.0)
    assert [item[2] for item in _times(items)] == ["uno.", "due"]
    assert sum(isinstance(item, CutShort) for item in items) == 1


def test_a_word_timed_past_the_end_of_its_piece_ends_with_the_piece(monkeypatch: pytest.MonkeyPatch) -> None:
    past = _Said("uno.", segments=[_word(_PIECE_S - 0.5, _PIECE_S + 0.03)])
    port = _FakePort({0.1: past, 0.2: _said("due.")})

    spoken, _heard = _decoder(monkeypatch, port)(_audio(0.1, 0.2), "it")

    assert _times(list(spoken)) == [(9.5, 10.0, "uno."), (10.0, 10.5, "due.")]


# Where, in the speech alone, the VAD cut ten seconds of pause out.
_CUT_AT_S = 5.0


class _Timeline:
    def get_chunk_index(self, time: float) -> int:
        return int(time >= _CUT_AT_S)

    def get_original_time(self, time: float, chunk_index: int | None = None, *, is_end: bool = False) -> float:
        assert not is_end
        index = self.get_chunk_index(time) if chunk_index is None else chunk_index
        return time + 10.0 * index


def test_with_the_vad_the_times_are_those_of_the_audio_with_its_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    words = [_word(4.0, 5.0), _word(5.0, 6.0)]
    port = _FakePort({0.1: _Said("prima dopo", segments=words)})
    monkeypatch.setattr(engine_qwen, "speech_only", lambda audio: (audio, _Timeline()))

    spoken, _heard = _decoder(monkeypatch, port, vad=True)(_audio(0.1), "it")

    # The word ending where the pause was cut ends before it, and the pause splits the two.
    assert _times(list(spoken)) == [(4.0, 5.0, "prima"), (15.0, 16.0, "dopo")]


def test_the_checkpoint_is_fetched_at_its_commit(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    asked: dict[str, object] = {}

    def download(repo: str, *, revision: str, cache_dir: Path) -> str:
        asked.update(repo=repo, revision=revision, cache_dir=cache_dir)
        return "folder"

    monkeypatch.setattr(engine_qwen, "snapshot_download", download)
    checkpoint = Checkpoint("someone/model", "abc123")

    assert engine_qwen.fetch(checkpoint, tmp_path) == "folder"
    assert asked == {"repo": "someone/model", "revision": "abc123", "cache_dir": tmp_path}
