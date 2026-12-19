from dataclasses import dataclass, field

import numpy as np
import pytest

import recovery
from audio import RATE
from segments import CutShort
from sentences import Sentence


# What is written for a piece: its words, why the model stopped (None if it did not) and,
# when they are not to spread over the whole piece, how far into it they get.
@dataclass(frozen=True)
class _Said:
    words: str
    cut: str | None = None
    until_s: float | None = None


# A piece is known by the second it starts at and by how long it is, both rounded.
@dataclass
class _Model:
    said: dict[tuple[int, int], _Said]
    asked: list[tuple[int, int]] = field(default_factory=list)

    def hear(self, samples: np.ndarray, offset: float) -> recovery.Take:
        key = (round(offset), round(samples.size / RATE))
        self.asked.append(key)
        said = self.said[key]
        seconds = said.until_s or samples.size / RATE
        words = said.words.split()
        timed = [recovery.Timed(word, offset + seconds * (at + 1) / len(words)) for at, word in enumerate(words)]
        spoken = [Sentence(offset, offset + seconds, said.words)] if words else []
        return recovery.Take(list(spoken), timed, [CutShort(said.cut, offset)] if said.cut else [])


# Sound all through but for a quarter of a second starting at each of `quiet_s`, which is
# where a cut falls.
def _piece(seconds: int, *quiet_s: int) -> np.ndarray:
    samples = np.full(seconds * RATE, 0.5, dtype=np.float32)
    for at_s in quiet_s:
        samples[at_s * RATE : at_s * RATE + RATE // 4] = 0
    return samples


# Thirty seconds, halved at 14 s, and the halves at 7 and at 22 s.
_WHOLE, _FIRST, _SECOND = (0, 30), (0, 14), (14, 16)


def _everything(_samples: np.ndarray, _offset: float) -> bool:
    return True


def _hear(model: _Model, *, samples: np.ndarray | None = None, worth: recovery.Worth = _everything) -> recovery.Take:
    audio = _piece(30, 7, 14, 22) if samples is None else samples
    return recovery.hear_all(audio, 0.0, hear=model.hear, worth=worth)


def _text(take: recovery.Take) -> list[str]:
    return [sentence.text for sentence in take.spoken]


def _cuts(take: recovery.Take) -> list[tuple[str, int]]:
    return [(cut.reason, round(cut.at_s)) for cut in take.cuts]


def test_a_piece_the_model_finishes_is_heard_once() -> None:
    model = _Model({_WHOLE: _Said("a b c")})

    take = _hear(model)

    assert (_text(take), _cuts(take), model.asked) == (["a b c"], [], [_WHOLE])


def test_halves_that_finish_replace_the_partial_text_and_its_warning() -> None:
    model = _Model({_WHOLE: _Said("a b c", "repetition", 9), _FIRST: _Said("a b c d"), _SECOND: _Said("e f g")})

    take = _hear(model)

    assert (_text(take), _cuts(take)) == (["a b c d", "e f g"], [])
    assert model.asked == [_WHOLE, _FIRST, _SECOND]


def test_a_half_that_still_stops_early_keeps_its_text_and_a_warning_at_its_own_second() -> None:
    model = _Model(
        {
            _WHOLE: _Said("a b", "repetition", 5),
            _FIRST: _Said("a b c d"),
            _SECOND: _Said("e f", "repetition"),
            (14, 8): _Said("e f g"),
            (22, 8): _Said("h", "length"),
        }
    )

    take = _hear(model)

    assert _text(take) == ["a b c d", "e f g", "h"]
    assert _cuts(take) == [("length", 22)]


def test_the_partial_text_is_kept_with_its_warning_when_the_second_try_has_less() -> None:
    model = _Model({_WHOLE: _Said("a b c d e f g h i j", "length"), _FIRST: _Said("a b c d"), _SECOND: _Said("i j")})

    take = _hear(model)

    assert (_text(take), _cuts(take)) == (["a b c d e f g h i j"], [("length", 0)])


# The first half writes nothing, or the second: the other writes more words than the whole
# partial text had, none of which may stand for the ones that would go.
@pytest.mark.parametrize(
    ("first", "second"), [("", "d e f g h i j k"), ("a b c x y z w v", "")], ids=["first-empty", "second-empty"]
)
def test_a_half_with_nothing_written_does_not_cost_the_partial_text_of_it(first: str, second: str) -> None:
    model = _Model({_WHOLE: _Said("a b c d e f", "repetition"), _FIRST: _Said(first), _SECOND: _Said(second)})

    take = _hear(model)

    assert (_text(take), _cuts(take)) == (["a b c d e f"], [("repetition", 0)])


def test_more_words_that_are_not_those_of_the_partial_text_do_not_replace_it() -> None:
    model = _Model({_WHOLE: _Said("a b c", "length", 9), _FIRST: _Said("p q r s t"), _SECOND: _Said("u v w")})

    take = _hear(model)

    assert (_text(take), _cuts(take)) == (["a b c"], [("length", 0)])


# Both halves finish. Of eight words two may be missing, when more words come than there were.
@pytest.mark.parametrize(
    ("partial", "first", "second", "replaced"),
    [
        ("a b c d e f g h", "a b c d e f", "i j k", True),
        ("a b c d e f g h", "a b c d e", "i j k l", False),
        ("a b c d e f g h", "a b c d", "e f x y", False),
        ("a b c", "a b d e", "f", False),
    ],
    ids=["two-of-eight", "three-of-eight", "two-of-eight-and-no-more-words", "one-of-three"],
)
def test_a_short_partial_text_may_miss_a_couple_of_words(
    partial: str, first: str, second: str, *, replaced: bool
) -> None:
    model = _Model({_WHOLE: _Said(partial, "repetition"), _FIRST: _Said(first), _SECOND: _Said(second)})

    take = _hear(model)

    assert _text(take) == ([first, second] if replaced else [partial])
    assert _cuts(take) == ([] if replaced else [("repetition", 0)])


def test_text_said_over_and_over_does_not_pass_for_more_text() -> None:
    model = _Model(
        {
            _WHOLE: _Said("a b c", "repetition"),
            _FIRST: _Said("a b c " * 4),
            _SECOND: _Said("a b c", "repetition"),
            (14, 8): _Said("a b c", "repetition"),
            (22, 8): _Said("a b c"),
        }
    )

    take = _hear(model)

    assert (_text(take), _cuts(take)) == (["a b c"], [("repetition", 0)])


def test_a_second_try_that_stops_short_of_where_the_partial_text_got_is_not_taken() -> None:
    model = _Model(
        {_WHOLE: _Said("a b c", "repetition", 25), _FIRST: _Said("a b c d e"), _SECOND: _Said("f g", until_s=5)}
    )

    take = _hear(model)

    assert (_text(take), _cuts(take)) == (["a b c"], [("repetition", 0)])


def test_a_half_with_nothing_written_is_still_warned_about() -> None:
    model = _Model({_WHOLE: _Said("a b", "repetition", 5), _FIRST: _Said("a b c d"), _SECOND: _Said("")})

    take = _hear(model)

    assert (_text(take), _cuts(take)) == (["a b c d"], [("repetition", 14)])


def test_a_half_with_nothing_to_hear_is_not_handed_to_the_model() -> None:
    model = _Model({_WHOLE: _Said("a b", "repetition", 5), _FIRST: _Said("a b c d")})

    take = _hear(model, worth=lambda _samples, offset: offset < 1)

    assert (_text(take), _cuts(take), model.asked) == (["a b c d"], [], [_WHOLE, _FIRST])


def test_the_model_is_asked_at_most_six_times_more_for_a_piece_it_never_finishes() -> None:
    pieces = [_WHOLE, _FIRST, (0, 7), (7, 7), _SECOND, (14, 8), (22, 8)]
    model = _Model({piece: _Said("a", "repetition") for piece in pieces})

    take = _hear(model)

    assert model.asked == pieces
    assert (_text(take), _cuts(take)) == (["a"], [("repetition", 0)])


def test_a_piece_of_a_few_seconds_is_not_halved() -> None:
    model = _Model({(0, 6): _Said("a", "repetition")})

    take = _hear(model, samples=_piece(6))

    assert (_cuts(take), model.asked) == ([("repetition", 0)], [(0, 6)])


def test_a_second_try_that_fails_leaves_the_partial_text_and_its_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    logged = []
    monkeypatch.setattr(recovery.log, "exception", lambda *args, **_fields: logged.append(args))
    # Nothing is known of the halves, so hearing them raises.
    model = _Model({_WHOLE: _Said("a b", "length")})

    take = _hear(model)

    assert (_text(take), _cuts(take)) == (["a b"], [("length", 0)])
    assert len(logged) == 1
