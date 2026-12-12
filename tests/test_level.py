import numpy as np
import pytest

from audio import RATE
from level import MAX_GAIN_DB, TARGET_DBFS, raise_quiet


def _tone(seconds: float, dbfs: float) -> np.ndarray:
    steps = np.arange(int(seconds * RATE))
    return (10 ** (dbfs / 20) * np.sin(2 * np.pi * 440 * steps / RATE)).astype(np.float32)


def _peak_dbfs(samples: np.ndarray) -> float:
    return float(20 * np.log10(np.abs(samples).max()))


def test_a_stretch_far_quieter_than_the_rest_is_brought_up_and_the_loud_ones_are_left_alone() -> None:
    audio = np.concatenate([_tone(3, -6), _tone(5, -45), _tone(3, -6)])

    raised = raise_quiet(audio)

    assert raised.dtype == np.float32
    assert raised.size == audio.size
    assert _peak_dbfs(raised[int(4.5 * RATE) : int(6.5 * RATE)]) == pytest.approx(TARGET_DBFS, abs=0.1)
    assert np.array_equal(raised[: 2 * RATE], audio[: 2 * RATE])
    assert np.array_equal(raised[-2 * RATE :], audio[-2 * RATE :])


def test_audio_that_already_reaches_the_target_is_handed_on_as_it_was() -> None:
    audio = _tone(2, TARGET_DBFS + 1)

    assert np.array_equal(raise_quiet(audio), audio)


def test_the_gain_has_a_ceiling_and_silence_stays_silent() -> None:
    faint = TARGET_DBFS - MAX_GAIN_DB - 20

    assert _peak_dbfs(raise_quiet(_tone(2, faint))) == pytest.approx(faint + MAX_GAIN_DB, abs=0.1)
    assert not raise_quiet(np.zeros(RATE, np.float32)).any()


# The gain goes down ahead of a loud instant, not once it is there.
def test_a_click_in_quiet_audio_does_not_clip() -> None:
    audio = _tone(4, -50)
    audio[2 * RATE] = 1.0

    raised = raise_quiet(audio)

    assert np.abs(raised).max() == 1.0
    assert raised[2 * RATE] == 1.0
    assert _peak_dbfs(raised[RATE * 3 // 2 : RATE * 5 // 2 - 1]) == 0.0
