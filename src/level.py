# Quiet speech brought up before the VAD and the model hear it.
#
# A recording holds voices at very different levels, one near the microphone and one across the
# room, and Whisper drops whole sentences of the quiet ones.
#
# It only amplifies: audio whose peaks already reach TARGET_DBFS is handed on as it was.
#
# The target is low on purpose. What loses words is the difference between the voices more than
# how loud they are: aiming near full scale, the loud ones went up to it while the faintest,
# stopped by the ceiling on the gain, stayed far below and were still dropped.

from collections.abc import Callable

import numpy as np

from audio import RATE


# The peak a quieter stretch is brought up to, and the most it is amplified to get there.
TARGET_DBFS = -20.0
MAX_GAIN_DB = 40.0
# The gain of an instant is set by the loudest sample within half of this on either side, so it
# holds through the pauses inside a sentence instead of swelling them.
_WINDOW_S = 1.5
_FRAME_S = 0.02
# Half of the ramp from one gain to another.
_RAMP_S = 0.2
# Samples amplified at a time.
_BLOCK = 10 * RATE


# `reduce` over each frame and the `reach` frames on either side of it.
def _around(values: np.ndarray, reach: int, reduce: Callable[..., np.ndarray]) -> np.ndarray:
    spans = np.lib.stride_tricks.sliding_window_view(np.pad(values, reach, mode="edge"), 2 * reach + 1)
    return reduce(spans, axis=1)


# `samples` are mono float32 at RATE, within -1 and 1, and not empty.
def raise_quiet(samples: np.ndarray) -> np.ndarray:
    frame = round(_FRAME_S * RATE)
    peaks = np.maximum.reduceat(np.abs(samples), np.arange(0, samples.size, frame))
    held = _around(peaks, round(_WINDOW_S / 2 / _FRAME_S), np.max)
    gain = np.clip(10 ** (TARGET_DBFS / 20) / np.maximum(held, 1e-9), 1.0, 10 ** (MAX_GAIN_DB / 20))
    # The minimum first and then the mean: a ramp that never goes above what a frame allows.
    reach = round(_RAMP_S / _FRAME_S)
    gain = _around(_around(gain, reach, np.min), reach, np.mean)
    centres = np.arange(peaks.size) * frame + frame / 2
    # A block at a time: the gain of every sample of a stretch at once, in double precision,
    # took several times the memory of the stretch.
    raised = np.empty_like(samples)
    for start in range(0, samples.size, _BLOCK):
        block = samples[start : start + _BLOCK]
        gains = np.interp(np.arange(start, start + block.size), centres, gain)
        raised[start : start + block.size] = np.clip(block * gains, -1.0, 1.0)
    return raised
