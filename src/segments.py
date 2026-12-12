# What passes between a model engine and the rest: what an engine hands back for a stretch
# of audio, what a segment of the transcript is, and which segments are not fit to leave.

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from numbers import Real
from typing import Protocol

import numpy as np


# A block of speech with its timings, in seconds from the first sample of the audio.
@dataclass(frozen=True)
class Segment:
    index: int
    start: float
    end: float
    text: str


# The three fields of an engine's segment the rest reads; times are from the start of
# the stretch of audio the engine was handed.
#
# Named structurally because faster-whisper cannot be imported at module level
# (cuda_libs says why), so its own Segment and TranscriptionInfo cannot be named
# here. Properties rather than plain attributes so that a read-only implementation,
# a NamedTuple say, would satisfy them too.
class Spoken(Protocol):
    @property
    def start(self) -> float: ...
    @property
    def end(self) -> float: ...
    @property
    def text(self) -> str: ...


# The two fields of faster-whisper's TranscriptionInfo the rest reads. A model that detects a
# language without saying how sure it is has no probability.
class Heard(Protocol):
    @property
    def language(self) -> str: ...
    @property
    def language_probability(self) -> float | None: ...


# A place where an engine's model stopped before the end of the speech it was given, so that
# some of it is missing from the transcript, and why.
@dataclass(frozen=True)
class CutShort:
    reason: str
    # From the start of the audio the engine was handed.
    at_s: float


# One stretch of audio (16 kHz mono float32) and its language, None to detect it,
# through a loaded model.
type Decode = Callable[[np.ndarray, str | None], tuple[Iterable[Spoken | CutShort], Heard]]


# Why a segment cannot be part of a transcript, or None when it can. `offset_s` is where the
# stretch it was heard in starts.
#
# A model can hand back nonsense times on a stretch of odd audio, and one such
# segment must not cost the rest of a long transcription.
def fault(start: object, end: object, text: object, offset_s: float = 0.0) -> str | None:
    if not isinstance(text, str):
        return "not_text"
    if not (isinstance(start, Real) and isinstance(end, Real) and math.isfinite(start) and math.isfinite(end)):
        return "non_finite_time"
    if offset_s + float(start) < 0 or offset_s + float(end) < 0:
        return "negative_time"
    if end < start:
        return "end_before_start"
    return None
