# A loaded model and the audio put through it: the one path the command, `-f jsonl` and
# `--serve` all go down, as events.
#
# Events rather than a function that returns at the end: on a long recording minutes pass
# before the last segment, and there would be nothing to show for all that time.
#
# Loading the model (models.py) and transcribing with it are two steps, because they cost
# different amounts and `--serve` wants the second without the first: it loads once and then
# transcribes live audio window after window.

import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

import audio
import machine
import models
from audio import RATE, Chunk, Chunker
from level import raise_quiet
from log import log
from segments import CutShort, Heard, Segment, Spoken, fault


@dataclass(frozen=True)
class Loaded:
    engine: models.Engine


# The audio is open; its length is None when the container does not say it.
@dataclass(frozen=True)
class Opened:
    total_s: float | None


# Once per audio: at the start when given, else with the first segment heard.
@dataclass(frozen=True)
class Language:
    language: str
    probability: float | None
    detected: bool


@dataclass(frozen=True)
class Decoded:
    segment: Segment


@dataclass(frozen=True)
class Discarded:
    reason: str
    at_s: float


# One more stretch of audio is done.
@dataclass(frozen=True)
class Advanced:
    done_s: float


# Corrupt packets of the audio were left out.
@dataclass(frozen=True)
class Skipped:
    packets: int
    at_s: float


@dataclass(frozen=True)
class Finished:
    language: str | None
    language_probability: float | None
    audio_s: float
    elapsed: float
    segments: int
    discarded: int


# CutShort is among them as the engine says it, its time counted from the first sample.
type Event = Loaded | Opened | Language | Decoded | Discarded | CutShort | Advanced | Skipped | Finished


# The blocks of an audio.AudioStream, and what it had to leave out.
class Source(Protocol):
    skipped: int
    skipped_at_s: float

    def blocks(self) -> Iterator[np.ndarray]: ...


# What has been said so far of one audio.
class _Transcript:
    def __init__(self, engine: models.Engine, language: str | None) -> None:
        self._engine = engine
        self.language = language
        self.probability: float | None = None
        self.segments = 0
        self.discarded = 0

    def add(self, chunk: Chunk) -> Iterator[Event]:
        samples = chunk.samples.astype(np.float32) / 32768.0
        if self._engine.level:
            samples = raise_quiet(samples)
        # Judged after the gain: speech far enough below SILENCE_DBFS to be dropped as it was
        # recorded is still speech once brought up, above all in a window of a few seconds.
        if not audio.silent(samples):
            spoken, heard = self._engine.decode(samples, self.language)
            for raw in spoken:
                if isinstance(raw, CutShort):
                    at_s = chunk.start_s + raw.at_s
                    log.warning("transcript cut short", reason=raw.reason, at_s=round(at_s, 3))
                    yield CutShort(raw.reason, at_s)
                else:
                    yield from self._segment(raw, heard, chunk)
        yield Advanced(chunk.start_s + chunk.seconds)

    def _segment(self, raw: Spoken, heard: Heard, chunk: Chunk) -> Iterator[Event]:
        offset_s = chunk.start_s
        if isinstance(raw.text, str) and not raw.text.strip():
            return
        why = fault(raw.start, raw.end, raw.text, offset_s)
        if why:
            self.discarded += 1
            log.warning("segment discarded", reason=why, at_s=round(offset_s, 3))
            yield Discarded(why, offset_s)
            return
        # Kept from the first stretch with speech in it: a recording is in one language, and
        # a last stretch of a few words is not a good place to ask again.
        if self.language is None:
            probability = heard.language_probability
            self.language, self.probability = heard.language, None if probability is None else float(probability)
            yield Language(self.language, self.probability, detected=True)
        self.segments += 1
        # A model pads what it hears out to its window and can time a word in the padding. No
        # segment ends after the stretch it was heard in, and one placed wholly after it is
        # brought back to its end, so that its text stays.
        start, end = (offset_s + min(float(time_s), chunk.seconds) for time_s in (raw.start, raw.end))
        yield Decoded(Segment(index=self.segments, start=start, end=end, text=raw.text.strip()))


# `language` is per audio rather than fixed at load: a server transcribing several calls in
# a row cannot assume they are all in one language.
def transcribe(engine: models.Engine, source: Source, language: str | None) -> Iterator[Event]:
    started_at = time.monotonic()
    chunker = Chunker()
    transcript = _Transcript(engine, language)
    if language:
        yield Language(language, None, detected=False)

    samples = 0
    for block in source.blocks():
        samples += block.size
        for chunk in chunker.feed(block):
            yield from transcript.add(chunk)
    for chunk in chunker.finish():
        yield from transcript.add(chunk)
    if source.skipped:
        log.warning("audio packets skipped", packets=source.skipped, at_s=round(source.skipped_at_s, 3))
        yield Skipped(source.skipped, source.skipped_at_s)

    elapsed = time.monotonic() - started_at
    log.info(
        "transcription complete",
        segments=transcript.segments,
        discarded=transcript.discarded,
        seconds=round(elapsed, 1),
    )
    yield Finished(
        language=transcript.language,
        language_probability=transcript.probability,
        audio_s=samples / RATE,
        elapsed=elapsed,
        segments=transcript.segments,
        discarded=transcript.discarded,
    )


# The whole of one run: open the input, load the model, transcribe. The input is opened
# first, so that a file that cannot be read says so before a model is loaded, and decoded
# only after `Loaded`.
def run(options: models.Options, resolved: machine.Backend, path: Path, language: str | None) -> Iterator[Event]:
    models.check_language(options.model, language)
    with audio.open_input(path) as stream:
        engine = models.load(options, resolved)
        yield Loaded(engine)
        with audio.decoding(stream) as source:
            yield Opened(source.total_s)
            yield from transcribe(engine, source, language)
