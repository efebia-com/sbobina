# A loaded model and the audio put through it: the one path the command, `-f jsonl` and
# `--serve` all go down, as events.
#
# Events rather than a function that returns at the end: on a long recording minutes pass
# before the last segment, and there would be nothing to show for all that time.
#
# Loading the model (models.py) and transcribing with it are two steps, because they cost
# different amounts and `--serve` wants the second without the first: it loads once and then
# transcribes live audio window after window.

import itertools
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

import audio
import machine
import models
import planning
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


# The stretches of one audio as they are cut, and the count of the samples gone by. It is
# read once: whoever stops in the middle leaves the rest for the next to read.
class _Chunks:
    def __init__(self, source: Source) -> None:
        self.samples = 0
        self._source = source
        self._cut = self._read()

    def _read(self) -> Iterator[Chunk]:
        chunker = Chunker()
        for block in self._source.blocks():
            self.samples += block.size
            yield from chunker.feed(block)
        yield from chunker.finish()

    def __iter__(self) -> Iterator[Chunk]:
        return self._cut


# A stretch as the model gets it: floats within -1 and 1, quiet speech raised with `level`.
def _samples(chunk: Chunk, *, level: bool) -> np.ndarray:
    samples = chunk.samples.astype(np.float32) / 32768.0
    return raise_quiet(samples) if level else samples


# What has been said so far of one audio. `heard` is the language heard before the model was
# loaded, when the choice of the model waited for it.
class _Transcript:
    def __init__(self, engine: models.Engine, language: str | None, heard: Heard | None = None) -> None:
        self._engine = engine
        self._heard = heard
        self.language = language
        self.probability: float | None = None
        self.segments = 0
        self.discarded = 0

    def add(self, chunk: Chunk) -> Iterator[Event]:
        samples = _samples(chunk, level=self._engine.level)
        # Judged after the gain: speech far enough below SILENCE_DBFS to be dropped as it was
        # recorded is still speech once brought up, above all in a window of a few seconds.
        if not audio.silent(samples):
            asked = self.language if self._heard is None else self._heard.language
            spoken, heard = self._engine.decode(samples, asked)
            # What was heard before loading says how sure it was; an engine told the
            # language does not.
            heard = self._heard or heard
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


# The events of an audio whose stretches are `read`, those already taken off `chunks`, and
# then what is left in it.
def _events(transcript: _Transcript, source: Source, chunks: _Chunks, read: Iterable[Chunk]) -> Iterator[Event]:
    started_at = time.monotonic()
    if transcript.language:
        yield Language(transcript.language, None, detected=False)

    for chunk in itertools.chain(read, chunks):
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
        audio_s=chunks.samples / RATE,
        elapsed=elapsed,
        segments=transcript.segments,
        discarded=transcript.discarded,
    )


# `language` is per audio rather than fixed at load: a server transcribing several calls in
# a row cannot assume they are all in one language.
def transcribe(engine: models.Engine, source: Source, language: str | None) -> Iterator[Event]:
    yield from _events(_Transcript(engine, language), source, _Chunks(source), ())


# The language, heard on the first stretch of `chunks` with speech in it: where the stretches
# before it end, that stretch (None when no stretch has speech) and what was heard in it.
def _first_speech(
    chunks: _Chunks, options: models.Options, resolved: machine.Backend, listener: planning.Plan
) -> tuple[list[float], Chunk | None, Heard | None]:
    quiet = []
    for chunk in chunks:
        samples = _samples(chunk, level=listener.level)
        if not audio.silent(samples):
            heard = models.hear_language(options, resolved, listener, samples)
            if heard is not None:
                return quiet, chunk, heard
        quiet.append(chunk.start_s + chunk.seconds)
    return quiet, None, None


# The whole of one run: open the input, load the model, transcribe. The input is opened
# first, so that a file that cannot be read says so before a model is loaded, and decoded
# only after `Loaded`; except when the model depends on the language of the audio, which is
# then read up to its first speech before loading.
def run(options: models.Options, resolved: machine.Backend, path: Path, language: str | None) -> Iterator[Event]:
    models.check_language(options.model, language)
    chosen = planning.plan(resolved, options, language=language)
    with audio.open_input(path) as stream:
        if chosen.otherwise is None:
            engine = models.load(options, resolved, language=language)
            yield Loaded(engine)
            with audio.decoding(stream) as source:
                yield Opened(source.total_s)
                yield from transcribe(engine, source, language)
            return
        with audio.decoding(stream) as source:
            chunks = _Chunks(source)
            quiet, first, heard = _first_speech(chunks, options, resolved, chosen.otherwise)
            # With no speech anywhere there is nothing to decode: the model that listens for
            # the language stands for the run, and the larger one is not loaded for nothing.
            runs = chosen.otherwise if heard is None else planning.plan(resolved, options, language=heard.language)
            engine = models.load_planned(runs, resolved, options.model_dir)
            yield Loaded(engine)
            yield Opened(source.total_s)
            # A stretch with no speech has nothing to say: it only counts as done.
            for done_s in quiet:
                yield Advanced(done_s)
            read = () if first is None else (first,)
            yield from _events(_Transcript(engine, None, heard), source, chunks, read)
