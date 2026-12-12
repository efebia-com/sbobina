# `-f jsonl`: one JSON object per line on stdout, for a program that called sbobina. The
# README has the protocol.
#
# `hello` comes first and exactly one terminal line, `done` or `error`, comes last: except when
# the client is gone, since then no line can be written.
#
# A heartbeat thread is how a client that went away is noticed: its write fails once the pipe
# is closed and the process ends on the spot, in the middle of a call into CTranslate2 or MLX
# if need be, which is what frees the GPU. There is nothing to clean up: no file is written,
# the lock goes with the process and the log is written line by line.

import contextlib
import json
import os
import threading
from collections.abc import Callable, Generator
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import BinaryIO

import lock
import machine
import models
import session
from errors import code_of, reason
from formats import segment_fields
from log import log


FORMAT = "jsonl"
SCHEMA = 1
HEARTBEAT_S = 2.0
EXIT_CLIENT_GONE = 74


# The protocol's stdout: one whole line at a time, from any thread.
class Wire:
    def __init__(self, out: BinaryIO) -> None:
        self._out = out
        self._lock = threading.Lock()

    def send(self, kind: str, /, **fields: object) -> None:
        line = json.dumps({"type": kind, **fields}, ensure_ascii=False, allow_nan=False).encode() + b"\n"
        try:
            with self._lock:
                self._out.write(line)
                self._out.flush()
        except OSError, ValueError:
            os._exit(EXIT_CLIENT_GONE)


# A heartbeat from now until the returned function is called, which the block's end does too.
@contextlib.contextmanager
def heartbeat(wire: Wire, every_s: float = HEARTBEAT_S) -> Generator[Callable[[], None]]:
    stopped = threading.Event()

    def beat() -> None:
        while not stopped.wait(every_s):
            wire.send("heartbeat")

    beating = threading.Thread(target=beat, name="heartbeat", daemon=True)

    def stop() -> None:
        stopped.set()
        beating.join()

    beating.start()
    try:
        yield stop
    finally:
        stop()


# What one call of `-f jsonl` asks for.
@dataclass(frozen=True)
class Job:
    path: Path
    options: models.Options
    device: str
    compute_type: str
    language: str | None
    # The caller's word on the length, for a stream that does not say its own.
    duration_s: float | None
    lock_file: Path | None


def _seconds(value: float | None) -> float | None:
    return None if value is None else round(value, 3)


# The lines of one run, up to but not including the terminal one, whose fields are returned.
class _Run:
    def __init__(self, wire: Wire, job: Job, resolved: machine.Backend) -> None:
        self._wire = wire
        self._job = job
        self._resolved = resolved
        self._total_s = job.duration_s
        self.done: dict[str, object] = {}

    def tell(self, event: session.Event) -> None:
        match event:
            case session.Loaded(engine=engine):
                self._ready(engine)
            case session.Opened(total_s=total_s):
                self._total_s = total_s or self._job.duration_s
            case session.Language(language=language, probability=probability, detected=detected):
                self._wire.send("language", language=language, probability=probability, detected=detected)
            case session.Decoded(segment=segment):
                self._wire.send("segment", **segment_fields(segment))
            case session.Advanced(done_s=done_s):
                self._wire.send("progress", done_s=_seconds(done_s), total_s=_seconds(self._total_s))
            case _:
                self._tell_the_rest(event)

    def _ready(self, engine: models.Engine) -> None:
        self._wire.send(
            "ready",
            device=self._resolved.device,
            device_name=self._resolved.gpu_name,
            compute_type=self._resolved.compute_type,
            model={"repo": engine.repo, "revision": engine.revision},
            beam_size=engine.beam_size,
            vad=engine.vad,
            level=engine.level,
            batch_size=engine.batch_size,
        )

    def _tell_the_rest(self, event: session.Event) -> None:
        match event:
            case session.Discarded(reason=why, at_s=at_s):
                message = "a segment with impossible values was left out"
                self._wire.send("warning", code="segment_discarded", message=message, reason=why, at_s=_seconds(at_s))
            case session.Skipped(packets=packets, at_s=at_s):
                message = f"{packets} corrupt audio packets were left out"
                self._wire.send("warning", code="audio_skipped", message=message, at_s=_seconds(at_s))
            case session.CutShort(reason=why, at_s=at_s):
                message = "the model stopped early: some speech is missing from the transcript"
                self._wire.send("warning", code="piece_cut_short", message=message, reason=why, at_s=_seconds(at_s))
            case session.Finished():
                self.done = {
                    "language": event.language,
                    "language_probability": event.language_probability,
                    "audio_s": _seconds(event.audio_s),
                    "elapsed_s": _seconds(event.elapsed),
                    "realtime": round(event.audio_s / event.elapsed, 2) if event.elapsed > 0 else None,
                    "segments": event.segments,
                    "discarded": event.discarded,
                }


def _transcribe(wire: Wire, job: Job) -> dict[str, object]:
    def waiting(waited_s: float) -> None:
        wire.send("status", stage="waiting_for_lock", waited_s=round(waited_s, 1))

    waited_s = lock.take(job.lock_file, waiting) if job.lock_file else 0.0
    wire.send("status", stage="loading_model", waited_s=round(waited_s, 1))
    resolved = machine.resolve(job.device, job.compute_type)
    run = _Run(wire, job, resolved)
    for event in session.run(job.options, resolved, job.path, job.language):
        run.tell(event)
    return run.done


# One call, from `hello` to the terminal line; returns the exit status. `prepare` is what
# the entry point sets up first (logging), inside the same boundary: its failure is an
# `error` line like any other.
def run(wire: Wire, job: Job, prepare: Callable[[], None]) -> int:
    wire.send("hello", schema=SCHEMA, version=version("sbobina"))
    with heartbeat(wire) as stop:
        try:
            prepare()
        except OSError as exc:
            # There is no log to put a traceback in: the line says it all.
            stop()
            wire.send("error", code="internal", message=f"cannot write the log: {reason(exc)}")
            return 1
        try:
            done = _transcribe(wire, job)
        except Exception as exc:  # noqa: BLE001
            # The top of the program mode: the client hears any failure as a line of the
            # protocol, and the traceback goes to the log.
            stop()
            log.exception("transcription failed")
            wire.send("error", code=code_of(exc), message=reason(exc))
            return 1
        stop()
        wire.send("done", **done)
    return 0
