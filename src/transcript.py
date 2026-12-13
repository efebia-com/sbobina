# The plain command: one file, or stdin, to a transcript on disk or on stdout.

from dataclasses import dataclass
from pathlib import Path

import console
import formats
import lock
import machine
import models
import output
import planning
import session
from audio import STDIN
from errors import SbobinaError, reason
from log import log
from segments import Segment


@dataclass(frozen=True)
class Command:
    audio: Path | None
    output: str | None
    output_format: str
    language: str | None
    options: models.Options
    device: str
    compute_type: str
    duration_s: float | None
    check: bool
    lock_file: Path | None
    log_file: Path


def _write_transcript(segments: list[Segment], destination: Path | None, output_format: str) -> None:
    try:
        output.write(formats.render(segments, output_format), destination)
    except BrokenPipeError:
        # `-o - | head` is the pipeline working, not sbobina failing: the reader
        # left early. Re-raised on purpose so it reaches click, which recognises
        # EPIPE and exits quietly; catching it here would mean printing an error
        # for a pipeline that did what it was asked. Skipping the `done` line is
        # the point — that line was the lie. It has to sit before the OSError
        # branch, which would otherwise match first (BrokenPipeError is an
        # OSError) and blame a destination that is stdout.
        raise
    except OSError as exc:
        # The one failure that arrives with the work already done: the transcript
        # is in memory and about to be thrown away. A read-only destination, a path
        # that is a directory or a full disk used to answer an hour of
        # transcription with a raw Python traceback.
        log.exception("write failed")
        console.fail(f"cannot write {destination}: {reason(exc)}")


def run(command: Command) -> None:
    try:
        if command.lock_file:
            lock.take(command.lock_file, console.waiting_for_lock)
        resolved = machine.resolve(command.device, command.compute_type)
        chosen = planning.plan(
            resolved,
            command.options,
            language=command.language,
            device=command.device,
            compute_type=command.compute_type,
        )
    except SbobinaError as exc:
        console.fail(str(exc))

    if command.check:
        console.check(resolved, chosen)
        return
    console.describe(resolved, chosen)
    audio = command.audio
    if audio is None:
        console.fail("no file to transcribe (use --check for diagnosis only)")

    name = "stdin" if audio == STDIN else audio.name
    destination = output.destination(audio, command.output, command.output_format)
    console.warn_if_overwriting(destination)
    try:
        events = session.run(command.options, resolved, audio, command.language)
        # A model chosen by the language heard is not yet the one the first line named.
        result = console.run(events, command.duration_s, name_model=chosen.otherwise is not None)
    except Exception as exc:  # noqa: BLE001
        # Best-effort boundary facing the world: a non-existent model, a file
        # ffmpeg cannot open, exhausted VRAM all land here. The traceback is
        # already in the log; the user needs the reason, not the stack.
        log.exception("transcription failed")
        console.fail(f"{name}: {reason(exc)}", command.log_file)

    if not result.segments:
        # Nothing to write, so nothing is written, and the exit code says so.
        # Rendering an empty transcript yields a single newline, and writing it
        # truncated whatever stood at the destination while still exiting 0:
        # measured, `sbobina meeting.mp4 -o minutes.txt && rm meeting.mp4` passed
        # the `&&`, left a 1-byte minutes.txt and deleted the 28 MB recording,
        # with nothing on screen to say so. The overwrite warning cannot cover
        # this — it fires on every run, long before anyone can know the result
        # will be empty. The non-zero exit is the part that matters: a user learns
        # to distrust a tool that prints an error, never one that exits 0.
        untouched = "" if destination is None else f", {destination} left untouched"
        console.fail(f"{name}: no speech detected{untouched}")

    _write_transcript(result.segments, destination, command.output_format)
    console.report(result, destination)
