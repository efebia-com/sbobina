# What a person at the terminal is shown.
#
# All of it on stderr, not stdout: with `-o -` the transcription goes to stdout to be piped,
# and the backend line and progress bar would end up inside the copied text. On a normal
# terminal nothing changes — everything is still visible — but `sbobina x.m4a -o - | pbcopy`
# copies the transcription alone.

import sys
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

from rich.console import Console
from rich.markup import escape
from rich.progress import BarColumn, Progress, TaskID, TaskProgressColumn, TextColumn, TimeElapsedColumn
from rich.table import Table

import machine
import planning
import session
from config import QWEN_LANGUAGES
from segments import Segment


console = Console(stderr=True)

# Below this, an auto-detected language is worth questioning out loud. Whisper
# transcribing Italian audio as if it were English does not fail — it returns
# fluent nonsense, which is far worse than an error, and the confidence score is
# the only warning anyone gets.
_LOW_CONFIDENCE = 0.5


@dataclass(frozen=True)
class RunResult:
    segments: list[Segment]
    duration: float
    elapsed: float


def note(message: str) -> None:
    console.print(f"[yellow]note[/] {escape(message)}")


def fail(cause: str, log_file: Path | None = None) -> NoReturn:
    details = f"  [dim](details in {escape(str(log_file))})[/]" if log_file else ""
    console.print(f"[bold red]error[/] {escape(cause)}{details}")
    sys.exit(1)


# The line telling the user what is about to happen, and what may go wrong.
#
# It is the first thing to ask when it is "dead slow": nine times out of ten
# this line says `cpu` and the question has already been answered.
def describe(resolved: machine.Backend, plan: planning.Plan) -> None:
    for warning in plan.warnings:
        note(warning)
    where = resolved.gpu_name or resolved.device.upper()
    model = plan.model
    if plan.otherwise:
        model = f"{model} or {plan.otherwise.model}, by the language heard"
    console.print(f"[dim]backend[/] {escape(where)} · {resolved.compute_type} · {escape(model)}")


def _gigabytes(size: int) -> str:
    return f"{size / 1e9:.1f} GB"


def _found(resolved: machine.Backend) -> str:
    if resolved.device == machine.DEVICE_CPU:
        count = resolved.processors or "an unknown number of"
        return f"processor · {count} usable logical processors"
    parts = [resolved.gpu_name or resolved.device.upper()]
    if resolved.memory:
        # On a Mac the free memory is the whole system's, and can exceed the GPU's share.
        now = "free now" if resolved.device == machine.DEVICE_MLX else "free"
        free = "" if resolved.free_memory is None else f" ({_gigabytes(resolved.free_memory)} {now})"
        parts.append(f"{_gigabytes(resolved.memory)} for models{free}")
    return " · ".join(parts)


def _model(plan: planning.Plan) -> str:
    where = plan.repo if plan.revision is None else f"{plan.repo}@{plan.revision[:8]}"
    return f"{plan.model} ({where})"


# `--check`: the machine, what a run would use and the reason for each choice. What may go
# wrong comes first.
def check(resolved: machine.Backend, plan: planning.Plan) -> None:
    for warning in plan.warnings:
        note(warning)
    model, speed = _model(plan), plan.speed or "not measured for this model"
    if plan.otherwise:
        covered = ", ".join(QWEN_LANGUAGES)
        model = f"{model} for {covered}, or {_model(plan.otherwise)} for another language, as heard"
        speed = f"{plan.model}: {speed}; {plan.otherwise.model}: {plan.otherwise.speed}"
    switches = f"vad {'on' if plan.vad else 'off'} · level {'on' if plan.level else 'off'}"
    used = f"{model} · {resolved.compute_type} · beam {plan.beam_size} · {switches} · batch {plan.batch_size}"
    rows = [("machine", _found(resolved)), ("plan", used), ("speed", speed)]
    table = Table.grid(padding=(0, 2))
    table.add_column(style="dim", no_wrap=True)
    table.add_column(overflow="fold")
    for name, value in rows:
        table.add_row(name, escape(value))
    reasons = Table.grid(padding=(0, 2))
    reasons.add_column(no_wrap=True)
    reasons.add_column(overflow="fold")
    for name, why in plan.reasons:
        reasons.add_row(name, escape(why))
    table.add_row("why", reasons)
    console.print(table)


# Say it *before* decoding, not after.
#
# The report line at the end already names the file it wrote, but by then the
# old one is gone. On an hour-long recording the useful moment to learn that
# `meeting.txt` already exists is the moment there is still time to hit Ctrl-C.
def warn_if_overwriting(destination: Path | None) -> None:
    if destination is not None and destination.exists():
        note(f"{destination} exists and will be overwritten")


def waiting_for_lock(waited_s: float) -> None:
    if not waited_s:
        note("waiting for the lock: another job has it")


# What was left out of a transcript, from the events that say so.
def warn(event: session.Event) -> None:
    if isinstance(event, session.Discarded):
        note(f"a segment with impossible values was left out ({event.reason}, around {event.at_s:.0f}s)")
    elif isinstance(event, session.Skipped):
        note(f"{event.packets} corrupt audio packets were left out (the first around {event.at_s:.0f}s)")
    elif isinstance(event, session.CutShort):
        note(f"the model stopped early ({event.reason}, around {event.at_s:.0f}s): some speech is missing")


def _show_language(progress: Progress, task: TaskID, event: session.Language) -> None:
    progress.update(task, description=f"transcribing [cyan]{escape(event.language)}[/]")
    if event.probability is not None and event.probability < _LOW_CONFIDENCE:
        console.print(
            f"[yellow]note[/] language detected as [cyan]{escape(event.language)}[/] with low confidence "
            f"({event.probability:.0%}) — pass -l to force it"
        )


# Draw a run's events as a progress bar, and gather what it said. `name_model` says which
# model was loaded, for a run that could not say it beforehand.
def run(events: Iterator[session.Event], duration_s: float | None, *, name_model: bool = False) -> RunResult:
    columns = (
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
    )
    segments: list[Segment] = []
    duration = 0.0
    elapsed = 0.0

    with Progress(*columns, console=console) as progress:
        # The bar starts indeterminate and with the wrong label on purpose: before
        # transcribing anything the model has to be loaded, and on a first run
        # that is a 1.6 GB download lasting longer than the transcription itself.
        # Saying "transcribing" there would make the tool look hung at exactly the
        # moment the user does not yet know whether it works.
        task = progress.add_task("loading model", total=None)
        for event in events:
            match event:
                case session.Loaded(engine=engine) if name_model:
                    progress.console.print(f"[dim]model[/] {escape(engine.repo)}")
                case session.Opened(total_s=total_s):
                    progress.update(task, total=total_s or duration_s, description="transcribing")
                case session.Language():
                    _show_language(progress, task, event)
                case session.Decoded(segment=segment):
                    segments.append(segment)
                    progress.update(task, completed=segment.end)
                case session.Advanced(done_s=done_s):
                    progress.update(task, completed=done_s)
                case session.Finished(audio_s=audio_s, elapsed=seconds):
                    duration, elapsed = audio_s, seconds
                    progress.update(task, total=audio_s or 1.0, completed=audio_s or 1.0)
                case _:
                    warn(event)

    return RunResult(segments=segments, duration=duration, elapsed=elapsed)


# The closing line, and it only ever describes a transcript that exists.
def report(result: RunResult, destination: Path | None) -> None:
    fast = result.elapsed > 0 and result.duration > 0
    speed = f" · {result.duration / result.elapsed:.0f}x realtime" if fast else ""
    where = "stdout" if destination is None else str(destination)
    console.print(
        f"[green]done[/] {len(result.segments)} segments in {result.elapsed:.0f}s{speed} → [bold]{escape(where)}[/]"
    )
