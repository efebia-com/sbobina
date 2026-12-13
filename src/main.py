# The entry point: the command line, and which of the three ways of running it asks for —
# a transcript (transcript.py), `-f jsonl` for a program (program.py) or `--serve` (serve.py).

import os
import signal
import sys
from pathlib import Path

import rich_click as click

# From click itself, not from the rich_click imported as `click` above: rich_click
# re-exports most of click under its own name, but not this enum.
from click.core import ParameterSource
from huggingface_hub.utils import disable_progress_bars

import console
import formats
import machine
import models
import output
import program
import serve as serve_module
import transcript
from config import APPLE_GPU, APPLE_GPU_WHISPER, MODELS, NVIDIA_GPU, PROCESSOR, QWEN_MODELS, Settings
from errors import reason
from log import LOG_FILE, setup_logging


_HELP = """Transcribe an audio or video file with Whisper or Qwen3-ASR.

Examples:
    sbobina meeting.m4a

    sbobina lecture.mp4 -l en -f srt

    sbobina interview.wav -o - | pbcopy

    ffmpeg -i call.mp4 -f matroska - | sbobina - -f jsonl

    sbobina --serve --batch-size 1
"""


# Stop at the options that describe a run --serve is not.
#
# --serve takes each file and its language from stdin and answers on stdout, so
# a file argument, a destination, a format or a language on the command line
# could only be ignored — and an option ignored without a word is the trap
# `Options(device="cpu")` once was. --lang in particular is refused rather than
# kept as a default for requests that name no language: `"language": null`
# already means "detect", and a default would give it a second meaning that
# depends on how the server happened to be started.
def _refuse_alongside_serve(context: click.RichContext) -> None:
    refused = {
        "audio": "AUDIO",
        "output_path": "--output",
        "output_format": "--format",
        "language": "--lang",
        "duration_s": "--duration",
        "check": "--check",
    }
    # -f has a default, so its value cannot tell `-f txt` from no -f at all. Where
    # the value came from can.
    conflicts = [
        name
        for parameter, name in refused.items()
        if context.get_parameter_source(parameter) is not ParameterSource.DEFAULT
    ]
    if conflicts:
        given = ", ".join(conflicts)
        console.fail(f"--serve reads each file and its language from stdin and answers on stdout: drop {given}")


def _check_program_options(audio: Path | None, output_path: str | None, *, check: bool) -> Path:
    if output_path is not None:
        message = "-f jsonl writes to stdout and to no file: drop --output"
        raise click.UsageError(message)
    if check:
        message = "-f jsonl transcribes: drop --check"
        raise click.UsageError(message)
    if audio is None:
        message = "-f jsonl needs the audio: a file, or - for stdin"
        raise click.UsageError(message)
    return audio


# Let SIGTERM and SIGINT end a run for a program on the spot, mid-transcription included.
#
# Python turns SIGINT into a KeyboardInterrupt, and a Python-level handler only
# runs between two bytecodes: during a call into C, which is where a server
# spends its time (CTranslate2 decoding a window), the signal waits for the call
# to return — the signal module documents exactly this. The default action ends
# the process at once, and nothing is lost by it: every reply has already gone
# out flushed, and the model's VRAM goes back to the driver with the process.
# SIGTERM is at the default already unless a library has changed it; setting it
# here makes that independent of the libraries.
def _die_on_signals() -> None:
    for signum in (signal.SIGTERM, signal.SIGINT):
        signal.signal(signum, signal.SIG_DFL)


def _run_program(job: program.Job, log_dir: Path) -> None:
    _die_on_signals()
    disable_progress_bars()
    # stdout belongs to the protocol: whatever else writes through sys.stdout goes to stderr.
    protocol = sys.stdout.buffer
    sys.stdout = sys.stderr
    sys.exit(program.run(program.Wire(protocol), job, lambda: setup_logging(log_dir)))


@click.command(help=_HELP)
@click.argument("audio", type=click.Path(exists=True, dir_okay=False, allow_dash=True, path_type=Path), required=False)
@click.option("-o", "--output", "output_path", default=None, help=f"Destination file ('{output.STDOUT}' for stdout).")
@click.option(
    "-f",
    "--format",
    "output_format",
    type=click.Choice((*formats.FORMATS, program.FORMAT)),
    default=formats.TXT,
    show_default=True,
    help="Output format. jsonl is for programs: one JSON line per event on stdout.",
)
@click.option("-l", "--lang", "language", default=None, help="Language code (it, en, ...). Default: auto-detect.")
@click.option(
    "-m",
    "--model",
    default=None,
    help=f"Alias ({', '.join(MODELS)}; on Apple Silicon also {', '.join(QWEN_MODELS)}) or a Hugging Face repo. "
    f"Default: {APPLE_GPU.model} on Apple Silicon ({APPLE_GPU_WHISPER.model} where it cannot run), "
    f"{NVIDIA_GPU.model} on NVIDIA and {PROCESSOR.model} on a processor.",
)
@click.option(
    "--device",
    type=click.Choice(machine.DEVICES),
    default=machine.DEVICE_AUTO,
    help="Force the CPU, an NVIDIA GPU (cuda) or an Apple Silicon GPU (mlx). Default: the GPU when there is one.",
)
@click.option(
    "--compute-type",
    default=machine.COMPUTE_AUTO,
    help="float16, int8, float32... Default: the best the card supports.",
)
@click.option(
    "--batch-size",
    type=int,
    default=None,
    help=f"Windows decoded in parallel. Default: {NVIDIA_GPU.batch_size}. Not on MLX, which decodes one at a time.",
)
@click.option(
    "--beam-size",
    type=click.IntRange(min=1),
    default=None,
    help=f"Beam search width. Default: {NVIDIA_GPU.beam_size}; on MLX there is no beam search and only 1 is accepted.",
)
@click.option("--vad/--no-vad", default=None, help="Trim silences before transcribing. Default: trim.")
@click.option("--level/--no-level", default=None, help="Amplify quiet speech before transcribing. Default: amplify.")
@click.option(
    "--duration",
    "duration_s",
    type=click.FloatRange(min=0, min_open=True),
    default=None,
    metavar="SECONDS",
    help="Length of the audio, for the progress of a stream that does not say it.",
)
@click.option(
    "--model-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Where to keep downloaded models. Default: the Hugging Face cache.",
)
@click.option(
    "--lock",
    "lock_file",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Wait for an exclusive lock on this file before loading the model, and hold it to the end.",
)
@click.option(
    "--log-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Where to write the log. Default: the state directory of the system.",
)
@click.option("--check", is_flag=True, help="Show the machine, what would run and why, then exit.")
@click.option(
    "--serve",
    is_flag=True,
    help="Load the model once, then transcribe one file per JSON line on stdin, answering on stdout. "
    "AUDIO, -o, -f, -l and --duration do not apply. The README has the protocol.",
)
# package_name spelled out: `rich_click.version_option` is its own function, not
# a re-export of click's, so click's frame-walking autodetection lands on
# `rich_click.decorators` and prints the version of rich-click. The first line of
# every bug report would then name a version that does not exist — and that moves
# on its own whenever `uv lock` updates rich-click.
@click.version_option(package_name="sbobina")
@click.pass_context
# click maps every option to one parameter of this function: the number of parameters is the
# command's interface, not a structural flaw (PLR0913). Keyword-only, as click passes them.
def main(  # noqa: PLR0913
    context: click.RichContext,
    *,
    audio: Path | None,
    output_path: str | None,
    output_format: str,
    language: str | None,
    model: str | None,
    device: str,
    compute_type: str,
    batch_size: int | None,
    beam_size: int | None,
    vad: bool | None,
    level: bool | None,
    duration_s: float | None,
    model_dir: Path | None,
    lock_file: Path | None,
    log_dir: Path | None,
    check: bool,
    serve: bool,
) -> None:
    # onnxruntime, under faster-whisper's VAD, sends usage events with an identifier of the
    # machine to its vendor, and keeps them in a folder of their own under the home. None of
    # that from a tool for private recordings. This variable is the one switch that stops all
    # of it, and only when set before the library is imported: its own function is too late.
    os.environ["ORT_DISABLE_TELEMETRY"] = "1"
    log_dir = log_dir or Settings().log_dir
    options = models.Options(
        model=model, batch_size=batch_size, beam_size=beam_size, vad=vad, level=level, model_dir=model_dir
    )

    if output_format == program.FORMAT and not serve:
        job = program.Job(
            path=_check_program_options(audio, output_path, check=check),
            options=options,
            device=device,
            compute_type=compute_type,
            language=language,
            duration_s=duration_s,
            lock_file=lock_file,
        )
        _run_program(job, log_dir)
        return

    try:
        setup_logging(log_dir)
    except OSError as exc:
        message = f"cannot write the log in {log_dir}: {reason(exc)}"
        if serve:
            sys.stdout.write(serve_module.not_ready_line(message) + "\n")
        console.fail(message)
    log_file = log_dir / LOG_FILE

    if serve:
        _refuse_alongside_serve(context)
        _die_on_signals()
        serve_module.run(options, device, compute_type, lock_file=lock_file, log_file=log_file)
        return

    transcript.run(
        transcript.Command(
            audio=audio,
            output=output_path,
            output_format=output_format,
            language=language,
            options=options,
            device=device,
            compute_type=compute_type,
            duration_s=duration_s,
            check=check,
            lock_file=lock_file,
            log_file=log_file,
        )
    )


if __name__ == "__main__":
    main()
