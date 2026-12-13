import errno
import os
import socket
import sys
from collections.abc import Callable, Iterator
from dataclasses import fields
from importlib.metadata import version
from pathlib import Path
from typing import Never

import pytest
from click.testing import CliRunner, Result

import machine
import main as main_module
import models
import session
from errors import reason
from machine import Backend
from models import Engine, Options
from output import destination, write
from segments import Segment
from session import Decoded, Event, Finished, Opened
from tests.processes import python
from tests.sounds import tone, wav_bytes, write_wav


# Shaped like av.error.InvalidDataError: the cause is in strerror, not in str().
class _FakeAvError(ValueError):
    strerror = "Invalid data found when processing input"

    def __str__(self) -> str:
        return "'/audio/notes.txt'"


def test_the_default_output_sits_next_to_the_input_with_the_format_extension() -> None:
    assert destination(Path("/audio/meeting.m4a"), None, "srt") == Path("/audio/meeting.srt")


def test_a_name_with_dots_only_loses_its_last_suffix() -> None:
    assert destination(Path("/audio/meeting.v2.m4a"), None, "txt") == Path("/audio/meeting.v2.txt")


def test_an_explicit_output_wins_over_the_derived_one() -> None:
    assert destination(Path("/audio/meeting.m4a"), "/other/x.txt", "txt") == Path("/other/x.txt")


def test_a_lone_dash_means_stdout() -> None:
    assert destination(Path("/audio/meeting.m4a"), "-", "txt") is None


def test_audio_from_stdin_goes_to_stdout_unless_a_file_is_named() -> None:
    assert destination(Path("-"), None, "srt") is None
    assert destination(Path("-"), "/other/x.srt", "srt") == Path("/other/x.srt")


# PyAV stringifies its errors to the filename, which tells the user nothing.
#
# Without this, `sbobina notes.txt` printed back `'notes.txt'` and left the only
# useful sentence ("Invalid data found when processing input") in the log file.
def test_an_undecodable_file_reports_its_cause_and_not_just_its_path() -> None:
    assert reason(_FakeAvError()) == "Invalid data found when processing input"


def test_an_exception_without_strerror_falls_back_to_its_message() -> None:
    assert reason(ValueError("no such model")) == "no such model"


def test_a_transcript_is_written_as_utf8_whatever_the_locale(tmp_path: Path) -> None:
    target = tmp_path / "out.txt"
    write("romănește — così\n", target)
    assert target.read_bytes().decode("utf-8").startswith("romănește")


# These two fields existed and were never read: the engine uses the Backend.
#
# A caller writing `Options(device="cpu")` was ignored without a word. This test
# is here so nobody re-adds them out of symmetry.
def test_options_carries_no_device_or_compute_type_because_the_backend_owns_them() -> None:
    names = {f.name for f in fields(Options)}
    assert "device" not in names
    assert "compute_type" not in names


_BACKEND = Backend(device="cpu", compute_type="int8", gpu_name=None)


def _finished(segments: int) -> Finished:
    return Finished(language="it", language_probability=0.99, audio_s=1.0, elapsed=1.0, segments=segments, discarded=0)


# A `session.run` stand-in emitting the events the CLI consumes, with no model.
def _events(segments: list[Segment]) -> Callable[..., Iterator[Event]]:
    def fake(_options: Options, _resolved: Backend, _path: Path, _language: str | None) -> Iterator[Event]:
        yield Opened(1.0)
        yield from (Decoded(segment) for segment in segments)
        yield _finished(len(segments))

    return fake


# The real command with only its external boundaries replaced.
#
# `resolve` imports ctranslate2 and interrogates the machine about its GPU,
# `session.run` downloads 1.6 GB of model, and `setup_logging` writes into the
# operator's own state directory. Everything else — argument parsing, the
# guards, the write, the exit code — is the real `main()`, which is the part
# these tests are about.
type RunCli = Callable[[list[str], list[Segment]], Result]


@pytest.fixture
def run_cli(monkeypatch: pytest.MonkeyPatch) -> RunCli:
    monkeypatch.setattr(main_module, "setup_logging", lambda _log_dir: None)
    monkeypatch.setattr(machine, "resolve", lambda _device, _compute_type: _BACKEND)

    def run(args: list[str], segments: list[Segment]) -> Result:
        monkeypatch.setattr(session, "run", _events(segments))
        return CliRunner().invoke(main_module.main, args)

    return run


# An empty transcript renders to a single newline, and writing it destroyed files.
#
# Measured before the fix: `sbobina meeting.mp4 -o minutes.txt && rm meeting.mp4`
# got past the `&&` because the exit code claimed success — leaving a 1-byte
# minutes.txt and no recording left to redo it from. Both halves are the
# invariant: the previous file survives, *and* the exit code stops the chain.
def test_an_audio_with_no_speech_leaves_the_destination_untouched_and_exits_nonzero(
    tmp_path: Path, run_cli: RunCli
) -> None:
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"")
    minutes = tmp_path / "minutes.txt"
    minutes.write_text("MINUTES 12 MARCH\nitem 1: budget\n", encoding="utf-8")

    result = run_cli([str(audio), "-o", str(minutes)], [])

    assert result.exit_code != 0
    assert minutes.read_text(encoding="utf-8") == "MINUTES 12 MARCH\nitem 1: budget\n"


# The write used to sit *after* the try/except that guards the whole run.
#
# A destination that is a directory, a read-only file or a full disk answered an
# hour of finished transcription with a raw Python traceback — the only place in
# the program where a user sees a stack instead of the `error ...` line.
def test_a_destination_that_cannot_be_written_is_reported_and_not_raised_as_a_traceback(
    tmp_path: Path, run_cli: RunCli
) -> None:
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"")
    occupied = tmp_path / "already-a-directory"
    occupied.mkdir()

    result = run_cli([str(audio), "-o", str(occupied)], [Segment(index=1, start=0.0, end=1.0, text="ciao")])

    assert not isinstance(result.exception, OSError)
    assert result.exit_code == 1
    assert "cannot write" in result.stderr


# The real command in a process of its own, writing its real log: the model alone is made up.
_LOGGED_RUN = """
import sys

import machine
import main
import models

machine.resolve = lambda device, compute_type: machine.Backend(device="cpu", compute_type="int8", gpu_name=None)
heard = type("Heard", (), {"language": "it", "language_probability": 0.99})()
spoken = type("Spoken", (), {"start": 0.0, "end": 1.0, "text": "ciao"})()
models.load = lambda options, resolved, **request: models.Engine(
    repo="fake/whisper", revision=None, beam_size=5, batch_size=1, vad=True, level=True,
    decode=lambda audio, language: ([spoken], heard),
)
main.main(sys.argv[1:])
"""


# The exit status, what was said on screen and what was written in the log.
def _logged(tmp_path: Path, args: list[str]) -> tuple[int, str, str]:
    logs = tmp_path / "logs"
    process = python(["-c", _LOGGED_RUN, *args, "--log-dir", str(logs)], env={**os.environ, "COLUMNS": "400"})
    _stdout, stderr = process.communicate(timeout=60)
    return process.returncode, stderr.decode(), (logs / "sbobina.log").read_text(encoding="utf-8")


# A socket is there, and readable, and cannot be opened: what gets past click and fails later.
@pytest.fixture
def unopenable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    monkeypatch.chdir(tmp_path)
    with socket.socket(socket.AF_UNIX) as server:
        server.bind("private-name.wav")
        yield tmp_path / "private-name.wav"


# The log belongs to whoever's recording it is: neither the path nor the name of a file goes in
# it, traceback included, while the person at the terminal is told which file and why.
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX sockets")
def test_a_file_that_cannot_be_opened_is_named_on_screen_and_not_in_the_log(tmp_path: Path, unopenable: Path) -> None:
    status, screen, log = _logged(tmp_path, [str(unopenable)])

    assert status == 1
    assert "private-name.wav: " in screen
    assert "Traceback" in log
    assert "BadAudioError" in log
    assert "private-name" not in log
    assert str(tmp_path) not in log


def test_an_unreadable_container_is_named_on_screen_and_not_in_the_log(tmp_path: Path) -> None:
    audio = tmp_path / "private-name.m4a"
    audio.write_bytes(b"not audio at all\n" * 50)

    status, screen, log = _logged(tmp_path, [str(audio)])

    assert status == 1
    assert "private-name.m4a: Invalid data found" in screen
    assert "Traceback" in log
    assert "InvalidDataError" in log
    assert "private-name" not in log
    assert str(tmp_path) not in log


def test_a_failed_write_is_logged_with_its_traceback_and_without_the_path(tmp_path: Path) -> None:
    audio = write_wav(tmp_path / "meeting.wav", tone(1))
    occupied = tmp_path / "private-destination"
    occupied.mkdir()

    status, screen, log = _logged(tmp_path, [str(audio), "-o", str(occupied)])

    assert status == 1
    assert "cannot write" in screen
    assert "Traceback" in log
    assert "write failed" in log
    assert "private-destination" not in log
    assert str(tmp_path) not in log


# `sbobina -` reads the audio from stdin, and with no -o the transcript goes to stdout.
def test_audio_on_stdin_is_transcribed_to_stdout(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    heard = type("Heard", (), {"language": "it", "language_probability": 0.99})()
    spoken = type("Spoken", (), {"start": 0.0, "end": 1.0, "text": "ciao"})()
    engine = Engine(
        repo="fake/whisper",
        revision=None,
        beam_size=5,
        batch_size=1,
        vad=True,
        level=True,
        decode=lambda _audio, _language: ([spoken], heard),
    )
    monkeypatch.setattr(main_module, "setup_logging", lambda _log_dir: None)
    monkeypatch.setattr(machine, "resolve", lambda _device, _compute_type: _BACKEND)
    monkeypatch.setattr(models, "load", lambda _options, _resolved, **_request: engine)
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(main_module.main, ["-", "-f", "json"], input=wav_bytes(tone(1)))

    assert result.exit_code == 0
    assert '"text": "ciao"' in result.stdout
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("args", [["--check"], ["-"]])
def test_a_gpu_asked_for_and_not_there_stops_the_run(monkeypatch: pytest.MonkeyPatch, args: list[str]) -> None:
    def missing(_device: str, _compute_type: str) -> Never:
        message = "no CUDA GPU detected (--device cuda)"
        raise machine.DeviceUnavailableError(message)

    monkeypatch.setattr(main_module, "setup_logging", lambda _log_dir: None)
    monkeypatch.setattr(machine, "resolve", missing)

    result = CliRunner().invoke(main_module.main, ["--device", "cuda", *args])

    assert result.exit_code == 1
    assert "no CUDA GPU detected" in result.stderr


# `write_text` opens in "w", so it truncates before the first byte.
#
# Reproduced on a filled tmpfs: `OSError: [Errno 122] Disk quota exceeded` left a
# 0-byte file where the previous transcript had been. This invariant does not
# descend from the error boundary and does not come with it — the boundary keeps
# the traceback off the screen, only the two-step write keeps the bytes that were
# already on disk.
def test_a_write_that_dies_halfway_leaves_the_transcript_already_on_disk_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "minutes.txt"
    target.write_text("GOOD TRANSCRIPT\n", encoding="utf-8")
    real_write_text = Path.write_text

    def disk_full(self: Path, data: str, *, encoding: str) -> Never:
        # Half of it lands, then the error: a write that fails *after* truncating
        # is the whole point, and one that never opens the file proves nothing.
        real_write_text(self, data[: len(data) // 2], encoding=encoding)
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(Path, "write_text", disk_full)

    with pytest.raises(OSError, match="No space left"):
        write("A LONGER AND NEWER TRANSCRIPT\n", target)

    assert target.read_text(encoding="utf-8") == "GOOD TRANSCRIPT\n"
    assert not (tmp_path / "minutes.txt.partial").exists()


# Run in a real subprocess because the failure only exists there: CliRunner catches
# the exception and the interpreter never reaches the shutdown flush that is the
# whole bug. The transcript is deliberately ~200 bytes — far below the kernel's
# 64 KB pipe buffer, which is where the threshold actually is, so the write is
# guaranteed to succeed into the buffer and the failure to surface only at flush.
_CLOSED_PIPE_RUN = """
import sys

import machine
import main
import session
from segments import Segment


def fake_run(options, resolved, path, language):
    yield session.Decoded(Segment(index=1, start=0.0, end=1.0, text="x" * 200))
    yield session.Finished(
        language="it", language_probability=0.99, audio_s=1.0, elapsed=1.0, segments=1, discarded=0
    )


main.setup_logging = lambda log_dir: None
machine.resolve = lambda device, compute_type: machine.Backend(device="cpu", compute_type="int8", gpu_name=None)
session.run = fake_run
main.main([sys.argv[1], "-o", "-"])
"""


# `sbobina x.m4a -o - | head -1` printed `done` and exited 120, having sent nothing.
#
# stdout is buffered as soon as it is a pipe, so the write raised nothing, click
# returned satisfied and `_report` announced success; the BrokenPipeError only
# arrived at interpreter shutdown, outside click's EPIPE handling, as
# "Exception ignored while flushing sys.stdout" and an exit code of 120 that no
# convention accounts for.
def test_a_transcript_that_never_reached_the_pipe_is_not_announced_as_done(tmp_path: Path) -> None:
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"")
    script = tmp_path / "piped_run.py"
    script.write_text(_CLOSED_PIPE_RUN, encoding="utf-8")

    process = python([str(script), str(audio)])
    assert process.stdout is not None
    assert process.stderr is not None
    # The reader leaves before the child has finished importing sbobina, which is
    # `| head -1` exiting on its first line: the pipe has no reader left by the
    # time anything is written to it.
    process.stdout.close()
    stderr = process.stderr.read().decode("utf-8", errors="replace")
    exit_code = process.wait(timeout=60)

    assert "done" not in stderr
    assert "Exception ignored" not in stderr
    assert exit_code not in (0, 120)


# A bare `@click.version_option()` printed 1.9.9, the version of rich-click.
#
# `rich_click.version_option` is not a re-export of click's, so click's
# frame-walking autodetection landed on `rich_click.decorators`. The first line of
# every bug report would then have named a version that does not exist — one that
# moves on its own every time `uv lock` updates rich-click.
def test_the_version_reported_is_sbobinas_own_and_not_rich_clicks() -> None:
    result = CliRunner().invoke(main_module.main, ["--version"])

    assert result.exit_code == 0
    assert version("sbobina") in result.output


# onnxruntime, which faster-whisper's VAD runs on, keeps a machine identifier and a queue of
# events to send away from the moment it is imported, unless told before. The command tells it.
_VAD_AFTER_THE_COMMAND = """
import sys

import numpy as np

import machine
import main

machine.resolve = lambda device, compute_type: machine.Backend(device="cpu", compute_type="int8", gpu_name=None)
try:
    main.main(["--check", "--log-dir", sys.argv[1]])
except SystemExit:
    pass

from faster_whisper.vad import get_speech_timestamps

get_speech_timestamps(np.zeros(16000, dtype=np.float32))
"""


def test_the_speech_detector_keeps_and_sends_no_usage_events(tmp_path: Path) -> None:
    home = tmp_path / "home"
    home.mkdir()
    env = {name: value for name, value in os.environ.items() if name not in ("XDG_CACHE_HOME", "ORT_DISABLE_TELEMETRY")}

    process = python(["-c", _VAD_AFTER_THE_COMMAND, str(tmp_path / "logs")], env={**env, "HOME": str(home)})
    _stdout, stderr = process.communicate(timeout=60)

    assert process.returncode == 0, stderr.decode()
    assert [path.name for path in home.rglob("*") if path.is_file()] == []
