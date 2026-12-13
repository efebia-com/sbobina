import json
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Never

import numpy as np
import pytest
from click.testing import CliRunner, Result
from structlog.testing import capture_logs

import machine
import main as main_module
import models
from audio import RATE
from formats import JSON, render
from machine import Backend
from models import Engine, Options
from segments import Segment
from serve import BadRequestError, error_line, not_ready_line, parse_request, ready_line, segments_line
from tests.processes import python
from tests.sounds import tone, write_wav


_BACKEND = Backend(device="cuda", compute_type="int8_float32", gpu_name="GTX 1050 Ti")


# --- the protocol, line by line ---


def test_a_request_names_a_file_and_its_language() -> None:
    request = parse_request('{"audio": "/calls/w1.wav", "language": "it"}\n')
    assert str(request.audio) == "/calls/w1.wav"
    assert request.language == "it"


@pytest.mark.parametrize("line", ['{"audio": "/w.wav"}', '{"audio": "/w.wav", "language": null}'])
def test_a_request_without_a_language_asks_for_detection(line: str) -> None:
    assert parse_request(line).language is None


@pytest.mark.parametrize(
    "line",
    [
        "",
        "not json",
        '["/w.wav"]',
        '{"language": "it"}',
        '{"audio": ""}',
        '{"audio": 42}',
        '{"audio": "/w.wav", "language": 1}',
        # stdin is where the requests come from.
        '{"audio": "-"}',
    ],
)
def test_a_line_that_names_no_file_is_a_bad_request(line: str) -> None:
    with pytest.raises(BadRequestError):
        parse_request(line)


def test_the_ready_line_says_what_was_loaded_and_where() -> None:
    assert json.loads(ready_line(_BACKEND, "deepdml/faster-whisper-large-v3-turbo-ct2")) == {
        "ready": True,
        "device": "cuda",
        "compute_type": "int8_float32",
        "model": "deepdml/faster-whisper-large-v3-turbo-ct2",
    }


# A program reads `-f json` today and `--serve` tomorrow: the two must not drift apart.
def test_a_reply_carries_the_same_segment_fields_as_the_json_format() -> None:
    segments = [Segment(index=1, start=0.1234, end=1.5, text="Pronto?")]
    assert json.loads(segments_line(segments))["segments"] == json.loads(render(segments, JSON))["segments"]


def test_no_speech_is_an_empty_list_and_not_an_error() -> None:
    assert json.loads(segments_line([])) == {"segments": []}


def test_a_cause_spanning_several_lines_is_reported_on_one() -> None:
    line = error_line("CUDA failed with error out of\n   memory\n")
    assert "\n" not in line
    assert json.loads(line) == {"error": "CUDA failed with error out of memory"}
    assert json.loads(not_ready_line("")) == {"ready": False, "error": "unknown error"}


# --- the server, through the real command ---


# What faster-whisper hands the engine, as plain data: a segment and the file's facts.
@dataclass(frozen=True)
class _Spoken:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class _Heard:
    language: str
    language_probability: float


# The files of the requests: the fake model tells them apart by their length in seconds.
_WORDS, _NOTHING, _OUT_OF_MEMORY, _MORE_WORDS = 1, 2, 3, 4


def _decode_by_length(seen_languages: list[str | None]) -> Callable[..., tuple[list[_Spoken], _Heard]]:
    def decode(audio: np.ndarray, language: str | None) -> tuple[list[_Spoken], _Heard]:
        seen_languages.append(language)
        seconds = round(audio.size / RATE)
        heard = _Heard(language=language or "it", language_probability=0.97)
        if seconds == _NOTHING:
            return [], heard
        if seconds == _OUT_OF_MEMORY:
            message = "CUDA failed with error out of memory"
            raise RuntimeError(message)
        return [_Spoken(0.0, 0.5, f"words of {seconds}")], heard

    return decode


def _request(directory: Path, seconds: int, **extra: object) -> str:
    path = write_wav(directory / f"call-{seconds}.wav", tone(seconds))
    return json.dumps({"audio": str(path), **extra})


# `sbobina --serve` with the model replaced, and with pytest's own signal handlers kept.
#
# The real `_die_on_signals` would leave pytest itself dying on Ctrl+C instead of
# reporting; the subprocess tests below exercise it where it belongs.
@dataclass(frozen=True)
class _Served:
    result: Result
    replies: list[dict[str, Any]]
    languages: list[str | None]
    loads: list[Options]


type ServeCli = Callable[[list[str], list[str]], _Served]


@pytest.fixture
def serve_cli(monkeypatch: pytest.MonkeyPatch) -> ServeCli:
    monkeypatch.setattr(main_module, "setup_logging", lambda _log_dir: None)
    monkeypatch.setattr(main_module, "_die_on_signals", lambda: None)
    monkeypatch.setattr(machine, "resolve", lambda _device, _compute_type: _BACKEND)
    languages: list[str | None] = []
    loads: list[Options] = []

    def fake_load(options: Options, _resolved: Backend, *, serving: bool) -> Engine:
        assert serving
        loads.append(options)
        decode = _decode_by_length(languages)
        return Engine(
            repo="fake/whisper", revision=None, beam_size=5, batch_size=1, vad=True, level=True, decode=decode
        )

    monkeypatch.setattr(models, "load", fake_load)

    def run(args: list[str], requests: list[str]) -> _Served:
        result = CliRunner().invoke(main_module.main, ["--serve", *args], input="".join(f"{r}\n" for r in requests))
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        return _Served(result=result, replies=replies, languages=languages, loads=loads)

    return run


def test_the_server_says_ready_then_answers_every_line_in_order_and_exits_zero_at_eof(
    serve_cli: ServeCli, tmp_path: Path
) -> None:
    requests = [
        _request(tmp_path, _WORDS, language="it"),
        _request(tmp_path, _NOTHING),
        "this is not json",
        json.dumps({"audio": str(tmp_path / "missing.wav")}),
        _request(tmp_path, _OUT_OF_MEMORY),
        _request(tmp_path, _MORE_WORDS, language=None),
    ]
    run = serve_cli([], requests)

    assert run.result.exit_code == 0
    assert run.replies[0] == {"ready": True, "device": "cuda", "compute_type": "int8_float32", "model": "fake/whisper"}
    assert run.replies[1] == {"segments": [{"index": 1, "start": 0.0, "end": 0.5, "text": "words of 1"}]}
    assert run.replies[2] == {"segments": []}
    assert set(run.replies[3]) == {"error"}
    assert run.replies[4] == {"error": "No such file or directory"}
    assert run.replies[5] == {"error": "CUDA failed with error out of memory"}
    # A failed window does not end the call: the model is still loaded for the next.
    assert run.replies[6]["segments"][0]["text"] == "words of 4"
    assert len(run.replies) == 1 + len(requests)
    assert len(run.loads) == 1


# The log belongs to whoever's recording it is: a failed file is logged without its path.
def test_a_failed_file_is_logged_without_its_path(serve_cli: ServeCli, tmp_path: Path) -> None:
    with capture_logs() as logs:
        serve_cli([], [json.dumps({"audio": str(tmp_path / "private-name.wav")})])

    assert "transcription failed" in [entry["event"] for entry in logs]
    assert "private-name" not in str(logs)
    assert str(tmp_path) not in str(logs)


def test_each_request_brings_its_own_language_and_null_means_detect(serve_cli: ServeCli, tmp_path: Path) -> None:
    run = serve_cli([], [_request(tmp_path, 1, language="en"), _request(tmp_path, 4), _request(tmp_path, 5)])
    assert run.languages == ["en", None, None]


def test_the_options_that_shape_the_model_reach_the_load(serve_cli: ServeCli) -> None:
    run = serve_cli(["--batch-size", "1", "--no-vad", "--no-level", "-m", "small", "--beam-size", "1"], [])
    assert run.result.exit_code == 0
    assert run.loads == [Options(model="small", batch_size=1, beam_size=1, vad=False, level=False, model_dir=None)]


def test_with_no_requests_at_all_the_server_says_ready_and_exits_zero(serve_cli: ServeCli) -> None:
    run = serve_cli([], [])
    assert run.result.exit_code == 0
    assert [reply["ready"] for reply in run.replies] == [True]


def test_a_model_that_cannot_load_is_a_single_not_ready_line_and_exit_one(
    serve_cli: ServeCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_vram(_options: Options, _resolved: Backend, **_request: object) -> Never:
        message = "CUDA failed with error out of memory"
        raise RuntimeError(message)

    monkeypatch.setattr(models, "load", no_vram)
    run = serve_cli([], ['{"audio": "/never.wav"}'])

    assert run.result.exit_code == 1
    assert run.replies == [{"ready": False, "error": "CUDA failed with error out of memory"}]
    assert "out of memory" in run.result.stderr


def test_a_compute_type_the_card_lacks_is_a_not_ready_line_too(
    serve_cli: ServeCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    def pascal(_device: str, _compute_type: str) -> Never:
        message = "compute type 'float16' is not supported on cuda"
        raise ValueError(message)

    monkeypatch.setattr(machine, "resolve", pascal)
    run = serve_cli(["--compute-type", "float16"], [])

    assert run.result.exit_code == 1
    assert run.replies == [{"ready": False, "error": "compute type 'float16' is not supported on cuda"}]


# `-f txt` is the case worth a parameter of its own: it is the default value, given explicitly.
@pytest.mark.parametrize(
    ("args", "named"),
    [
        (["AUDIO"], "AUDIO"),
        (["-o", "-"], "--output"),
        (["-f", "txt"], "--format"),
        (["--format", "json"], "--format"),
        (["-f", "jsonl"], "--format"),
        (["-l", "it"], "--lang"),
        (["--check"], "--check"),
        (["--duration", "5"], "--duration"),
    ],
)
def test_options_that_describe_a_one_shot_run_are_refused_before_anything_loads(
    serve_cli: ServeCli, tmp_path: Path, args: list[str], named: str
) -> None:
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"")
    args = [str(audio) if arg == "AUDIO" else arg for arg in args]

    run = serve_cli(args, ['{"audio": "/w.wav"}'])

    assert run.result.exit_code == 1
    assert run.result.stdout == ""
    assert named in run.result.stderr
    assert run.loads == []


# --- the server as a real process: what CliRunner cannot show ---

# CliRunner hands the command all of stdin at once and reads stdout when it is
# over, so it cannot tell a reply that was flushed from one still sitting in a
# buffer, nor show what a signal does to the process. These run the command for
# real, with only the model replaced. A file of four seconds takes the fake model a minute.
_SERVE_RUN = """
import sys
import time
from types import SimpleNamespace

import machine
import main
import models


def decode(audio, language):
    if round(audio.size / 16000) == 4:
        print("decoding the slow one", file=sys.stderr, flush=True)
        time.sleep(60)
    heard = SimpleNamespace(language="it", language_probability=0.99)
    return [SimpleNamespace(start=0.0, end=1.0, text="à côté")], heard


main.setup_logging = lambda log_dir: None
machine.resolve = lambda device, compute_type: machine.Backend(device="cpu", compute_type="int8", gpu_name=None)
models.load = lambda options, resolved, **request: models.Engine(
    repo="fake/whisper", revision=None, beam_size=5, batch_size=1, vad=True, level=True, decode=decode
)
main.main(["--serve"])
"""

_PATIENCE = 30.0
_SIGNAL_DEADLINE = 5.0


def _pump(stream: IO[bytes], lines: queue.Queue[bytes]) -> None:
    for line in stream:
        lines.put(line)


class _Server:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        script = directory / "serve_run.py"
        script.write_text(_SERVE_RUN, encoding="utf-8")
        self.process = python([str(script)])
        self.stdout: queue.Queue[bytes] = queue.Queue()
        self.stderr: queue.Queue[bytes] = queue.Queue()
        threading.Thread(target=_pump, args=(self.process.stdout, self.stdout), daemon=True).start()
        threading.Thread(target=_pump, args=(self.process.stderr, self.stderr), daemon=True).start()

    def send(self, seconds: int) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(_request(self.directory, seconds).encode() + b"\n")
        self.process.stdin.flush()

    def reply(self) -> dict[str, Any]:
        return json.loads(self.stdout.get(timeout=_PATIENCE))

    def wait_on_stderr(self, text: bytes) -> None:
        deadline = time.monotonic() + _PATIENCE
        while text not in self.stderr.get(timeout=max(0.0, deadline - time.monotonic())):
            pass


@pytest.fixture
def server(tmp_path: Path) -> Iterator[_Server]:
    started = _Server(tmp_path)
    yield started
    if started.process.poll() is None:
        started.process.kill()
        started.process.wait()


# The client blocks on every reply, so a reply left in stdout's buffer is a deadlock.
def test_each_reply_arrives_before_the_next_request_is_sent_and_eof_exits_zero(server: _Server) -> None:
    assert server.reply()["ready"] is True
    for seconds in (1, 2):
        server.send(seconds)
        assert server.reply() == {"segments": [{"index": 1, "start": 0.0, "end": 1.0, "text": "à côté"}]}

    assert server.process.stdin is not None
    server.process.stdin.close()
    assert server.process.wait(timeout=_PATIENCE) == 0
    assert server.stdout.empty()


# Killed by the signal itself, not by an exception that would wait for C code to return.
#
# Exit status -signum is what proves it: with Python's own SIGINT handler the
# KeyboardInterrupt would surface as click's "Aborted!" and an exit status of 1.
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_ends_the_server_at_once_even_in_the_middle_of_a_file(server: _Server, signum: signal.Signals) -> None:
    assert server.reply()["ready"] is True
    server.send(4)
    server.wait_on_stderr(b"decoding the slow one")

    sent_at = time.monotonic()
    server.process.send_signal(signum)
    assert server.process.wait(timeout=_PATIENCE) == -signum
    assert time.monotonic() - sent_at < _SIGNAL_DEADLINE
