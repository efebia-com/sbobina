import json
import queue
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any, Never

import pytest
from click.testing import CliRunner, Result
from structlog.testing import capture_logs

import main as main_module
import transcribe as transcribe_module
from backend import Backend
from formats import JSON, render
from serve import BadRequestError, error_line, not_ready_line, parse_request, ready_line, segments_line
from transcribe import Decoded, Engine, Finished, Options, Segment, Started


_BACKEND = Backend(device="cuda", compute_type="int8_float32", gpu_name="GTX 1050 Ti", note=None)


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


# --- the engine: one model, many files ---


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
    duration: float


def _spoken(start: float, end: float, text: str) -> _Spoken:
    return _Spoken(start=start, end=end, text=text)


def _heard(language: str = "it") -> _Heard:
    return _Heard(language=language, language_probability=0.97, duration=10.0)


def test_the_engine_numbers_the_segments_of_each_file_from_one_and_skips_empty_ones() -> None:
    def decode(_audio: str, _language: str | None) -> tuple[list[_Spoken], _Heard]:
        return [_spoken(0.0, 1.0, " Pronto? "), _spoken(1.0, 2.0, "  "), _spoken(2.0, 3.0, "Sì.")], _heard()

    engine = Engine(repo="fake/whisper", decode=decode)

    for _ in range(2):
        events = list(engine.transcribe(Path("/w.wav"), "it"))
        assert isinstance(events[0], Started)
        assert [e.segment for e in events if isinstance(e, Decoded)] == [
            Segment(index=1, start=0.0, end=1.0, text="Pronto?"),
            Segment(index=2, start=2.0, end=3.0, text="Sì."),
        ]
        assert isinstance(events[-1], Finished)


def test_the_one_shot_path_loads_then_transcribes_with_the_language_it_was_given(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, ...]] = []

    def decode(audio: str, language: str | None) -> tuple[list[_Spoken], _Heard]:
        calls.append(("decode", audio, str(language)))
        return [_spoken(0.0, 1.0, "ciao")], _heard()

    def fake_load(options: Options, _resolved: Backend) -> Engine:
        calls.append(("load", options.model))
        return Engine(repo="fake/whisper", decode=decode)

    monkeypatch.setattr(transcribe_module, "load", fake_load)
    events = transcribe_module.transcribe(Path("/w.wav"), Options(language="en"), _BACKEND)

    # Still a generator that loads on the first next(): the CLI's "loading model"
    # bar is drawn around exactly that wait.
    assert calls == []
    assert isinstance(next(events), Started)
    assert calls == [("load", "turbo"), ("decode", "/w.wav", "en")]


# --- the server, through the real command ---


# A model whose answer depends on the file name: one fake engine covers every case.
def _decode_by_name(seen_languages: list[str | None]) -> Callable[[str, str | None], tuple[list[_Spoken], _Heard]]:
    def decode(audio: str, language: str | None) -> tuple[list[_Spoken], _Heard]:
        seen_languages.append(language)
        if audio.endswith("silence.wav"):
            return [], _heard()
        if audio.endswith("broken.wav"):
            raise OSError(2, "No such file or directory")
        if audio.endswith("oom.wav"):
            message = "CUDA failed with error out of memory"
            raise RuntimeError(message)
        return [_spoken(0.0, 1.2, f"words of {audio.rsplit('/', 1)[-1]}")], _heard(language or "it")

    return decode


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
    monkeypatch.setattr(main_module.backend_module, "resolve", lambda _device, _compute_type: _BACKEND)
    languages: list[str | None] = []
    loads: list[Options] = []

    def fake_load(options: Options, _resolved: Backend) -> Engine:
        loads.append(options)
        return Engine(repo="fake/whisper", decode=_decode_by_name(languages))

    monkeypatch.setattr(main_module, "load", fake_load)

    def run(args: list[str], requests: list[str]) -> _Served:
        result = CliRunner().invoke(main_module.main, ["--serve", *args], input="".join(f"{r}\n" for r in requests))
        replies = [json.loads(line) for line in result.stdout.splitlines()]
        return _Served(result=result, replies=replies, languages=languages, loads=loads)

    return run


def test_the_server_says_ready_then_answers_every_line_in_order_and_exits_zero_at_eof(serve_cli: ServeCli) -> None:
    requests = [
        '{"audio": "/calls/one.wav", "language": "it"}',
        '{"audio": "/calls/silence.wav"}',
        "this is not json",
        '{"audio": "/calls/broken.wav"}',
        '{"audio": "/calls/oom.wav"}',
        '{"audio": "/calls/two.wav", "language": null}',
    ]
    run = serve_cli([], requests)

    assert run.result.exit_code == 0
    assert run.replies[0] == {"ready": True, "device": "cuda", "compute_type": "int8_float32", "model": "fake/whisper"}
    assert run.replies[1] == {"segments": [{"index": 1, "start": 0.0, "end": 1.2, "text": "words of one.wav"}]}
    assert run.replies[2] == {"segments": []}
    assert set(run.replies[3]) == {"error"}
    assert run.replies[4] == {"error": "No such file or directory"}
    assert run.replies[5] == {"error": "CUDA failed with error out of memory"}
    # A failed window does not end the call: the model is still loaded for the next.
    assert run.replies[6]["segments"][0]["text"] == "words of two.wav"
    assert len(run.replies) == 1 + len(requests)
    assert len(run.loads) == 1


# The log belongs to whoever's recording it is: a failed file is logged without its path.
def test_a_failed_file_is_logged_without_its_path(serve_cli: ServeCli) -> None:
    with capture_logs() as logs:
        serve_cli([], ['{"audio": "/calls/broken.wav"}'])

    assert "transcription failed" in [entry["event"] for entry in logs]
    assert "broken.wav" not in str(logs)
    assert "/calls" not in str(logs)


def test_each_request_brings_its_own_language_and_null_means_detect(serve_cli: ServeCli) -> None:
    run = serve_cli([], ['{"audio": "/a.wav", "language": "en"}', '{"audio": "/b.wav"}', '{"audio": "/c.wav"}'])
    assert run.languages == ["en", None, None]


def test_the_options_that_shape_the_model_reach_the_load(serve_cli: ServeCli) -> None:
    run = serve_cli(["--batch-size", "1", "--no-vad", "-m", "small"], [])
    assert run.result.exit_code == 0
    assert run.loads == [Options(model="small", language=None, batch_size=1, vad=False, model_dir=None)]


def test_with_no_requests_at_all_the_server_says_ready_and_exits_zero(serve_cli: ServeCli) -> None:
    run = serve_cli([], [])
    assert run.result.exit_code == 0
    assert [reply["ready"] for reply in run.replies] == [True]


def test_a_model_that_cannot_load_is_a_single_not_ready_line_and_exit_one(
    serve_cli: ServeCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_vram(_options: Options, _resolved: Backend) -> Never:
        message = "CUDA failed with error out of memory"
        raise RuntimeError(message)

    monkeypatch.setattr(main_module, "load", no_vram)
    run = serve_cli([], ['{"audio": "/never.wav"}'])

    assert run.result.exit_code == 1
    assert run.replies == [{"ready": False, "error": "CUDA failed with error out of memory"}]
    assert "out of memory" in run.result.stderr


def test_a_compute_type_the_card_lacks_is_a_not_ready_line_too(
    serve_cli: ServeCli, monkeypatch: pytest.MonkeyPatch
) -> None:
    def pascal(_device: str, _compute_type: str) -> Never:
        message = "compute type 'float16' is not supported on cuda"
        raise main_module.backend_module.UnsupportedComputeTypeError(message)

    monkeypatch.setattr(main_module.backend_module, "resolve", pascal)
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
        (["-l", "it"], "--lang"),
        (["--check"], "--check"),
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


def test_the_one_shot_command_is_untouched_by_the_new_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"")
    monkeypatch.setattr(main_module, "setup_logging", lambda _log_dir: None)
    monkeypatch.setattr(main_module.backend_module, "resolve", lambda _device, _compute_type: _BACKEND)

    def fake_transcribe(_audio: Path, _options: Options, _resolved: Backend) -> Iterator[Started | Finished]:
        yield Started(language="it", language_probability=0.99, duration=1.0)
        yield Finished(segments=[Segment(index=1, start=0.0, end=1.0, text="ciao")], elapsed=1.0)

    monkeypatch.setattr(main_module, "transcribe", fake_transcribe)
    result = CliRunner().invoke(main_module.main, [str(audio), "-o", "-", "-f", "json", "-l", "it"])

    assert result.exit_code == 0
    assert json.loads(result.stdout)["segments"][0]["text"] == "ciao"


# --- the server as a real process: what CliRunner cannot show ---

# CliRunner hands the command all of stdin at once and reads stdout when it is
# over, so it cannot tell a reply that was flushed from one still sitting in a
# buffer, nor show what a signal does to the process. These run the command for
# real, with only the model replaced.
_SERVE_RUN = """
import sys
import time
from types import SimpleNamespace

import main as main_module
from backend import Backend
from transcribe import Engine


def decode(audio, language):
    if audio.endswith("slow.wav"):
        print("decoding slow.wav", file=sys.stderr, flush=True)
        time.sleep(60)
    info = SimpleNamespace(language="it", language_probability=0.99, duration=1.0)
    return [SimpleNamespace(start=0.0, end=1.0, text="à côté")], info


main_module.setup_logging = lambda log_dir: None
main_module.backend_module.resolve = lambda device, compute_type: Backend(
    device="cpu", compute_type="int8", gpu_name=None, note=None
)
main_module.load = lambda options, resolved: Engine(repo="fake/whisper", decode=decode)
main_module.main(["--serve"])
"""

_PATIENCE = 30.0
_SIGNAL_DEADLINE = 5.0


def _pump(stream: IO[str], lines: queue.Queue[str]) -> None:
    for line in stream:
        lines.put(line)


class _Server:
    def __init__(self, tmp_path: Path) -> None:
        script = tmp_path / "serve_run.py"
        script.write_text(_SERVE_RUN, encoding="utf-8")
        # Approved S603 (E4): our own interpreter and a script the test wrote, no outside input.
        self.process = subprocess.Popen(  # noqa: S603
            [sys.executable, str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.stdout: queue.Queue[str] = queue.Queue()
        self.stderr: queue.Queue[str] = queue.Queue()
        threading.Thread(target=_pump, args=(self.process.stdout, self.stdout), daemon=True).start()
        threading.Thread(target=_pump, args=(self.process.stderr, self.stderr), daemon=True).start()

    def send(self, audio: str) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"audio": audio}) + "\n")
        self.process.stdin.flush()

    def reply(self) -> dict[str, Any]:
        return json.loads(self.stdout.get(timeout=_PATIENCE))

    def wait_on_stderr(self, text: str) -> None:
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
    for name in ("/one.wav", "/two.wav"):
        server.send(name)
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
    server.send("/slow.wav")
    server.wait_on_stderr("decoding slow.wav")

    sent_at = time.monotonic()
    server.process.send_signal(signum)
    assert server.process.wait(timeout=_PATIENCE) == -signum
    assert time.monotonic() - sent_at < _SIGNAL_DEADLINE
