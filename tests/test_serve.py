import json
import queue
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from sbobina import cli as cli_module
from sbobina import transcribe as transcribe_module
from sbobina.backend import Backend
from sbobina.formats import JSON, render
from sbobina.serve import (
    BadRequestError,
    error_line,
    not_ready_line,
    parse_request,
    ready_line,
    segments_line,
)
from sbobina.transcribe import Decoded, Engine, Finished, Options, Segment, Started


_BACKEND = Backend(device="cuda", compute_type="int8_float32", gpu_name="GTX 1050 Ti", note=None)


# --- the protocol, line by line ---


def test_a_request_names_a_file_and_its_language():
    request = parse_request('{"audio": "/calls/w1.wav", "language": "it"}\n')
    assert str(request.audio) == "/calls/w1.wav"
    assert request.language == "it"


@pytest.mark.parametrize("line", ['{"audio": "/w.wav"}', '{"audio": "/w.wav", "language": null}'])
def test_a_request_without_a_language_asks_for_detection(line):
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
def test_a_line_that_names_no_file_is_a_bad_request(line):
    with pytest.raises(BadRequestError):
        parse_request(line)


def test_the_ready_line_says_what_was_loaded_and_where():
    assert json.loads(ready_line(_BACKEND, "deepdml/faster-whisper-large-v3-turbo-ct2")) == {
        "ready": True,
        "device": "cuda",
        "compute_type": "int8_float32",
        "model": "deepdml/faster-whisper-large-v3-turbo-ct2",
    }


def test_a_reply_carries_the_same_segment_fields_as_the_json_format():
    """meetrec reads `-f json` today and `--serve` tomorrow: the two must not drift apart."""
    segments = [Segment(index=1, start=0.1234, end=1.5, text="Pronto?")]
    assert json.loads(segments_line(segments))["segments"] == json.loads(render(segments, JSON))["segments"]


def test_no_speech_is_an_empty_list_and_not_an_error():
    assert json.loads(segments_line([])) == {"segments": []}


def test_a_cause_spanning_several_lines_is_reported_on_one():
    line = error_line("CUDA failed with error out of\n   memory\n")
    assert "\n" not in line
    assert json.loads(line) == {"error": "CUDA failed with error out of memory"}
    assert json.loads(not_ready_line("")) == {"ready": False, "error": "unknown error"}


# --- the engine: one model, many files ---


def _spoken(start, end, text):
    return SimpleNamespace(start=start, end=end, text=text)


def _heard(language="it"):
    return SimpleNamespace(language=language, language_probability=0.97, duration=10.0)


def test_the_engine_numbers_the_segments_of_each_file_from_one_and_skips_empty_ones():
    def decode(audio, language):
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


def test_the_one_shot_path_loads_then_transcribes_with_the_language_it_was_given(monkeypatch):
    calls = []

    def decode(audio, language):
        calls.append(("decode", audio, language))
        return [_spoken(0.0, 1.0, "ciao")], _heard()

    def fake_load(options, resolved):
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


def _decode_by_name(seen_languages):
    """A model whose answer depends on the file name: one fake engine covers every case."""

    def decode(audio, language):
        seen_languages.append(language)
        if audio.endswith("silence.wav"):
            return [], _heard()
        if audio.endswith("broken.wav"):
            raise OSError(2, "No such file or directory")
        if audio.endswith("oom.wav"):
            raise RuntimeError("CUDA failed with error out of memory")
        return [_spoken(0.0, 1.2, f"words of {audio.rsplit('/', 1)[-1]}")], _heard(language or "it")

    return decode


@pytest.fixture
def serve_cli(monkeypatch):
    """`sbobina --serve` with the model replaced, and with pytest's own signal handlers kept.

    The real `_die_on_signals` would leave pytest itself dying on Ctrl+C instead of
    reporting; the subprocess tests below exercise it where it belongs.
    """
    monkeypatch.setattr(cli_module, "setup_logging", lambda log_dir: None)
    monkeypatch.setattr(cli_module, "_die_on_signals", lambda: None)
    monkeypatch.setattr(cli_module.backend_module, "resolve", lambda device, compute_type: _BACKEND)
    state = SimpleNamespace(languages=[], loads=[])

    def fake_load(options, resolved):
        state.loads.append(options)
        return Engine(repo="fake/whisper", decode=_decode_by_name(state.languages))

    monkeypatch.setattr(cli_module, "load", fake_load)

    def run(args, requests):
        result = CliRunner().invoke(cli_module.cli, ["--serve", *args], input="".join(f"{r}\n" for r in requests))
        state.result = result
        state.replies = [json.loads(line) for line in result.stdout.splitlines()]
        return state

    return run


def test_the_server_says_ready_then_answers_every_line_in_order_and_exits_zero_at_eof(serve_cli):
    run = serve_cli(
        [],
        [
            '{"audio": "/calls/one.wav", "language": "it"}',
            '{"audio": "/calls/silence.wav"}',
            "this is not json",
            '{"audio": "/calls/broken.wav"}',
            '{"audio": "/calls/oom.wav"}',
            '{"audio": "/calls/two.wav", "language": null}',
        ],
    )

    assert run.result.exit_code == 0
    assert run.replies[0] == {"ready": True, "device": "cuda", "compute_type": "int8_float32", "model": "fake/whisper"}
    assert run.replies[1] == {"segments": [{"index": 1, "start": 0.0, "end": 1.2, "text": "words of one.wav"}]}
    assert run.replies[2] == {"segments": []}
    assert set(run.replies[3]) == {"error"}
    assert run.replies[4] == {"error": "No such file or directory"}
    assert run.replies[5] == {"error": "CUDA failed with error out of memory"}
    # A failed window does not end the call: the model is still loaded for the next.
    assert run.replies[6]["segments"][0]["text"] == "words of two.wav"
    assert len(run.replies) == 7
    assert len(run.loads) == 1


def test_each_request_brings_its_own_language_and_null_means_detect(serve_cli):
    run = serve_cli([], ['{"audio": "/a.wav", "language": "en"}', '{"audio": "/b.wav"}', '{"audio": "/c.wav"}'])
    assert run.languages == ["en", None, None]


def test_the_options_that_shape_the_model_reach_the_load(serve_cli):
    run = serve_cli(["--batch-size", "1", "--no-vad", "-m", "small"], [])
    assert run.result.exit_code == 0
    assert run.loads == [Options(model="small", language=None, batch_size=1, vad=False, model_dir=None)]


def test_with_no_requests_at_all_the_server_says_ready_and_exits_zero(serve_cli):
    run = serve_cli([], [])
    assert run.result.exit_code == 0
    assert [reply["ready"] for reply in run.replies] == [True]


def test_a_model_that_cannot_load_is_a_single_not_ready_line_and_exit_one(serve_cli, monkeypatch):
    def no_vram(options, resolved):
        raise RuntimeError("CUDA failed with error out of memory")

    monkeypatch.setattr(cli_module, "load", no_vram)
    run = serve_cli([], ['{"audio": "/never.wav"}'])

    assert run.result.exit_code == 1
    assert run.replies == [{"ready": False, "error": "CUDA failed with error out of memory"}]
    assert "out of memory" in run.result.stderr


def test_a_compute_type_the_card_lacks_is_a_not_ready_line_too(serve_cli, monkeypatch):
    def pascal(device, compute_type):
        raise cli_module.backend_module.UnsupportedComputeTypeError("compute type 'float16' is not supported on cuda")

    monkeypatch.setattr(cli_module.backend_module, "resolve", pascal)
    run = serve_cli(["--compute-type", "float16"], [])

    assert run.result.exit_code == 1
    assert run.replies == [{"ready": False, "error": "compute type 'float16' is not supported on cuda"}]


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
def test_options_that_describe_a_one_shot_run_are_refused_before_anything_loads(serve_cli, tmp_path, args, named):
    """`-f txt` is the case worth a parameter of its own: it is the default value, given explicitly."""
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"")
    args = [str(audio) if arg == "AUDIO" else arg for arg in args]

    run = serve_cli(args, ['{"audio": "/w.wav"}'])

    assert run.result.exit_code == 1
    assert run.result.stdout == ""
    assert named in run.result.stderr
    assert run.loads == []


def test_the_one_shot_command_is_untouched_by_the_new_flag(tmp_path, monkeypatch):
    """Without --serve, -f/-l/-o mean what they always meant."""
    audio = tmp_path / "meeting.wav"
    audio.write_bytes(b"")
    monkeypatch.setattr(cli_module, "setup_logging", lambda log_dir: None)
    monkeypatch.setattr(cli_module.backend_module, "resolve", lambda device, compute_type: _BACKEND)

    def fake_transcribe(audio, options, resolved):
        yield Started(language="it", language_probability=0.99, duration=1.0)
        yield Finished(segments=[Segment(index=1, start=0.0, end=1.0, text="ciao")], elapsed=1.0)

    monkeypatch.setattr(cli_module, "transcribe", fake_transcribe)
    result = CliRunner().invoke(cli_module.cli, [str(audio), "-o", "-", "-f", "json", "-l", "it"])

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

from sbobina import cli as cli_module
from sbobina.backend import Backend
from sbobina.transcribe import Engine


def decode(audio, language):
    if audio.endswith("slow.wav"):
        print("decoding slow.wav", file=sys.stderr, flush=True)
        time.sleep(60)
    info = SimpleNamespace(language="it", language_probability=0.99, duration=1.0)
    return [SimpleNamespace(start=0.0, end=1.0, text="à côté")], info


cli_module.setup_logging = lambda log_dir: None
cli_module.backend_module.resolve = lambda device, compute_type: Backend(
    device="cpu", compute_type="int8", gpu_name=None, note=None
)
cli_module.load = lambda options, resolved: Engine(repo="fake/whisper", decode=decode)
cli_module.cli(["--serve"])
"""

_PATIENCE = 30.0


def _pump(stream, lines):
    for line in stream:
        lines.put(line)


class _Server:
    def __init__(self, tmp_path):
        script = tmp_path / "serve_run.py"
        script.write_text(_SERVE_RUN, encoding="utf-8")
        self.process = subprocess.Popen(
            [sys.executable, str(script)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        self.stdout = queue.Queue()
        self.stderr = queue.Queue()
        threading.Thread(target=_pump, args=(self.process.stdout, self.stdout), daemon=True).start()
        threading.Thread(target=_pump, args=(self.process.stderr, self.stderr), daemon=True).start()

    def send(self, audio):
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"audio": audio}) + "\n")
        self.process.stdin.flush()

    def reply(self):
        return json.loads(self.stdout.get(timeout=_PATIENCE))

    def wait_on_stderr(self, text):
        deadline = time.monotonic() + _PATIENCE
        while text not in self.stderr.get(timeout=max(0.0, deadline - time.monotonic())):
            pass


@pytest.fixture
def server(tmp_path):
    started = _Server(tmp_path)
    yield started
    if started.process.poll() is None:
        started.process.kill()
        started.process.wait()


def test_each_reply_arrives_before_the_next_request_is_sent_and_eof_exits_zero(server):
    """The client blocks on every reply, so a reply left in stdout's buffer is a deadlock."""
    assert server.reply()["ready"] is True
    for name in ("/one.wav", "/two.wav"):
        server.send(name)
        assert server.reply() == {"segments": [{"index": 1, "start": 0.0, "end": 1.0, "text": "à côté"}]}

    assert server.process.stdin is not None
    server.process.stdin.close()
    assert server.process.wait(timeout=_PATIENCE) == 0
    assert server.stdout.empty()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_ends_the_server_at_once_even_in_the_middle_of_a_file(server, signum):
    """Killed by the signal itself, not by an exception that would wait for C code to return.

    Exit status -signum is what proves it: with Python's own SIGINT handler the
    KeyboardInterrupt would surface as click's "Aborted!" and an exit status of 1.
    """
    assert server.reply()["ready"] is True
    server.send("/slow.wav")
    server.wait_on_stderr("decoding slow.wav")

    sent_at = time.monotonic()
    server.process.send_signal(signum)
    assert server.process.wait(timeout=_PATIENCE) == -signum
    assert time.monotonic() - sent_at < 5.0
