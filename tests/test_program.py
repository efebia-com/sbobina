import contextlib
import importlib
import json
import os
import queue
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator
from importlib.metadata import version
from pathlib import Path
from typing import IO, Any

import pytest

import lock
from config import MODELS, QWEN_MODELS
from program import HEARTBEAT_S
from tests.processes import python
from tests.sounds import matroska_bytes, silence, tone, write_wav


# `-f jsonl` is run as a real process, with the model alone made up: what matters here is the
# pipe, the threads and the exit status. The first argument says how the fake model behaves.
_RUN = """
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import engine_ctranslate2
import engine_mlx
import engine_qwen
import machine
import main
from segments import CutShort

behaviour, gate = sys.argv[1], Path(sys.argv[2])
heard = SimpleNamespace(language="it", language_probability=0.99)


def spoken(start, end, text):
    return SimpleNamespace(start=start, end=end, text=text)


def decode(audio, language):
    print("decoding", file=sys.stderr, flush=True)
    if behaviour == "slow":
        time.sleep(60)
    if behaviour == "gate":
        while not gate.exists():
            time.sleep(0.05)
    if behaviour == "out-of-memory":
        raise RuntimeError("CUDA failed with error out of memory")
    if behaviour == "broken":
        raise ValueError("something nobody expected")
    if behaviour == "cut-short":
        unsure = SimpleNamespace(language="it", language_probability=None)
        return [spoken(0.0, 1.0, "good"), CutShort("repetition", 0.5)], unsure
    if behaviour == "bad-segments":
        return [spoken(float("nan"), 1.0, "x"), spoken(2.0, 1.0, "y"), spoken(0.0, 1.0, "good")], heard
    return [spoken(0.0, 1.0, "parole segrete")], heard


def fetch(repo, revision, model_dir):
    if behaviour == "no-model":
        raise OSError("Repository not found")
    return "/nowhere/snapshots/abc123"


def resolve(device, compute_type):
    if behaviour == "apple":
        memory = 17_000_000_000
        return machine.Backend("mlx", "float16", "Apple M4 Pro", memory=memory, free_memory=memory)
    if device == "cuda":
        raise machine.DeviceUnavailableError("no CUDA GPU detected (--device cuda)")
    supported = {"int8"}
    compute_type = machine.choose_compute_type("cpu", compute_type, supported)
    return machine.Backend(device="cpu", compute_type=compute_type, gpu_name=None)


engine_ctranslate2.fetch = fetch
engine_ctranslate2.load = lambda path, **settings: decode
engine_mlx.fetch = fetch
engine_mlx.hear = lambda path, audio, **settings: heard
engine_mlx.release = lambda: None
engine_qwen.fetch = lambda checkpoint, model_dir: "/nowhere/snapshots/abc123"
engine_qwen.load = lambda path, aligner_path, **settings: decode
machine.resolve = resolve
main.main(sys.argv[3:])
"""

_PATIENCE = 30.0
# The heartbeat is every two seconds, so a client gone is noticed within little more.
_GONE_DEADLINE = 8.0
_EXIT_CLIENT_GONE = 74
_EXIT_USAGE = 2


def _pump(stream: IO[bytes], lines: queue.Queue[bytes]) -> None:
    for line in stream:
        lines.put(line)


class _Program:
    def __init__(
        self,
        directory: Path,
        args: list[str],
        behaviour: str = "words",
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.gate = directory / "gate"
        script = directory / "program_run.py"
        script.write_text(_RUN, encoding="utf-8")
        self.process = python([str(script), behaviour, str(self.gate), *args], cwd=cwd or directory, env=env)
        self.lines: queue.Queue[bytes] = queue.Queue()
        self.stderr: queue.Queue[bytes] = queue.Queue()
        assert self.process.stdout is not None
        assert self.process.stderr is not None
        self._reader = threading.Thread(target=_pump, args=(self.process.stdout, self.lines), daemon=True)
        self._reader.start()
        threading.Thread(target=_pump, args=(self.process.stderr, self.stderr), daemon=True).start()

    # From a thread: a run reads its input only once the model is loaded, and one that fails
    # before that leaves the pipe closed under the writer.
    def send(self, audio: bytes) -> None:
        def write(pipe: IO[bytes]) -> None:
            with contextlib.suppress(BrokenPipeError), pipe:
                pipe.write(audio)

        assert self.process.stdin is not None
        threading.Thread(target=write, args=(self.process.stdin,), daemon=True).start()

    # A part of the audio, the pipe left open for the rest.
    def feed(self, audio: bytes) -> None:
        assert self.process.stdin is not None
        self.process.stdin.write(audio)
        self.process.stdin.flush()

    def line(self) -> dict[str, Any]:
        return json.loads(self.lines.get(timeout=_PATIENCE))

    # The lines up to and including the first of `kind`.
    def until(self, kind: str) -> list[dict[str, Any]]:
        seen = [self.line()]
        while seen[-1]["type"] != kind:
            seen.append(self.line())
        return seen

    def wait_on_stderr(self, text: bytes) -> None:
        deadline = time.monotonic() + _PATIENCE
        while text not in self.stderr.get(timeout=max(0.0, deadline - time.monotonic())):
            pass

    # Every line but the heartbeats, once the process is over.
    def finish(self) -> list[dict[str, Any]]:
        self.process.wait(timeout=_PATIENCE)
        self._reader.join(timeout=_PATIENCE)
        lines = []
        while not self.lines.empty():
            lines.append(self.line())
        return [line for line in lines if line["type"] != "heartbeat"]


type Start = Callable[..., _Program]


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Start]:
    started: list[_Program] = []

    def run(
        args: list[str], behaviour: str = "words", *, cwd: Path | None = None, env: dict[str, str] | None = None
    ) -> _Program:
        args = [*args, "--log-dir", str(tmp_path / "logs")]
        started.append(_Program(tmp_path, args, behaviour, cwd=cwd, env=env))
        return started[-1]

    yield run
    for program in started:
        if program.process.poll() is None:
            program.process.kill()
            program.process.wait()


def test_a_stream_on_stdin_gives_the_lines_of_the_protocol_in_order(start: Start) -> None:
    program = start(["-", "-f", "jsonl"])
    program.send(matroska_bytes(tone(3)))
    lines = program.finish()

    assert program.process.returncode == 0
    assert [line["type"] for line in lines] == ["hello", "status", "ready", "language", "segment", "progress", "done"]
    hello, status, ready, language, segment, progress, done = lines
    assert hello == {"type": "hello", "schema": 1, "version": version("sbobina")}
    assert status == {"type": "status", "stage": "loading_model", "waited_s": 0.0}
    assert ready == {
        "type": "ready",
        "device": "cpu",
        "device_name": None,
        "compute_type": "int8",
        "model": {"repo": MODELS["turbo"], "revision": "abc123"},
        "beam_size": 5,
        "vad": True,
        "level": True,
        "batch_size": 1,
    }
    assert language == {"type": "language", "language": "it", "probability": 0.99, "detected": True}
    assert segment == {"type": "segment", "index": 1, "start": 0.0, "end": 1.0, "text": "parole segrete"}
    # A stream on a pipe does not say how long it is.
    assert progress == {"type": "progress", "done_s": 3.0, "total_s": None}
    assert done == {
        "type": "done",
        "language": "it",
        "language_probability": 0.99,
        "audio_s": 3.0,
        "elapsed_s": done["elapsed_s"],
        "realtime": done["realtime"],
        "segments": 1,
        "discarded": 0,
    }


@pytest.mark.parametrize(
    ("args", "total_s"),
    [
        # The caller's word, for a stream that does not say.
        (["-", "-f", "jsonl", "--duration", "12.5"], 12.5),
        # The file's own, which wins over the caller's.
        (["AUDIO", "-f", "jsonl", "--duration", "12.5"], 3.0),
    ],
)
def test_the_total_is_the_containers_and_else_the_callers(
    start: Start, tmp_path: Path, args: list[str], total_s: float
) -> None:
    audio = write_wav(tmp_path / "a.wav", tone(3))
    program = start([str(audio) if arg == "AUDIO" else arg for arg in args])
    if "-" in args:
        program.send(matroska_bytes(tone(3)))
    progress = [line for line in program.finish() if line["type"] == "progress"]

    assert [line["total_s"] for line in progress] == [total_s]


def test_a_given_language_is_said_without_a_probability(start: Start) -> None:
    program = start(["-", "-f", "jsonl", "-l", "it"])
    program.send(matroska_bytes(tone(3)))
    lines = program.finish()

    assert {"type": "language", "language": "it", "probability": None, "detected": False} in lines
    assert lines[-1]["language_probability"] is None


def test_silence_is_done_with_no_segments_and_no_language(start: Start) -> None:
    program = start(["-", "-f", "jsonl"])
    program.send(matroska_bytes(silence(3)))
    lines = program.finish()

    assert program.process.returncode == 0
    assert (lines[-1]["type"], lines[-1]["segments"], lines[-1]["language"]) == ("done", 0, None)


def test_a_segment_left_out_is_a_warning_without_its_text(start: Start) -> None:
    program = start(["-", "-f", "jsonl"], "bad-segments")
    program.send(matroska_bytes(tone(3)))
    lines = program.finish()

    warnings = [line for line in lines if line["type"] == "warning"]
    assert [(line["code"], line["reason"], line["at_s"]) for line in warnings] == [
        ("segment_discarded", "non_finite_time", 0.0),
        ("segment_discarded", "end_before_start", 0.0),
    ]
    assert not any("text" in line for line in warnings)
    assert (lines[-1]["segments"], lines[-1]["discarded"]) == (1, 2)


# A model that stops early and names a language without saying how sure it is.
def test_speech_the_model_left_unsaid_is_a_warning_and_no_probability_is_null(start: Start) -> None:
    program = start(["-", "-f", "jsonl"], "cut-short")
    program.send(matroska_bytes(tone(3)))
    lines = program.finish()

    language = next(line for line in lines if line["type"] == "language")
    assert (language["language"], language["probability"], language["detected"]) == ("it", None, True)
    warnings = [line for line in lines if line["type"] == "warning"]
    assert [(line["code"], line["reason"], line["at_s"]) for line in warnings] == [
        ("piece_cut_short", "repetition", 0.5)
    ]
    done = lines[-1]
    assert (done["type"], done["segments"], done["discarded"], done["language_probability"]) == ("done", 1, 0, None)


@pytest.mark.parametrize(
    ("args", "behaviour", "audio", "code"),
    [
        (["-"], "words", b"not audio at all\n" * 50, "bad_audio"),
        (["-"], "words", b"1\n00:00:00,000 --> 00:00:01,000\nhello\n", "no_audio_stream"),
        (["-"], "no-model", b"", "model_unavailable"),
        (["-", "-m", "enormous"], "words", b"", "model_unavailable"),
        (["-", "--compute-type", "float16"], "words", b"", "unsupported_option"),
        (["-", "--device", "cuda"], "words", b"", "device_unavailable"),
        (["-", "--lock", "no/such/folder/lock"], "words", b"", "lock_unavailable"),
        (["-"], "out-of-memory", None, "out_of_memory"),
        (["-"], "broken", None, "internal"),
    ],
)
def test_a_failure_is_one_error_line_with_its_code_and_the_last(
    start: Start, args: list[str], behaviour: str, audio: bytes | None, code: str
) -> None:
    program = start([*args, "-f", "jsonl"], behaviour)
    program.send(matroska_bytes(tone(3)) if audio is None else audio)
    lines = program.finish()

    assert program.process.returncode == 1
    assert [line["type"] for line in lines if line["type"] in ("done", "error")] == ["error"]
    assert (lines[-1]["type"], lines[-1]["code"]) == ("error", code)
    assert lines[-1]["message"]


def test_a_log_folder_that_cannot_be_made_is_an_error_line_too(tmp_path: Path) -> None:
    occupied = tmp_path / "a-file"
    occupied.touch()
    script = tmp_path / "program_run.py"
    script.write_text(_RUN, encoding="utf-8")

    process = python([str(script), "words", "gate", "-", "-f", "jsonl", "--log-dir", str(occupied / "logs")])
    stdout, stderr = process.communicate(timeout=_PATIENCE)

    assert process.returncode == 1
    hello, error = [json.loads(line) for line in stdout.splitlines()]
    assert hello["type"] == "hello"
    assert (error["type"], error["code"]) == ("error", "internal")
    assert error["message"].startswith("cannot write the log")
    assert b"Traceback" not in stderr


@pytest.mark.parametrize(
    "args", [["-f", "jsonl"], ["-", "-f", "jsonl", "-o", "out.txt"], ["-", "-f", "jsonl", "--check"]]
)
def test_a_wrong_call_exits_two_and_writes_no_line(start: Start, args: list[str]) -> None:
    program = start(args)
    assert program.finish() == []
    assert program.process.returncode == _EXIT_USAGE


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes")
def test_the_heartbeat_goes_on_while_the_model_is_busy(start: Start) -> None:
    program = start(["-", "-f", "jsonl"], "slow")
    program.send(matroska_bytes(tone(3)))
    program.wait_on_stderr(b"decoding")

    since = time.monotonic()
    program.until("heartbeat")
    program.until("heartbeat")
    assert time.monotonic() - since < _GONE_DEADLINE


# On a Mac with no -l the model waits for the language, so the stream is read before `ready`.
# A source that stops half way, as a slow one does, must not make the client hear nothing.
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes")
def test_the_heartbeat_goes_on_before_ready_while_a_slow_stream_is_read(start: Start) -> None:
    audio = matroska_bytes(tone(3))
    program = start(["-", "-f", "jsonl"], "apple")
    program.feed(audio[: len(audio) // 2])

    seen = [program.line()]
    last, gaps = time.monotonic(), []
    stalled_until = last + 3 * HEARTBEAT_S
    while time.monotonic() < stalled_until:
        seen.append(program.line())
        now = time.monotonic()
        gaps.append(now - last)
        last = now

    assert [line["type"] for line in seen if line["type"] != "heartbeat"] == ["hello", "status"]
    assert max(gaps) < HEARTBEAT_S + 1.0

    program.send(audio[len(audio) // 2 :])
    lines = program.finish()
    assert [line["type"] for line in lines] == ["ready", "language", "segment", "progress", "done"]
    assert lines[0]["model"]["repo"] == QWEN_MODELS["qwen3-asr-1.7b"].repo


# What a cancelled or dropped caller looks like: nobody reads stdout any more. The process
# must end, and with it free the GPU, in the middle of the model's call.
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes")
def test_a_client_that_goes_away_ends_the_run_within_seconds(tmp_path: Path) -> None:
    script = tmp_path / "program_run.py"
    script.write_text(_RUN, encoding="utf-8")
    process = python([str(script), "slow", "gate", "-", "-f", "jsonl", "--log-dir", str(tmp_path / "logs")])
    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None
    process.stdin.write(matroska_bytes(tone(3)))
    process.stdin.close()
    while b"decoding" not in process.stderr.readline():
        pass

    gone_at = time.monotonic()
    process.stdout.close()

    assert process.wait(timeout=_PATIENCE) == _EXIT_CLIENT_GONE
    assert time.monotonic() - gone_at < _GONE_DEADLINE
    process.stderr.close()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
def test_a_signal_ends_a_run_at_once(start: Start) -> None:
    program = start(["-", "-f", "jsonl"], "slow")
    program.send(matroska_bytes(tone(3)))
    program.wait_on_stderr(b"decoding")

    program.process.send_signal(signal.SIGTERM)

    assert program.process.wait(timeout=_PATIENCE) == -signal.SIGTERM


@pytest.mark.skipif(sys.platform == "win32", reason="flock")
def test_a_second_run_waits_for_the_lock_and_says_so_before_loading(start: Start, tmp_path: Path) -> None:
    lock_file = tmp_path / "gpu.lock"
    args = ["-", "-f", "jsonl", "--lock", str(lock_file)]
    first = start(args, "gate")
    first.send(matroska_bytes(tone(3)))
    first.until("ready")

    second = start(args)
    second.send(matroska_bytes(tone(3)))
    waiting = second.until("status")[-1]
    assert waiting == {"type": "status", "stage": "waiting_for_lock", "waited_s": 0.0}
    time.sleep(1.0)
    assert [json.loads(line)["type"] for line in list(second.lines.queue)] in ([], ["heartbeat"])

    first.gate.touch()

    assert first.finish()[-1]["type"] == "done"
    lines = second.finish()
    assert [line["type"] for line in lines][:2] == ["status", "ready"]
    assert lines[0]["stage"] == "loading_model"
    assert lines[0]["waited_s"] >= 1.0
    assert lines[-1]["type"] == "done"
    # The lock file stays: removing it would let two runs hold a lock each.
    assert lock_file.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="flock")
def test_a_wait_for_the_lock_is_said_again_until_it_ends(tmp_path: Path) -> None:
    fcntl = importlib.import_module("fcntl")
    path = tmp_path / "gpu.lock"
    holder = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    fcntl.flock(holder, fcntl.LOCK_EX)
    waits: list[float] = []
    every_s, held_s = 0.05, 0.3
    release = threading.Timer(held_s, os.close, args=(holder,))
    release.start()

    waited_s = lock.take(path, waits.append, every_s=every_s)

    release.join()
    assert waited_s > held_s / 2
    # Said at once, and then again and again.
    assert waits[:1] == [0.0]
    assert len(waits) > held_s / every_s / 2
    assert waits == sorted(waits)


# Private recordings go through here: nothing of them is written, and the log says nothing
# about what was in them.
@pytest.mark.skipif(sys.platform == "win32", reason="POSIX pipes")
def test_a_run_on_a_stream_creates_no_file_and_logs_nothing_said(start: Start, tmp_path: Path) -> None:
    empty = [tmp_path / name for name in ("cwd", "tmp", "home")]
    for directory in empty:
        directory.mkdir()
    cwd, temporary, home = empty
    env = {**os.environ, "TMPDIR": str(temporary), "HOME": str(home)}

    program = start(["-", "-f", "jsonl"], cwd=cwd, env=env)
    program.send(matroska_bytes(tone(400)))

    assert program.finish()[-1]["type"] == "done"
    assert [list(directory.rglob("*")) for directory in empty] == [[], [], []]
    log = (tmp_path / "logs" / "sbobina.log").read_text(encoding="utf-8")
    assert "transcription complete" in log
    assert "parole" not in log


# Three hours through the real decoding and chunking, made as they are read, and how far the
# process's memory went up: the whole of it would be 350 MB of 16-bit samples.
_MEMORY = """
import io
import resource
import struct
import sys

import numpy as np

import audio
import models
import session

RATE, SECONDS = 16000, 3 * 3600


class Recording(io.RawIOBase):
    def __init__(self):
        size = SECONDS * RATE * 2
        fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 1, RATE, RATE * 2, 2, 16)
        header = struct.pack("<4sI4s", b"RIFF", 36 + size, b"WAVE") + fmt + struct.pack("<4sI", b"data", size)
        self.pending = bytearray(header)
        self.second = (8000 * np.sin(np.arange(RATE) * 2 * np.pi * 440 / RATE)).astype(np.int16).tobytes()
        self.left = SECONDS

    def readable(self):
        return True

    def readinto(self, buffer):
        if not self.pending and self.left:
            self.pending += self.second
            self.left -= 1
        count = min(len(buffer), len(self.pending))
        buffer[:count] = self.pending[:count]
        del self.pending[:count]
        return count


def peak_mib():
    unit = 1 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * unit / 2**20


engine = models.Engine(
    repo="fake/whisper", revision=None, beam_size=5, batch_size=1, vad=True, level=True,
    decode=lambda chunk, language: ([], None),
)
before = peak_mib()
with audio.decoding(Recording()) as source:
    events = list(session.transcribe(engine, source, "it"))
print(events[-1].audio_s, sum(isinstance(e, session.Advanced) for e in events), peak_mib() - before)
"""

# Under the 350 MiB of holding it all, with room for what macOS's allocator keeps to itself: a
# run has been seen over 200.
_GROWTH_LIMIT_MIB = 250


@pytest.mark.skipif(sys.platform == "win32", reason="getrusage")
def test_memory_does_not_grow_with_the_length_of_the_audio(tmp_path: Path) -> None:
    process = python(["-c", _MEMORY], cwd=tmp_path)
    stdout, stderr = process.communicate(timeout=120)
    assert process.returncode == 0, stderr.decode()
    # structlog, not configured here, prints to stdout: the figures are the last line.
    audio_s, chunks, growth = stdout.decode().splitlines()[-1].split()

    assert float(audio_s) == 3 * 3600
    assert int(chunks) >= 3 * 3600 / 320
    assert float(growth) < _GROWTH_LIMIT_MIB, f"peak memory grew by {growth} MiB"
