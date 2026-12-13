# --serve: load the model once, then one reply per request line until stdin closes.
#
# It exists for live transcription. Live audio transcribed a few seconds at a
# time cannot pay for loading the model on every window — on a GTX 1050 Ti the load
# costs more than transcribing the window does — so the model is loaded once and
# then handed one file per line on stdin, for as long as stdin stays open:
#
#     -> {"ready": true, "device": "cuda", "compute_type": "int8_float32", "model": "..."}
#     <- {"audio": "/tmp/window-0001.wav", "language": "it"}
#     -> {"segments": [{"index": 1, "start": 0.0, "end": 1.2, "text": "..."}]}
#
# stdout carries these lines and nothing else. Every line on stdin gets exactly one line
# back, in order, whatever it held — a reply that could be skipped is a reply a client can
# lose count of, and from then on it would pair each answer with the wrong window.

import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import audio
import console
import lock
import machine
import models
import planning
import session
from errors import reason
from formats import segment_fields
from log import log
from segments import Segment


# One file to transcribe. `language` None means detect it for this file.
@dataclass(frozen=True)
class Request:
    audio: Path
    language: str | None


class BadRequestError(ValueError):
    pass


# The cause on a single line, however the exception formatted it.
#
# json.dumps would escape a newline anyway, so the protocol is never at risk;
# this is for whoever reads the cause. CUDA and PyAV errors can span lines, and
# a client that logs the string should log one readable sentence.
def _one_line(cause: str) -> str:
    return " ".join(cause.split()) or "unknown error"


def _line(payload: dict[str, object]) -> str:
    # ensure_ascii=False so that a transcript stays readable in a log or a
    # terminal; stdout is put in UTF-8 before the first line goes out.
    return json.dumps(payload, ensure_ascii=False)


def ready_line(resolved: machine.Backend, repo: str) -> str:
    return _line({"ready": True, "device": resolved.device, "compute_type": resolved.compute_type, "model": repo})


# The first and only line when the model could not be loaded.
def not_ready_line(cause: str) -> str:
    return _line({"ready": False, "error": _one_line(cause)})


# The reply for a file transcribed. An empty list is the VAD finding no speech.
#
# Empty is an answer here, not the error the one-shot command makes of it: the
# one-shot refuses to write an empty transcript over a file, and a window of a
# call where nobody spoke has no file to protect.
def segments_line(segments: list[Segment]) -> str:
    return _line({"segments": [segment_fields(segment) for segment in segments]})


# The reply for a request that failed. The server carries on with the next.
def error_line(cause: str) -> str:
    return _line({"error": _one_line(cause)})


# Read one request line. Keys other than `audio` and `language` are ignored.
#
# Raises:
#     BadRequestError: the line is not a JSON object with an `audio` path.
def parse_request(line: str) -> Request:
    try:
        request = json.loads(line)
    except json.JSONDecodeError as exc:
        message = f"request is not JSON ({exc})"
        raise BadRequestError(message) from exc
    if not isinstance(request, dict):
        message = "request is not a JSON object"
        raise BadRequestError(message)
    path = request.get("audio")
    if not isinstance(path, str) or not path:
        message = 'request has no "audio" path'
        raise BadRequestError(message)
    # stdin carries the requests themselves, so it cannot also be the audio of one.
    if Path(path) == audio.STDIN:
        message = '"audio" cannot be stdin'
        raise BadRequestError(message)
    language = request.get("language")
    if language is not None and not isinstance(language, str):
        message = '"language" is neither a language code nor null'
        raise BadRequestError(message)
    # An empty code is read as no code: "detect", the same as null or absent.
    return Request(audio=Path(path), language=language or None)


# One protocol line, flushed: the client is blocked until it arrives.
def _reply(replies: TextIO, line: str) -> None:
    replies.write(line + "\n")
    replies.flush()


def _segments(engine: models.Engine, request: Request) -> list[Segment]:
    segments: list[Segment] = []
    with audio.open_input(request.audio) as stream, audio.decoding(stream) as source:
        for event in session.transcribe(engine, source, request.language):
            if isinstance(event, session.Decoded):
                segments.append(event.segment)
            else:
                console.warn(event)
    return segments


# The reply to one request line. It does not raise: one bad window must not end the call.
def _answer(engine: models.Engine, line: str) -> str:
    try:
        request = parse_request(line)
    except BadRequestError as exc:
        log.warning("bad request", error=str(exc))
        return error_line(str(exc))

    try:
        segments = _segments(engine, request)
    except Exception as exc:  # noqa: BLE001
        # The one-shot path's boundary, one file wide: a file ffmpeg cannot open,
        # a language code Whisper does not know, a CUDA out of memory. The
        # traceback goes to the log, the reply carries the reason, and the next
        # request still finds the model loaded.
        log.exception("transcription failed")
        return error_line(reason(exc))
    return segments_line(segments)


# A failure to load is told both ways: as the not-ready line, for the program
# waiting on stdout, and as the usual error line on stderr, for a person who
# started the server by hand.
def run(options: models.Options, device: str, compute_type: str, *, lock_file: Path | None, log_file: Path) -> None:
    for stream in (sys.stdin, sys.stdout):
        # On Windows a redirected stream falls back to the ANSI code page, and here both
        # directions carry paths and transcripts.
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")

    # stdout belongs to the protocol, so everything else that writes through
    # sys.stdout goes to stderr for as long as the server runs. Not hypothetical:
    # structlog before configure() prints to stdout, and a test that skipped
    # setup_logging got its log lines interleaved with the replies, each one a
    # line the client would fail to parse as JSON.
    replies = sys.stdout
    sys.stdout = sys.stderr

    try:
        if lock_file:
            lock.take(lock_file, console.waiting_for_lock)
        resolved = machine.resolve(device, compute_type)
        console.describe(resolved, planning.plan(resolved, options, serving=True))
        engine = models.load(options, resolved, serving=True)
    except Exception as exc:  # noqa: BLE001
        # Best-effort boundary, as in the one-shot path: a compute type the card
        # does not have, an unknown model, a download that fails, VRAM that is not there.
        log.exception("serve could not load the model", model=options.model)
        _reply(replies, not_ready_line(reason(exc)))
        console.fail(reason(exc), log_file)

    _reply(replies, ready_line(resolved, engine.repo))
    log.info("serving", repo=engine.repo, device=resolved.device, compute_type=resolved.compute_type)
    for line in sys.stdin:
        _reply(replies, _answer(engine, line))
    log.info("stdin closed, serve done")
