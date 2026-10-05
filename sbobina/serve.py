"""The --serve protocol: JSON lines in, JSON lines out. Pure functions, like formats.

`--serve` exists for live transcription. A phone call transcribed a few seconds at a
time cannot pay for loading the model on every window — on a GTX 1050 Ti the load
costs more than transcribing the window does — so the model is loaded once and
then handed one file per line on stdin, for as long as stdin stays open:

    -> {"ready": true, "device": "cuda", "compute_type": "int8_float32", "model": "..."}
    <- {"audio": "/tmp/window-0001.wav", "language": "it"}
    -> {"segments": [{"index": 1, "start": 0.0, "end": 1.2, "text": "..."}]}

stdout carries these lines and nothing else, so they are built here and only
cli.py writes them. Every line on stdin gets exactly one line back, in order,
whatever it held — a reply that could be skipped is a reply a client can lose
count of, and from then on it would pair each answer with the wrong window.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from sbobina.backend import Backend
from sbobina.formats import segment_fields
from sbobina.transcribe import Segment


@dataclass(frozen=True)
class Request:
    """One file to transcribe. `language` None means detect it for this file."""

    audio: Path
    language: str | None


class BadRequestError(ValueError):
    """A request line that names no file to transcribe."""


def _one_line(cause: str) -> str:
    """The cause on a single line, however the exception formatted it.

    json.dumps would escape a newline anyway, so the protocol is never at risk;
    this is for whoever reads the cause. CUDA and PyAV errors can span lines, and
    a client that logs the string should log one readable sentence.
    """
    return " ".join(cause.split()) or "unknown error"


def _line(payload: dict[str, object]) -> str:
    # ensure_ascii=False so that a transcript stays readable in a log or a
    # terminal; cli.py puts stdout in UTF-8 before the first line goes out.
    return json.dumps(payload, ensure_ascii=False)


def ready_line(resolved: Backend, repo: str) -> str:
    """The first line, once the model is in memory and requests can come."""
    return _line({"ready": True, "device": resolved.device, "compute_type": resolved.compute_type, "model": repo})


def not_ready_line(cause: str) -> str:
    """The first and only line when the model could not be loaded."""
    return _line({"ready": False, "error": _one_line(cause)})


def segments_line(segments: list[Segment]) -> str:
    """The reply for a file transcribed. An empty list is the VAD finding no speech.

    Empty is an answer here, not the error the one-shot command makes of it: the
    one-shot refuses to write an empty transcript over a file, and a window of a
    call where nobody spoke has no file to protect.
    """
    return _line({"segments": [segment_fields(segment) for segment in segments]})


def error_line(cause: str) -> str:
    """The reply for a request that failed. The server carries on with the next."""
    return _line({"error": _one_line(cause)})


def parse_request(line: str) -> Request:
    """Read one request line. Keys other than `audio` and `language` are ignored.

    Raises:
        BadRequestError: the line is not a JSON object with an `audio` path.
    """
    try:
        request = json.loads(line)
    except json.JSONDecodeError as exc:
        raise BadRequestError(f"request is not JSON ({exc})") from exc
    if not isinstance(request, dict):
        raise BadRequestError("request is not a JSON object")
    audio = request.get("audio")
    if not isinstance(audio, str) or not audio:
        raise BadRequestError('request has no "audio" path')
    language = request.get("language")
    if language is not None and not isinstance(language, str):
        raise BadRequestError('"language" is neither a language code nor null')
    # An empty code is read as no code: "detect", the same as null or absent.
    return Request(audio=Path(audio), language=language or None)
