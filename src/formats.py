import json
from collections.abc import Callable

from transcribe import Segment


TXT = "txt"
SRT = "srt"
VTT = "vtt"
JSON = "json"
FORMATS = (TXT, SRT, VTT, JSON)


class UnknownFormatError(ValueError):
    pass


# HH:MM:SS<sep>mmm — the millisecond separator is what tells SRT from VTT.
def _clock(seconds: float, separator: str) -> str:
    whole = int(seconds)
    milliseconds = round((seconds - whole) * 1000)
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{milliseconds:03d}"


# Text only, one segment per line.
#
# No timestamps: this is the format you paste into a document or hand to an LLM,
# and there timestamps are noise. Anyone who wants them uses SRT.
def _render_txt(segments: list[Segment]) -> str:
    return "\n".join(segment.text for segment in segments)


def _render_srt(segments: list[Segment]) -> str:
    blocks = [
        f"{segment.index}\n{_clock(segment.start, ',')} --> {_clock(segment.end, ',')}\n{segment.text}"
        for segment in segments
    ]
    return "\n\n".join(blocks)


def _render_vtt(segments: list[Segment]) -> str:
    blocks = [f"{_clock(segment.start, '.')} --> {_clock(segment.end, '.')}\n{segment.text}" for segment in segments]
    return "WEBVTT\n\n" + "\n\n".join(blocks)


# One segment as the JSON format writes it.
#
# Public because --serve answers with the same objects, and a second copy of
# these four keys is a second copy that can drift: a script reading both outputs
# would find `start` rounded in one and not in the other.
def segment_fields(segment: Segment) -> dict[str, int | float | str]:
    return {
        "index": segment.index,
        "start": round(segment.start, 3),
        "end": round(segment.end, 3),
        "text": segment.text,
    }


# A stable structure for anyone consuming sbobina from a script.
#
# The keys are these and they do not change: `text` with the whole transcript
# already joined (that is the most common use, and whoever reassembles it
# downstream gets the spacing wrong), and `segments` with the timings for those
# who need them.
def _render_json(segments: list[Segment]) -> str:
    payload = {
        "text": " ".join(segment.text for segment in segments),
        "segments": [segment_fields(segment) for segment in segments],
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


_RENDERERS: dict[str, Callable[[list[Segment]], str]] = {
    TXT: _render_txt,
    SRT: _render_srt,
    VTT: _render_vtt,
    JSON: _render_json,
}


def render(segments: list[Segment], output_format: str) -> str:
    renderer = _RENDERERS.get(output_format)
    if renderer is None:
        known = ", ".join(FORMATS)
        message = f"unknown format '{output_format}'; available: {known}"
        raise UnknownFormatError(message)
    return renderer(segments) + "\n"
