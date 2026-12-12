# Measure the installed session. Observe raw overruns without changing its text or timing.
import argparse
import hashlib
import json
import sys
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

import audio
import lock
import machine
import models
import session
from segments import CutShort, Decode, Heard, Spoken


if sys.platform != "win32":
    import resource


@dataclass
class Trace:
    decode: Decode
    mode: str
    chunks: list[str] = field(default_factory=list)
    past: list[tuple[float, float, float, str]] = field(default_factory=list)

    def probe(self, samples: np.ndarray, language: str | None) -> tuple[Iterator[Spoken | CutShort], Heard]:
        spoken, heard = self.decode(samples, None if self.mode == "per-chunk" else language)
        self.chunks.append(heard.language)
        length = len(samples) / audio.RATE

        def listen() -> Iterator[Spoken | CutShort]:
            for segment in spoken:
                if not isinstance(segment, CutShort) and segment.end > length + 1e-6:
                    self.past.append((float(segment.start), float(segment.end), length, segment.text.strip()))
                yield segment

        return listen(), heard


def measure(engine: models.Engine, path: Path, mode: str) -> dict[str, object]:
    trace = Trace(engine.decode, mode)
    traced = replace(engine, decode=trace.probe)
    language = path.name[:2] if mode == "given" else None
    segments, cuts = [], []
    started = time.monotonic()
    with audio.open_input(path) as stream, audio.decoding(stream) as source:
        for event in session.transcribe(traced, source, language):
            match event:
                case session.Decoded():
                    segment = event.segment
                    segments.append((segment.start, segment.end, segment.text))
                case session.Advanced():
                    cuts.append(event.done_s)
                case session.Finished():
                    return {
                        **asdict(event),
                        "seconds": time.monotonic() - started,
                        "cuts": cuts,
                        "past": trace.past,
                        "chunks": trace.chunks,
                        "segments": segments,
                        "text": " ".join(s[2] for s in segments),
                    }
                case session.Skipped() | CutShort() | session.Discarded():
                    raise RuntimeError(str(event))
    message = "Session ended without a result"
    raise RuntimeError(message)


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("device", choices=["cpu", "cuda", "mlx"])
    parser.add_argument("model")
    parser.add_argument("precision")
    parser.add_argument("beam", type=int)
    parser.add_argument("batch", type=int)
    parser.add_argument("vad", choices=["vad", "no-vad"])
    parser.add_argument("out", type=Path)
    parser.add_argument("clips", nargs="+", type=Path)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--language", choices=["given", "detect", "per-chunk"], default="given")
    parser.add_argument("--stop-after", type=int, help="Release the device after this many seconds, between clips.")
    parser.add_argument("--stdin", action="store_true", help="Read one stream from stdin. Use its clip name as the ID.")
    args = parser.parse_args()
    if args.stdin and (len(args.clips) != 1 or args.language == "given"):
        parser.error("--stdin needs one clip name and --language detect or per-chunk")
    return args


def inputs(args: argparse.Namespace) -> dict[Path, str | None]:
    clips = {path.name: path for path in args.clips}
    if len(clips) != len(args.clips):
        message = "Use distinct clip names"
        raise ValueError(message)
    if args.stdin:
        return {args.clips[0]: None}
    result = {}
    for path in args.clips:
        with path.open("rb") as stream:
            result[path] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def pending(args: argparse.Namespace) -> dict[Path, str | None]:
    todo = inputs(args)
    if not args.out.exists():
        return todo
    # Pilot and full sets share filenames but can have different recordings at each position.
    paths = {path.name: path for path in todo}
    for line in args.out.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        path = paths.get(row["clip"])
        if args.stdin or path not in todo or todo.pop(path) != row["sha256"]:
            message = f"Cannot resume {args.out} with different inputs, duplicates or stdin"
            raise ValueError(message)
        if row["request"] != request(args):
            message = f"Different options in {args.out}"
            raise ValueError(message)
    return todo


def request(args: argparse.Namespace) -> list[str | int]:
    return [args.device, args.model, args.precision, args.beam, args.batch, args.vad, args.language]


def memory(device: str) -> dict[str, int | None]:
    rss = None
    if sys.platform != "win32":
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    peak = sys.modules["mlx.core"].get_peak_memory() if device == "mlx" else None
    return {"rss": rss, "gpu": peak}


def waiting(seconds: float) -> None:
    sys.stderr.write(f"Waiting {seconds:.0f} s\n")


def main() -> None:
    args = arguments()
    todo = pending(args)
    if not todo:
        return
    if args.lock:
        lock.take(args.lock, waiting)
    backend = machine.resolve(args.device, args.precision)
    options = models.Options(model=args.model, beam_size=args.beam, batch_size=args.batch, vad=args.vad == "vad")
    started = time.monotonic()
    engine = models.load(options, backend)
    meta = {
        "request": request(args),
        "repo": engine.repo,
        "rev": engine.revision,
        "load_s": time.monotonic() - started,
        "device": backend.device,
        "precision": backend.compute_type,
        "beam": engine.beam_size,
        "batch": engine.batch_size,
        "vad": engine.vad,
        "level": engine.level,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as handle:
        for path, digest in todo.items():
            row = measure(engine, audio.STDIN if args.stdin else path, args.language)
            record = {**row, **meta, **memory(backend.device), "clip": path.name, "sha256": digest}
            handle.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
            handle.flush()
            if args.stop_after and time.monotonic() - started >= args.stop_after:
                break


if __name__ == "__main__":
    main()
