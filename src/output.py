# Where a transcript goes: stdout, or a file written whole or not at all.

import io
import sys
from pathlib import Path

from audio import STDIN


# Write to stdout instead of a file: handy for `sbobina x.m4a -o - | pbcopy`.
STDOUT = "-"


# None means stdout, which is also where audio read from stdin goes: it has no name to
# derive one from.
def destination(audio: Path, output: str | None, output_format: str) -> Path | None:
    if output == STDOUT or (output is None and audio == STDIN):
        return None
    if output:
        return Path(output)
    return audio.with_suffix(f".{output_format}")


def write(text: str, destination: Path | None) -> None:
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Written beside the destination and then moved onto it, because
        # `write_text` opens in "w" and truncates before the first byte. A failure
        # halfway through used to leave, in place of the previous transcript, a
        # file of arbitrary length that looks like a valid one: measured on a full
        # tmpfs, `OSError: [Errno 122] Disk quota exceeded` left a 0-byte output
        # sitting where the good transcript had been. `os.replace` is atomic on
        # the same filesystem, Windows included, so the destination ends up either
        # the old file or the whole new one — which is also why the temporary is a
        # sibling instead of something under the system temp dir: across
        # filesystems the move stops being a rename and becomes a copy.
        temporary = destination.with_name(f"{destination.name}.partial")
        try:
            temporary.write_text(text, encoding="utf-8")
            temporary.replace(destination)
        except OSError:
            # The half-written file is worth removing on the way out: on the
            # disk-full path it is holding the very space a retry needs, and
            # otherwise it stays next to the transcript the user still has,
            # looking plausible enough to be mistaken for the output.
            temporary.unlink(missing_ok=True)
            raise
        return

    # Windows falls back to the ANSI code page for stdout as soon as it is
    # redirected, so a transcript holding anything outside cp1252 dies with
    # UnicodeEncodeError exactly when it is being piped somewhere — the one case
    # where the user cannot see the traceback scroll past. Files already go out as
    # UTF-8; this makes the pipe agree with them. Guarded by isinstance because
    # under pytest, and under any other capture, stdout is not a TextIOWrapper.
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.stdout.write(text)
    # Flushed here rather than left to interpreter shutdown. click already handles
    # EPIPE (core.py:1571): it installs a _PacifyFlushWrapper and exits 1 — but
    # only for an error raised while the command is still running. With stdout
    # buffered, which is what it is as soon as it is a pipe, the write above
    # raises nothing, click returns satisfied, and the closing flush explodes
    # where nothing protects it any more: "Exception ignored while flushing
    # sys.stdout" and exit 120, after the `done` line has already been printed.
    # The threshold is not the 8 KB stdio buffer but the kernel's 64 KB pipe
    # buffer, and a real meeting transcript sits below it — so
    # `sbobina x.m4a -o - | head` claimed success and delivered nothing at all.
    sys.stdout.flush()
