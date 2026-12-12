# structlog, file only.
#
# No console handler: the user reads rich's output, and mixing log lines into it
# would make both unreadable. When someone says "it doesn't work", this file is
# what they get asked to attach — which is why device, compute type and GPU name
# end up in it, being the first thing to check on hardware we cannot inspect.

import logging
import os
import sys
import traceback
from collections.abc import Iterator
from logging.handlers import RotatingFileHandler
from pathlib import Path

import structlog


LOG_FILE = "sbobina.log"

log = structlog.get_logger()


# The files an exception, or one behind it, names.
def _file_names(exc: BaseException) -> Iterator[object]:
    pending, seen = [exc], set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        for attribute in ("filename", "filename2"):
            name = getattr(current, attribute, None)
            if name is not None:
                yield name
        pending.extend(link for link in (current.__cause__, current.__context__) if link is not None)


# The traceback of the event's exception, without the file names in it: an OSError names
# the file it failed on, and the names of somebody's recordings and transcripts are theirs.
def _traceback_without_file_names(
    _logger: object, _method: str, event: structlog.typing.EventDict
) -> structlog.typing.EventDict:
    exc_info = event.pop("exc_info", None)
    if not exc_info:
        return event
    if isinstance(exc_info, BaseException):
        exc = exc_info
    else:
        exc = exc_info[1] if isinstance(exc_info, tuple) else sys.exception()
    if exc is None:
        return event
    text = "".join(traceback.format_exception(exc)).rstrip()
    for name in _file_names(exc):
        text = text.replace(repr(name), "'<path>'")
    event["exception"] = text
    return event


def setup_logging(log_dir: Path) -> None:
    log_dir.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(log_dir / LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(
            # What the libraries log through the standard logging goes the same way.
            foreign_pre_chain=[_traceback_without_file_names],
            processor=structlog.dev.ConsoleRenderer(colors=False),
        )
    )
    root = logging.getLogger()
    root.addHandler(handler)
    root.setLevel(logging.INFO)

    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.processors.TimeStamper(fmt="%Y-%m-%d %H:%M:%S"),
            structlog.processors.StackInfoRenderer(),
            _traceback_without_file_names,
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.stdlib.BoundLogger,
        cache_logger_on_first_use=True,
    )
    structlog.contextvars.bind_contextvars(pid=os.getpid())
