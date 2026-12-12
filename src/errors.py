# The failures a caller is told about by name: each class carries the code that `-f jsonl`
# writes on its error line.


class SbobinaError(Exception):
    code = "internal"


class BadAudioError(SbobinaError):
    code = "bad_audio"


class NoAudioStreamError(SbobinaError):
    code = "no_audio_stream"


class ModelUnavailableError(SbobinaError):
    code = "model_unavailable"


class UnknownModelError(ModelUnavailableError):
    pass


class UnsupportedOptionError(SbobinaError):
    code = "unsupported_option"


class UnsupportedComputeTypeError(UnsupportedOptionError):
    pass


class DeviceUnavailableError(SbobinaError):
    code = "device_unavailable"


class LockUnavailableError(SbobinaError):
    code = "lock_unavailable"


# What the message of an exhausted memory looks like: CTranslate2's CUDA allocator, Metal's.
_OUT_OF_MEMORY = ("out of memory", "outofmemory", "insufficient memory", "metal::malloc")


# A one-line cause the user can act on.
#
# PyAV's exceptions stringify to the file name alone: `str()` on the
# InvalidDataError raised for something ffmpeg cannot parse hands back the name
# and nothing else. The actual sentence ("Invalid data found when processing
# input") lives in `strerror`, which OSError-shaped exceptions carry and plain
# ones do not.
def reason(exc: BaseException) -> str:
    strerror = getattr(exc, "strerror", None)
    cause = str(strerror) if strerror else str(exc)
    return " ".join(cause.split()) or type(exc).__name__


def code_of(exc: BaseException) -> str:
    text = str(exc).lower()
    # A guess from the text: neither CTranslate2 nor Metal has an exception type of its own for it.
    if isinstance(exc, MemoryError) or any(sign in text for sign in _OUT_OF_MEMORY):
        return "out_of_memory"
    return exc.code if isinstance(exc, SbobinaError) else "internal"
