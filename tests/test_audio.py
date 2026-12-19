import io
from pathlib import Path
from typing import BinaryIO

import av
import numpy as np
import pytest
from faster_whisper.audio import decode_audio

from audio import RATE, Chunker, decoding, open_input, quietest, silent
from errors import BadAudioError, NoAudioStreamError
from tests.sounds import damaged, encoded, hollow_aac, matroska_bytes, silence, tone, wav_bytes, write_wav


# Ten seconds damaged in the middle: what is left of them, and where the damage is.
_TEN_S, _MOST_OF_TEN_S = 10.0, 8.0
_BEFORE_THE_DAMAGE_S, _AFTER_THE_DAMAGE_S = 4.0, 6.0
# The quiet stretch the chunker has to find.
_QUIET_FROM_S, _QUIET_TO_S = 9.5, 10.0


# A stream that can only be read, which is what a pipe is: it says it cannot seek.
class _Pipe(io.BytesIO):
    def seekable(self) -> bool:
        return False


def _decoded(stream: BinaryIO) -> np.ndarray:
    with decoding(stream) as source:
        return np.concatenate(list(source.blocks()))


def test_matroska_on_a_pipe_is_decoded_to_the_last_sample() -> None:
    samples = tone(3.0)
    decoded = _decoded(_Pipe(matroska_bytes(samples)))
    assert np.array_equal(decoded, samples)


def test_matroska_at_another_rate_comes_out_at_sixteen_thousand() -> None:
    decoded = _decoded(_Pipe(matroska_bytes(tone(2.0, rate=48000), rate=48000)))
    assert abs(decoded.size - 2 * RATE) <= 1


# The defaults did not change when faster-whisper's own decoding was replaced: the model is
# handed the very same samples.
def test_a_file_decodes_to_the_samples_faster_whisper_would_have_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # faster-whisper 1.2.1 passes `metadata_errors`, which PyAV no longer takes.
    opening = av.open
    monkeypatch.setattr(av, "open", lambda path, mode, **_dropped: opening(path, mode=mode))
    stereo = np.stack([tone(5.0, rate=44100), tone(5.0, rate=44100) // 3], axis=1)
    path = tmp_path / "stereo.wav"
    path.write_bytes(wav_bytes(stereo, rate=44100, channels=2))

    with open_input(path) as stream:
        ours = _decoded(stream)

    assert np.array_equal(ours.astype(np.float32) / 32768.0, decode_audio(str(path), sampling_rate=RATE))


# Tags written in another encoding, as older recorders do, must not cost the file.
def test_tags_that_are_not_utf8_do_not_stop_the_decoding() -> None:
    title = "TITLE-TO-SPOIL"
    data = matroska_bytes(tone(1), title=title).replace(
        title.encode(), title.replace("TITLE", "T\xe0t\xe8").encode("latin-1")
    )

    assert _decoded(_Pipe(data)).size == RATE


def test_bytes_that_are_no_container_are_bad_audio_and_the_message_names_no_file(tmp_path: Path) -> None:
    path = tmp_path / "private-name.m4a"
    path.write_bytes(b"not audio at all\n" * 50)

    with open_input(path) as stream, pytest.raises(BadAudioError) as raised, decoding(stream):
        pass

    assert "Invalid data" in str(raised.value)
    assert "private-name" not in str(raised.value.__cause__)


def test_a_file_that_cannot_be_opened_says_why_and_the_error_names_no_file(tmp_path: Path) -> None:
    missing = tmp_path / "private-name.m4a"

    with pytest.raises(BadAudioError) as raised, open_input(missing):
        pass

    assert str(raised.value) == "No such file or directory"
    # Raised from None: nothing behind it holds the path either.
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__


def test_a_container_without_audio_is_said_to_have_none() -> None:
    subtitles = io.BytesIO(b"1\n00:00:00,000 --> 00:00:01,000\nhello\n")
    with pytest.raises(NoAudioStreamError), decoding(subtitles):
        pass


def _read(data: bytes) -> tuple[float, int, float]:
    with decoding(io.BytesIO(data)) as source:
        seconds = sum(block.size for block in source.blocks()) / RATE
    return seconds, source.skipped, source.skipped_at_s


@pytest.mark.parametrize(("codec", "container"), [("aac", "adts"), ("mp3", "mp3")])
def test_a_corrupt_packet_costs_that_packet_and_is_counted(codec: str, container: str) -> None:
    seconds, skipped, at_s = _read(damaged(encoded(tone(10), codec, container)))

    # The audio goes on past the damage, a tenth of the file in the middle of it.
    assert _MOST_OF_TEN_S < seconds < _TEN_S
    assert skipped >= 1
    assert _BEFORE_THE_DAMAGE_S < at_s < _AFTER_THE_DAMAGE_S


def test_a_demuxer_that_gives_up_ends_the_audio_where_it_is() -> None:
    seconds, skipped, _at_s = _read(damaged(encoded(tone(10), "aac", "matroska")))

    assert _BEFORE_THE_DAMAGE_S < seconds < _AFTER_THE_DAMAGE_S
    assert skipped >= 1


def test_audio_of_which_nothing_can_be_decoded_is_bad_audio_and_not_silence() -> None:
    with pytest.raises(BadAudioError, match="no audio in it could be decoded"):
        _read(hollow_aac(tone(3)))


def test_the_cut_falls_in_the_quietest_quarter_second() -> None:
    audio = tone(10.0)
    audio[int(6.0 * RATE) : int(6.5 * RATE)] = 0

    assert 6.0 * RATE < quietest(audio, 4.0, 8.0) < 6.5 * RATE
    # The same of floats, as a model gets them: none of them is taken for zero.
    assert 6.0 * RATE < quietest(audio.astype(np.float32) / 32768, 4.0, 8.0) < 6.5 * RATE


def test_silence_is_told_from_speech_quarter_second_by_quarter_second() -> None:
    assert silent(silence(3.0) / 32768)
    assert silent((silence(3.0) + 20) / 32768)
    assert not silent(np.concatenate([silence(3.0), tone(0.25)]) / 32768)


def test_chunks_are_cut_at_the_quiet_moment_and_put_together_are_the_whole_audio() -> None:
    audio = tone(20.0)
    audio[int(_QUIET_FROM_S * RATE) : int(_QUIET_TO_S * RATE)] = 0
    chunker = Chunker(target_s=8.0, margin_s=3.0)

    chunks = [chunk for start in range(0, audio.size, 1000) for chunk in chunker.feed(audio[start : start + 1000])]
    chunks += chunker.finish()

    assert _QUIET_FROM_S < chunks[0].seconds < _QUIET_TO_S
    assert [chunk.start_s for chunk in chunks] == [sum(c.seconds for c in chunks[:i]) for i in range(len(chunks))]
    assert np.array_equal(np.concatenate([chunk.samples for chunk in chunks]), audio)


def test_a_rest_of_less_than_half_a_second_is_not_a_chunk() -> None:
    chunker = Chunker()
    assert chunker.feed(tone(0.4)) == []
    assert chunker.finish() == []


def test_a_file_shorter_than_the_target_and_its_margin_stays_whole(tmp_path: Path) -> None:
    chunker = Chunker(target_s=8.0, margin_s=3.0)
    with open_input(write_wav(tmp_path / "a.wav", tone(10.5))) as stream, decoding(stream) as source:
        chunks = [chunk for block in source.blocks() for chunk in chunker.feed(block)]
    assert chunks == []
    assert [chunk.seconds for chunk in chunker.finish()] == [10.5]
