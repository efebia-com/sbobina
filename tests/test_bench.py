import argparse
import io
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from scripts.analyze import metrics, paired, repeating
from scripts.measure import Trace, inputs, measure, pending, request
from scripts.score import marker, read, recordings
from scripts.streams import join, noise, quiet

import audio
from models import Engine
from segments import Segment
from tests.sounds import tone, wav_bytes


def _samples(path: Path) -> np.ndarray:
    with audio.open_input(path) as stream, audio.decoding(stream) as source:
        return np.concatenate(list(source.blocks()))


@dataclass(frozen=True)
class _Detected:
    language: str
    language_probability: float = 1.0


def _decode(_samples: np.ndarray, language: str | None) -> tuple[list[Segment], _Detected]:
    return [Segment(1, 0.25, 30, "Speech.")], _Detected(language or "it")


def test_stdin_trace_observes_overruns_and_scores_the_session_output(monkeypatch: pytest.MonkeyPatch) -> None:
    engine = Engine("model", None, 1, 1, vad=True, level=True, decode=_decode)
    data = io.TextIOWrapper(io.BytesIO(wav_bytes(tone(1))))
    monkeypatch.setattr(sys, "stdin", data)
    row = measure(engine, audio.STDIN, "detect")
    assert row["language"] == "it"
    assert row["past"] == [(0.25, 30, 1, "Speech.")]
    assert row["segments"] == [(0.25, 1, "Speech.")]
    assert row["cuts"] == [1]
    assert row["text"] == "Speech."


def test_only_the_per_chunk_control_ignores_the_session_language() -> None:
    _, normal = Trace(_decode, "detect").probe(tone(1), "en")
    _, control = Trace(_decode, "per-chunk").probe(tone(1), "en")
    assert normal.language == "en"
    assert control.language == "it"


def test_resume_rejects_another_configuration_or_audio_with_the_same_name(tmp_path: Path) -> None:
    path = tmp_path / "it_it-000.wav"
    path.write_bytes(wav_bytes(tone(1)))
    args = argparse.Namespace(
        out=tmp_path / "run.jsonl",
        clips=[path],
        stdin=False,
        device="cpu",
        model="turbo",
        precision="int8",
        beam=1,
        batch=1,
        vad="vad",
        language="given",
    )
    row = {"request": request(args), "clip": path.name, "sha256": inputs(args)[path]}
    row["text"] = "test"
    args.out.write_text(json.dumps(row) + "\n")
    assert not pending(args)
    assert read(args.out, recordings(tmp_path, {path.name})) == {path.name: "test"}
    args.beam = 5
    with pytest.raises(ValueError, match="Different options"):
        pending(args)
    args.beam = 1
    path.write_bytes(wav_bytes(tone(2)))
    with pytest.raises(ValueError, match="different inputs"):
        pending(args)
    with pytest.raises(ValueError, match="Recording mismatch"):
        read(args.out, recordings(tmp_path, {path.name}))


def test_hums_keep_their_distinctions_and_extra_words_count() -> None:
    assert marker("Mm hmm.") == marker("MM-HMM")
    assert marker("Hm?") == marker("HMM")
    assert marker("MM") != marker("HMM")
    assert marker("yeah and") != marker("YEAH")
    assert marker("7.") != ""


def test_streams_preserve_whole_utterances_and_use_matched_noise(tmp_path: Path) -> None:
    clip = tmp_path / "tiny.wav"
    clip.write_bytes(wav_bytes(tone(1)))
    row = json.dumps({"clip": clip.name, "text": "test"})
    (tmp_path / "it_it.jsonl").write_text((row + "\n") * 4)
    samples, text = join(tmp_path, "it_it", 4)
    assert text == "test test test"
    np.testing.assert_array_equal(samples[: audio.RATE], tone(1))
    np.testing.assert_array_equal(samples[-audio.RATE :], tone(1))
    np.testing.assert_array_equal(noise(1, -40), noise(2, -40)[: audio.RATE])


def test_the_quiet_copy_is_the_same_speech_twenty_decibels_down(tmp_path: Path) -> None:
    for language in ("it_it", "en_us"):
        (tmp_path / f"{language}.wav").write_bytes(wav_bytes(tone(1)))
        row = json.dumps({"clip": f"{language}.wav", "text": language})
        (tmp_path / f"{language}.jsonl").write_text((row + "\n") * 2)

    quiet(tmp_path, tmp_path / "out")

    refs = json.loads((tmp_path / "out" / "streams.json").read_text())
    assert refs["en_us-quiet.wav"] == {"text": "en_us en_us", "speech_s": 3.0}
    loud, soft = (_samples(tmp_path / "out" / f"it_it-{level}.wav") for level in ("raw", "quiet"))
    np.testing.assert_allclose(soft, loud * 0.1, atol=0.5)


def test_trailing_words_can_cross_the_boundary_or_start_in_the_tail() -> None:
    row = {
        "clip": "it_it-1800.wav",
        "text": "uno due tre quattro",
        "seconds": 2,
        "load_s": 1,
        "audio_s": 6,
        "rss": 0,
        "gpu": None,
        "segments": [(0, 3, "uno due tre"), (3, 5, "quattro")],
    }
    reference = {"text": "uno due", "speech_s": 2}
    assert "after=1 suffix=2" in metrics(row, reference)
    assert repeating(["uno", "due"] * 4)
    assert not repeating(["uno", "due"] * 3)


def _stream(path: Path, clip: str, text: str) -> Path:
    path.write_text(json.dumps({"clip": clip, "text": text}) + "\n")
    return path


def test_long_streams_are_compared_sentence_by_sentence_and_skipped_passages_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    said = ["uno due tre quattro cinque", "sei sette otto nove dieci", "undici dodici tredici"]
    english = ["red green blue", "black white pink"]
    references = {}
    for language, sentences in (("it_it", said), ("en_us", english)):
        (tmp_path / f"{language}.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in sentences))
        references[f"{language}-3600.wav"] = {"text": " ".join(sentences)}
    streams = tmp_path / "streams.json"
    streams.write_text(json.dumps(references))
    base_it = _stream(tmp_path / "base.it.jsonl", "it_it-3600.wav", " ".join(said))
    base_en = _stream(tmp_path / "base.en.jsonl", "en_us-3600.wav", " ".join(english))
    skipping = _stream(tmp_path / "skip.it.jsonl", "it_it-3600.wav", said[2])
    other_en = _stream(tmp_path / "skip.en.jsonl", "en_us-3600.wav", "red green glue black white pink")

    paired(streams, tmp_path, [base_it, base_en, skipping, other_en])

    _header, base, candidate = capsys.readouterr().out.splitlines()
    assert base.split() == ["base.it", "0.00/0.00", "0.00", "+0.00", "[+0.00,", "+0.00]", "0"]
    # Ten words in a row left out of 13 in Italian, one word wrong of 6 in English.
    assert candidate.split()[1:4] == ["76.92/16.67", "46.79", "+46.79"]
    assert candidate.split()[-1] == "10"
    with pytest.raises(ValueError, match="en_us"):
        paired(streams, tmp_path, [base_en, base_it])
