# Join complete public test utterances. Each variant keeps the same speech and its reference.
import argparse
import json
import wave
from collections.abc import Iterator
from pathlib import Path

import numpy as np

import audio
from audio import RATE


HALF_HOUR = 1800
# 20 dB under the recording.
QUIET_GAIN = 0.1
MIN_CLIPS = 2
ENDING_COUNT = 3


def utterances(directory: Path, language: str) -> Iterator[tuple[np.ndarray, str]]:
    for line in (directory / f"{language}.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        with audio.open_input(directory / row["clip"]) as stream, audio.decoding(stream) as source:
            yield np.concatenate(list(source.blocks())), row["text"]


def join(directory: Path, language: str, seconds: int) -> tuple[np.ndarray, str]:
    # Fill the requested duration exactly by spreading the remainder over the pauses.
    room = seconds * RATE
    clips, texts = [], []
    for clip, text in utterances(directory, language):
        if len(clip) + len(clips) * RATE // 2 > room:
            break
        room -= len(clip)
        clips.append(clip)
        texts.append(text)
    else:
        # A partial corpus runs out before the next sentence can exceed the budget.
        if room > len(clips) * RATE:
            message = "Use the full FLEURS test set for long streams"
            raise ValueError(message)
    if len(clips) < MIN_CLIPS:
        message = "Use the full FLEURS test set for long streams"
        raise ValueError(message)
    gap, extra = divmod(room, len(clips) - 1)
    result = np.zeros(seconds * RATE, dtype=np.int16)
    position = 0
    for i, clip in enumerate(clips):
        result[position : position + len(clip)] = clip
        position += len(clip) + gap + (i < extra)
    return result, " ".join(texts)


def noise(seconds: int, dbfs: int | None) -> np.ndarray:
    if dbfs is None:
        return np.zeros(seconds * RATE, dtype=np.int16)
    # Use the same noise prefix for every duration and level.
    white = np.random.default_rng(0).standard_normal(seconds * RATE)
    return np.rint(white * (32768 * 10 ** (dbfs / 20))).astype(np.int16)


def endings(directory: Path) -> Iterator[tuple[str, np.ndarray, str, str]]:
    # Put the only stretch of digital silence in the cut search right before the
    # last utterance. A single PCM step breaks zero-energy ties in the prefix.
    prefix, text = join(directory, "it_it", 313)
    search = prefix[280 * RATE :]
    search[search == 0] = 1
    gap = np.zeros(RATE, dtype=np.int16)
    count = 0
    for clip, last in utterances(directory, "it_it"):
        if 6 * RATE <= len(clip) <= 7 * RATE:
            yield f"it-end-{count}", np.concatenate((prefix, gap, clip)), f"{text} {last}", last
            count += 1
            if count == ENDING_COUNT:
                return
    message = "Missing the short Italian endings"
    raise ValueError(message)


def write(path: Path, speech: np.ndarray, tail: np.ndarray | None = None) -> None:
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        target.writeframesraw(speech.astype("<i2", copy=False).tobytes())
        if tail is not None:
            target.writeframesraw(tail.astype("<i2", copy=False).tobytes())


# Every sentence of a set, half a second apart, as recorded and 20 dB quieter.
def quiet(directory: Path, out: Path) -> None:
    refs = {}
    out.mkdir(parents=True, exist_ok=True)
    pause = np.zeros(RATE // 2, dtype=np.int16)
    for language in ("it_it", "en_us"):
        clips, texts = zip(*utterances(directory, language), strict=True)
        speech = np.concatenate([part for clip in clips for part in (clip, pause)])
        softened = np.rint(speech * QUIET_GAIN).astype(np.int16)
        for level, samples in (("raw", speech), ("quiet", softened)):
            name = f"{language}-{level}.wav"
            write(out / name, samples)
            refs[name] = {"text": " ".join(texts), "speech_s": speech.size / RATE}
    (out / "streams.json").write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare(directory: Path, out: Path, *, tails: bool) -> None:
    refs = {}
    out.mkdir(parents=True, exist_ok=True)
    for language in ("it_it", "en_us"):
        for seconds in (HALF_HOUR, 2 * HALF_HOUR):
            speech, text = join(directory, language, seconds)
            name = f"{language}-{seconds}.wav"
            write(out / name, speech)
            refs[name] = {"text": text, "speech_s": seconds}
            if tails and seconds == HALF_HOUR:
                for duration in (30, 60, 120):
                    for level in (None, -50, -40):
                        variant = f"{language}-tail-{duration}-{level or 'silent'}.wav"
                        write(out / variant, speech, noise(duration, level))
                        refs[variant] = refs[name]
    for name, speech, text, last in endings(directory):
        write(out / f"{name}.wav", speech)
        refs[f"{name}.wav"] = {"text": text, "ending": last}
    (out / "streams.json").write_text(json.dumps(refs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("full", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--tails", action="store_true")
    parser.add_argument("--quiet", action="store_true", help="Write the quiet speech files instead.")
    args = parser.parse_args()
    if args.quiet:
        quiet(args.full, args.out)
    else:
        prepare(args.full, args.out, tails=args.tails)


if __name__ == "__main__":
    main()
