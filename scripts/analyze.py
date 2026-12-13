# One line per long stream, including detections on the short last stretch. With --sentences,
# paired intervals between candidates over the sentences the long streams are made of.
import argparse
import json
import re
import sys
from pathlib import Path

import jiwer
import numpy as np
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer

from scripts.score import LANGUAGES, bootstrap, rate


STRETCHES = 2
MIN_END_S = 2
MAX_END_S = 8
# Reference words in a row with nothing aligned to them: a passage skipped, not words misheard.
HOLE_WORDS = 8


def normalizer(clip: str) -> EnglishTextNormalizer | BasicTextNormalizer:
    return EnglishTextNormalizer() if clip.startswith("en") else BasicTextNormalizer(remove_diacritics=False)


def clean(text: str) -> str:
    # Whisper's normalizers remove the words inside brackets. Keep the spoken words.
    return re.sub(r"[()\[\]<>]", " ", text)


# The reference words lost in holes.
def holes(alignment: list[jiwer.AlignmentChunk]) -> int:
    lengths = (chunk.ref_end_idx - chunk.ref_start_idx for chunk in alignment if chunk.type == "delete")
    return sum(length for length in lengths if length >= HOLE_WORDS)


def repeating(words: list[str]) -> bool:
    # Four consecutive copies of a sequence of one to eight words.
    return any(
        words[i : i + 4 * size] == words[i : i + size] * 4
        for size in range(1, 9)
        for i in range(len(words) - 4 * size + 1)
    )


def metrics(row: dict, reference: dict) -> str:
    normalize = normalizer(row["clip"])
    target = normalize(clean(reference["text"]))
    actual = normalize(clean(row["text"]))
    words = jiwer.process_words(target, actual)
    wer = 100 * words.wer
    cer = 100 * jiwer.cer(target, actual)
    seconds, load = row["seconds"], row["load_s"]
    warm, cold = (row["audio_s"] / elapsed for elapsed in (seconds, seconds + load))
    rss = row["rss"] / 1e9 if row["rss"] else 0
    peak = row["gpu"] / 1e9 if row["gpu"] else 0
    stats = f"{wer:.2f} {cer:.2f} {warm:.2f} {cold:.2f} {load:.2f} {rss:.2f} {peak:.2f}"
    stats = f"{stats} holes={holes(words.alignments[0])}"
    if "ending" in reference:
        lengths = row["cuts"]
        if len(lengths) != STRETCHES or not MIN_END_S <= lengths[-1] - lengths[-2] <= MAX_END_S:
            message = "Expected a short final stretch"
            raise ValueError(message)
        last = " ".join(text for start, _, text in row["segments"] if start >= lengths[-2])
        result = normalize(last)
        error = 100 * jiwer.wer(normalize(reference["ending"]), result)
        return f"{stats} end={error:.2f} languages={row['chunks']} loop={repeating(result.split())}"
    # A timestamp can cross the boundary. Report the text alignment separately.
    tail = " ".join(text for start, _, text in row["segments"] if start >= reference["speech_s"])
    end = words.alignments[0][-1]
    inserted = end.hyp_end_idx - end.hyp_start_idx if end.type == "insert" else 0
    return f"{stats} after={len(normalize(tail).split())} suffix={inserted}"


# The sentences a stream's reference was joined from: the first of the set, in order.
def sentences(directory: Path, language: str, reference: str) -> list[str]:
    lines = (directory / f"{language}.jsonl").read_text(encoding="utf-8").splitlines()
    texts = [json.loads(line)["text"] for line in lines]
    for count in range(1, len(texts) + 1):
        if " ".join(texts[:count]) == reference:
            return texts[:count]
    message = f"The {language} sentences of {directory} do not make this stream"
    raise ValueError(message)


# Errors and reference words of each sentence, from one alignment of the whole stream, and the
# words lost in holes. An insertion goes to the sentence of the reference word before it.
def sentence_errors(parts: list[str], hypothesis: str, language: str) -> tuple[np.ndarray, int]:
    normalize = normalizer(language)
    normalized = [normalize(clean(part)) for part in parts]
    owner = [i for i, part in enumerate(normalized) for _ in part.split()]
    result = jiwer.process_words(" ".join(part for part in normalized if part), normalize(clean(hypothesis)))
    table = np.zeros((len(parts), 2), dtype=int)
    np.add.at(table[:, 1], owner, 1)
    for chunk in result.alignments[0]:
        if chunk.type in ("substitute", "delete"):
            np.add.at(table[:, 0], owner[chunk.ref_start_idx : chunk.ref_end_idx], 1)
        elif chunk.type == "insert":
            table[owner[max(chunk.ref_start_idx - 1, 0)], 0] += chunk.hyp_end_idx - chunk.hyp_start_idx
    return table, holes(result.alignments[0])


def stream_row(path: Path, language: str) -> dict:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != 1 or not rows[0]["clip"].startswith(f"{language}-"):
        message = f"{path} must hold one {language} stream: give each candidate its it_it run, then its en_us run"
        raise ValueError(message)
    return rows[0]


# The runs come in pairs, one per language, and the first pair is the baseline.
def paired(streams: Path, directory: Path, runs: list[Path]) -> None:
    if len(runs) % len(LANGUAGES):
        message = "Give each candidate its it_it run, then its en_us run"
        raise ValueError(message)
    refs = json.loads(streams.read_text(encoding="utf-8"))
    baseline, clips = None, None
    sys.stdout.write("Run  WER(it/en)  macro WER  difference  95% CI  words in holes\n")
    for pair in zip(runs[::2], runs[1::2], strict=True):
        rows = [stream_row(path, language) for path, language in zip(pair, LANGUAGES, strict=True)]
        if clips not in (None, [row["clip"] for row in rows]):
            message = f"{pair[0]} is of other streams than the first pair"
            raise ValueError(message)
        clips = [row["clip"] for row in rows]
        rng = np.random.default_rng(0)
        wers, draws, lost = [], [], 0
        for row, language in zip(rows, LANGUAGES, strict=True):
            parts = sentences(directory, language, refs[row["clip"]]["text"])
            table, skipped = sentence_errors(parts, row["text"], language)
            wers.append(rate(table))
            draws.append(bootstrap(table, rng))
            lost += skipped
        macro, sample = sum(wers) / len(wers), sum(draws) / len(draws)
        if baseline is None:
            baseline = macro, sample
        low, high = np.percentile(sample - baseline[1], [2.5, 97.5])
        sys.stdout.write(
            f"{pair[0].stem}  {wers[0]:.2f}/{wers[1]:.2f}  {macro:.2f}  {macro - baseline[0]:+.2f}  "
            f"[{low:+.2f}, {high:+.2f}]  {lost}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("references", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--sentences", type=Path, help="The full set the streams were joined from: pair the runs.")
    args = parser.parse_args()
    if args.sentences:
        paired(args.references, args.sentences, args.runs)
        return
    refs = json.loads(args.references.read_text(encoding="utf-8"))
    sys.stdout.write("Run WER CER warm_x with_load_x load_s RSS_GB MLX_GB details\n")
    for path in args.runs:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            sys.stdout.write(f"{path.stem} {metrics(row, refs[row['clip']])}\n")


if __name__ == "__main__":
    main()
