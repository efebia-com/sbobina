# One line per long stream, including detections on the short last stretch.
import argparse
import json
import re
import sys
from pathlib import Path

import jiwer
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer


STRETCHES = 2
MIN_END_S = 2
MAX_END_S = 8


def repeating(words: list[str]) -> bool:
    # Four consecutive copies of a sequence of one to eight words.
    return any(
        words[i : i + 4 * size] == words[i : i + size] * 4
        for size in range(1, 9)
        for i in range(len(words) - 4 * size + 1)
    )


def metrics(row: dict, reference: dict) -> str:
    normalize = (
        EnglishTextNormalizer() if row["clip"].startswith("en") else BasicTextNormalizer(remove_diacritics=False)
    )
    target = normalize(re.sub(r"[()\[\]<>]", " ", reference["text"]))
    actual = normalize(re.sub(r"[()\[\]<>]", " ", row["text"]))
    wer = 100 * jiwer.wer(target, actual)
    cer = 100 * jiwer.cer(target, actual)
    seconds, load = row["seconds"], row["load_s"]
    warm, cold = (row["audio_s"] / elapsed for elapsed in (seconds, seconds + load))
    rss = row["rss"] / 1e9 if row["rss"] else 0
    peak = row["gpu"] / 1e9 if row["gpu"] else 0
    stats = f"{wer:.2f} {cer:.2f} {warm:.2f} {cold:.2f} {load:.2f} {rss:.2f} {peak:.2f}"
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
    end = jiwer.process_words(target, actual).alignments[0][-1]
    inserted = end.hyp_end_idx - end.hyp_start_idx if end.type == "insert" else 0
    return f"{stats} after={len(normalize(tail).split())} suffix={inserted}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("references", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    refs = json.loads(args.references.read_text(encoding="utf-8"))
    sys.stdout.write("Run WER CER warm_x with_load_x load_s RSS_GB MLX_GB details\n")
    for path in args.runs:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            sys.stdout.write(f"{path.stem} {metrics(row, refs[row['clip']])}\n")


if __name__ == "__main__":
    main()
