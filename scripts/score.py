# Error rates over distinct sentences and paired differences from the first run.
import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import jiwer
import numpy as np
from whisper_normalizer.basic import BasicTextNormalizer
from whisper_normalizer.english import EnglishTextNormalizer


LANGUAGES = ("it_it", "en_us")
DRAWS = 10_000


@dataclass(frozen=True)
class Scores:
    wer: float
    cer: float
    basic_wer: float
    draws: np.ndarray


def read(path: Path, inputs: dict[str, str] | None = None) -> dict[str, str]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    result = {row["clip"]: row["text"] for row in rows}
    if len(result) != len(rows):
        message = f"Duplicate clip in {path}"
        raise ValueError(message)
    if inputs is not None:
        for row in rows:
            if row["sha256"] != inputs.get(row["clip"]):
                message = f"Recording mismatch for {row['clip']} in {path}"
                raise ValueError(message)
    return result


def recordings(directory: Path, keys: set[str]) -> dict[str, str]:
    result = {}
    for key in keys:
        with (directory / key).open("rb") as stream:
            result[key] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def marker(text: str) -> str:
    # One labelled turn per clip. Treat "mm hmm" and "mm-hmm" alike, and allow
    # different lengths of a hum. Preserve other words and digits as errors.
    return re.sub("m+", "m", "".join(re.findall(r"[^\W_]", text.casefold())))


def turns(directory: Path, runs: list[Path]) -> None:
    refs = read(directory / "ami.jsonl")
    inputs = recordings(directory, set(refs))
    sys.stdout.write("Run  mic  MM  HMM  MM-HMM  YEAH  correct  empty  other  thank-you\n")
    for run in runs:
        texts = read(run, inputs)
        if texts.keys() != refs.keys():
            message = f"{run} must contain exactly the {len(refs)} AMI turns"
            raise ValueError(message)
        for mic in ("ihm", "sdm"):
            pairs = [(ref, marker(texts[key])) for key, ref in refs.items() if key.startswith(f"en-{mic}-")]
            hits = [
                sum(ref == name and marker(ref) == said for ref, said in pairs)
                for name in ("MM", "HMM", "MM-HMM", "YEAH")
            ]
            empty = sum(not said for _, said in pairs)
            thanks = sum(said == "thankyou" for _, said in pairs)
            scores = "  ".join(map(str, hits))
            sys.stdout.write(
                f"{run.stem}  {mic}  {scores}  {sum(hits)}/{len(pairs)}  {empty}  "
                f"{len(pairs) - sum(hits) - empty}  {thanks}\n"
            )


def error_counts(result: jiwer.WordOutput | jiwer.CharacterOutput) -> tuple[int, int]:
    return (
        result.substitutions + result.deletions + result.insertions,
        result.substitutions + result.deletions + result.hits,
    )


def rate(counts: np.ndarray) -> float:
    return float(100 * counts[:, 0].sum() / counts[:, 1].sum())


def bootstrap(counts: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    # Each candidate uses exactly the same indices. Resample sentences within a language.
    indices = rng.integers(len(counts), size=(DRAWS, len(counts)))
    return 100 * counts[indices, 0].sum(axis=1) / counts[indices, 1].sum(axis=1)


def scores(refs: dict[str, str], texts: dict[str, str], language: str, rng: np.random.Generator) -> Scores:
    basic = BasicTextNormalizer(remove_diacritics=False)
    normalizer = EnglishTextNormalizer() if language == "en_us" else basic
    words, chars, plain = [], [], []
    for key, reference in refs.items():
        # Whisper's normalizers remove the words inside brackets. Keep the spoken words.
        raw = re.sub(r"[()\[\]<>]", " ", reference)
        guess = re.sub(r"[()\[\]<>]", " ", texts[key])
        target, actual = normalizer(raw), normalizer(guess)
        words.append(error_counts(jiwer.process_words(target, actual)))
        chars.append(error_counts(jiwer.process_characters(target, actual)))
        plain.append(error_counts(jiwer.process_words(basic(raw), basic(guess))))
    counts = np.asarray(words)
    return Scores(rate(counts), rate(np.asarray(chars)), rate(np.asarray(plain)), bootstrap(counts, rng))


def report(directory: Path, runs: list[Path]) -> None:
    refs = {lang: read(directory / f"{lang}.jsonl") for lang in LANGUAGES}
    expected = set().union(*(table.keys() for table in refs.values()))
    inputs = recordings(directory, expected)
    baseline = None
    sys.stdout.write("Run  WER(it/en)  CER(it/en)  basic WER(it/en)  macro WER  difference  95% CI\n")
    for run in runs:
        texts = read(run, inputs)
        if texts.keys() != expected:
            message = f"{run} must contain exactly the {len(expected)} reference clips"
            raise ValueError(message)
        rng = np.random.default_rng(0)
        it, en = (scores(refs[lang], texts, lang, rng) for lang in LANGUAGES)
        macro = (it.wer + en.wer) / 2
        draws = (it.draws + en.draws) / 2
        if baseline is None:
            baseline = macro, draws
        low, high = np.percentile(draws - baseline[1], [2.5, 97.5])
        sys.stdout.write(
            f"{run.stem}  {it.wer:.2f}/{en.wer:.2f}  {it.cer:.2f}/{en.cer:.2f}  "
            f"{it.basic_wer:.2f}/{en.basic_wer:.2f}  {macro:.2f}  "
            f"{macro - baseline[0]:+.2f}  [{low:+.2f}, {high:+.2f}]\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("references", type=Path)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--ami", action="store_true", help="Score the isolated AMI turns.")
    args = parser.parse_args()
    if args.ami:
        turns(args.references, args.runs)
    else:
        report(args.references, args.runs)


if __name__ == "__main__":
    main()
