# Recreate the public test clips without executing dataset code.
import argparse
import io
import json
import re
import wave
from collections.abc import Iterator
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from audio import RATE


FLEURS = "d5f215a493cfee7cb1c6cf53fca907904cd02f61"
AMI = "0c2aaba73353af9145afbdea75badca51196ef12"
LANGUAGES = ("it_it", "en_us")
MARKERS = ("MM", "HMM", "MM-HMM", "YEAH")


def shard(dataset: str, config: str, revision: str) -> Path:
    return Path(hf_hub_download(dataset, f"{config}/test/0000.parquet", repo_type="dataset", revision=revision))


def clips(path: Path, positions: set[int]) -> Iterator[tuple[int, bytes]]:
    with pq.ParquetFile(path) as source:
        offset = 0
        for batch in source.iter_batches(batch_size=32, columns=["audio"], use_threads=False):
            for i, item in enumerate(batch.column(0)):
                if offset + i in positions:
                    yield offset + i, item.as_py()["bytes"]
            offset += len(batch)


def fleurs(path: Path, config: str, out: Path, *, pilot: bool) -> None:
    rows = pq.read_table(path, columns=["id", "raw_transcription", "transcription"]).to_pylist()
    first = {}
    for i, row in enumerate(rows):
        first.setdefault(row["id"], i)
    # Keep the original pilot IDs even if a future runtime changes its sampling algorithm.
    chosen = json.loads(Path(__file__).with_name("pilot.json").read_text())[config] if pilot else sorted(first)
    names = {first[sentence]: f"{config}-{n:03}.wav" for n, sentence in enumerate(chosen)}
    for position, blob in clips(path, set(names)):
        (out / names[position]).write_bytes(blob)
    with (out / f"{config}.jsonl").open("w", encoding="utf-8") as index:
        for sentence in chosen:
            pos = first[sentence]
            ref = {
                "clip": names[pos],
                "id": sentence,
                "text": rows[pos]["raw_transcription"],
                "normalized": rows[pos]["transcription"],
            }
            index.write(json.dumps(ref, ensure_ascii=False) + "\n")


def samples(stream: Path | io.BytesIO) -> np.ndarray:
    with av.open(stream, mode="r") as container:
        frames = [frame.to_ndarray().reshape(-1) for frame in container.decode(audio=0)]
    return np.concatenate(frames)


def save(path: Path, parts: list[np.ndarray]) -> None:
    with wave.open(str(path), "wb") as target:
        target.setparams((1, 2, RATE, 0, "NONE", "NONE"))
        for part in parts:
            target.writeframesraw(np.clip(np.rint(part * 32768), -32768, 32767).astype("<i2").tobytes())


def turns(path: Path) -> dict[str, tuple[int, str]]:
    # Match the same speaker and time span across microphones. Row order is different.
    rows = pq.read_table(path, columns=["audio_id", "text"]).to_pylist()
    return {re.sub(r"_(H\d\d|sdm)_", "_", row["audio_id"]): (i, row["text"]) for i, row in enumerate(rows)}


def ami(paths: dict[str, Path], out: Path) -> None:
    near, far = turns(paths["ihm"]), turns(paths["sdm"])
    paired = sorted(near.keys() & far.keys())
    chosen = []
    for marker in MARKERS:
        pool = [key for key in paired if near[key][1] == far[key][1] == marker]
        chosen.extend(np.random.default_rng(0).choice(pool, size=10, replace=False).tolist())
    # A short turn alone can fall below the session's 0.5 s minimum. Keep it intact
    # and put it in silence. Neither the VAD nor the recognizer knows its boundaries.
    gap = np.zeros(RATE, dtype=np.float32)
    with (out / "ami.jsonl").open("w", encoding="utf-8") as index:
        for mic, source in (("ihm", near), ("sdm", far)):
            selected = {source[key][0]: n for n, key in enumerate(chosen)}
            for pos, blob in clips(paths[mic], set(selected)):
                n = selected[pos]
                name = f"en-{mic}-{n:02}.wav"
                save(out / name, [gap, samples(io.BytesIO(blob)), gap])
                index.write(json.dumps({"clip": name, "text": source[chosen[n]][1]}) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("subset", choices=["pilot", "full", "ami"])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.subset == "ami":
        ami({mic: shard("edinburghcstr/ami", mic, AMI) for mic in ("ihm", "sdm")}, args.out)
    else:
        for config in LANGUAGES:
            fleurs(shard("google/fleurs", config, FLEURS), config, args.out, pilot=args.subset == "pilot")


if __name__ == "__main__":
    main()
