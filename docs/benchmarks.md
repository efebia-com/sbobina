# Speech recognition benchmarks

These measurements use public test audio and the same gain, chunking, language handling and segment validation as the command line. The benchmark records raw model timings before the session clips them, then scores the text the session actually returns. A discarded segment, damaged packet or truncated decode fails the run.

## Short utterances on an Apple M4 Pro

The FLEURS test set contains several recordings of some sentences. Use the first recording of each distinct sentence ID, giving 346 Italian and 350 English utterances. Supply the language. Each error rate pools edits and reference lengths within a language. The macro word error rate (WER) gives each language equal weight. Lower is better.

| MLX model | VAD | WER it / en (%) | CER it / en (%) | Basic English WER (%) | Macro WER (%) | Difference from first row in points (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| large-v3, fp16 | on | 2.52 / 4.08 | 0.83 / 1.66 | 4.75 | 3.30 | Reference |
| large-v3, fp16 | off | 2.44 / 4.00 | 0.81 / 1.64 | 4.61 | 3.22 | -0.08 [-0.27, +0.10] |
| large-v3-turbo, fp16 | on | 3.02 / 4.30 | 1.00 / 1.70 | 4.84 | 3.66 | +0.36 [+0.11, +0.62] |
| Qwen3-ASR 1.7B, fp16 | on | 3.18 / 3.55 | 1.39 / 1.47 | 5.56 | 3.36 | +0.06 [-0.29, +0.41] |
| Qwen3-ASR 1.7B, fp16 | off | 2.76 / 3.24 | 0.94 / 1.35 | 4.41 | 3.00 | -0.30 [-0.61, +0.01] |

With voice activity detection (VAD) enabled, large-v3 beats turbo. The interval for each Qwen comparison includes zero. Short clips alone cannot establish sustained speed. The runs use greedy decoding, batch size one and the default gain. Some runs predate the change that clips times to the decoded audio. That change preserves text.

Use the same Whisper text normalizer for references and hypotheses. Remove bracket characters first to retain the words inside. Italian uses the basic normalizer with accents preserved. English uses the English normalizer, including its number rules. Basic English WER uses the basic normalizer instead. Character error rate (CER) includes spaces. The paired percentile intervals use 10,000 bootstrap samples, resampling sentences independently within each language and sharing the indices across candidates. Intervals describe individual comparisons.

## Short acknowledgements

The first AMI test shard for each microphone includes 2,803 matched turns with the same speaker, time span and transcript. Sample ten turns per marker and keep both microphones for each turn. Pad each end with one second of silence so a very short clip reaches the recognizer. Use English and the default gain. The score requires a whole-turn match, ignoring case, punctuation, spaces and the length of a repeated m.

| large-v3 fp16 | VAD | MM | HMM | MM-HMM | YEAH | Correct | Empty | Other | Of which “Thank you” |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Headset (IHM) | on | 3 | 6 | 4 | 9 | 22/40 | 7 | 11 | 1 |
| Headset (IHM) | off | 2 | 5 | 6 | 9 | 22/40 | 5 | 13 | 4 |
| Distant (SDM) | on | 0 | 1 | 1 | 5 | 7/40 | 17 | 16 | 3 |
| Distant (SDM) | off | 0 | 2 | 2 | 6 | 10/40 | 1 | 29 | 14 |

Disabling VAD recovered three more distant turns overall, with eleven more instances of “Thank you”. A distant microphone can also pick up other speakers. These isolated turns only test agreement with one speaker's label.

## Short Italian endings

On the M4 Pro, large-v3 fp16 transcribed all three final utterances correctly with VAD on and off, both keeping the first detected language and detecting it again on each stretch. All twelve stdin runs cut at 313.125 seconds, leaving 6.935, 7.835 or 7.475 seconds to decode. Every ending had zero word errors and no repeated phrase. Fresh detection also returned Italian on all three endings. This small sample did not reproduce a switch to English or establish a difference between the language policies.

## Reproduce the comparison

Run from the checkout with Python 3.14 and uv. The optional benchmark group supplies the dataset reader and scorers. Use separate directories for the pilot and full set since filenames overlap. The corpus builder reads Parquet data directly from [FLEURS](https://huggingface.co/datasets/google/fleurs) and [AMI](https://huggingface.co/datasets/edinburghcstr/ami). Dataset revisions are in `scripts/corpus.py`. The pilot uses 100 sentence IDs per language from `scripts/pilot.json`.

```bash
uv sync --locked --group bench
bench() { uv run --locked --group bench python -I "scripts/$1.py" "${@:2}"; }
work=$(mktemp -d)
bench corpus "$work/pilot" pilot
bench corpus "$work/full" full
bench corpus "$work/ami" ami
bench streams "$work/full" "$work/streams" --tails
```

The positional arguments to `measure` are device, model, compute type, beam size, batch size, VAD, output and input clips. Use `--lock FILE` for a shared device. With `--stop-after SECONDS`, the command exits between clips. Repeat the same command to resume. Keep a separate output per configuration. Each JSON line records a clip, the actual model settings, load time, elapsed time, memory and segments. Each process loads its model once.

```bash
for vad in vad no-vad; do
  for model in large-v3 turbo qwen3-asr-1.7b; do
    bench measure mlx "$model" float16 1 1 "$vad" "$work/$model.$vad.jsonl" "$work/full"/*.wav
  done
  bench measure mlx large-v3 float16 1 1 "$vad" "$work/ami.$vad.jsonl" "$work/ami"/*.wav
done
bench score "$work/full" "$work/large-v3.vad.jsonl" "$work/large-v3.no-vad.jsonl" \
  "$work/turbo.vad.jsonl" "$work"/qwen3-asr-1.7b.*.jsonl
bench score --ami "$work/ami" "$work"/ami.*.jsonl
```

For CTranslate2 use a supported combination such as `cuda large-v3 int8_float32 5 1 vad` or `cpu turbo int8 1 1 vad`. With VAD disabled the session forces batch size one. MLX uses beam and batch size one. Whisper sampling on fallback can change an individual output on repeated runs.

### Streams

The generator spreads pauses between complete utterances to reach exactly 30 or 60 minutes. The 30-minute variants append 30, 60 or 120 seconds of digital silence or seeded Gaussian noise at -50 or -40 dBFS. The short Italian endings use a 313-second prefix, a pause and one final utterance. In the cut search, replacing zeros in the prefix with one PCM step ensures that the pause wins a tie.

```bash
set -o pipefail
for vad in vad no-vad; do
  for file in "$work"/streams/*.wav; do
    name=${file##*/}
    cat "$file" | bench measure --stdin --language detect mlx large-v3 float16 1 1 "$vad" \
      "$work/stream.$name.$vad.jsonl" "$name"
    case "$name" in
      it-end-*) cat "$file" | bench measure --stdin --language per-chunk mlx large-v3 float16 1 1 "$vad" \
        "$work/stream.$name.$vad.control.jsonl" "$name" ;;
    esac
  done
done
bench analyze "$work/streams/streams.json" "$work"/stream.*.jsonl
```

Use a new output file for every stdin run. Warm speed divides audio duration by session time. The second speed includes model loading from a populated cache. Neither measures downloading. RSS is peak resident memory, MLX reports peak active memory, both in decimal GB. The two can overlap on unified memory. For tails, `after` counts words in segments starting at or beyond the speech boundary. `suffix` counts trailing insertions in the word alignment, including words in segments that straddle the boundary. Inspect both alongside the plain 30-minute run. For each short Italian ending compare the normal language policy with fresh detection on every stretch. The loop flag catches four consecutive copies of a sequence of one to eight words.

### Model snapshots

| MLX repository | Revision |
|---|---|
| `mlx-community/whisper-large-v3-mlx` | `49e6aa286ad60c14352c404340ded53710378a11` |
| `mlx-community/whisper-large-v3-turbo` | `a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb` |
| `mlx-community/whisper-turbo` | `ec8e501925a1e2e85b082740a208c37ff6c4f59a` |

Both turbo snapshots have the same configuration. All 587 tensors match in name, type and values. The Qwen model and aligner revisions are fixed in `src/config.py`. To repeat an older Whisper run after an alias changes, download its listed revision with `uv run --locked --group bench hf download REPOSITORY --revision REVISION` and pass the resulting snapshot directory as the model.
