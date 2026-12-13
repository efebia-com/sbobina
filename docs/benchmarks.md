# Speech recognition benchmarks

These measurements use public test audio and the same gain, chunking, language handling and segment validation as the command line. The benchmark records raw model timings before the session clips them, then scores the text the session actually returns. A discarded segment, damaged packet or truncated decode fails the run.

## Defaults

| Machine | Model | Precision | Beam | VAD | Windows at a time | Speed |
|---|---|---|---:|---|---:|---|
| Apple Silicon GPU | Qwen3-ASR 1.7B, or large-v3 [where it cannot run](#where-large-v3-runs-on-apple-silicon) | float16 | 1 | on | 1 | 14 to 16x real time on an M4 Pro; large-v3 17 to 19x |
| NVIDIA GPU | large-v3-turbo | int8_float32 where there is no float16 | 5 | on | 1 | 4.4x or more on a GTX 1050 Ti with 4 GB |
| Processor only | large-v3-turbo | int8 | 5 | on | 1 | estimated, see [On a processor](#on-a-processor) |

The command line wins over each value on its own. `sbobina --check` says which values a run would use and why. On an NVIDIA card with float16 the precision is float16, which was not measured here.

### How a default is chosen

1. A setting is eligible if it fits in memory, holds real time on an hour of audio where that was measured, transcribes any language Whisper does and writes nothing on silence or noise after the speech, beyond a single word starting within half a second of the end of the last one.
2. Among the eligible, the fastest is the default unless a slower one wins: better on the sentences or on the hour with a 95% paired interval that excludes zero, and not worse in that way on the other.
3. When the hour contradicts a result on the sentences (its error rate, at two decimals, favours the other), the sentences do not decide: the setting that loses fewer words in holes on the hour wins.

A default may name a second model that takes over where the first cannot run: a language it has no times for, or a machine without the memory for it. Rule 1 then asks the pair for every language and for a fit in memory. Accuracy and holes are compared on the first, where it runs.

Words lost in holes are reference words in a run of eight or more with nothing aligned to them, summed over the Italian and the English hour. Shorter runs are ordinary recognition errors. A missing passage of eight words is something the reader of a long transcript cannot repair.

What this gives:

- Apple Silicon: large-v3 is better than turbo on the sentences and the hour is a tie (3.82 both). Qwen3-ASR with VAD beats large-v3 on the hour and is not worse on the sentences, so it is the default. It has times for nine languages only and needs twice the memory, so large-v3 takes over for the rest.
- NVIDIA: eight windows at a time beat one on the sentences, and the hour says the opposite: 140 words lost in holes against 42. large-v3 beat turbo on the sentences, and the hour says the opposite: 77 against 42. Turbo with one window at a time also loses the fewest words when holes start at five, ten or fifteen words.
- Processor only: large-v3 was not better with an interval excluding zero on 200 sentences, and it is slower.

The rule was written after these measurements, to make the choice repeatable. A new candidate is judged by it. The allowance in rule 1 for one word at the end of the speech was added after them too: Qwen3-ASR with VAD wrote "The." at 1800.0 s, 0.4 s after the last word, in one of its six 120-second tails, and large-v3 wrote nothing in any. Read as "not a single word", the rule would leave Qwen3-ASR out.

### Where large-v3 runs on Apple Silicon

With no `-m`, an Apple Silicon GPU runs large-v3 instead of Qwen3-ASR:

- for a language Qwen3-ASR has no times for. A language given with `-l` settles the model at once. With no `-l`, large-v3 hears the language on the first stretch of audio with speech: for one of the nine it is let go and Qwen3-ASR is loaded, so the two are never in memory together, and for another it goes on with the transcript. Qwen3-ASR is not asked to hear it: it knows fewer languages than Whisper, and one it does not know could be named as another. With no `-l`, audio with no speech anywhere also stays on large-v3: there is nothing to transcribe, and Qwen3-ASR is not loaded for it.
- when the memory Metal recommends for a process, or the memory free at that moment, is under 10 GB. The measured peak of Qwen3-ASR with its aligner is 8.16 GB.
- for `--serve`, which loads before any request says its language. On the short sentences Qwen3-ASR was not significantly better.
- for `--compute-type float32`, in which Qwen3-ASR was not measured.

The measures behind the choice, on an M4 Pro, fp16 with VAD:

| | large-v3 | Qwen3-ASR 1.7B | Difference in points (95% CI) |
|---|---:|---:|---|
| 696 sentences, macro WER (%) | 3.30 | 3.00 | -0.30 [-0.61, +0.01] |
| An hour of Italian and one of English, macro WER (%) | 3.82 | 2.88 | -0.94 [-1.58, -0.41] |
| Words lost in holes on those hours | 42 | 0 | |
| 100 + 100 sentences joined, macro WER (%) | 4.08 | 2.75 | -1.32 [-2.63, -0.36] |
| The same 20 dB quieter | 3.81 | 3.15 | -0.66 [-1.23, -0.09] |
| Words after the speech, six 120-second tails | 0 | 1 | |
| Speed on the hour | 18x | 14 to 16x | |
| Peak memory (GB) | 4.05 | 8.16 | |

Run as the default, with no `-l`, the two hours gave the same segments, text and times, as with Qwen3-ASR asked for by name, at 14.6 and 15.4 times real time. Hearing the language first makes the model ready about 2 s later: on a 19 s clip, 3.4 to 4.1 s from the start of the command against 1.9 s with `-l it`, with the models already read once from disk. Peak memory stays at 8.16 GB. A Ukrainian and a Japanese recording, six FLEURS test sentences each, were heard as such and went to large-v3.

## Short utterances

The FLEURS test set contains several recordings of some sentences. Use the first recording of each distinct sentence ID, giving 346 Italian and 350 English utterances. Supply the language. Each error rate pools edits and reference lengths within a language. The macro word error rate (WER) gives each language equal weight. Lower is better.

Apple M4 Pro, MLX:

| Model | VAD | WER it / en (%) | CER it / en (%) | Basic English WER (%) | Macro WER (%) | Difference from first row in points (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| large-v3, fp16 | on | 2.52 / 4.08 | 0.83 / 1.66 | 4.75 | 3.30 | Reference |
| large-v3, fp16 | off | 2.44 / 4.00 | 0.81 / 1.64 | 4.61 | 3.22 | -0.08 [-0.27, +0.10] |
| large-v3-turbo, fp16 | on | 3.02 / 4.30 | 1.00 / 1.70 | 4.84 | 3.66 | +0.36 [+0.11, +0.62] |
| Qwen3-ASR 1.7B, fp16 | on or off | 2.76 / 3.24 | 0.94 / 1.35 | 4.41 | 3.00 | -0.30 [-0.61, +0.01] |

With VAD on, Qwen3-ASR hears each piece whole and the VAD only drops the segments where it hears no speech, so the text of these sentences is the same as with VAD off. Handing it the speech alone, the pauses cut out, gave 3.36% (+0.06 [-0.29, +0.41]).

GTX 1050 Ti, CTranslate2 in int8_float32 with VAD:

| Model | Beam | Windows at a time | WER it / en (%) | CER it / en (%) | Basic English WER (%) | Macro WER (%) | Difference from first row in points (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---:|
| large-v3-turbo | 5 | 1 | 2.96 / 4.27 | 0.99 / 1.72 | 4.84 | 3.62 | Reference |
| large-v3-turbo | 5 | 8 | 2.71 / 4.17 | 1.03 / 1.78 | 4.75 | 3.44 | -0.18 [-0.33, -0.02] |
| large-v3 | 1 | 1 | 2.54 / 4.12 | 0.88 / 1.65 | 4.81 | 3.33 | -0.29 [-0.54, -0.05] |
| large-v3-turbo | 1 | 8 | 3.01 / 4.55 | 1.11 / 2.06 | 5.14 | 3.78 | +0.16 [-0.10, +0.52] |

Beam 1 is 0.34 points worse than beam 5 with eight windows at a time (95% CI 0.11 to 0.68). For large-v3 beam 5 was no more accurate than beam 1 on the 200 sentences of the pilot set: beam 1 differed by -0.18 [-0.42, +0.05].

Short clips alone cannot establish sustained speed, or what happens between the windows of a long recording. Some MLX runs predate the change that clips times to the decoded audio. That change preserves text.

Use the same Whisper text normalizer for references and hypotheses. Remove bracket characters first to retain the words inside. Italian uses the basic normalizer with accents preserved. English uses the English normalizer, including its number rules. Basic English WER uses the basic normalizer instead. Character error rate (CER) includes spaces. The paired percentile intervals use 10,000 bootstrap samples, resampling sentences independently within each language and sharing the indices across candidates. Intervals describe individual comparisons.

## An hour of audio

One hour per language from stdin: 228 Italian and 340 English sentences with pauses between them. Errors are charged to the sentence of their reference words after one alignment of the whole hour, and the intervals resample sentences as above. One run per setting; a repeat of large-v3 on the M4 Pro gave the same text.

Apple M4 Pro, MLX:

| Model | VAD | WER it / en (%) | Macro WER (%) | Difference from first row (95% CI) | Words lost in holes | Speed | Peak memory (GB) |
|---|---|---:|---:|---:|---:|---:|---:|
| large-v3, fp16 | on | 3.37 / 4.28 | 3.82 | Reference | 42 | 18x | 4.05 |
| large-v3, fp16 | off | 3.38 / 4.48 | 3.93 | +0.11 [-0.56, +0.74] | 50 | 17 to 18x | 4.10 |
| large-v3-turbo, fp16 | on | 3.14 / 4.50 | 3.82 | -0.00 [-0.74, +0.74] | 27 | 40x | 2.58 |
| Qwen3-ASR 1.7B, fp16 | on or off | 2.65 / 3.12 | 2.88 | -0.94 [-1.58, -0.41] | 0 | 14 to 16x | 8.16 |

GTX 1050 Ti, CTranslate2 in int8_float32 with VAD. Every run on this card was held to a quarter of one logical processor to keep a laptop cool, so its speeds are lower bounds.

| Model | Beam | Windows at a time | WER it / en (%) | Macro WER (%) | Difference from first row (95% CI) | Words lost in holes | Speed | Peak GPU memory (GB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| large-v3-turbo | 5 | 1 | 2.89 / 5.17 | 4.03 | Reference | 42 | 4.4 to 4.5x | 1.44 |
| large-v3-turbo | 5 | 8 | 3.81 / 5.66 | 4.74 | +0.71 [-0.03, +1.53] | 140 | 8.7 to 8.9x | 3.35 |
| large-v3 | 1 | 1 | 4.01 / 4.24 | 4.13 | +0.10 [-0.70, +1.04] | 77 | 2.1 to 2.2x | 2.88 |

With eight windows at a time the missing words were whole sentences. The same happened on all three five-minute streams with a short Italian ending: a sentence of 20 words was skipped, and one window at a time kept it.

## Silence and noise after speech

Thirty minutes of speech followed by 30, 60 or 120 seconds of digital silence, or of noise at -50 or -40 dBFS.

With VAD on, large-v3 on MLX added no words to any of them, and large-v3-turbo on CTranslate2 none to the 120-second tails of silence and of noise at -40 dBFS, with one window at a time and with eight.

With VAD off the model writes a phrase in about every 30-second window of the tail, such as "Grazie a tutti." or "Thank you.". Qwen3-ASR without VAD added 9 to 13 words to 120 seconds of noise and none to digital silence. With VAD it added one word, "The." at 1800.0 s, 0.4 s after the last word, in one of the six 120-second tails. This is why VAD is on everywhere.

## Short acknowledgements

The first AMI test shard for each microphone includes 2,803 matched turns with the same speaker, time span and transcript. Sample ten turns per marker and keep both microphones for each turn. Pad each end with one second of silence so a very short clip reaches the recognizer. Use English and the default gain. The score requires a whole-turn match, ignoring case, punctuation, spaces and the length of a repeated m.

| Model | Microphone | VAD | MM | HMM | MM-HMM | YEAH | Correct | Empty | Other | Of which “Thank you” |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| large-v3, MLX | Headset (IHM) | on | 3 | 6 | 4 | 9 | 22/40 | 7 | 11 | 1 |
| large-v3, MLX | Headset (IHM) | off | 2 | 5 | 6 | 9 | 22/40 | 5 | 13 | 4 |
| large-v3, MLX | Distant (SDM) | on | 0 | 1 | 1 | 5 | 7/40 | 17 | 16 | 3 |
| large-v3, MLX | Distant (SDM) | off | 0 | 2 | 2 | 6 | 10/40 | 1 | 29 | 14 |
| turbo, CTranslate2 | Headset (IHM) | on | 2 | 6 | 3 | 9 | 20/40 | 4 | 16 | 2 |
| turbo, CTranslate2 | Headset (IHM) | off | 3 | 5 | 6 | 9 | 23/40 | 0 | 17 | 4 |
| turbo, CTranslate2 | Distant (SDM) | on | 0 | 1 | 1 | 5 | 7/40 | 16 | 17 | 2 |
| turbo, CTranslate2 | Distant (SDM) | off | 0 | 2 | 2 | 5 | 9/40 | 0 | 31 | 15 |
| Qwen3-ASR 1.7B, MLX | Headset (IHM) | on | 0 | 8 | 0 | 10 | 18/40 | 4 | 18 | 0 |
| Qwen3-ASR 1.7B, MLX | Headset (IHM) | off | 0 | 8 | 0 | 10 | 18/40 | 0 | 22 | 0 |
| Qwen3-ASR 1.7B, MLX | Distant (SDM) | on | 0 | 1 | 0 | 6 | 7/40 | 16 | 17 | 0 |
| Qwen3-ASR 1.7B, MLX | Distant (SDM) | off | 0 | 3 | 0 | 7 | 10/40 | 0 | 30 | 0 |

Disabling VAD recovered up to three more turns in 40 at the price of many more invented “Thank you”. A distant microphone can also pick up other speakers. These isolated turns only test agreement with one speaker's label. Turbo ran one window at a time. Qwen3-ASR spells an “mm” as “Hmm.” or “Um.” and an “mm-hmm” as “Uh huh.”, which the score counts as errors.

## Quiet speech

The 100 sentences per language of the pilot set, joined with half a second of silence, as recorded and 20 dB quieter. Apple M4 Pro, VAD on, errors charged to sentences as on the hour:

| Model | Recording | WER it / en (%) | Macro WER (%) | Difference from large-v3 (95% CI) | Words lost in holes |
|---|---|---:|---:|---:|---:|
| large-v3, fp16 | as recorded | 3.73 / 4.43 | 4.08 | Reference | 28 |
| Qwen3-ASR 1.7B, fp16 | as recorded | 2.21 / 3.30 | 2.75 | -1.32 [-2.63, -0.36] | 0 |
| large-v3, fp16 | 20 dB down | 2.29 / 5.34 | 3.81 | Reference | 0 |
| Qwen3-ASR 1.7B, fp16 | 20 dB down | 2.48 / 3.82 | 3.15 | -0.66 [-1.23, -0.09] | 0 |

Qwen's text with VAD was the same as without: the filter dropped no speech.

## Short Italian endings

On the M4 Pro, large-v3 fp16 transcribed all three final utterances correctly with VAD on and off, both keeping the first detected language and detecting it again on each stretch. All twelve stdin runs cut at 313.125 seconds, leaving 6.935, 7.835 or 7.475 seconds to decode. Every ending had zero word errors and no repeated phrase. Fresh detection also returned Italian on all three endings. Turbo on the GTX 1050 Ti got the three endings right too, with one and with eight windows at a time. This small sample did not reproduce a switch to English or establish a difference between the language policies.

## Weight precision

On the 100 sentences per language of the pilot set, MLX large-v3 gave the same error rate in float16 and float32 (3.08%), and float32 was half as fast. With 8-bit weights the text differed from float16 by a comma in 3 sentences, and by one word over the two hours, while peak memory fell from 3.96 to 2.59 GB. 4-bit weights were worse: large-v3 by 0.22 points (95% CI 0.06 to 0.41).

## On a processor

CTranslate2 with VAD on an M4 Pro, on the 100 sentences per language of the pilot set, one sentence at a time:

| Model | Precision | Beam | Macro WER (%) | Difference from first row (95% CI) | Speed | Peak memory (GB) |
|---|---|---:|---:|---:|---:|---:|
| large-v3-turbo | int8 | 5 | 3.35 | Reference | 2.8 to 3.7x | 2.1 |
| large-v3 | float32 | 1 | 3.08 | -0.27 [-0.61, +0.06] | 2.5 to 2.8x | 8.2 |
| large-v3-turbo | float32 | 1 | 3.41 | +0.06 [-0.15, +0.28] | 4.6 to 5.7x | 4.4 |

On this ARM processor float32 is faster than int8. On x86, where CTranslate2 has faster int8 kernels, that does not follow.

On an i7-8750H with six cores, one thread held to a quarter of a logical processor transcribed five minutes of audio at 0.07x with turbo int8 beam 5, giving the same text as the GPU. That is about 0.28x for one core. `--check` estimates a processor's speed as that figure times its cores, counting two logical processors as one core on x86, and warns under 1.5x. Threads scale worse than one for one, so the estimate is optimistic. No other x86 processor was measured, and no smaller model on a processor.

## Reproduce the comparison

Run from the checkout with Python 3.14 and uv. The optional benchmark group supplies the dataset reader and scorers. Use separate directories for the pilot and full set since filenames overlap. The corpus builder reads Parquet data directly from [FLEURS](https://huggingface.co/datasets/google/fleurs) and [AMI](https://huggingface.co/datasets/edinburghcstr/ami). Dataset revisions are in `scripts/corpus.py`. The pilot uses 100 sentence IDs per language from `scripts/pilot.json`.

```bash
uv sync --locked --group bench
bench() { uv run --locked --group bench python -m "scripts.$1" "${@:2}"; }
work=$(mktemp -d)
bench corpus "$work/pilot" pilot
bench corpus "$work/full" full
bench corpus "$work/ami" ami
bench streams "$work/full" "$work/streams" --tails
```

The positional arguments to `measure` are device, model, compute type, beam size, batch size (windows at a time), VAD, output and input clips. Use `--lock FILE` for a shared device. With `--stop-after SECONDS`, the command exits between clips. Repeat the same command to resume. Keep a separate output per configuration. Each JSON line records a clip, the actual model settings, load time, elapsed time, memory and segments. Each process loads its model once.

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

For an NVIDIA GPU, with the model, the beam and the windows at a time of each row:

```bash
bench measure cuda turbo int8_float32 5 1 vad "$work/turbo.b5.1.jsonl" "$work/full"/*.wav
bench measure cuda turbo int8_float32 5 8 vad "$work/turbo.b5.8.jsonl" "$work/full"/*.wav
bench measure cuda large-v3 int8_float32 1 1 vad "$work/large.b1.1.jsonl" "$work/full"/*.wav
bench score "$work/full" "$work"/turbo.b5.1.jsonl "$work"/turbo.b5.8.jsonl "$work"/large.b1.1.jsonl
```

On a processor use `cpu turbo int8 5 1 vad` and the pilot set. With VAD disabled the session forces one window at a time. MLX uses beam 1 and one window at a time. Whisper sampling on fallback can change an individual output on repeated runs.

### Streams

The generator spreads pauses between complete utterances to reach exactly 30 or 60 minutes. The 30-minute variants append 30, 60 or 120 seconds of digital silence or seeded Gaussian noise at -50 or -40 dBFS. The short Italian endings use a 313-second prefix, a pause and one final utterance. In the cut search, replacing zeros in the prefix with one PCM step ensures that the pause wins a tie.

```bash
set -o pipefail
stream() { # name of the setting, then device, model, compute type, beam, batch and VAD
  for file in "$work"/streams/*.wav; do
    name=${file##*/}
    cat "$file" | bench measure --stdin --language detect "${@:2}" "$work/$1.$name.jsonl" "$name"
  done
}
stream large mlx large-v3 float16 1 1 vad
stream turbo mlx turbo float16 1 1 vad
for file in "$work"/streams/it-end-*.wav; do
  name=${file##*/}
  cat "$file" | bench measure --stdin --language per-chunk mlx large-v3 float16 1 1 vad \
    "$work/control.$name.jsonl" "$name"
done
bench analyze "$work/streams/streams.json" "$work"/large.*.jsonl "$work"/control.*.jsonl
bench analyze "$work/streams/streams.json" --sentences "$work/full" \
  "$work"/large.{it_it,en_us}-3600.wav.jsonl "$work"/turbo.{it_it,en_us}-3600.wav.jsonl
```

The quiet speech files, and their comparison:

```bash
bench streams "$work/pilot" "$work/quiet" --quiet
for file in "$work"/quiet/*.wav; do
  name=${file##*/}
  cat "$file" | bench measure --stdin --language detect mlx large-v3 float16 1 1 vad "$work/large.$name.jsonl" "$name"
  cat "$file" | bench measure --stdin --language detect mlx qwen3-asr-1.7b float16 1 1 vad "$work/qwen.$name.jsonl" "$name"
done
bench analyze "$work/quiet/streams.json" --sentences "$work/pilot" \
  "$work"/large.{it_it,en_us}-quiet.wav.jsonl "$work"/qwen.{it_it,en_us}-quiet.wav.jsonl
```

The first `analyze` prints one line per stream, with the words lost in holes. With `--sentences` it compares settings over the sentences of the streams: give each setting its Italian run, then its English run. The first pair is the reference. Use a new output file for every stdin run.

Warm speed divides audio duration by session time. The second speed includes model loading from a populated cache. Neither measures downloading. RSS is peak resident memory, MLX reports peak active memory, both in decimal GB. The two can overlap on unified memory. For tails, `after` counts words in segments starting at or beyond the speech boundary. `suffix` counts trailing insertions in the word alignment, including words in segments that straddle the boundary. Inspect both alongside the plain 30-minute run. For each short Italian ending compare the normal language policy with fresh detection on every stretch. The loop flag catches four consecutive copies of a sequence of one to eight words.

### Model snapshots

| Repository | Revision |
|---|---|
| `mlx-community/whisper-large-v3-mlx` | `49e6aa286ad60c14352c404340ded53710378a11` |
| `mlx-community/whisper-large-v3-turbo` | `a4aaeec0636e6fef84abdcbe3544cb2bf7e9f6fb` |
| `mlx-community/whisper-turbo` | `ec8e501925a1e2e85b082740a208c37ff6c4f59a` |
| `deepdml/faster-whisper-large-v3-turbo-ct2` | `4df90f75321148c3a29a9e2351b7ddf8f5b115a8` |
| `Systran/faster-whisper-large-v3` | `edaa852ec7e145841d8ffdb056a99866b5f0a478` |

The aliases load these commits (`PINNED` in `src/config.py`, where the Qwen model and aligner are fixed too). Both MLX turbo snapshots have the same configuration, and all 587 tensors match in name, type and values. To repeat a run on another commit, download it with `uv run --locked --group bench hf download REPOSITORY --revision REVISION` and pass the resulting snapshot directory as the model.
