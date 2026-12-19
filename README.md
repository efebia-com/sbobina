# sbobina

Audio or video file in, transcript out. Whisper via
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), or via
[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on the
GPU of an Apple Silicon Mac, where [Qwen3-ASR](#qwen3-asr-on-apple-silicon) runs by
default for the languages it can time. Which model and settings run
[depends on the machine](#what-runs-by-default).

```bash
git clone https://github.com/efebia-com/sbobina && cd sbobina
uv export --locked --no-dev --no-emit-project --no-hashes -o constraints.txt
uv tool install . --constraints constraints.txt
sbobina --check       # what would run on this machine, and why
sbobina meeting.m4a   # -> meeting.txt
```

`sbobina --help` documents the options. `-` reads the audio from stdin and writes to
stdout unless `-o` names a file.

## Install notes

`uv tool install` is the entire install, on NVIDIA machines, Apple Silicon Macs and
machines with a processor only. cuBLAS comes in as a Python wheel and `src/cuda_libs.py`
preloads it by absolute path before CTranslate2 asks for it, on Windows as well as
Linux — no CUDA Toolkit, no PATH edits. The wheel is ~575 MB (plus ~90 MB of NVRTC, which
it depends on) and Linux and Windows machines without a GPU download it too.

- The constraints file holds every dependency to the version in `uv.lock`, the ones tested.
  After a `git pull`, the same two commands update the install.
  `uv tool install git+https://github.com/efebia-com/sbobina` works too, with the newest
  version of each dependency instead.
- `uv tool install` does not check the hashes of what it downloads. To have them checked
  against `uv.lock`, run `uv sync --locked` in the clone and put the command on PATH with
  `ln -sf "$PWD/.venv/bin/sbobina" ~/.local/bin/sbobina`.
- Python 3.14, which uv fetches if the machine has none (3.15 is not possible yet: onnxruntime
  has no wheels for it).
- Intel Macs are not supported.
- First run downloads the model into the Hugging Face cache, then works offline:
  ~1.6 GB for `turbo`; on a Mac ~6.5 GB for Qwen3-ASR and its aligner, and ~3.1 GB more
  for `large-v3`, fetched the first time no `-l` is given or `large-v3` has to run.
  `--model-dir` moves the models; set `HF_HOME` to keep everything the download writes in
  one folder.
- onnxruntime, which runs the speech detector, has usage telemetry that sends events with a
  machine identifier to its vendor: sbobina turns it off (`ORT_DISABLE_TELEMETRY`).

## What runs by default

No flags needed. Each value was chosen by measuring ([benchmarks](docs/benchmarks.md)),
and each option wins over its own.

| Machine | Model | Compute type | Beam | VAD | `--batch-size` |
|---|---|---|---|---|---|
| Apple Silicon GPU | `qwen3-asr-1.7b`, or `large-v3` (below) | `float16` | 1 | on | 1 |
| NVIDIA GPU | `turbo` | `float16` on Turing and newer, `int8_float32` on Pascal | 5 | on | 1 |
| Processor only | `turbo` | `int8`, on every core it may use | 5 | on | 1 |

With no `--device`, a machine with no usable GPU runs on the processor. A device asked
for by name (`--device cuda`, `--device mlx`) and not there is an error. On an Apple
Silicon Mac decoding is greedy: mlx-whisper has no beam search, so `--beam-size` can only
be 1.

On an Apple Silicon Mac `large-v3` runs instead of Qwen3-ASR for a language Qwen3-ASR has
no times for, when the GPU's share of memory or the memory free at that moment is under
10 GB, with `--serve` and with `--compute-type float32`. With no `-l`, `large-v3` first
hears the language on the first stretch with speech, then makes way for Qwen3-ASR when it
is one of its nine: the two are never in memory together. This adds a couple of seconds to
the start. With no `-l`, a recording with no speech anywhere does not load Qwen3-ASR:
`large-v3` is the model named, and the transcript is empty.

The aliases `turbo` and `large-v3` load the commit of the model that was measured; a repo
named in full loads its newest.

`--check` prints the machine, the settings and the reason for each, and loads nothing; on a
Mac with no `-l` it names both models and the languages of each. It
warns when the model may not fit in the memory there is, or when a processor may not keep
up with the audio (an estimate: only two processors were measured).

## Qwen3-ASR on Apple Silicon

The default on a Mac transcribes with Qwen3-ASR 1.7B through
[mlx-qwen3-asr](https://github.com/moona3k/mlx-qwen3-asr), and takes the times from
Qwen3-ForcedAligner: a segment ends with a sentence or before a pause. Both models are
fixed at a commit, and the process needs about 8.5 GB of memory (`large-v3`: about 5).
`-m qwen3-asr-1.7b` asks for it whatever the memory, with `--serve` too; `-m large-v3` asks
for Whisper. On other devices it is refused.

It hears the audio whole, pauses included: the VAD only drops what it writes where there is
no speech. With `--no-vad` it can invent words on noise.

It reads pieces of up to 30 s, and the port ends one early when its text starts to repeat,
which words said twice can also cause, or at its token budget. Such a piece is heard again in
two halves, and a half that ends early in halves once more (at most 6 more decodes), with the
same model and language. The new text is used only if it has the words of the partial one in
their order but for one in ten, repetitions counted once, and reaches as far into the piece. A
short partial text may miss up to two words, never more than a quarter of it, if the new text
has more words. Otherwise the partial text stays. These are heuristics: a warning is left for
each part known to be cut, and its absence does not prove that nothing is missing.

It has times for German, English, Spanish, French, Italian, Portuguese, Russian, Chinese
and Cantonese. Asked for by name, it refuses another language, given or detected: use a
Whisper model there. When it detects the language itself (`-m` without `-l`) it says nothing
of how sure it is, and it has no beam search. When it stops early on a piece, caught in a
repetition, a warning says that some speech is missing.

## Long audio

The audio is decoded as it is read and transcribed in stretches of about five minutes,
cut at the quietest moment near the mark, so memory does not grow with its length and
nothing is written to disk on the way. The language, unless given, is detected on the
first stretch with speech and kept for the rest; a stretch of silence is not handed to
the model. A segment with impossible times or text is left out and said so.

A stream on stdin must be in a container that can be read front to back (Matroska, WAV,
MP3, Ogg): an MP4 with its index at the end cannot.

## Quiet speech

Whisper drops whole sentences that are far quieter than the rest of a recording: a voice
across the room next to one at the microphone. Before the speech detector and the model
hear it, a stretch whose peaks stay under -20 dBFS is amplified up to there, by 40 dB at
most. Nothing is ever made quieter, and audio already that loud is left as it is.
What counts as silence, and is not handed to the model, is judged after this, so a few
seconds of a faint voice are not dropped as silence. `--no-level` turns it off. With
`--no-vad` stretches of noise alone are amplified too, and Whisper invents more words there.

## For programs: `-f jsonl`

```bash
ffmpeg -i call.mp4 -f matroska - | sbobina - -f jsonl -l it --duration 3600
```

stdout carries one JSON object per line and nothing else, each flushed as it happens.
Times are seconds from the first sample. It also works on a file; `-o` and `--check` are
refused.

| `type` | Fields | When |
|---|---|---|
| `hello` | `schema` (1), `version` | first of all |
| `status` | `stage`: `waiting_for_lock` or `loading_model`; `waited_s` | a wait for `--lock`, again every 10 s; then the load |
| `ready` | `device`, `device_name`, `compute_type`, `model` (`repo`, `revision`), `beam_size`, `vad`, `level`, `batch_size` | the model is loaded; the stream is read from here, or has been read up to its first speech (below) |
| `language` | `language`, `probability` (null when given, or when the model says none, as `-m qwen3-asr-1.7b`), `detected` | once: at the start when given, else with the first segment |
| `segment` | `index` (from 1), `start`, `end`, `text` | as soon as there is one |
| `progress` | `done_s`, `total_s` (null when unknown) | after each stretch |
| `warning` | `code` (`segment_discarded`, with `reason`; `audio_skipped`; `piece_cut_short`, with `reason` `repetition` or `length`, `at_s` being where the part still cut starts), `message`, `at_s` | something was left out |
| `heartbeat` | | every 2 s from the start |
| `done` | `language`, `language_probability`, `audio_s`, `elapsed_s`, `realtime`, `segments`, `discarded` | last line of a success |
| `error` | `code`, `message` | last line of a failure |

On an Apple Silicon Mac with no `-l` and no `-m` the language decides the model, so the
stream is read before the model is loaded: a stretch of about five minutes, more if it
opens with no speech. `ready` comes after that and names the model that runs; heartbeats go
on meanwhile. With `-l` nothing is read before `ready`.

There is exactly one `done` or `error`, always the last line. `segments` is the number of
`segment` lines written and `audio_s` the audio actually decoded: compare them with what
was sent and received. `revision` is the commit of the model snapshot, null for a local
folder. `total_s` is what the container says, else `--duration`.

Error codes: `bad_audio`, `no_audio_stream`, `model_unavailable`, `unsupported_option`,
`device_unavailable`, `lock_unavailable`, `out_of_memory`, `internal`.

Exit status: 0 after `done`; 1 after `error`; 2 for a wrong command line (no lines); 74
when the client is gone. A client that goes away (pipe closed, ssh dropped) is noticed
by the heartbeat within a few seconds, and the process ends at once, freeing the GPU.
SIGTERM and SIGINT end it at once too.

## Serve

`sbobina --serve` loads the model once and then transcribes one file per line
on stdin, for as long as stdin stays open. It is for live transcription, where
reloading the model for every few seconds of audio would leave the text far
behind the voice. stdout carries the protocol and nothing else; logs go to
stderr and to the log file.

```
-> {"ready": true, "device": "cuda", "compute_type": "int8_float32", "model": "..."}
<- {"audio": "/tmp/window-0001.wav", "language": "it"}
-> {"segments": [{"index": 1, "start": 0.0, "end": 1.2, "text": "..."}]}
<- {"audio": "/tmp/window-0002.wav", "language": null}
-> {"segments": []}
<- {"audio": "/tmp/missing.wav"}
-> {"error": "..."}
```

- The first line says the model is loaded. If it could not be,
  `{"ready": false, "error": "..."}` is the only line and the exit status is 1.
- Every request gets exactly one reply, in order: `segments` (empty when no speech
  was heard) or `error`. A failed file does not stop the server.
- `"language": null`, empty or absent means detect it for that file.
- On an Apple Silicon Mac it runs `large-v3` unless `-m` says otherwise.
- EOF on stdin ends it with status 0; SIGTERM and SIGINT end it at once.
- `-m`, `--device`, `--compute-type`, `--batch-size`, `--beam-size`, `--vad/--no-vad`,
  `--level/--no-level`, `--model-dir`, `--lock` and `--log-dir` apply; AUDIO, `-o`, `-f`, `-l`,
  `--duration` and `--check` are refused.

On a GTX 1050 Ti (`int8_float32`) a 5 s window takes about 2.6 s.

## Sharing a GPU

`--lock FILE` waits for an exclusive `flock` on the file before loading the model and
keeps it until the process ends, so that two jobs do not fight for the same memory.
Other programs can take the same lock. Not on Windows.

## Logs

Tracebacks land in `sbobina.log` under `~/.config/sbobina/logs/`,
`~/Library/Application Support/sbobina/logs/`, or `%LOCALAPPDATA%\sbobina\logs\`;
`--log-dir` moves it. The log holds no transcript text and no names of audio or
transcript files.

## Dev

```bash
bash scripts/check.sh   # Ruff, ty and pytest
```
