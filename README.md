# sbobina

Audio or video file in, transcript out. Whisper `large-v3-turbo` via
[faster-whisper](https://github.com/SYSTRAN/faster-whisper), or via
[mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) on the
GPU of an Apple Silicon Mac.

```bash
uv sync
uv run sbobina --check      # which device and compute type it picked
uv run sbobina meeting.m4a  # -> meeting.txt
```

`uv run sbobina --help` documents the options.

## Install notes

`uv sync` is the entire install. cuBLAS comes in as a Python wheel and
`sbobina/cuda_libs.py` preloads it by absolute path before CTranslate2 asks for
it, on Windows as well as Linux — no CUDA Toolkit, no PATH edits.

- No GPU: `uv sync --no-group cuda` skips ~1 GB of wheels.
- Intel Mac: `uv sync --python 3.13` (3.11 and 3.12 work too). onnxruntime's last
  macOS x86_64 wheels are cp313 — there is no 3.14 build.
- First run downloads the model (~1.6 GB for `turbo`) into the HF cache, then
  works offline.
- On PATH: `ln -sf "$PWD/.venv/bin/sbobina" ~/.local/bin/sbobina`.

## Device selection

No flags needed: `float16` on Turing and newer, `int8_float32` on Pascal (faster
than float32 *and* it fits in 4 GB), `int8` on CPU, with every core. On an Apple
Silicon Mac the GPU through mlx-whisper, in `float16`: there decoding is greedy
(mlx-whisper has no beam search) and the segments arrive together at the end.
Falls back to CPU when there is no usable GPU.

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
- Every request gets exactly one reply, in order: `segments` (empty when the
  VAD heard no speech) or `error`. A failed file does not stop the server.
- `"language": null`, empty or absent means detect it for that file.
- EOF on stdin ends it with status 0; SIGTERM and SIGINT end it at once.
- `-m`, `--device`, `--compute-type`, `--batch-size`, `--no-vad` and `--model-dir` apply;
  AUDIO, `-o`, `-f`, `-l` and `--check` are refused.

On a GTX 1050 Ti (`int8_float32`, `--batch-size 1`) a 5 s window takes about 2.6 s.

## Logs

Tracebacks land in `sbobina.log` under `~/.config/sbobina/logs/`,
`~/Library/Application Support/sbobina/logs/`, or `%LOCALAPPDATA%\sbobina\logs\`.

## Dev

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
```
