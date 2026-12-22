# Hillsmodel 1.3

[中文](README.md) · [Model layout](ckpts/README.md) · [Architecture](docs/architecture.md)

An independent desktop and local web voice conversion application based on [ASLP-lab/MeanVC2](https://github.com/ASLP-lab/MeanVC2). Real-time responsiveness takes priority over extra processing. The default desktop UI uses Tkinter, not a browser. Output is mono 16 kHz.

## Native Lite

Version 1.3 adds a desktop model manager. Import a previous installation directory, a ZIP with the documented paths, or an individual checkpoint. Lite excludes weights and FFmpeg. Downloads of the five public models can resume; the fine-tuned speaker model is a separate manual download. The CLI exits with status 1 while required files are missing. See [model setup](ckpts/README.md).

## Windows quick start

Use 64-bit Python 3.11 with Tkinter. Run in PowerShell from the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.5.1 torchaudio==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-runtime.txt
.\.venv\Scripts\python.exe initialization.py --task all
```

**Manual step:** download the fine-tuned WavLM checkpoint separately and verify all seven [model files](ckpts/README.md). Provide `ffmpeg` and `ffprobe` on PATH or set `FFMPEG_DIR` to their directory. Then run `.\.venv\Scripts\python.exe app_native.py`. For the optional localhost web UI, install `requirements-app.txt` and run `app.py` instead.

Use 10–15 seconds of clean, authorized single-speaker speech. Save the voice, then convert a file or choose audio devices. Start with 40ms / one step for streaming. Model names do not indicate total latency. [Benchmarks](docs/performance.md) are not hardware guarantees.

Recordings, speaker embeddings, weights, FFmpeg and installers are not included. Keep `output_app/` and `voice_library/` private. Do not impersonate others or use recordings without permission. See [LICENSE](LICENSE), [NOTICE](NOTICE) and the [paper](https://arxiv.org/abs/2606.09050). Check third-party licenses separately before redistributing binaries, artwork or models.
