# Speech Enhancement — Project Overview and Pipeline

This document explains the repository structure, the audio enhancement pipeline, and how the main components interact.

## Repository layout

- `api/main.py`: FastAPI HTTP server exposing the `/enhance` endpoint. It initializes enhancement strategies and uses `AudioEnhancementPipeline` to process uploaded audio files.
- `generate_noisy.py`: Small script to synthesize noisy audio from a clean sample for testing.
- `evaluate.py`: Utility to compute objective metrics (SNR, PESQ, STOI) comparing clean / noisy / enhanced audio.
- `requirements.txt`: Python dependencies required to run the project.

- `core/`
  - `pipeline.py`: Central `AudioEnhancementPipeline` wiring preprocessor → strategy → postprocessor at each strategy's native sample rate.
  - `preprocessor.py`: Loads and resamples standard audio formats (`WAV`, `MP3`, `FLAC`, `OGG`, `M4A`, `AAC`, `MP4`, `AIFF`, `CAF`, `OPUS`, `WEBM`) via `librosa`/`soundfile` with `ffmpeg`/`afconvert` fallback.
  - `postprocessor.py`: Peak-safe output normalization.
  - `progress.py`: Thread-safe `JobProgress` state and cooperative chunk-boundary cancellation.
  - `strategies/`:
    - `base.py`: `EnhancementStrategy` base class and `StrategyInfo` metadata dataclass.
    - `registry.py`: Centralized `StrategyRegistry` auto-wiring all single models, multi-stage presets, and the auto-router into the API and UI.
    - `composite.py`: `ChainedStrategy` (multi-stage resampling chains) and `AutoRouterStrategy` (automatic audio triage).
    - `device_utils.py`: Cross-platform PyTorch device resolver (`cuda` / `xpu` / `mps` / `cpu`), `-25 dBFS` RMS normalization, and unity-gain Hann-crossfaded chunking.
    - `wiener.py`: `WienerStrategy` — STFT enhancer with two-stage **IMCRA** noise tracking, **Ephraim–Malah Decision-Directed** *a priori* SNR, **MMSE-LSA** gain, and 3-bin frequency gain smoothing.
    - `metricgan.py`: `MetricGanStrategy` — 16 kHz SpeechBrain `MetricGAN+` with `-25 dBFS` RMS leveling, 5 s Hann-crossfaded chunks, and cross-platform accelerator support.
    - `deepfilternet.py`: `DeepFilterNetStrategy` — Full-band 48 kHz `DeepFilterNet3` (ERB envelope + complex periodic harmonic deep filtering).
    - `mossformer2.py`: `MossFormer2Strategy` — 48 kHz `MossFormer2_SE_48K` (DNS-Challenge noise + reverb with complex phase refinement) and 16 kHz `MossFormerGAN_SE_16K`.
    - `clearvoice_models.py`: `FRCRNStrategy` (16 kHz transients), `SuperResolutionStrategy` (48 kHz `MossFormer2_SR_48K` with hybrid MPS/CPU placement), and `SpeechSeparationStrategy` (16 kHz `MossFormer2_SS_16K` foreground voice isolation).
    - `generative.py`: `GenerativeRestorationStrategy` — 44.1 kHz cubic-spline declipping + `VoiceFixer` neural vocoder restoration for mic clipping and room echo.
    - `demucs_vocals.py`: Optional `DemucsVocalStrategy` (`htdemucs`, install `demucs` to strip loud background music).

- `data/`: Recommended location for example audio files used by `generate_noisy.py` and `evaluate.py`.
- `pretrained_models/`: Stores downloaded model weights for `MetricGanStrategy` (e.g. `metricgan-plus-voicebank`).

## High-level pipeline

1. Input audio file (any supported format) is received by the API or loaded by local scripts.
2. `preprocessor.load_and_resample()` loads the file and resamples to 16 kHz (mono) — this ensures the downstream strategy assumptions hold (MetricGAN expects 16 kHz).
3. `AudioEnhancementPipeline` calls the currently selected strategy's `process(audio_signal, sample_rate)` method.
   - `WienerStrategy.process()` computes an STFT, estimates noise PSD from the initial frames, computes a Wiener gain, applies it to the STFT and returns the reconstructed signal.
   - `MetricGanStrategy.process()` converts the numpy audio to a PyTorch tensor, runs the SpeechBrain enhancement model (preloaded at startup), and returns the enhanced waveform. It validates sample rate == 16000.
4. The raw enhanced output is passed to `postprocessor.normalize_and_clean()` which scales/limits the signal to avoid clipping.
5. The final signal is returned (and in the API, written to a temporary WAV returned to the client).

## API behavior (brief)

- `api/main.py` exposes `POST /enhance` which accepts a file upload and a query param `strategy` with allowed values `wiener`, `metricgan`, `deepfilternet`, `mossformer2`, or `generative`.
- Each strategy specifies its native `preferred_sample_rate` (16 kHz for `wiener`/`metricgan`, 48 kHz for `deepfilternet`/`mossformer2`, and 44.1 kHz for `generative`), and `AudioEnhancementPipeline` loads and enhances at that native sample rate without global state races across concurrent requests.
- Heavy 44.1/48 kHz neural models (`deepfilternet`, `mossformer2`, `generative`) lazy-load and cache their weights on first request so server startup stays fast.

## Notes

- `MetricGanStrategy` expects 16 kHz audio. `preprocessor.load_and_resample()` enforces this for files processed through the pipeline.
- The `MetricGanStrategy` uses `speechbrain` and PyTorch; ensure `requirements.txt` includes `speechbrain` and a torch build compatible with your system (CUDA vs CPU).
- Temporary files created by the API are cleaned up for the input file; the output temporary file is written and returned — you may want to add explicit cleanup after the response if long-term storage is a concern.

## Generating test data and evaluating

Generate a noisy sample from a clean WAV file:

```bash
python3 generate_noisy.py
```

Run the enhancement pipeline on it (via the API or directly), then evaluate:

```bash
python3 evaluate.py
```

For meaningful PESQ/STOI results, use matched clean/noisy pairs from the
[Voicebank-DEMAND dataset](https://datashare.ed.ac.uk/handle/10283/2791)
rather than synthetically generated noise — MetricGAN+ was trained on
Voicebank-DEMAND and scores significantly higher on in-distribution data.

## How to run locally

1. Install dependencies:

```bash
python3 -m pip install -r requirements.txt
```

2. Run the interactive Studio UI & API server:

```bash
python3 -m uvicorn api.main:app --reload
```

3. Open the interactive web interface in your browser at:

```text
http://127.0.0.1:8000
```

Upload any standard audio file (`WAV`, `MP3`, `FLAC`, `OGG`, `M4A`, `AAC`, `AIFF`, `OPUS`, `WEBM`) or record from your microphone, select one of the 5 enhancement models, compare before/after waveforms with live A/B playback, and download the cleaned WAV.

4. Or test the HTTP API directly with `curl`:

```bash
curl -X POST "http://127.0.0.1:8000/enhance?strategy=deepfilternet" -F "file=@data/noisy_sample.wav" --output enhanced.wav
```

Swagger API docs are also available at `http://127.0.0.1:8000/docs` and JSON status at `http://127.0.0.1:8000/api/status`.

For offline objective evaluation (`evaluate.py`) and the test suite (`test.py`), install the optional evaluation dependencies (note the `pesq` licensing notice below):

```bash
python3 -m pip install -r requirements-eval.txt
```

## Licensing & Third-Party Attributions

- **Project License:** This repository's original source code is licensed under the **[Apache License 2.0](LICENSE)** (`Copyright 2026 Duc Nguyen`).
- **Attribution Notices:** See **[NOTICE](NOTICE)** and **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)** for the full list of upstream toolkits, pretrained model weight licenses, and required attributions:
  - **DeepFilterNet3** — Dual-licensed `MIT` / `Apache-2.0`
  - **ClearerVoice-Studio (`MossFormer2_SE_48K`, `MossFormerGAN_SE_16K`, `MossFormer2_SR_48K`, `MossFormer2_SS_16K`, `FRCRN_SE_16K`)** — `Apache-2.0`
  - **SpeechBrain & `metricgan-plus-voicebank`** — `Apache-2.0`
  - **VoiceFixer** — `MIT` (code) and **`CC BY 4.0`** (pretrained model weights; attribute Haohe Liu et al.)
  - **Demucs** *(optional)* — `MIT`
- **Important Notice on `pesq` (`requirements-eval.txt`):** The `pesq` Python wrapper is MIT-licensed, but bundles ITU-T P.862 reference C code that restricts external commercial use without a commercial PESQ license from OPTICOM GmbH or Psytechnics Ltd. `pesq` is **only** used in `evaluate.py` and `test.py` and is not imported by the runtime API or enhancement pipeline.

## Responsible Use, Limitations & Deployment Safety

To use and deploy this project responsibly:

1. **Not for Forensic, Legal, Evidentiary, Medical, or Safety-Critical Use:**
   Neural speech enhancement and generative restoration models—especially neural vocoders such as **VoiceFixer (`generative`)** and **Speech Super-Resolution (`super_resolution`)**—reconstruct missing frequency bands and formants probabilistically. They may alter speaker timbre or mis-reconstruct heavily degraded words. Enhanced outputs must **never** be presented as unaltered primary evidence in legal, law-enforcement, journalistic verification, medical, or safety-critical workflows.
2. **Recording Consent & Privacy:**
   Ensure you have the legal right and informed consent of all recorded speakers before capturing audio (including via the browser microphone recorder) or uploading third-party voice recordings, in compliance with applicable recording-consent and privacy laws. Do not use this tool for covert surveillance or unauthorized voice harvesting.
3. **Local Processing & Public Deployment Hardening:**
   By default, the server processes audio locally and deletes temporary input/output files after completion. Before exposing this API on a public network or multi-tenant server, you are responsible for adding authentication, HTTPS/TLS, maximum file-size and duration limits, rate limiting, and proper request logging/retention policies.
4. **No Warranty:**
   Per the Apache License 2.0, this software is provided **"AS IS"** without warranties of any kind; users are solely responsible for validating outputs and complying with applicable laws and upstream model licenses.
