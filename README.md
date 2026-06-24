# Speech Enhancement — Project Overview and Pipeline

This document explains the repository structure, the audio enhancement pipeline, and how the main components interact.

## Repository layout

- `api/main.py`: FastAPI HTTP server exposing the `/enhance` endpoint. It initializes enhancement strategies and uses `AudioEnhancementPipeline` to process uploaded audio files.
- `generate_noisy.py`: Small script to synthesize noisy audio from a clean sample for testing.
- `evaluate.py`: Utility to compute objective metrics (SNR, PESQ, STOI) comparing clean / noisy / enhanced audio.
- `requirements.txt`: Python dependencies required to run the project.

- `core/`
  - `pipeline.py`: The central `AudioEnhancementPipeline` class that wires preprocessor -> strategy -> postprocessor.
  - `preprocessor.py`: Loads and resamples audio to the target sample rate (default 16 kHz).
  - `postprocessor.py`: Normalization and light cleaning of the enhanced signal.
  - `strategies/`:
    - `base.py`: `EnhancementStrategy` abstract base class defining the `process()` interface.
    - `wiener.py`: `WienerStrategy` — a classical STFT-based Wiener filter implementation (fast, deterministic).
    - `metricgan.py`: `MetricGanStrategy` — learned enhancement using SpeechBrain's `SpectralMaskEnhancement` (higher quality for low SNR, but heavier to load/run).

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

- `api/main.py` exposes `POST /enhance` which accepts a file upload and a query param `strategy` with allowed values `wiener` or `metricgan`.
- The API initializes `WienerStrategy` and `MetricGanStrategy` once at startup, keeps them in `STRATEGIES`, and switches `pipeline.strategy` per request.
- MetricGAN can be slow to initialize, so startup-time loading is deliberate to avoid repeated per-request overhead.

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

2. Run the API server (development):

```bash
python3 -m uvicorn api.main:app --reload
```

3. Test with `curl` (example):

```bash
curl -X POST "http://127.0.0.1:8000/enhance?strategy=wiener" -F "file=@data/noisy_sample.wav" --output enhanced.wav
```

Or use the web UI at `http://127.0.0.1:8000/docs` (FastAPI automatic docs).
