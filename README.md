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
    - `base.py`: `EnhancementStrategy` abstract base class defining `preferred_sample_rate` and the `process()` interface.
    - `device_utils.py`: Cross-platform PyTorch device resolver (`cuda` / `xpu` / `mps` / `cpu`), `-25 dBFS` RMS normalization, and unity-gain Hann-crossfaded chunking utilities.
    - `wiener.py`: `WienerStrategy` — STFT speech enhancer with two-stage **IMCRA** noise PSD tracking (updates only during speech pauses / low-energy bins), **Ephraim–Malah Decision-Directed** *a priori* SNR, **MMSE-LSA** log-spectral gain, and a **3-bin frequency median + moving-average** gain smoother.
    - `metricgan.py`: `MetricGanStrategy` — SpeechBrain `MetricGAN+` (16 kHz) upgraded with `-25 dBFS` input RMS normalization + scale restoration, 5 s overlapping chunks with 0.5 s Hann crossfades, and cross-platform CUDA/XPU/MPS/CPU execution.
    - `deepfilternet.py`: `DeepFilterNetStrategy` — Full-band 48 kHz `DeepFilterNet3` combining ERB-band spectral envelope filtering with complex-valued periodic deep filtering between speech harmonics.
    - `mossformer2.py`: `MossFormer2Strategy` — Full-band 48 kHz `MossFormer2` (`clearvoice`) trained on diverse DNS-Challenge noise + reverberation, paired with mask-weighted complex STFT phase refinement (plus optional 16 kHz dual-head real/imag `MossFormerGAN_SE_16K`).
    - `generative.py`: `GenerativeRestorationStrategy` — 44.1 kHz cubic-spline waveform declipping + `VoiceFixer` analysis & TFGAN neural vocoder restoration to reconstruct clean vocal formants from room echo and mic clipping.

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
