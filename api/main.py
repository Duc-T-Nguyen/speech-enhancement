import os
from pathlib import Path
import tempfile
import time
from typing import Literal

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
import soundfile as sf
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from core.pipeline import AudioEnhancementPipeline
from core.preprocessor import SUPPORTED_AUDIO_EXTENSIONS
from core.strategies.deepfilternet import DeepFilterNetStrategy
from core.strategies.generative import GenerativeRestorationStrategy
from core.strategies.metricgan import MetricGanStrategy
from core.strategies.mossformer2 import MossFormer2Strategy
from core.strategies.wiener import WienerStrategy

app = FastAPI(title="Speech Enhancement Studio API", version="2.1.0")

STATIC_DIR = Path(__file__).parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

# Initialize lightweight & locally cached strategies eagerly, and lazy-load heavy
# 44.1/48 kHz neural models on first request so startup stays fast while caching weights
# in memory across subsequent requests.
wiener_strategy = WienerStrategy(noise_duration_sec=0.5)
metricgan_strategy = MetricGanStrategy()
deepfilternet_strategy = DeepFilterNetStrategy(lazy_load=True)
mossformer2_strategy = MossFormer2Strategy(lazy_load=True)
generative_strategy = GenerativeRestorationStrategy(lazy_load=True)

StrategyName = Literal[
    "wiener",
    "metricgan",
    "deepfilternet",
    "mossformer2",
    "generative",
]

STRATEGIES = {
    "wiener": wiener_strategy,
    "metricgan": metricgan_strategy,
    "deepfilternet": deepfilternet_strategy,
    "mossformer2": mossformer2_strategy,
    "generative": generative_strategy,
}

STRATEGY_METADATA = [
    {
        "id": "deepfilternet",
        "name": "DeepFilterNet3",
        "badge": "Recommended · 48 kHz",
        "speed": "Fast",
        "sample_rate": 48000,
        "description": "Full-band ERB envelope + complex periodic harmonic deep filtering. Best all-around choice for broadband noise and garbled speech.",
    },
    {
        "id": "mossformer2",
        "name": "MossFormer2",
        "badge": "Noise + Reverb · 48 kHz",
        "speed": "Medium",
        "sample_rate": 48000,
        "description": "Trained on diverse DNS-Challenge noise and room reverberation, with mask-weighted complex STFT phase refinement.",
    },
    {
        "id": "generative",
        "name": "Generative Restoration",
        "badge": "Echo & Clipping · 44.1 kHz",
        "speed": "Thorough",
        "sample_rate": 44100,
        "description": "Cubic-spline waveform declipping + VoiceFixer neural vocoder to reconstruct clean vocal formants from mic clipping or heavy room echo.",
    },
    {
        "id": "metricgan",
        "name": "MetricGAN+",
        "badge": "Low SNR · 16 kHz",
        "speed": "Fast",
        "sample_rate": 16000,
        "description": "SpeechBrain MetricGAN+ with -25 dBFS RMS leveling and 5s Hann-crossfaded chunking for consistent low-SNR enhancement.",
    },
    {
        "id": "wiener",
        "name": "Wiener IMCRA + MMSE-LSA",
        "badge": "Classical DSP · 16 kHz",
        "speed": "Instant",
        "sample_rate": 16000,
        "description": "Zero-ML IMCRA pause-gated noise tracking, Decision-Directed SNR, MMSE-LSA gain, and 3-bin frequency smoothing.",
    },
]

pipeline = AudioEnhancementPipeline(strategy=wiener_strategy)


def _safe_remove(path: str) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


@app.get("/", include_in_schema=False)
def serve_ui():
    if not INDEX_HTML.exists():
        return {
            "status": "online",
            "message": "Speech Enhancement API now running",
            "available_strategies": list(STRATEGIES.keys()),
        }
    return FileResponse(path=str(INDEX_HTML), media_type="text/html")


@app.get("/api/status")
def read_status():
    return {
        "status": "online",
        "message": "Speech Enhancement API now running",
        "available_strategies": list(STRATEGIES.keys()),
        "strategies": STRATEGY_METADATA,
        "supported_formats": list(SUPPORTED_AUDIO_EXTENSIONS),
    }


@app.post("/enhance")
async def enhance_audio(
    file: UploadFile = File(...),
    strategy: StrategyName = Query(
        default="wiener",
        description=(
            "Enhancement strategy: "
            "'wiener' (IMCRA + Decision-Directed MMSE-LSA), "
            "'metricgan' (16 kHz chunked & RMS-normalized MetricGAN+), "
            "'deepfilternet' (48 kHz ERB envelope + complex periodic deep filter), "
            "'mossformer2' (48 kHz DNS-Challenge noise+reverb MossFormer2 with phase refinement), or "
            "'generative' (44.1 kHz declipping + VoiceFixer neural vocoder formant restoration)."
        ),
    ),
):
    filename = file.filename or "upload.wav"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        allowed = ", ".join(e.lstrip(".").upper() for e in SUPPORTED_AUDIO_EXTENSIONS)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext or 'unknown'}'. Supported formats: {allowed}",
        )

    selected_strategy = STRATEGIES[strategy]

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_in:
        content = await file.read()
        temp_in.write(content)
        temp_in_path = temp_in.name

    temp_out_path = temp_in_path + "_enhanced.wav"

    try:
        t0 = time.perf_counter()
        enhanced_signal, sr = await run_in_threadpool(
            pipeline.enhance_file, temp_in_path, selected_strategy
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        duration_sec = len(enhanced_signal) / float(sr) if sr > 0 else 0.0

        await run_in_threadpool(sf.write, temp_out_path, enhanced_signal, sr)

        stem = Path(filename).stem
        out_filename = f"{stem}_{strategy}_cleaned.wav"

        return FileResponse(
            path=temp_out_path,
            media_type="audio/wav",
            filename=out_filename,
            headers={
                "X-Strategy": strategy,
                "X-Sample-Rate": str(sr),
                "X-Duration-Sec": f"{duration_sec:.2f}",
                "X-Processing-Time-Ms": f"{elapsed_ms:.0f}",
                "Access-Control-Expose-Headers": "X-Strategy, X-Sample-Rate, X-Duration-Sec, X-Processing-Time-Ms",
            },
            background=BackgroundTask(_safe_remove, temp_out_path),
        )
    except Exception as error:
        _safe_remove(temp_out_path)
        raise HTTPException(
            status_code=500, detail=f"Processing error: {str(error)}"
        ) from error
    finally:
        _safe_remove(temp_in_path)
