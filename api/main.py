from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import FileResponse
import soundfile as sf
import os
import tempfile
from typing import Literal
from core.pipeline import AudioEnhancementPipeline
from core.strategies.wiener import WienerStrategy
from core.strategies.metricgan import MetricGanStrategy

app = FastAPI(title = "Speech Enhancement API", version = "1.0.0")

# Initialize strategies once at startup — MetricGAN+ in particular is expensive to
# load (downloads/loads model weights), so we pay that cost once, not per-request
wiener_strategy = WienerStrategy(noise_duration_sec=0.5)
metricgan_strategy = MetricGanStrategy()

# Registry of available strategies, keyed by the query param value
STRATEGIES = {
    "wiener": wiener_strategy,
    "metricgan": metricgan_strategy,
}

# Pipeline starts with wiener as the default; strategy is swapped per-request below
pipeline = AudioEnhancementPipeline(strategy=wiener_strategy)

@app.get("/")
def read_root():
    return {"status": "online", "message": "Speech Enhancement API now running", "available_strategies": list(STRATEGIES.keys())}

@app.post("/enhance")
async def enhance_audio(
    file: UploadFile = File(...),
    strategy: Literal["wiener", "metricgan"] = Query(
        default="wiener",
        description="Enhancement strategy to use: 'wiener' (fast, classical) or 'metricgan' (learned model, better at low SNR)"
    ),
):
    if not file.filename.lower().endswith(('.wav', '.mp3', '.flac', '.ogg')):
        raise HTTPException(status_code = 400, detail="Invalid file format. Please upload a file in format: WAV, MP3, FLAC, or OGG")

    # Select the requested strategy — STRATEGIES dict guarantees this never KeyErrors
    # since FastAPI's Literal type already validates the query param before we get here
    pipeline.set_strategy(STRATEGIES[strategy])

    # Temporary file to hold upload
    with tempfile.NamedTemporaryFile(delete= False, suffix= os.path.splitext(file.filename)[1]) as temp_in:
        content = await file.read()
        temp_in.write(content)
        temp_in_path = temp_in.name

    # Temporary file for output
    temp_out_path = temp_in_path.replace(os.path.splitext(temp_in_path)[1], "_enhanced.wav")

    try: 
        # Enhancement pipline
        enhanced_signal, sr = pipeline.enhance_file(temp_in_path)

        # Write enhanced audio
        sf.write(temp_out_path, enhanced_signal, sr)

        # Return the file
        return FileResponse(path = temp_out_path, media_type = "audio/wav", filename = f"enhanced_audio_{strategy}.wav")
    except Exception as error:
        raise HTTPException(status_code = 500, detail = f"Processing error: {str(error)} ")
    finally:
        # Clear Temporary files after response or error situation
        if os.path.exists(temp_in_path):
            os.remove(temp_in_path)