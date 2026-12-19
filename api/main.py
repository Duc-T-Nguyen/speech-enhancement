import os
from pathlib import Path
import tempfile
import threading
import time
import uuid

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
import soundfile as sf
from starlette.background import BackgroundTask
from starlette.concurrency import run_in_threadpool

from core.pipeline import AudioEnhancementPipeline
from core.preprocessor import SUPPORTED_AUDIO_EXTENSIONS
from core.progress import (
    JobCancelledError,
    JobProgress,
    check_cancelled,
    progress_context,
    report_stage,
)
from core.strategies.composite import AutoRouterStrategy, ChainedStrategy
from core.strategies.registry import build_default_registry

app = FastAPI(title="Speech Enhancement Studio API", version="2.3.0")

STATIC_DIR = Path(__file__).parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

# Centralized plug-and-play strategy registry (single models, multi-stage chains, auto-router)
registry = build_default_registry()
STRATEGIES = registry.as_dict()

# Convenience aliases for backward compatibility with direct module imports
wiener_strategy = registry.get("wiener")
metricgan_strategy = registry.get("metricgan")
deepfilternet_strategy = registry.get("deepfilternet")
mossformer2_strategy = registry.get("mossformer2")
generative_strategy = registry.get("generative")

pipeline = AudioEnhancementPipeline(strategy=wiener_strategy)

# In-memory registry of active/recent async enhancement jobs for live progress & cancellation
JOBS: dict[str, JobProgress] = {}
JOBS_LOCK = threading.Lock()
JOB_TTL_SEC = 900.0  # Prune finished jobs after 15 minutes


def _safe_remove(path: str | None) -> None:
    if path and os.path.exists(path):
        try:
            os.remove(path)
        except OSError:
            pass


def _prune_old_jobs() -> None:
    now = time.time()
    with JOBS_LOCK:
        stale_ids = [
            jid
            for jid, j in JOBS.items()
            if j.status in ("done", "cancelled", "error")
            and (now - j.created_at) > JOB_TTL_SEC
        ]
        for jid in stale_ids:
            job = JOBS.pop(jid, None)
            if job:
                _safe_remove(job.out_path)


def _validate_upload_and_strategy(filename: str | None, strategy: str) -> tuple[str, str]:
    if not registry.contains(strategy):
        available = ", ".join(registry.list_ids())
        raise HTTPException(
            status_code=400,
            detail=f"Unknown strategy '{strategy}'. Available strategies: {available}",
        )

    clean_name = filename or "upload.wav"
    ext = os.path.splitext(clean_name)[1].lower()
    if ext not in SUPPORTED_AUDIO_EXTENSIONS:
        allowed = ", ".join(e.lstrip(".").upper() for e in SUPPORTED_AUDIO_EXTENSIONS)
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{ext or 'unknown'}'. Supported formats: {allowed}",
        )
    return clean_name, ext


def _run_job_worker(job: JobProgress, temp_in_path: str, orig_filename: str) -> None:
    temp_out_path = temp_in_path + "_enhanced.wav"
    selected_strategy = registry.get(job.strategy)
    strategy_info = registry.get_info(job.strategy)

    with job._lock:
        job.status = "running"
        job.started_at = time.perf_counter()
        job.message = f"Loading audio for {strategy_info.name}..."

    try:
        with progress_context(job):
            check_cancelled()
            if not isinstance(selected_strategy, (AutoRouterStrategy, ChainedStrategy)):
                report_stage(1, 1, strategy_info.name)

            enhanced_signal, sr = pipeline.enhance_file(temp_in_path, selected_strategy)
            check_cancelled()

            with job._lock:
                job.message = "Encoding cleaned WAV..."
                job.percent = 99.0

            sf.write(temp_out_path, enhanced_signal, sr)

            elapsed_ms = (time.perf_counter() - job.started_at) * 1000.0
            duration_sec = len(enhanced_signal) / float(sr) if sr > 0 else 0.0
            routed_id = job.strategy
            routed_reason = ""
            if isinstance(selected_strategy, AutoRouterStrategy):
                routed_id = selected_strategy.last_route or job.strategy
                routed_reason = selected_strategy.last_reason or ""

            stem = Path(orig_filename).stem
            with job._lock:
                job.routed_strategy = routed_id
                job.routed_reason = routed_reason
                job.sample_rate = int(sr)
                job.duration_sec = duration_sec
                job.elapsed_ms = elapsed_ms
                job.out_path = temp_out_path
                job.out_filename = f"{stem}_{routed_id}_cleaned.wav"
                job.percent = 100.0
                job.message = "Completed"
                job.status = "done"

    except JobCancelledError:
        _safe_remove(temp_out_path)
        with job._lock:
            job.elapsed_ms = (time.perf_counter() - job.started_at) * 1000.0
            job.status = "cancelled"
            job.message = "Cancelled by user"
    except Exception as exc:
        _safe_remove(temp_out_path)
        with job._lock:
            job.elapsed_ms = (time.perf_counter() - job.started_at) * 1000.0
            job.status = "error"
            job.error = str(exc)
            job.message = f"Error: {exc}"
    finally:
        _safe_remove(temp_in_path)


def _cleanup_job_after_download(job_id: str) -> None:
    with JOBS_LOCK:
        job = JOBS.pop(job_id, None)
    if job:
        _safe_remove(job.out_path)


@app.get("/", include_in_schema=False)
def serve_ui():
    if not INDEX_HTML.exists():
        return {
            "status": "online",
            "message": "Speech Enhancement API now running",
            "available_strategies": registry.list_ids(),
        }
    return FileResponse(path=str(INDEX_HTML), media_type="text/html")


@app.get("/api/status")
def read_status():
    return {
        "status": "online",
        "message": "Speech Enhancement API now running",
        "available_strategies": registry.list_ids(),
        "strategies": registry.list_metadata(),
        "supported_formats": list(SUPPORTED_AUDIO_EXTENSIONS),
    }


@app.post("/api/jobs")
async def start_enhancement_job(
    file: UploadFile = File(...),
    strategy: str = Query(
        default="auto",
        description="Registered strategy ID (see GET /api/status).",
    ),
):
    """Start an asynchronous enhancement job that supports live progress polling and cancellation."""
    _prune_old_jobs()
    filename, ext = _validate_upload_and_strategy(file.filename, strategy)

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_in:
        content = await file.read()
        temp_in.write(content)
        temp_in_path = temp_in.name

    job_id = uuid.uuid4().hex
    job = JobProgress(job_id=job_id, strategy=strategy)
    with JOBS_LOCK:
        JOBS[job_id] = job

    worker = threading.Thread(
        target=_run_job_worker,
        args=(job, temp_in_path, filename),
        daemon=True,
    )
    worker.start()

    return job.to_public_dict()


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job.to_public_dict()


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    job.request_cancel()
    return job.to_public_dict()


@app.get("/api/jobs/{job_id}/result")
def download_job_result(job_id: str):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    if job.status != "done" or not job.out_path or not os.path.exists(job.out_path):
        raise HTTPException(
            status_code=409,
            detail=f"Job '{job_id}' is not ready (status: {job.status}).",
        )

    headers = {
        "X-Strategy": job.strategy,
        "X-Routed-Strategy": job.routed_strategy or job.strategy,
        "X-Routed-Reason": job.routed_reason,
        "X-Sample-Rate": str(job.sample_rate),
        "X-Duration-Sec": f"{job.duration_sec:.2f}",
        "X-Processing-Time-Ms": f"{job.elapsed_ms:.0f}",
        "Access-Control-Expose-Headers": (
            "X-Strategy, X-Routed-Strategy, X-Routed-Reason, "
            "X-Sample-Rate, X-Duration-Sec, X-Processing-Time-Ms"
        ),
    }

    return FileResponse(
        path=job.out_path,
        media_type="audio/wav",
        filename=job.out_filename,
        headers=headers,
        background=BackgroundTask(_cleanup_job_after_download, job_id),
    )


@app.post("/enhance")
async def enhance_audio(
    file: UploadFile = File(...),
    strategy: str = Query(
        default="wiener",
        description="Registered strategy ID (see GET /api/status for all available strategies, chains, and 'auto').",
    ),
):
    filename, ext = _validate_upload_and_strategy(file.filename, strategy)
    selected_strategy = registry.get(strategy)

    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_in:
        content = await file.read()
        temp_in.write(content)
        temp_in_path = temp_in.name

    temp_out_path = temp_in_path + "_enhanced.wav"

    def _run_enhancement():
        t0 = time.perf_counter()
        signal, sr = pipeline.enhance_file(temp_in_path, selected_strategy)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        routed_id = strategy
        routed_reason = ""
        if isinstance(selected_strategy, AutoRouterStrategy):
            routed_id = selected_strategy.last_route or strategy
            routed_reason = selected_strategy.last_reason or ""
        return signal, sr, elapsed_ms, routed_id, routed_reason

    try:
        enhanced_signal, sr, elapsed_ms, routed_id, routed_reason = (
            await run_in_threadpool(_run_enhancement)
        )
        duration_sec = len(enhanced_signal) / float(sr) if sr > 0 else 0.0

        await run_in_threadpool(sf.write, temp_out_path, enhanced_signal, sr)

        stem = Path(filename).stem
        out_filename = f"{stem}_{routed_id}_cleaned.wav"

        headers = {
            "X-Strategy": strategy,
            "X-Routed-Strategy": routed_id,
            "X-Routed-Reason": routed_reason,
            "X-Sample-Rate": str(sr),
            "X-Duration-Sec": f"{duration_sec:.2f}",
            "X-Processing-Time-Ms": f"{elapsed_ms:.0f}",
            "Access-Control-Expose-Headers": (
                "X-Strategy, X-Routed-Strategy, X-Routed-Reason, "
                "X-Sample-Rate, X-Duration-Sec, X-Processing-Time-Ms"
            ),
        }

        return FileResponse(
            path=temp_out_path,
            media_type="audio/wav",
            filename=out_filename,
            headers=headers,
            background=BackgroundTask(_safe_remove, temp_out_path),
        )
    except Exception as error:
        _safe_remove(temp_out_path)
        raise HTTPException(
            status_code=500, detail=f"Processing error: {str(error)}"
        ) from error
    finally:
        _safe_remove(temp_in_path)
