from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import threading
import time
from typing import Optional


class JobCancelledError(Exception):
    """Raised cooperatively inside enhancement loops when a user cancels a job."""


@dataclass
class JobProgress:
    """Thread-safe progress and cooperative cancellation state for an enhancement job."""

    job_id: str
    strategy: str
    status: str = "queued"  # queued | running | done | cancelled | error
    routed_strategy: Optional[str] = None
    routed_reason: str = ""
    stage_index: int = 1
    stage_total: int = 1
    stage_name: str = ""
    chunk_index: int = 0
    chunk_total: int = 0
    percent: float = 0.0
    message: str = "Starting..."
    sample_rate: int = 0
    duration_sec: float = 0.0
    elapsed_ms: float = 0.0
    out_path: Optional[str] = None
    out_filename: str = "enhanced.wav"
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: float = field(default_factory=time.perf_counter)
    cancel_event: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def request_cancel(self) -> None:
        self.cancel_event.set()
        with self._lock:
            if self.status in ("queued", "running"):
                self.message = "Cancelling..."

    def is_cancelled(self) -> bool:
        return self.cancel_event.is_set()

    def set_route(self, routed_id: str, reason: str = "") -> None:
        with self._lock:
            self.routed_strategy = routed_id
            self.routed_reason = reason
            self.message = f"Selected {routed_id}" + (f" ({reason})" if reason else "")

    def set_stage(self, stage_index: int, stage_total: int, stage_name: str = "") -> None:
        with self._lock:
            self.stage_index = max(1, int(stage_index))
            self.stage_total = max(1, int(stage_total))
            self.stage_name = stage_name
            self.chunk_index = 0
            self.chunk_total = 0
            base_pct = ((self.stage_index - 1) / self.stage_total) * 100.0
            self.percent = max(self.percent, round(base_pct, 1))
            prefix = f"Stage {self.stage_index}/{self.stage_total}" if self.stage_total > 1 else ""
            label = f"{prefix} · {stage_name}".strip(" ·")
            self.message = label or "Processing..."

    def set_chunk(self, chunk_index: int, chunk_total: int) -> None:
        with self._lock:
            self.chunk_index = int(chunk_index)
            self.chunk_total = max(1, int(chunk_total))
            stage_span = 100.0 / max(1, self.stage_total)
            stage_base = (self.stage_index - 1) * stage_span
            # Keep progress strictly < 99% until file write completes
            chunk_frac = min(1.0, max(0.0, self.chunk_index / self.chunk_total))
            self.percent = min(99.0, round(stage_base + chunk_frac * stage_span, 1))
            parts = []
            if self.stage_total > 1:
                parts.append(f"Stage {self.stage_index}/{self.stage_total}")
            if self.stage_name:
                parts.append(self.stage_name)
            parts.append(f"Chunk {min(self.chunk_index + 1, self.chunk_total)}/{self.chunk_total}")
            self.message = " · ".join(parts)

    def to_public_dict(self) -> dict:
        with self._lock:
            elapsed = (
                self.elapsed_ms
                if self.status in ("done", "error", "cancelled") and self.elapsed_ms > 0
                else (time.perf_counter() - self.started_at) * 1000.0
            )
            return {
                "job_id": self.job_id,
                "status": self.status,
                "strategy": self.strategy,
                "routed_strategy": self.routed_strategy or self.strategy,
                "routed_reason": self.routed_reason,
                "stage_index": self.stage_index,
                "stage_total": self.stage_total,
                "stage_name": self.stage_name,
                "chunk_index": self.chunk_index,
                "chunk_total": self.chunk_total,
                "percent": self.percent,
                "message": self.message,
                "elapsed_ms": round(elapsed, 0),
                "sample_rate": self.sample_rate,
                "duration_sec": round(self.duration_sec, 2),
                "error": self.error,
            }


_ACTIVE_JOB = threading.local()


@contextmanager
def progress_context(job: Optional[JobProgress]):
    prev = getattr(_ACTIVE_JOB, "job", None)
    _ACTIVE_JOB.job = job
    try:
        yield job
    finally:
        _ACTIVE_JOB.job = prev


def get_active_job() -> Optional[JobProgress]:
    return getattr(_ACTIVE_JOB, "job", None)


def check_cancelled() -> None:
    job = get_active_job()
    if job is not None and job.is_cancelled():
        raise JobCancelledError("Enhancement job was cancelled by the user.")


def report_route(routed_id: str, reason: str = "") -> None:
    job = get_active_job()
    if job is not None:
        job.set_route(routed_id, reason)


def report_stage(stage_index: int, stage_total: int, stage_name: str = "") -> None:
    job = get_active_job()
    if job is not None:
        job.set_stage(stage_index, stage_total, stage_name)


def report_chunk(chunk_index: int, chunk_total: int) -> None:
    job = get_active_job()
    if job is not None:
        job.set_chunk(chunk_index, chunk_total)


def estimate_chunk_count(total_len: int, chunk_len: int, overlap_len: int) -> int:
    if total_len <= chunk_len:
        return 1
    hop_len = max(chunk_len - overlap_len, 1)
    return 1 + int(math.ceil((total_len - chunk_len) / hop_len))
