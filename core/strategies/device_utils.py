from contextlib import contextmanager
import logging
import os
from typing import Callable, Optional

import numpy as np
import torch

from core.progress import check_cancelled, estimate_chunk_count, report_chunk

# Allow individual unsupported PyTorch ops on Apple Silicon MPS to fall back
# cleanly to CPU kernels instead of raising runtime errors.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

logger = logging.getLogger(__name__)


@contextmanager
def legacy_torch_load_context():
    """Temporarily allow loading legacy PyTorch checkpoints on PyTorch 2.6+ and non-CUDA hosts.

    Third-party speech checkpoints (e.g., VoiceFixer, ClearVoice, DeepFilterNet) often store
    training configs or tensors serialized on CUDA without `weights_only=False` or `map_location`.
    """
    orig_load = torch.load

    def _patched_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        if "map_location" not in kwargs and not torch.cuda.is_available():
            kwargs["map_location"] = torch.device("cpu")
        return orig_load(*args, **kwargs)

    torch.load = _patched_load
    try:
        yield
    finally:
        torch.load = orig_load


def _is_mps_available() -> bool:
    """Safely check Apple Silicon MPS availability across all OSes and PyTorch builds."""
    try:
        mps_backend = getattr(torch.backends, "mps", None)
        return bool(
            mps_backend is not None
            and mps_backend.is_built()
            and mps_backend.is_available()
        )
    except Exception:
        return False


def _is_xpu_available() -> bool:
    """Safely check Intel XPU availability if supported by the installed PyTorch build."""
    try:
        xpu_mod = getattr(torch, "xpu", None)
        return bool(xpu_mod is not None and xpu_mod.is_available())
    except Exception:
        return False


def resolve_torch_device(
    requested_device: Optional[str] = None,
    allow_mps: bool = True,
) -> str:
    """Resolve the best available PyTorch compute device across diverse hardware.

    Priority when `requested_device` is None or 'auto':
      1. Environment variable `SPEECH_ENHANCEMENT_DEVICE` (if set)
      2. 'cuda' (NVIDIA CUDA / AMD ROCm)
      3. 'xpu'  (Intel Arc / Data Center GPU)
      4. 'mps'  (Apple Silicon Metal Performance Shaders, when `allow_mps=True`)
      5. 'cpu'  (Universal fallback for Intel/ARM CPUs on Linux, Windows, macOS)

    If a specific device is requested (e.g., 'mps' on a Linux server or 'cuda' on
    a CPU-only machine) and is unavailable, logs a warning and falls back gracefully.
    """
    choice = (requested_device or os.environ.get("SPEECH_ENHANCEMENT_DEVICE") or "auto").strip().lower()

    if choice not in ("", "auto"):
        if choice.startswith("cuda"):
            if torch.cuda.is_available():
                return choice
            logger.warning("Requested device '%s' is unavailable; falling back to auto-detection.", choice)
        elif choice == "mps":
            if allow_mps and _is_mps_available():
                return "mps"
            logger.warning("Requested device 'mps' is unavailable or disabled; falling back to auto-detection.")
        elif choice.startswith("xpu"):
            if _is_xpu_available():
                return choice
            logger.warning("Requested device '%s' is unavailable; falling back to auto-detection.", choice)
        elif choice == "cpu":
            return "cpu"
        else:
            logger.warning("Unrecognized device '%s'; falling back to auto-detection.", choice)

    if torch.cuda.is_available():
        return "cuda"
    if _is_xpu_available():
        return "xpu"
    if allow_mps and _is_mps_available():
        return "mps"
    return "cpu"


def rms_normalize(
    signal: np.ndarray,
    target_dbfs: float = -25.0,
    max_gain_db: float = 40.0,
    silence_floor: float = 1e-7,
) -> tuple[np.ndarray, float]:
    """Normalize waveform RMS to `target_dbfs` (default -25 dBFS) and return (normalized, gain).

    Restore original loudness scale after inference by dividing by `gain`.
    """
    orig_rms = float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))
    if orig_rms < silence_floor:
        return signal.astype(np.float32), 1.0

    target_rms = 10.0 ** (target_dbfs / 20.0)
    max_linear_gain = 10.0 ** (abs(max_gain_db) / 20.0)
    min_linear_gain = 1.0 / max_linear_gain

    gain = float(np.clip(target_rms / orig_rms, min_linear_gain, max_linear_gain))
    return (signal * gain).astype(np.float32), gain


def process_in_chunks(
    signal: np.ndarray,
    sample_rate: int,
    chunk_fn: Callable[[np.ndarray], np.ndarray],
    chunk_duration_sec: float = 5.0,
    overlap_duration_sec: float = 0.5,
) -> np.ndarray:
    """Process a 1D waveform in overlapping windows with unity-gain Hann crossfades.

    Uses complementary sin^2 / cos^2 half-Hann tapers across each `overlap_duration_sec`
    boundary so adjacent chunks sum to exact unity (1.0) with zero boundary clicks.
    """
    total_len = len(signal)
    if total_len == 0:
        return signal.astype(np.float32)

    chunk_len = max(int(round(chunk_duration_sec * sample_rate)), 1)
    overlap_len = max(int(round(overlap_duration_sec * sample_rate)), 0)
    if overlap_len * 2 >= chunk_len:
        overlap_len = max(chunk_len // 4, 0)

    if total_len <= chunk_len:
        check_cancelled()
        report_chunk(0, 1)
        enhanced = chunk_fn(signal)
        report_chunk(1, 1)
        check_cancelled()
        if len(enhanced) > total_len:
            return enhanced[:total_len].astype(np.float32)
        if len(enhanced) < total_len:
            return np.pad(enhanced, (0, total_len - len(enhanced)), mode="constant").astype(np.float32)
        return enhanced.astype(np.float32)

    hop_len = chunk_len - overlap_len
    total_chunks = estimate_chunk_count(total_len, chunk_len, overlap_len)
    min_stft_len = max(overlap_len * 2, int(round(0.25 * sample_rate)), 512)

    if overlap_len > 0:
        phase = ((np.arange(overlap_len, dtype=np.float32) + 0.5) / overlap_len) * (np.pi / 2.0)
        fade_in = np.sin(phase) ** 2
        fade_out = np.cos(phase) ** 2
    else:
        fade_in = np.empty(0, dtype=np.float32)
        fade_out = np.empty(0, dtype=np.float32)

    output = np.zeros(total_len, dtype=np.float32)
    weight_sum = np.zeros(total_len, dtype=np.float32)

    start = 0
    chunk_idx = 0
    while start < total_len:
        check_cancelled()
        report_chunk(chunk_idx, total_chunks)

        end = min(start + chunk_len, total_len)
        seg_len = end - start
        chunk = signal[start:end]

        # Pad very short final tails so STFT-based models never fail on tiny buffers
        if seg_len < min_stft_len:
            pad_len = min_stft_len - seg_len
            pad_mode = "reflect" if seg_len > 1 else "constant"
            padded_chunk = np.pad(chunk, (0, pad_len), mode=pad_mode)
            enhanced_chunk = chunk_fn(padded_chunk)[:seg_len]
        else:
            enhanced_chunk = chunk_fn(chunk)
            if len(enhanced_chunk) > seg_len:
                enhanced_chunk = enhanced_chunk[:seg_len]
            elif len(enhanced_chunk) < seg_len:
                enhanced_chunk = np.pad(
                    enhanced_chunk, (0, seg_len - len(enhanced_chunk)), mode="constant"
                )

        window = np.ones(seg_len, dtype=np.float32)
        if overlap_len > 0:
            if start > 0:
                fi_len = min(overlap_len, seg_len)
                window[:fi_len] *= fade_in[:fi_len]
            if end < total_len and seg_len >= overlap_len:
                window[-overlap_len:] *= fade_out

        output[start:end] += enhanced_chunk.astype(np.float32) * window
        weight_sum[start:end] += window

        chunk_idx += 1
        report_chunk(chunk_idx, total_chunks)
        check_cancelled()

        if end >= total_len:
            break
        start += hop_len

    return (output / np.maximum(weight_sum, 1e-8)).astype(np.float32)
