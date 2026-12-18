import logging
import os
import shutil
from typing import Literal, Optional

import librosa
import numpy as np
from scipy.interpolate import CubicSpline

from .base import EnhancementStrategy
from .device_utils import (
    legacy_torch_load_context,
    process_in_chunks,
    resolve_torch_device,
    rms_normalize,
)

logger = logging.getLogger(__name__)


class GenerativeRestorationStrategy(EnhancementStrategy):
    """Generative speech restoration for recordings degraded by room echo (reverberation),
    microphone clipping, bandwidth loss, and heavy distortion.

    Pipeline:
      1. Cubic-spline waveform declipping pre-conditioner repairs flat-topped hard-clipped
         excursions to suppress broadband clipping harmonics prior to mel analysis.
      2. VoiceFixer analysis network + 44.1 kHz TFGAN neural vocoder generatively
         reconstructs clean vocal formants and harmonic structure while stripping room
         reverberation tails and severe distortion.
    """

    preferred_sample_rate = 44100

    def __init__(
        self,
        mode: Literal[0, 1, 2] = 0,
        enable_declip: bool = True,
        clip_threshold_ratio: float = 0.97,
        chunk_duration_sec: float = 8.0,
        overlap_duration_sec: float = 0.5,
        device: Optional[str] = None,
        lazy_load: bool = True,
    ):
        if mode not in (0, 1, 2):
            raise ValueError(f"VoiceFixer mode must be 0, 1, or 2, got {mode}.")

        self.mode = int(mode)
        self.enable_declip = bool(enable_declip)
        self.clip_threshold_ratio = float(np.clip(clip_threshold_ratio, 0.80, 0.999))
        self.chunk_duration_sec = float(chunk_duration_sec)
        self.overlap_duration_sec = float(overlap_duration_sec)
        # VoiceFixer internally supports CUDA or CPU tensors (`cuda: bool`).
        resolved = resolve_torch_device(device, allow_mps=False)
        self.use_cuda = resolved.startswith("cuda")
        self.device = "cuda" if self.use_cuda else "cpu"

        self._native_sr = 44100
        self._voicefixer = None

        if not lazy_load:
            self._ensure_loaded()

    @staticmethod
    def _ensure_weights_cached() -> None:
        """Ensure VoiceFixer checkpoints exist locally, pulling from Hugging Face CDN
        mirrors if needed to avoid Zenodo HTTP 429 rate-limiting on `import voicefixer`.
        """
        cache_root = os.path.join(os.path.expanduser("~"), ".cache", "voicefixer")
        required = {
            "vf.ckpt": os.path.join(
                cache_root, "analysis_module", "checkpoints", "vf.ckpt"
            ),
            "model.ckpt-1490000_trimed.pt": os.path.join(
                cache_root, "synthesis_module", "44100", "model.ckpt-1490000_trimed.pt"
            ),
        }

        # Remove partial/0-byte files left by interrupted Zenodo downloads
        missing = {}
        for filename, target_path in required.items():
            if os.path.exists(target_path) and os.path.getsize(target_path) > 1_000_000:
                continue
            if os.path.exists(target_path):
                try:
                    os.remove(target_path)
                except OSError:
                    pass
            missing[filename] = target_path

        if not missing:
            return

        from huggingface_hub import hf_hub_download, list_repo_files

        hf_mirrors = [
            "Diogodiogod/voicefixer-models",
            "teamup-tech/VoiceFixer-weights",
        ]

        for filename, target_path in list(missing.items()):
            os.makedirs(os.path.dirname(target_path), exist_ok=True)
            for repo_id in hf_mirrors:
                try:
                    repo_files = list_repo_files(repo_id=repo_id)
                    matched = next(
                        (rf for rf in repo_files if os.path.basename(rf) == filename),
                        None,
                    )
                    if matched is None:
                        continue
                    downloaded = hf_hub_download(repo_id=repo_id, filename=matched)
                    shutil.copyfile(downloaded, target_path)
                    if os.path.getsize(target_path) > 1_000_000:
                        missing.pop(filename, None)
                        break
                except Exception as exc:
                    logger.warning(
                        "Mirror '%s' failed for '%s' (%s); trying next source.",
                        repo_id,
                        filename,
                        exc,
                    )

    def _ensure_loaded(self) -> None:
        if self._voicefixer is not None:
            return

        self._ensure_weights_cached()

        # Lazy import because `import voicefixer` verifies TFGAN/analysis weights on import
        with legacy_torch_load_context():
            from voicefixer import VoiceFixer

            self._voicefixer = VoiceFixer()

    @staticmethod
    def declip_waveform(
        signal: np.ndarray,
        threshold_ratio: float = 0.97,
        max_clipped_run: int = 128,
    ) -> np.ndarray:
        """Repair hard-clipped waveform plateaus via local cubic-spline interpolation."""
        peak = float(np.max(np.abs(signal)))
        if peak < 1e-4:
            return signal.astype(np.float32)

        clip_level = threshold_ratio * peak
        clipped_mask = np.abs(signal) >= clip_level

        # Require at least 2 consecutive samples near the ceiling to avoid altering clean peaks
        consecutive_clipped = clipped_mask & (
            np.roll(clipped_mask, 1) | np.roll(clipped_mask, -1)
        )
        consecutive_clipped[0] = False
        consecutive_clipped[-1] = False

        if not np.any(consecutive_clipped):
            return signal.astype(np.float32)

        repaired = signal.astype(np.float64).copy()
        diff = np.diff(consecutive_clipped.astype(np.int8))
        starts = np.where(diff == 1)[0] + 1
        ends = np.where(diff == -1)[0] + 1

        n = len(repaired)
        context = 4
        for s, e in zip(starts, ends):
            run_len = e - s
            if run_len <= 0 or run_len > max_clipped_run:
                continue
            left_start = max(0, s - context)
            right_end = min(n, e + context)
            anchor_idx = np.concatenate(
                [np.arange(left_start, s), np.arange(e, right_end)]
            )
            # Keep only unclipped anchors
            anchor_idx = anchor_idx[~consecutive_clipped[anchor_idx]]
            if len(anchor_idx) < 4:
                continue
            spline = CubicSpline(anchor_idx, repaired[anchor_idx], bc_type="natural")
            repaired[s:e] = spline(np.arange(s, e))

        # Rescale smoothly if spline peaks exceed [-1.0, 1.0]
        new_peak = float(np.max(np.abs(repaired)))
        if new_peak > 1.0:
            repaired /= new_peak

        return repaired.astype(np.float32)

    def _restore_chunk_44k(self, chunk_44k: np.ndarray) -> np.ndarray:
        # Match input/output RMS per chunk because neural vocoders synthesize at canonical energy
        chunk_rms = float(np.sqrt(np.mean(np.square(chunk_44k, dtype=np.float64))))
        if chunk_rms < 1e-6:
            return np.zeros_like(chunk_44k, dtype=np.float32)

        restored = self._voicefixer.restore_inmem(
            wav_10k=chunk_44k.astype(np.float32),
            cuda=self.use_cuda,
            mode=self.mode,
        )
        restored = np.asarray(restored, dtype=np.float32).squeeze()

        out_rms = float(np.sqrt(np.mean(np.square(restored, dtype=np.float64))))
        if out_rms > 1e-6:
            restored = restored * (chunk_rms / out_rms)

        if len(restored) > len(chunk_44k):
            restored = restored[: len(chunk_44k)]
        elif len(restored) < len(chunk_44k):
            restored = np.pad(
                restored, (0, len(chunk_44k) - len(restored)), mode="constant"
            )
        return restored.astype(np.float32)

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio_signal.size == 0:
            return audio_signal.astype(np.float32)

        orig_len = len(audio_signal)
        orig_rms = float(np.sqrt(np.mean(np.square(audio_signal, dtype=np.float64))))
        if orig_rms < 1e-7:
            return np.zeros(orig_len, dtype=np.float32)

        self._ensure_loaded()

        working = audio_signal.astype(np.float32)
        if self.enable_declip:
            working = self.declip_waveform(
                working, threshold_ratio=self.clip_threshold_ratio
            )

        if sample_rate != self._native_sr:
            working_44k = librosa.resample(
                working, orig_sr=sample_rate, target_sr=self._native_sr
            )
        else:
            working_44k = working

        norm_44k, applied_gain = rms_normalize(working_44k, target_dbfs=-22.0)

        restored_44k = process_in_chunks(
            signal=norm_44k,
            sample_rate=self._native_sr,
            chunk_fn=self._restore_chunk_44k,
            chunk_duration_sec=self.chunk_duration_sec,
            overlap_duration_sec=self.overlap_duration_sec,
        )
        restored_44k = (restored_44k / applied_gain).astype(np.float32)

        if sample_rate != self._native_sr:
            restored_signal = librosa.resample(
                restored_44k, orig_sr=self._native_sr, target_sr=sample_rate
            )
        else:
            restored_signal = restored_44k

        if len(restored_signal) > orig_len:
            restored_signal = restored_signal[:orig_len]
        elif len(restored_signal) < orig_len:
            restored_signal = np.pad(
                restored_signal, (0, orig_len - len(restored_signal)), mode="constant"
            )

        return restored_signal.astype(np.float32)
