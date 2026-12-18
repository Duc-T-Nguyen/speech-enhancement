import logging
from typing import Optional

import numpy as np
import torch
from speechbrain.inference.enhancement import SpectralMaskEnhancement

from .base import EnhancementStrategy
from .device_utils import process_in_chunks, resolve_torch_device, rms_normalize

logger = logging.getLogger(__name__)


class MetricGanStrategy(EnhancementStrategy):
    """SpeechBrain MetricGAN+ enhancement with input RMS leveling (-25 dBFS),
    overlapping Hann-crossfaded chunk inference, and cross-platform device support
    (CUDA/ROCm, Intel XPU, Apple Silicon MPS, and CPU fallback).
    """

    preferred_sample_rate = 16000

    def __init__(
        self,
        device: Optional[str] = None,
        savedir: str = "pretrained_models/metricgan-plus-voicebank",
        target_dbfs: float = -25.0,
        chunk_duration_sec: float = 5.0,
        overlap_duration_sec: float = 0.5,
    ):
        if not (0.0 <= overlap_duration_sec < chunk_duration_sec / 2.0):
            raise ValueError(
                f"overlap_duration_sec ({overlap_duration_sec}) must be >= 0 and less than "
                f"half of chunk_duration_sec ({chunk_duration_sec})."
            )

        self.savedir = savedir
        self.target_dbfs = float(target_dbfs)
        self.chunk_duration_sec = float(chunk_duration_sec)
        self.overlap_duration_sec = float(overlap_duration_sec)

        self.device = resolve_torch_device(device, allow_mps=True)
        self.enhance_model = self._load_model(self.device)

    def _load_model(self, device: str) -> SpectralMaskEnhancement:
        # SpeechBrain 1.1.x only sets `self.device_type` for "cpu" and "cuda" inside
        # Pretrained.__init__, raising AttributeError if "mps" or "xpu" is passed directly.
        # For non-CUDA accelerators, initialize on "cpu" first and then move modules over.
        init_device = device if (device == "cpu" or device.startswith("cuda")) else "cpu"

        try:
            model = SpectralMaskEnhancement.from_hparams(
                source="speechbrain/metricgan-plus-voicebank",
                savedir=self.savedir,
                run_opts={"device": init_device},
            )
            if init_device != device:
                target = torch.device(device)
                model.device = device
                model.device_type = target.type
                model.to(target)
                for mod in model.mods.values():
                    if mod is not None:
                        mod.to(target)
            return model
        except Exception as exc:
            if device != "cpu":
                logger.warning(
                    "MetricGAN+ failed to initialize on '%s' (%s); falling back to 'cpu'.",
                    device,
                    exc,
                )
                self.device = "cpu"
                return SpectralMaskEnhancement.from_hparams(
                    source="speechbrain/metricgan-plus-voicebank",
                    savedir=self.savedir,
                    run_opts={"device": "cpu"},
                )
            raise

    def _enhance_chunk(self, chunk: np.ndarray) -> np.ndarray:
        noisy_tensor = torch.from_numpy(chunk).float().unsqueeze(0).to(self.device)
        lengths = torch.tensor([1.0], device=self.device)

        try:
            with torch.no_grad():
                enhanced_tensor = self.enhance_model.enhance_batch(
                    noisy_tensor, lengths=lengths
                )
        except Exception as exc:
            if self.device != "cpu":
                logger.warning(
                    "MetricGAN+ runtime op unsupported on '%s' (%s); switching model to 'cpu'.",
                    self.device,
                    exc,
                )
                self.device = "cpu"
                self.enhance_model = self._load_model("cpu")
                noisy_tensor = torch.from_numpy(chunk).float().unsqueeze(0).to("cpu")
                lengths = torch.tensor([1.0], device="cpu")
                with torch.no_grad():
                    enhanced_tensor = self.enhance_model.enhance_batch(
                        noisy_tensor, lengths=lengths
                    )
            else:
                raise

        return enhanced_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if sample_rate != 16000:
            raise ValueError(
                f"MetricGan strategy expects 16kHz audio but got {sample_rate} Hz. "
                "Please have pipeline resample before using MetricGan strategy."
            )

        if audio_signal.size == 0:
            return audio_signal.astype(np.float32)

        orig_len = len(audio_signal)
        orig_rms = float(np.sqrt(np.mean(np.square(audio_signal, dtype=np.float64))))
        if orig_rms < 1e-7:
            return np.zeros(orig_len, dtype=np.float32)

        # Normalize to -25 dBFS RMS to match VoiceBank-DEMAND training distribution
        norm_signal, applied_gain = rms_normalize(
            audio_signal, target_dbfs=self.target_dbfs
        )

        # Process in overlapping 4-6s chunks (default 5.0s) with 0.5s Hann crossfades
        enhanced_norm = process_in_chunks(
            signal=norm_signal,
            sample_rate=sample_rate,
            chunk_fn=self._enhance_chunk,
            chunk_duration_sec=self.chunk_duration_sec,
            overlap_duration_sec=self.overlap_duration_sec,
        )

        # Restore original signal scale
        enhanced_signal = (enhanced_norm / applied_gain).astype(np.float32)

        if len(enhanced_signal) > orig_len:
            enhanced_signal = enhanced_signal[:orig_len]
        elif len(enhanced_signal) < orig_len:
            enhanced_signal = np.pad(
                enhanced_signal, (0, orig_len - len(enhanced_signal)), mode="constant"
            )

        return enhanced_signal
