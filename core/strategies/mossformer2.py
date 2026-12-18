import logging
import os
from typing import Literal, Optional

import librosa
import numpy as np
from scipy.signal import istft, stft
import torch

from .base import EnhancementStrategy
from .device_utils import (
    legacy_torch_load_context,
    process_in_chunks,
    resolve_torch_device,
    rms_normalize,
)

logger = logging.getLogger(__name__)

MossFormerVariant = Literal["MossFormer2_SE_48K", "MossFormerGAN_SE_16K"]


class MossFormer2Strategy(EnhancementStrategy):
    """MossFormer2 speech enhancement trained on diverse DNS-Challenge noise + reverberation,
    with joint magnitude and phase enhancement.

    Supports two pretrained ClearerVoice-Studio variants:
      - 'MossFormer2_SE_48K' (default, 48 kHz): Full-band MossFormer2 trained on diverse
        DNS-Challenge noise and room reverberation, paired with mask-weighted STFT complex
        phase-consistency refinement so suppressed/reverberant bins receive coherent phase
        while high-SNR speech transients retain exact original phase.
      - 'MossFormerGAN_SE_16K' (16 kHz): Dual-head complex MossFormerGAN predicting both
        compressed real and imaginary STFT components directly.
    """

    def __init__(
        self,
        model_name: MossFormerVariant = "MossFormer2_SE_48K",
        checkpoint_root: str = "pretrained_models",
        phase_refinement: bool = True,
        chunk_duration_sec: float = 5.0,
        overlap_duration_sec: float = 0.5,
        device: Optional[str] = None,
        lazy_load: bool = True,
    ):
        if model_name not in ("MossFormer2_SE_48K", "MossFormerGAN_SE_16K"):
            raise ValueError(
                f"Unsupported MossFormer model '{model_name}'. "
                "Choose 'MossFormer2_SE_48K' or 'MossFormerGAN_SE_16K'."
            )

        self.model_name = model_name
        self.preferred_sample_rate = 48000 if model_name == "MossFormer2_SE_48K" else 16000
        self._native_sr = self.preferred_sample_rate
        self.checkpoint_dir = os.path.join(checkpoint_root, model_name)
        self.phase_refinement = bool(phase_refinement)
        self.chunk_duration_sec = float(chunk_duration_sec)
        self.overlap_duration_sec = float(overlap_duration_sec)
        self.device = resolve_torch_device(device, allow_mps=True)

        self._clearvoice = None
        if not lazy_load:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._clearvoice is not None:
            return

        from clearvoice import ClearVoice
        from clearvoice.network_wrapper import network_wrapper

        os.makedirs(self.checkpoint_dir, exist_ok=True)

        with legacy_torch_load_context():
            cv = ClearVoice.__new__(ClearVoice)
            wrapper = network_wrapper()
            wrapper.model_name = self.model_name
            wrapper.load_args_se()
            wrapper.args.task = "speech_enhancement"
            wrapper.args.network = self.model_name
            wrapper.args.checkpoint_dir = self.checkpoint_dir

            if self.model_name == "MossFormer2_SE_48K":
                from clearvoice.networks import CLS_MossFormer2_SE_48K

                speech_model = CLS_MossFormer2_SE_48K(wrapper.args)
            else:
                from clearvoice.networks import CLS_MossFormerGAN_SE_16K

                speech_model = CLS_MossFormerGAN_SE_16K(wrapper.args)

            cv.network_wrapper = wrapper
            cv.models = [speech_model]
        target_device = torch.device(self.device)
        try:
            speech_model.device = target_device
            speech_model.args.use_cuda = 0 if self.device == "cpu" else 1
            speech_model.model.to(target_device)
            speech_model.model.eval()
        except (NotImplementedError, RuntimeError) as exc:
            logger.warning(
                "MossFormer2 could not move to '%s' (%s); falling back to 'cpu'.",
                self.device,
                exc,
            )
            self.device = "cpu"
            speech_model.device = torch.device("cpu")
            speech_model.args.use_cuda = 0
            speech_model.model.to(torch.device("cpu"))
            speech_model.model.eval()

        self._clearvoice = cv

    @staticmethod
    def _refine_complex_phase(
        noisy_chunk: np.ndarray,
        enhanced_chunk: np.ndarray,
        sample_rate: int,
    ) -> np.ndarray:
        """Mask-weighted STFT complex phase consistency refinement.

        Preserves original phase in speech-dominant time-frequency bins (where effective
        gain M -> 1) while replacing corrupted noisy/reverberant phase in suppressed bins
        with STFT-consistent phase estimated from the enhanced harmonic structure.
        """
        nperseg = 1024 if sample_rate >= 32000 else 512
        noverlap = (3 * nperseg) // 4
        eps = 1e-10

        _, _, z_noisy = stft(
            noisy_chunk, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
        )
        _, _, z_enh = stft(
            enhanced_chunk, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
        )

        mag_noisy = np.abs(z_noisy)
        mag_enh = np.abs(z_enh)

        # Effective speech dominance weight per bin in [0, 1]
        speech_weight = np.clip(mag_enh / (mag_noisy + eps), 0.0, 1.0)

        unit_noisy = z_noisy / (mag_noisy + eps)
        unit_consistent = z_enh / (mag_enh + eps)

        # Iterative consistency pass to align inter-frame phase in low-SNR regions
        blended_dir = speech_weight * unit_noisy + (1.0 - speech_weight) * unit_consistent
        blended_phase = blended_dir / (np.abs(blended_dir) + eps)
        z_pass1 = mag_enh * blended_phase

        _, x_pass1 = istft(
            z_pass1, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
        )
        x_pass1 = x_pass1[: len(enhanced_chunk)]
        if len(x_pass1) < len(enhanced_chunk):
            x_pass1 = np.pad(x_pass1, (0, len(enhanced_chunk) - len(x_pass1)))

        _, _, z_re = stft(
            x_pass1, fs=sample_rate, window="hann", nperseg=nperseg, noverlap=noverlap
        )
        unit_re = z_re / (np.abs(z_re) + eps)
        final_dir = speech_weight * unit_noisy + (1.0 - speech_weight) * unit_re
        final_unit = final_dir / (np.abs(final_dir) + eps)

        _, refined = istft(
            mag_enh * final_unit,
            fs=sample_rate,
            window="hann",
            nperseg=nperseg,
            noverlap=noverlap,
        )
        if len(refined) >= len(enhanced_chunk):
            return refined[: len(enhanced_chunk)].astype(np.float32)
        return np.pad(refined, (0, len(enhanced_chunk) - len(refined))).astype(np.float32)

    def _enhance_chunk_native(self, chunk: np.ndarray) -> np.ndarray:
        batch_input = np.reshape(chunk.astype(np.float32), (1, len(chunk)))
        try:
            with torch.no_grad():
                out = self._clearvoice(batch_input, online_write=False)
        except (NotImplementedError, RuntimeError) as exc:
            if self.device != "cpu":
                logger.warning(
                    "MossFormer2 op failed on '%s' (%s); switching to 'cpu'.",
                    self.device,
                    exc,
                )
                self.device = "cpu"
                speech_model = self._clearvoice.models[0]
                speech_model.device = torch.device("cpu")
                speech_model.args.use_cuda = 0
                speech_model.model.to(torch.device("cpu"))
                with torch.no_grad():
                    out = self._clearvoice(batch_input, online_write=False)
            else:
                raise

        enhanced = np.asarray(out, dtype=np.float32).squeeze()
        if len(enhanced) > len(chunk):
            enhanced = enhanced[: len(chunk)]
        elif len(enhanced) < len(chunk):
            enhanced = np.pad(enhanced, (0, len(chunk) - len(enhanced)), mode="constant")

        # MossFormerGAN_SE_16K already predicts real+imag STFT directly; for 48kHz
        # MossFormer2_SE_48K, apply mask-weighted complex phase consistency refinement.
        if self.phase_refinement and self.model_name == "MossFormer2_SE_48K":
            enhanced = self._refine_complex_phase(chunk, enhanced, self._native_sr)

        return enhanced.astype(np.float32)

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio_signal.size == 0:
            return audio_signal.astype(np.float32)

        orig_len = len(audio_signal)
        orig_rms = float(np.sqrt(np.mean(np.square(audio_signal, dtype=np.float64))))
        if orig_rms < 1e-7:
            return np.zeros(orig_len, dtype=np.float32)

        self._ensure_loaded()

        if sample_rate != self._native_sr:
            working = librosa.resample(
                audio_signal.astype(np.float32),
                orig_sr=sample_rate,
                target_sr=self._native_sr,
            )
        else:
            working = audio_signal.astype(np.float32)

        # Level-normalize before chunked MossFormer2 decoding and restore gain afterward
        norm_working, applied_gain = rms_normalize(working, target_dbfs=-25.0)

        enhanced_native = process_in_chunks(
            signal=norm_working,
            sample_rate=self._native_sr,
            chunk_fn=self._enhance_chunk_native,
            chunk_duration_sec=self.chunk_duration_sec,
            overlap_duration_sec=self.overlap_duration_sec,
        )
        enhanced_native = (enhanced_native / applied_gain).astype(np.float32)

        if sample_rate != self._native_sr:
            enhanced_signal = librosa.resample(
                enhanced_native,
                orig_sr=self._native_sr,
                target_sr=sample_rate,
            )
        else:
            enhanced_signal = enhanced_native

        if len(enhanced_signal) > orig_len:
            enhanced_signal = enhanced_signal[:orig_len]
        elif len(enhanced_signal) < orig_len:
            enhanced_signal = np.pad(
                enhanced_signal, (0, orig_len - len(enhanced_signal)), mode="constant"
            )

        return enhanced_signal.astype(np.float32)
