import importlib.util
import logging
from typing import Optional

import librosa
import numpy as np
import torch

from .base import EnhancementStrategy
from .device_utils import resolve_torch_device

logger = logging.getLogger(__name__)


def is_demucs_installed() -> bool:
    return importlib.util.find_spec("demucs") is not None


class DemucsVocalStrategy(EnhancementStrategy):
    """Vocal stem isolation using Hybrid Transformer Demucs v4 (`htdemucs`).

    Removes loud background music, instruments, and soundtracks from speech recordings.
    Requires the optional `demucs` package (`pip install demucs`).
    """

    preferred_sample_rate = 44100

    def __init__(
        self,
        model_name: str = "htdemucs",
        device: Optional[str] = None,
        lazy_load: bool = True,
    ):
        self.model_name = model_name
        self.device = resolve_torch_device(device, allow_mps=True)
        self._model = None
        self._native_sr = 44100
        self._vocals_idx = 3

        if not lazy_load:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return

        if not is_demucs_installed():
            raise RuntimeError(
                "Demucs is not installed. Install it with: pip install demucs"
            )

        from demucs.pretrained import get_model

        model = get_model(self.model_name)
        model.eval()
        self._native_sr = int(getattr(model, "samplerate", 44100))
        sources = list(getattr(model, "sources", ["drums", "bass", "other", "vocals"]))
        self._vocals_idx = sources.index("vocals") if "vocals" in sources else len(sources) - 1

        try:
            model.to(torch.device(self.device))
        except Exception as exc:
            logger.warning("Demucs could not move to '%s' (%s); using 'cpu'.", self.device, exc)
            self.device = "cpu"
            model.to(torch.device("cpu"))

        self._model = model

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio_signal.size == 0:
            return audio_signal.astype(np.float32)

        self._ensure_loaded()
        from demucs.apply import apply_model

        orig_len = len(audio_signal)
        if sample_rate != self._native_sr:
            working = librosa.resample(
                audio_signal.astype(np.float32),
                orig_sr=sample_rate,
                target_sr=self._native_sr,
            )
        else:
            working = audio_signal.astype(np.float32)

        # Demucs expects [batch=1, channels=2, samples]
        stereo = np.stack([working, working], axis=0)
        wav_tensor = torch.from_numpy(stereo).float().unsqueeze(0).to(self.device)

        try:
            with torch.no_grad():
                stems = apply_model(self._model, wav_tensor, device=self.device)
        except Exception as exc:
            if self.device != "cpu":
                logger.warning("Demucs failed on '%s' (%s); falling back to 'cpu'.", self.device, exc)
                self.device = "cpu"
                self._model.to(torch.device("cpu"))
                with torch.no_grad():
                    stems = apply_model(self._model, wav_tensor.cpu(), device="cpu")
            else:
                raise

        vocals_stereo = stems[0, self._vocals_idx].detach().cpu().numpy()
        vocals_mono = np.mean(vocals_stereo, axis=0).astype(np.float32)

        if sample_rate != self._native_sr:
            out = librosa.resample(
                vocals_mono, orig_sr=self._native_sr, target_sr=sample_rate
            )
        else:
            out = vocals_mono

        if len(out) > orig_len:
            out = out[:orig_len]
        elif len(out) < orig_len:
            out = np.pad(out, (0, orig_len - len(out)), mode="constant")

        return out.astype(np.float32)
