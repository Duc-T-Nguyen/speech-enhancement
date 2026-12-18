import logging
import sys
import types
from typing import NamedTuple, Optional

import librosa
import numpy as np
import torch

from .base import EnhancementStrategy
from .device_utils import (
    legacy_torch_load_context,
    process_in_chunks,
    resolve_torch_device,
)

logger = logging.getLogger(__name__)


def _ensure_torchaudio_backend_shim() -> None:
    """Provide `torchaudio.backend.common.AudioMetaData` when running on TorchAudio >= 2.1.

    DeepFilterNet imports `AudioMetaData` from `torchaudio.backend.common`, which was
    removed in modern TorchAudio 2.x releases.
    """
    try:
        from torchaudio.backend.common import AudioMetaData  # noqa: F401
        return
    except ImportError:
        pass

    class AudioMetaData(NamedTuple):
        sample_rate: int
        num_frames: int
        num_channels: int
        bits_per_sample: int
        encoding: str

    backend_mod = sys.modules.get("torchaudio.backend")
    if backend_mod is None:
        backend_mod = types.ModuleType("torchaudio.backend")
        sys.modules["torchaudio.backend"] = backend_mod

    common_mod = sys.modules.get("torchaudio.backend.common")
    if common_mod is None:
        common_mod = types.ModuleType("torchaudio.backend.common")
        sys.modules["torchaudio.backend.common"] = common_mod

    common_mod.AudioMetaData = AudioMetaData
    backend_mod.common = common_mod


class DeepFilterNetStrategy(EnhancementStrategy):
    """Full-band (48 kHz) speech enhancement using DeepFilterNet3.

    Combines two stages:
      1. ERB-band spectral envelope filtering to suppress broadband background noise
         without musical-noise artifacts.
      2. Complex-valued periodic deep filtering across speech harmonics (up to ~5 kHz)
         to clean inter-harmonic garbled noise and restore vocal pitch/phase coherence.
    """

    preferred_sample_rate = 48000

    def __init__(
        self,
        model_name: str = "DeepFilterNet3",
        post_filter: bool = False,
        atten_lim_db: Optional[float] = None,
        chunk_duration_sec: float = 10.0,
        overlap_duration_sec: float = 0.5,
        device: Optional[str] = None,
        lazy_load: bool = True,
    ):
        self.model_name = model_name
        self.post_filter = bool(post_filter)
        self.atten_lim_db = atten_lim_db
        self.chunk_duration_sec = float(chunk_duration_sec)
        self.overlap_duration_sec = float(overlap_duration_sec)
        # DeepFilterNet's libdf STFT/ERB feature extractor runs in native Rust on CPU
        # and transfers compact tensors to CUDA or CPU; MPS complex tensor ops are avoided
        # unless CUDA is present, ensuring fast, universal cross-platform execution.
        self.device = resolve_torch_device(device, allow_mps=False)

        self._model = None
        self._df_state = None
        self._native_sr = 48000

        if not lazy_load:
            self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._df_state is not None:
            return

        _ensure_torchaudio_backend_shim()
        import importlib

        df_enhance_mod = importlib.import_module("df.enhance")
        df_utils = importlib.import_module("df.utils")

        target_dev = torch.device(self.device)
        df_utils.get_device = lambda: target_dev
        df_enhance_mod.get_device = lambda: target_dev

        with legacy_torch_load_context():
            model, df_state, _ = df_enhance_mod.init_df(
                model_base_dir=None,
                post_filter=self.post_filter,
                log_level="ERROR",
                log_file=None,
                config_allow_defaults=True,
                default_model=self.model_name,
                mask_only=False,  # Keep both ERB envelope + complex periodic deep filter active
            )

        self._model = model.to(target_dev)
        self._model.eval()
        self._df_state = df_state
        self._native_sr = int(df_state.sr())

    def _enhance_chunk_48k(self, chunk_48k: np.ndarray) -> np.ndarray:
        from df.enhance import enhance as df_enhance_fn

        audio_tensor = torch.from_numpy(chunk_48k).float().unsqueeze(0)  # [1, T]
        with torch.no_grad():
            enhanced_tensor = df_enhance_fn(
                self._model,
                self._df_state,
                audio_tensor,
                pad=True,
                atten_lim_db=self.atten_lim_db,
            )
        return enhanced_tensor.squeeze(0).detach().cpu().numpy().astype(np.float32)

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio_signal.size == 0:
            return audio_signal.astype(np.float32)

        self._ensure_loaded()
        orig_len = len(audio_signal)

        if sample_rate != self._native_sr:
            working_signal = librosa.resample(
                audio_signal.astype(np.float32),
                orig_sr=sample_rate,
                target_sr=self._native_sr,
            )
        else:
            working_signal = audio_signal.astype(np.float32)

        enhanced_48k = process_in_chunks(
            signal=working_signal,
            sample_rate=self._native_sr,
            chunk_fn=self._enhance_chunk_48k,
            chunk_duration_sec=self.chunk_duration_sec,
            overlap_duration_sec=self.overlap_duration_sec,
        )

        if sample_rate != self._native_sr:
            enhanced_signal = librosa.resample(
                enhanced_48k,
                orig_sr=self._native_sr,
                target_sr=sample_rate,
            )
        else:
            enhanced_signal = enhanced_48k

        if len(enhanced_signal) > orig_len:
            enhanced_signal = enhanced_signal[:orig_len]
        elif len(enhanced_signal) < orig_len:
            enhanced_signal = np.pad(
                enhanced_signal, (0, orig_len - len(enhanced_signal)), mode="constant"
            )

        return enhanced_signal.astype(np.float32)
