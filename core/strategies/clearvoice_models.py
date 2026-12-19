import logging
import os
from typing import Optional

import librosa
import numpy as np
import torch

from .base import EnhancementStrategy
from .device_utils import (
    legacy_torch_load_context,
    process_in_chunks,
    resolve_torch_device,
    rms_normalize,
)

logger = logging.getLogger(__name__)


class _BaseClearVoiceStrategy(EnhancementStrategy):
    """Shared loader, chunking, and cross-platform device management for ClearVoice models."""

    _task: str = "speech_enhancement"
    _model_name: str = ""
    _native_sr: int = 16000
    _allow_mps: bool = True

    def __init__(
        self,
        checkpoint_root: str = "pretrained_models",
        chunk_duration_sec: float = 5.0,
        overlap_duration_sec: float = 0.5,
        device: Optional[str] = None,
        lazy_load: bool = True,
    ):
        self.preferred_sample_rate = self._native_sr
        self.checkpoint_dir = os.path.join(checkpoint_root, self._model_name)
        self.chunk_duration_sec = float(chunk_duration_sec)
        self.overlap_duration_sec = float(overlap_duration_sec)
        self.device = resolve_torch_device(device, allow_mps=self._allow_mps)
        self._clearvoice = None

        if not lazy_load:
            self._ensure_loaded()

    def _build_speech_model(self, wrapper):
        raise NotImplementedError

    def _move_speech_model(self, speech_model, device_str: str) -> None:
        target = torch.device(device_str)
        speech_model.device = target
        speech_model.args.use_cuda = 0 if device_str == "cpu" else 1
        if isinstance(speech_model.model, torch.nn.ModuleList):
            for mod in speech_model.model:
                mod.to(target)
                mod.eval()
        else:
            speech_model.model.to(target)
            speech_model.model.eval()

    def _ensure_loaded(self) -> None:
        if self._clearvoice is not None:
            return

        from clearvoice import ClearVoice
        from clearvoice.network_wrapper import network_wrapper

        os.makedirs(self.checkpoint_dir, exist_ok=True)

        with legacy_torch_load_context():
            cv = ClearVoice.__new__(ClearVoice)
            wrapper = network_wrapper()
            wrapper.model_name = self._model_name
            speech_model = self._build_speech_model(wrapper)
            cv.network_wrapper = wrapper
            cv.models = [speech_model]

        try:
            self._move_speech_model(speech_model, self.device)
        except Exception as exc:
            logger.warning(
                "%s could not move to '%s' (%s); falling back to 'cpu'.",
                self._model_name,
                self.device,
                exc,
            )
            self.device = "cpu"
            self._move_speech_model(speech_model, "cpu")

        self._clearvoice = cv

    def _decode_chunk_raw(self, chunk: np.ndarray):
        batch_input = np.reshape(chunk.astype(np.float32), (1, len(chunk)))
        try:
            with torch.no_grad():
                return self._clearvoice(batch_input, online_write=False)
        except Exception as exc:
            if self.device != "cpu":
                logger.warning(
                    "%s op failed on '%s' (%s); switching to 'cpu'.",
                    self._model_name,
                    self.device,
                    exc,
                )
                self.device = "cpu"
                self._move_speech_model(self._clearvoice.models[0], "cpu")
                with torch.no_grad():
                    return self._clearvoice(batch_input, online_write=False)
            raise

    def _postprocess_chunk(self, raw_out, chunk_len: int) -> np.ndarray:
        arr = np.asarray(raw_out, dtype=np.float32).squeeze()
        if arr.ndim > 1:
            arr = arr[0]
        if len(arr) > chunk_len:
            return arr[:chunk_len].astype(np.float32)
        if len(arr) < chunk_len:
            return np.pad(arr, (0, chunk_len - len(arr)), mode="constant").astype(np.float32)
        return arr.astype(np.float32)

    def _enhance_chunk_native(self, chunk: np.ndarray) -> np.ndarray:
        raw = self._decode_chunk_raw(chunk)
        return self._postprocess_chunk(raw, len(chunk))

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
            out = librosa.resample(
                enhanced_native, orig_sr=self._native_sr, target_sr=sample_rate
            )
        else:
            out = enhanced_native

        if len(out) > orig_len:
            out = out[:orig_len]
        elif len(out) < orig_len:
            out = np.pad(out, (0, orig_len - len(out)), mode="constant")

        return out.astype(np.float32)


class FRCRNStrategy(_BaseClearVoiceStrategy):
    """Complex Frequency-Recurrent Convolutional Network (FRCRN_SE_16K).

    Trained on DNS-Challenge noise for harsh non-stationary and transient interference
    (wind buffeting, keyboard clacks, sirens, construction).
    """

    _task = "speech_enhancement"
    _model_name = "FRCRN_SE_16K"
    _native_sr = 16000

    def _build_speech_model(self, wrapper):
        from clearvoice.networks import CLS_FRCRN_SE_16K

        wrapper.load_args_se()
        wrapper.args.task = self._task
        wrapper.args.network = self._model_name
        wrapper.args.checkpoint_dir = self.checkpoint_dir
        return CLS_FRCRN_SE_16K(wrapper.args)


class SuperResolutionStrategy(_BaseClearVoiceStrategy):
    """48 kHz Neural Speech Super-Resolution (MossFormer2_SR_48K).

    Reconstructs missing high-frequency speech harmonics and consonant sibilance from
    narrowband / muffled telephone calls, walkie-talkies, or low-bitrate recordings.

    Uses hybrid device placement on Apple Silicon:
      - `model[0]` (heavy 24-layer MossFormer2 transformer) runs on MPS / CUDA / XPU.
      - `model[1]` (TorchScript HiFi-GAN vocoder) runs on CUDA or CPU (avoiding MPS JIT fuser error).
    Uses larger 12 s chunks by default to minimize crossfade overlap recomputation.
    """

    _task = "speech_super_resolution"
    _model_name = "MossFormer2_SR_48K"
    _native_sr = 48000
    _allow_mps = True

    def __init__(
        self,
        checkpoint_root: str = "pretrained_models",
        chunk_duration_sec: float = 12.0,
        overlap_duration_sec: float = 0.5,
        device: Optional[str] = None,
        lazy_load: bool = True,
    ):
        self.transformer_device = resolve_torch_device(device, allow_mps=True)
        # HiFi-GAN vocoder uses TorchScript graph fuser which is unsupported on MPS
        self.vocoder_device = resolve_torch_device(device, allow_mps=False)
        super().__init__(
            checkpoint_root=checkpoint_root,
            chunk_duration_sec=chunk_duration_sec,
            overlap_duration_sec=overlap_duration_sec,
            device=self.transformer_device,
            lazy_load=lazy_load,
        )

    def _build_speech_model(self, wrapper):
        from clearvoice.networks import CLS_MossFormer2_SR_48K

        wrapper.load_args_sr()
        wrapper.args.task = self._task
        wrapper.args.network = self._model_name
        wrapper.args.checkpoint_dir = self.checkpoint_dir
        return CLS_MossFormer2_SR_48K(wrapper.args)

    def _move_speech_model(self, speech_model, device_str: str) -> None:
        # Place MossFormer2 transformer (model[0]) on fast accelerator (e.g. MPS/CUDA)
        # and HiFi-GAN vocoder (model[1]) on CUDA/CPU.
        t_dev = torch.device(self.transformer_device if device_str != "cpu" else "cpu")
        v_dev = torch.device(self.vocoder_device if device_str != "cpu" else "cpu")

        speech_model.model[0].to(t_dev).eval()
        speech_model.model[1].to(v_dev).eval()
        speech_model.device = t_dev
        speech_model.args.use_cuda = 0 if (t_dev.type == "cpu" and v_dev.type == "cpu") else 1

    def _decode_chunk_raw(self, chunk: np.ndarray):
        """Run hybrid MPS/CPU MossFormer2_SR_48K directly, bypassing ClearVoice squeeze() bug."""
        from clearvoice.utils.bandwidth_sub import bandwidth_sub
        from clearvoice.utils.decode_batch import get_mel

        speech_model = self._clearvoice.models[0]
        args = speech_model.args
        chunk_f32 = chunk.astype(np.float32)
        audio_t = torch.from_numpy(chunk_f32).unsqueeze(0)  # [1, T]

        mel_cpu = get_mel(audio_t, args)
        with torch.no_grad():
            try:
                mel_t = mel_cpu.to(torch.device(self.transformer_device))
                moss_out = speech_model.model[0](mel_t)
            except Exception as exc:
                if self.transformer_device != "cpu":
                    logger.warning(
                        "MossFormer2_SR_48K transformer failed on '%s' (%s); falling back to 'cpu'.",
                        self.transformer_device,
                        exc,
                    )
                    self.transformer_device = "cpu"
                    self.device = "cpu"
                    speech_model.model[0].to(torch.device("cpu")).eval()
                    moss_out = speech_model.model[0](mel_cpu)
                else:
                    raise

            gen_in = moss_out.to(torch.device(self.vocoder_device))
            gen_out = speech_model.model[1](gen_in)
            pred_1d = gen_out.reshape(-1).detach().cpu().numpy().astype(np.float32)

        return bandwidth_sub(chunk_f32, pred_1d)


class SpeechSeparationStrategy(_BaseClearVoiceStrategy):
    """Blind 2-Speaker Speech Separation (MossFormer2_SS_16K) with foreground selection.

    Separates overlapping voices (café chatter, background TV, crosstalk) and extracts
    the dominant foreground speaker (or an explicitly chosen `speaker_index`).
    """

    _task = "speech_separation"
    _model_name = "MossFormer2_SS_16K"
    _native_sr = 16000

    def __init__(
        self,
        speaker_index: Optional[int] = None,
        checkpoint_root: str = "pretrained_models",
        chunk_duration_sec: float = 8.0,
        overlap_duration_sec: float = 0.5,
        device: Optional[str] = None,
        lazy_load: bool = True,
    ):
        self.speaker_index = speaker_index
        super().__init__(
            checkpoint_root=checkpoint_root,
            chunk_duration_sec=chunk_duration_sec,
            overlap_duration_sec=overlap_duration_sec,
            device=device,
            lazy_load=lazy_load,
        )

    def _build_speech_model(self, wrapper):
        from clearvoice.networks import CLS_MossFormer2_SS_16K

        wrapper.load_args_ss()
        wrapper.args.task = self._task
        wrapper.args.network = self._model_name
        wrapper.args.checkpoint_dir = self.checkpoint_dir
        return CLS_MossFormer2_SS_16K(wrapper.args)

    @staticmethod
    def _select_foreground_speaker(tracks: np.ndarray, speaker_index: Optional[int]) -> np.ndarray:
        """Pick either the requested speaker or the track with highest sustained speech energy."""
        # tracks shape: (num_spks, T)
        if speaker_index is not None and 0 <= speaker_index < tracks.shape[0]:
            return tracks[speaker_index]

        # Use 85th-percentile frame RMS so sustained foreground speech beats brief background spikes
        scores = []
        frame_len = 1600  # 100 ms at 16 kHz
        for spk in range(tracks.shape[0]):
            wav = tracks[spk]
            n_frames = max(len(wav) // frame_len, 1)
            framed = wav[: n_frames * frame_len].reshape(n_frames, -1)
            frame_rms = np.sqrt(np.mean(framed**2, axis=1))
            scores.append(float(np.percentile(frame_rms, 85)))
        best_idx = int(np.argmax(scores))
        return tracks[best_idx]

    def _postprocess_chunk(self, raw_out, chunk_len: int) -> np.ndarray:
        arr = np.asarray(raw_out, dtype=np.float32)
        # ClearVoice SS returns (num_spks, batch=1, T) or (num_spks, T)
        if arr.ndim == 3:
            tracks = arr[:, 0, :]
        elif arr.ndim == 2:
            tracks = arr
        else:
            tracks = arr.reshape(1, -1)

        chosen = self._select_foreground_speaker(tracks, self.speaker_index)
        if len(chosen) > chunk_len:
            return chosen[:chunk_len].astype(np.float32)
        if len(chosen) < chunk_len:
            return np.pad(chosen, (0, chunk_len - len(chosen)), mode="constant").astype(
                np.float32
            )
        return chosen.astype(np.float32)
