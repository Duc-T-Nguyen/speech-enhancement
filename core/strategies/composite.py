import logging
import threading
from typing import Mapping, Optional, Sequence

import librosa
import numpy as np
from scipy.signal import stft

from core.progress import check_cancelled, report_route, report_stage

from .base import EnhancementStrategy

logger = logging.getLogger(__name__)


class ChainedStrategy(EnhancementStrategy):
    """Composable multi-stage pipeline chaining multiple `EnhancementStrategy` stages.

    Automatically resamples between stages when consecutive strategies operate at
    different native sample rates, reports per-stage progress, and supports cancellation.
    """

    def __init__(
        self,
        stages: Sequence[EnhancementStrategy],
        preferred_sample_rate: Optional[int] = None,
        stage_names: Optional[Sequence[str]] = None,
    ):
        if not stages:
            raise ValueError("ChainedStrategy requires at least one stage.")
        self.stages = list(stages)
        self.stage_names = (
            list(stage_names)
            if stage_names and len(stage_names) == len(self.stages)
            else [type(s).__name__.replace("Strategy", "") for s in self.stages]
        )

        if preferred_sample_rate is not None:
            self.preferred_sample_rate = int(preferred_sample_rate)
        else:
            rates = [
                int(s.preferred_sample_rate)
                for s in self.stages
                if getattr(s, "preferred_sample_rate", None)
            ]
            self.preferred_sample_rate = max(rates) if rates else 16000

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        if audio_signal.size == 0:
            return audio_signal.astype(np.float32)

        orig_len = len(audio_signal)
        working = audio_signal.astype(np.float32)
        current_sr = int(sample_rate)
        total_stages = len(self.stages)

        for idx, (stage, name) in enumerate(zip(self.stages, self.stage_names), start=1):
            check_cancelled()
            report_stage(idx, total_stages, name)

            target_sr = getattr(stage, "preferred_sample_rate", None) or current_sr
            if current_sr != target_sr:
                working = librosa.resample(
                    working, orig_sr=current_sr, target_sr=target_sr
                ).astype(np.float32)
                current_sr = int(target_sr)

            working = stage.process(working, current_sr).astype(np.float32)

        if current_sr != sample_rate:
            working = librosa.resample(
                working, orig_sr=current_sr, target_sr=sample_rate
            ).astype(np.float32)

        if len(working) > orig_len:
            working = working[:orig_len]
        elif len(working) < orig_len:
            working = np.pad(
                working, (0, orig_len - len(working)), mode="constant"
            )

        return working.astype(np.float32)


class AutoRouterStrategy(EnhancementStrategy):
    """Automatic audio triage router (~15 ms) that inspects signal characteristics
    and delegates to the best-fit registered enhancement strategy for maximum clarity.

    Routing rules:
      1. Hard mic clipping detected (>= 0.1% consecutive ceiling samples) -> 'generative'
      2. Narrowband / muffled audio (< 0.4% energy above 4.2 kHz) -> 'phone_restoration' (or 'super_resolution')
      3. Strong reverberation / echo tail -> 'mossformer2'
      4. Default broadband / garbled background noise -> 'deepfilternet'
    """

    preferred_sample_rate = 48000

    def __init__(
        self,
        strategies: Mapping[str, EnhancementStrategy],
        default_strategy: str = "deepfilternet",
        narrowband_threshold: float = 0.004,
    ):
        self._strategies = strategies
        self.default_strategy = default_strategy
        self.narrowband_threshold = float(narrowband_threshold)
        self._tls = threading.local()

    @property
    def last_route(self) -> Optional[str]:
        return getattr(self._tls, "last_route", None)

    @property
    def last_reason(self) -> Optional[str]:
        return getattr(self._tls, "last_reason", None)

    @staticmethod
    def analyze_signal(audio_signal: np.ndarray, sample_rate: int) -> dict:
        """Compute lightweight diagnostic features (sampling at most 20 s for speed)."""
        duration_sec = len(audio_signal) / float(sample_rate) if sample_rate > 0 else 0.0

        # Cap analysis slice at 20 s so triage always completes in ~15 ms even on long recordings
        max_analyze_samples = int(20.0 * sample_rate)
        sample_slice = (
            audio_signal[:max_analyze_samples]
            if len(audio_signal) > max_analyze_samples
            else audio_signal
        )

        sig = sample_slice.astype(np.float64)
        peak = float(np.max(np.abs(sig))) if sig.size else 0.0
        rms = float(np.sqrt(np.mean(sig**2))) if sig.size else 0.0

        # 1. Clipping plateau ratio (consecutive samples stuck near digital ceiling)
        clipping_ratio = 0.0
        if peak >= 0.85 and sig.size > 4:
            clipped = np.abs(sig) >= (0.97 * peak)
            runs = clipped & (np.roll(clipped, 1) | np.roll(clipped, -1))
            runs[0] = False
            runs[-1] = False
            clipping_ratio = float(np.mean(runs))

        # 2. Spectral bandwidth roll-off (true narrowband telephone / 8 kHz brick-wall cutoff)
        high_band_ratio = 1.0
        reverb_score = 0.0

        if sig.size >= 512 and rms > 1e-6:
            if sample_rate != 16000:
                sig_16k = librosa.resample(
                    sample_slice.astype(np.float32), orig_sr=sample_rate, target_sr=16000
                )
            else:
                sig_16k = sample_slice.astype(np.float32)

            freqs, _, zxx = stft(sig_16k, fs=16000, nperseg=512, noverlap=256)
            power = np.abs(zxx) ** 2

            speech_core = (freqs >= 300.0) & (freqs <= 3400.0)
            upper_band = (freqs >= 4200.0) & (freqs <= 7500.0)
            core_energy = float(np.mean(power[speech_core, :])) + 1e-12
            upper_energy = float(np.mean(power[upper_band, :]))
            high_band_ratio = upper_energy / core_energy

            # 3. Reverberation proxy: frame energy modulation depth & slow decay lag
            frame_env = np.sqrt(np.mean(power[speech_core, :], axis=0) + 1e-12)
            if frame_env.size >= 16:
                p90 = float(np.percentile(frame_env, 90))
                p20 = float(np.percentile(frame_env, 20))
                env_centered = frame_env - np.mean(frame_env)
                denom = float(np.dot(env_centered, env_centered)) + 1e-12
                lag4_corr = float(np.dot(env_centered[:-4], env_centered[4:]) / denom)
                floor_ratio = p20 / (p90 + 1e-12)
                reverb_score = float(
                    np.clip(lag4_corr * (1.0 - abs(floor_ratio - 0.25)), 0.0, 1.0)
                )

        return {
            "duration_sec": duration_sec,
            "peak": peak,
            "rms": rms,
            "clipping_ratio": clipping_ratio,
            "high_band_ratio": high_band_ratio,
            "reverb_score": reverb_score,
        }

    def select_strategy_id(
        self, audio_signal: np.ndarray, sample_rate: int
    ) -> tuple[str, str]:
        stats = self.analyze_signal(audio_signal, sample_rate)

        fallback = (
            self.default_strategy
            if self.default_strategy in self._strategies
            else next(iter(self._strategies))
        )

        # 1. Hard clipping -> Generative Restoration (declipping + neural vocoder)
        if stats["clipping_ratio"] >= 0.001 and "generative" in self._strategies:
            return (
                "generative",
                f"Detected hard clipping ({stats['clipping_ratio'] * 100:.2f}% clipped samples)",
            )

        # 2. Narrowband / muffled audio (< 0.4% energy above 4.2 kHz) -> Phone Restoration
        if stats["high_band_ratio"] < self.narrowband_threshold:
            if "phone_restoration" in self._strategies:
                return (
                    "phone_restoration",
                    f"Detected narrowband/muffled audio (upper-band ratio {stats['high_band_ratio']:.4f})",
                )
            if "super_resolution" in self._strategies:
                return (
                    "super_resolution",
                    f"Detected narrowband/muffled audio (upper-band ratio {stats['high_band_ratio']:.4f})",
                )

        # 3. Reverberant / echo tail -> MossFormer2
        if stats["reverb_score"] >= 0.72 and "mossformer2" in self._strategies:
            return (
                "mossformer2",
                f"Detected reverberant/echo tail (reverb score {stats['reverb_score']:.2f})",
            )

        return fallback, "General broadband / garbled noise profile"

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        check_cancelled()
        chosen_id, reason = self.select_strategy_id(audio_signal, sample_rate)
        self._tls.last_route = chosen_id
        self._tls.last_reason = reason
        report_route(chosen_id, reason)
        logger.info("AutoRouter selected '%s' (%s)", chosen_id, reason)

        target = self._strategies[chosen_id]
        if not isinstance(target, ChainedStrategy):
            report_stage(1, 1, chosen_id)
        return target.process(audio_signal, sample_rate)
