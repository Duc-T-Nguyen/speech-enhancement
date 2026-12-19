from collections import OrderedDict
from typing import Dict, List, Optional

from .base import EnhancementStrategy, StrategyInfo
from .clearvoice_models import (
    FRCRNStrategy,
    SpeechSeparationStrategy,
    SuperResolutionStrategy,
)
from .composite import AutoRouterStrategy, ChainedStrategy
from .deepfilternet import DeepFilterNetStrategy
from .demucs_vocals import DemucsVocalStrategy, is_demucs_installed
from .generative import GenerativeRestorationStrategy
from .metricgan import MetricGanStrategy
from .mossformer2 import MossFormer2Strategy
from .wiener import WienerStrategy


class StrategyRegistry:
    """Plug-and-play registry mapping strategy IDs to instances and UI/API metadata."""

    def __init__(self):
        self._strategies: "OrderedDict[str, EnhancementStrategy]" = OrderedDict()
        self._metadata: "OrderedDict[str, StrategyInfo]" = OrderedDict()

    def register(self, strategy: EnhancementStrategy, info: StrategyInfo) -> None:
        self._strategies[info.id] = strategy
        self._metadata[info.id] = info

    def get(self, strategy_id: str) -> EnhancementStrategy:
        if strategy_id not in self._strategies:
            raise KeyError(f"Unknown strategy '{strategy_id}'")
        return self._strategies[strategy_id]

    def get_info(self, strategy_id: str) -> StrategyInfo:
        if strategy_id not in self._metadata:
            raise KeyError(f"Unknown strategy '{strategy_id}'")
        return self._metadata[strategy_id]

    def contains(self, strategy_id: str) -> bool:
        return strategy_id in self._strategies

    def list_ids(self) -> List[str]:
        return list(self._strategies.keys())

    def as_dict(self) -> Dict[str, EnhancementStrategy]:
        return dict(self._strategies)

    def list_metadata(self) -> List[dict]:
        return [info.to_dict() for info in self._metadata.values()]


def build_default_registry(eager_metricgan: bool = True) -> StrategyRegistry:
    """Construct the default registry of single models, multi-stage chains, and auto-router."""
    registry = StrategyRegistry()

    # Core single-model strategies
    deepfilternet = DeepFilterNetStrategy(lazy_load=True)
    mossformer2 = MossFormer2Strategy(model_name="MossFormer2_SE_48K", lazy_load=True)
    mossformergan = MossFormer2Strategy(model_name="MossFormerGAN_SE_16K", lazy_load=True)
    frcrn = FRCRNStrategy(lazy_load=True)
    super_res = SuperResolutionStrategy(lazy_load=True)
    separation = SpeechSeparationStrategy(lazy_load=True)
    generative = GenerativeRestorationStrategy(lazy_load=True)
    metricgan = MetricGanStrategy() if eager_metricgan else MetricGanStrategy()
    wiener = WienerStrategy(noise_duration_sec=0.5)
    demucs_vocals = DemucsVocalStrategy(lazy_load=True)

    # Multi-stage composable presets
    phone_restoration = ChainedStrategy(
        stages=[mossformer2, super_res],
        preferred_sample_rate=48000,
        stage_names=["MossFormer2", "Speech Super-Resolution"],
    )
    crowd_cleanup = ChainedStrategy(
        stages=[separation, deepfilternet],
        preferred_sample_rate=48000,
        stage_names=["Voice Isolation", "DeepFilterNet3"],
    )
    music_and_noise = ChainedStrategy(
        stages=[demucs_vocals, deepfilternet],
        preferred_sample_rate=48000,
        stage_names=["Demucs Vocals", "DeepFilterNet3"],
    )

    # Auto-router delegates to registered models based on quick signal diagnostics
    router_targets = {
        "deepfilternet": deepfilternet,
        "mossformer2": mossformer2,
        "generative": generative,
        "super_resolution": super_res,
        "phone_restoration": phone_restoration,
    }
    auto_router = AutoRouterStrategy(
        strategies=router_targets, default_strategy="deepfilternet"
    )

    registry.register(
        auto_router,
        StrategyInfo(
            id="auto",
            name="Auto-Detect Best Model",
            category="auto",
            badge="Smart Router · 48 kHz",
            speed="Auto",
            sample_rate=48000,
            description="Analyzes clipping, phone bandwidth cutoff, and room echo in ~15 ms, then automatically routes to the best-fit model or chain.",
            best_for=("Unsure which model to pick", "Mixed uploads"),
        ),
    )

    registry.register(
        deepfilternet,
        StrategyInfo(
            id="deepfilternet",
            name="DeepFilterNet3",
            category="denoise",
            badge="Recommended · 48 kHz",
            speed="Fast",
            sample_rate=48000,
            description="Full-band ERB envelope + complex periodic harmonic deep filtering. Best all-around choice for broadband noise and garbled speech.",
            best_for=("Broadband noise", "Garbled speech", "CPU speed"),
        ),
    )

    registry.register(
        mossformer2,
        StrategyInfo(
            id="mossformer2",
            name="MossFormer2",
            category="denoise",
            badge="Noise + Reverb · 48 kHz",
            speed="Medium",
            sample_rate=48000,
            description="Trained on diverse DNS-Challenge noise and room reverberation, with mask-weighted complex STFT phase refinement.",
            best_for=("Heavy noise", "Room reverberation"),
        ),
    )

    registry.register(
        frcrn,
        StrategyInfo(
            id="frcrn",
            name="FRCRN",
            category="denoise",
            badge="Transients · 16 kHz",
            speed="Fast",
            sample_rate=16000,
            description="Complex Frequency-Recurrent CNN trained on DNS-Challenge for harsh non-stationary bursts like wind, clacks, and sirens.",
            best_for=("Wind pops", "Keyboard clacks", "Sirens"),
        ),
    )

    registry.register(
        mossformergan,
        StrategyInfo(
            id="mossformergan",
            name="MossFormerGAN",
            category="denoise",
            badge="Complex GAN · 16 kHz",
            speed="Medium",
            sample_rate=16000,
            description="Dual-head complex STFT real + imaginary GAN enhancer for severe low-SNR background noise.",
            best_for=("Very low SNR", "Complex phase noise"),
        ),
    )

    registry.register(
        metricgan,
        StrategyInfo(
            id="metricgan",
            name="MetricGAN+",
            category="denoise",
            badge="Low SNR · 16 kHz",
            speed="Fast",
            sample_rate=16000,
            description="SpeechBrain MetricGAN+ with -25 dBFS RMS leveling and 5s Hann-crossfaded chunking for consistent low-SNR enhancement.",
            best_for=("VoiceBank-style noise", "Quiet recordings"),
        ),
    )

    registry.register(
        wiener,
        StrategyInfo(
            id="wiener",
            name="Wiener IMCRA + MMSE-LSA",
            category="denoise",
            badge="Classical DSP · 16 kHz",
            speed="Instant",
            sample_rate=16000,
            description="Zero-ML IMCRA pause-gated noise tracking, Decision-Directed SNR, MMSE-LSA gain, and 3-bin frequency smoothing.",
            best_for=("Steady hum/fan hiss", "Instant zero-ML"),
        ),
    )

    registry.register(
        generative,
        StrategyInfo(
            id="generative",
            name="Generative Restoration",
            category="restore",
            badge="Echo & Clipping · 44.1 kHz",
            speed="Thorough",
            sample_rate=44100,
            description="Cubic-spline waveform declipping + VoiceFixer neural vocoder to reconstruct clean vocal formants from mic clipping or heavy room echo.",
            best_for=("Mic clipping", "Heavy room echo", "Damaged audio"),
        ),
    )

    registry.register(
        super_res,
        StrategyInfo(
            id="super_resolution",
            name="Speech Super-Resolution",
            category="restore",
            badge="Phone / Tape · 48 kHz",
            speed="Medium",
            sample_rate=48000,
            description="MossFormer2 48 kHz bandwidth extension that restores missing high-frequency consonants in muffled 8/16 kHz phone or radio recordings.",
            best_for=("Phone calls", "Walkie-talkie", "Muffled recordings"),
        ),
    )

    registry.register(
        separation,
        StrategyInfo(
            id="speech_separation",
            name="Voice Isolation (Crowd)",
            category="separate",
            badge="Overlapping Voices · 16 kHz",
            speed="Medium",
            sample_rate=16000,
            description="MossFormer2 blind speech separation that splits overlapping speakers (café chatter, background TV) and isolates the primary voice.",
            best_for=("Background TV", "Café chatter", "Crosstalk"),
        ),
    )

    demucs_note: Optional[str] = None if is_demucs_installed() else "pip install demucs"
    registry.register(
        demucs_vocals,
        StrategyInfo(
            id="music_removal",
            name="Music Removal (Demucs)",
            category="separate",
            badge="Vocals Stem · 44.1 kHz",
            speed="Thorough",
            sample_rate=44100,
            description="Hybrid Transformer Demucs v4 vocal isolation to strip loud background music, instruments, and soundtracks from speech.",
            best_for=("Background music", "Street videos", "Podcasts"),
            requires_optional=demucs_note,
        ),
    )

    registry.register(
        phone_restoration,
        StrategyInfo(
            id="phone_restoration",
            name="Phone Call Restoration",
            category="preset",
            badge="2-Stage Chain · 48 kHz",
            speed="Thorough",
            sample_rate=48000,
            description="2-stage chain: MossFormer2 denoising + dereverberation followed by 48 kHz Speech Super-Resolution to clean and brighten muffled call audio.",
            best_for=("Noisy phone calls", "Low-bitrate voice memos"),
        ),
    )

    registry.register(
        crowd_cleanup,
        StrategyInfo(
            id="crowd_cleanup",
            name="Crowd + Noise Cleanup",
            category="preset",
            badge="2-Stage Chain · 48 kHz",
            speed="Thorough",
            sample_rate=48000,
            description="2-stage chain: Voice Isolation removes competing talkers, then DeepFilterNet3 polishes residual broadband noise at 48 kHz.",
            best_for=("Crowded rooms", "Noisy interviews"),
        ),
    )

    registry.register(
        music_and_noise,
        StrategyInfo(
            id="music_and_noise",
            name="Music + Noise Cleanup",
            category="preset",
            badge="2-Stage Chain · 48 kHz",
            speed="Thorough",
            sample_rate=48000,
            description="2-stage chain: Demucs strips background music, then DeepFilterNet3 removes remaining room and broadband noise.",
            best_for=("Cafés with music", "Outdoor music + wind"),
            requires_optional=demucs_note,
        ),
    )

    return registry
