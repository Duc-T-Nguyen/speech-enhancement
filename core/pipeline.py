from typing import Optional
import numpy as np

from .postprocessor import normalize_and_clean
from .preprocessor import load_and_resample
from .strategies.base import EnhancementStrategy


class AudioEnhancementPipeline:
    def __init__(self, strategy: EnhancementStrategy):
        self.strategy = strategy

    def set_strategy(self, strategy: EnhancementStrategy):
        self.strategy = strategy

    def enhance_file(
        self,
        audio_path: str,
        strategy: Optional[EnhancementStrategy] = None,
    ) -> tuple[np.ndarray, int]:
        active_strategy = strategy or self.strategy
        target_sr = getattr(active_strategy, "preferred_sample_rate", 16000) or 16000

        signal, sr = load_and_resample(audio_path, target_sr=target_sr)
        enhanced_signal = active_strategy.process(signal, sr)
        final_signal = normalize_and_clean(enhanced_signal)

        return final_signal, sr
