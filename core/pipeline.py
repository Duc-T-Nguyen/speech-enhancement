import numpy as np
from .strategies.base import EnhancementStrategy
from .preprocessor import load_and_resample
from .postprocessor import normalize_and_clean

class AudioEnhancementPipeline:
    def __init__(self, strategy: EnhancementStrategy):
        self.strategy = strategy

    def set_strategy(self, strategy: EnhancementStrategy):
        self.strategy = strategy
    
    def enhance_file(self, audio_path: str) -> tuple[np.ndarray, int]:
        signal, sr = load_and_resample(audio_path)

        enhance_signal = self.strategy.process(signal, sr)

        final_signal = normalize_and_clean(enhance_signal)

        return final_signal, sr