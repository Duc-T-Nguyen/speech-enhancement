from abc import ABC, abstractmethod
import numpy as np

class EnhancementStrategy(ABC):
    @abstractmethod
    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """Takes noisy audio in, returns clean audio out."""
        pass