from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class EnhancementStrategy(ABC):
    """Base interface for all speech enhancement and restoration strategies."""

    # Preferred native sample rate for loading audio in the pipeline.
    # None indicates the strategy operates natively at any sample rate.
    preferred_sample_rate: Optional[int] = 16000

    @abstractmethod
    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """Takes noisy 1D mono audio in, returns enhanced 1D mono audio out at `sample_rate`."""
        pass
