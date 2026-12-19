from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Optional
import numpy as np


@dataclass(frozen=True)
class StrategyInfo:
    """Self-describing metadata for a speech enhancement strategy or preset."""

    id: str
    name: str
    category: str  # "auto" | "denoise" | "restore" | "separate" | "preset"
    badge: str
    speed: str
    sample_rate: int
    description: str
    best_for: tuple[str, ...] = ()
    requires_optional: Optional[str] = None

    def to_dict(self) -> dict:
        data = asdict(self)
        data["best_for"] = list(self.best_for)
        return data


class EnhancementStrategy(ABC):
    """Base interface for all speech enhancement, separation, and restoration strategies."""

    # Preferred native sample rate for loading audio in the pipeline.
    # None indicates the strategy operates natively at any sample rate.
    preferred_sample_rate: Optional[int] = 16000

    @abstractmethod
    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        """Takes noisy 1D mono audio in, returns enhanced 1D mono audio out at `sample_rate`."""
        pass
