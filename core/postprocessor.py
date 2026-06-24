import numpy as np

def normalize_and_clean(signal: np.ndarray) -> np.ndarray:
    max_val = np.max(np.abs(signal))
    if max_val > 1.0:
        return signal / max_val
    return signal