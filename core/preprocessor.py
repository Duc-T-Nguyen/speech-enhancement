import librosa
import numpy as np



def load_and_resample(audio_path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    signal, sr = librosa.load(audio_path, sr = target_sr, mono = True)
    return signal, sr