import numpy as np 
from scipy.signal import stft, istft
from .base import EnhancementStrategy

class WienerStrategy(EnhancementStrategy):
    def __init__(self, noise_duration_sec: float = 0.5):
        self.noise_duration_sec = noise_duration_sec

    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:
        # Set STFT parameters
        nperseg = 512
        noverlap = 384

        # Compute STFT
        f, t, Zxx = stft(audio_signal, fs = sample_rate, nperseg = nperseg, noverlap = noverlap)

        # DIAGNOSTIC: bypass test
        _, identity_signal = istft(Zxx, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)
        if len(identity_signal) > len(audio_signal):
            identity_signal = identity_signal[:len(audio_signal)]
        else:
            identity_signal = np.pad(identity_signal, (0, len(audio_signal) - len(identity_signal)), 'constant')

        # Calculate how many frames make up the first noise_duration_sec
        hop_size = nperseg - noverlap
        noise_frames = int((self.noise_duration_sec * sample_rate) / hop_size)
        noise_frames = max(noise_frames, 1)

        # Compute Power Spectral Density (psd)
        psd = np.abs(Zxx) ** 2

        # Attain noise baseline by averaging psd over initial noise frames
        noise_psd = np.mean(psd[:, :noise_frames], axis = 1, keepdims = True)

        # Track noise PSD per-frame (recursive update), instead of overwriting a single value,
        # so the Wiener gain is computed using the noise estimate as of that frame, not just the final one
        noise_psd_track = np.zeros_like(psd)
        noise_psd_track[:, :noise_frames] = noise_psd

        smoothing = 0.98
        for i in range(noise_frames, psd.shape[1]):
            frame_psd = psd[:, i: i + 1 ]
            noise_psd = smoothing * noise_psd + (1-smoothing) * frame_psd
            noise_psd_track[:, i: i + 1] = noise_psd

        # Wiener Filter (Formula: H = max(P_signal - P_noise) / P_signal)
        # P_signal = instantaneous PSD 
        # subtract noise PSD from signal PSD and have a floor of 0 to have a negative power
        alpha = 1.0
        floor = 0.1
        signal_psd_est = np.maximum(psd -(noise_psd_track * alpha), 0)

        # SNR estimate per bin
        snr_estimate = signal_psd_est / (noise_psd_track + 1e-8)

        # Wiener gain
        wiener_gain = np.sqrt( snr_estimate / (snr_estimate + 1.0))

        wiener_gain = np.maximum(wiener_gain, floor)

        # Apply gain to STFT
        Zxx_clean = Zxx * wiener_gain

        # Recover audio
        _, enhanced_signal = istft(Zxx_clean, fs = sample_rate, nperseg = nperseg, noverlap = noverlap)

        # Have output length match input length
        if len(enhanced_signal) > len(audio_signal):
            enhanced_signal = enhanced_signal[:len(audio_signal)]
        else: 
            padding = len(audio_signal) - len(enhanced_signal)
            enhanced_signal = np.pad(enhanced_signal, (0, padding), 'constant')

        return enhanced_signal