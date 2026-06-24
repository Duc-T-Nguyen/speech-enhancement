import numpy as np 
import torch
from speechbrain.inference.enhancement import SpectralMaskEnhancement
from .base import EnhancementStrategy

class MetricGanStrategy(EnhancementStrategy): 

    def __init__(self, device: str = None, savedir: str = "pretrained_models/metricgan-plus-voicebank"):
        self.device = device or ("cuda" if torch.cuda.is_available()  else "cpu")
        self.enhance_model = SpectralMaskEnhancement.from_hparams(
            source = "speechbrain/metricgan-plus-voicebank",
            savedir = savedir,
            run_opts = {"device": self.device},
        )
    
    def process(self, audio_signal: np.ndarray, sample_rate: int) -> np.ndarray:

        if sample_rate != 16000:
            raise ValueError(f"MetricGan strategy expects 16kHz audio but got {sample_rate} Hz."
                             "Please have pipeline resample before using MetricGan strategy.")
        noisy_tensor = torch.from_numpy(audio_signal).float().unsqueeze(0).to(self.device)

        lengths = torch.tensor([1.0]).to(self.device)

        with torch.no_grad():
            enhanced_tensor = self.enhance_model.enhance_batch(noisy_tensor, lengths = lengths)
        
        enhanced_signal = enhanced_tensor.squeeze(0).cpu().numpy().astype(np.float32)

        if len(enhanced_signal) > len(audio_signal):
            enhanced_signal = enhanced_signal[:len(audio_signal)]

        elif len(enhanced_signal) < len(audio_signal):
            padding = len(audio_signal) - len(enhanced_signal)
            enhanced_signal = np.pad(enhanced_signal, (0, padding), 'constant')

        return enhanced_signal