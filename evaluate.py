import librosa
import soundfile as sf
import numpy as np
from pesq import pesq
from pystoi import stoi
import os

def evaluate_audio(clean_path, noisy_path, enhanced_path):
    print("Loading audio files")
    # Load files at 16kHz
    clean, sr = librosa.load(clean_path, sr = 16000, mono = True)
    noisy, _ = librosa.load(noisy_path, sr = 16000, mono = True)
    enhanced, _ = librosa.load(enhanced_path, sr = 16000, mono = True)

    # Truncate all files to the same length
    min_len = min(len(clean), len(noisy), len(enhanced))
    clean = clean[:min_len]
    noisy = noisy[:min_len]
    enhanced = enhanced[:min_len]

    print("clean peak:", np.max(np.abs(clean)), "rms:", np.sqrt(np.mean(clean**2)))
    print("noisy peak:", np.max(np.abs(noisy)), "rms:", np.sqrt(np.mean(noisy**2)))
    print("enhanced peak:", np.max(np.abs(enhanced)), "rms:", np.sqrt(np.mean(enhanced**2)))

    print("Calculated Metrics: ")
    # Calculate SNR
    noise_noisy = clean - noisy
    noise_enhanced = clean - enhanced
    snr_noisy = 10 * np.log10(np.sum(clean**2) / (np.sum(noise_noisy**2) + 1e-8))
    snr_enhanced = 10 * np.log10(np.sum(clean**2) / (np.sum(noise_enhanced**2) + 1e-8))

    # Calculate PESQ
    pesq_noisy = pesq(16000, clean, noisy, 'wb')
    pesq_enhanced = pesq(16000, clean, enhanced, 'wb')

    # Calculate STOI
    stoi_noisy = stoi(clean, noisy, 16000, extended = False)
    stoi_enhanced = stoi(clean, enhanced, 16000, extended = False )


    print("RESULTS: ")
    print(f"{'Metric':<10} | {'Noisy':<10} | {'Enhanced':<10} | {'Improvement':<10}")
    print("----------------------------------------")
    print(f"{'SNR (dB)':<10} | {snr_noisy:<10.2f} | {snr_enhanced:<10.2f} | {snr_enhanced - snr_noisy:<+10.2f}")
    print(f"{'PESQ':<10} | {pesq_noisy:<10.2f} | {pesq_enhanced:<10.2f} | {pesq_enhanced - pesq_noisy:<+10.2f}")
    print(f"{'STOI':<10} | {stoi_noisy:<10.2f} | {stoi_enhanced:<10.2f} | {stoi_enhanced - stoi_noisy:<+10.2f}")
    print("========================================\n")

if __name__ == "__main__":
    # paths to files
    clean_file = "data/clean_sample.wav"
    noisy_file = "data/noisy_sample.wav"  
    enhanced_file = "data/enhanced_audio.wav"

    if os.path.exists(clean_file) and os.path.exists(noisy_file) and os.path.exists(enhanced_file):
        evaluate_audio(clean_file, noisy_file, enhanced_file)
    else:
        print("Error: Could not find one or more audio files. Please check the paths.")