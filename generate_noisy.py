import librosa 
import soundfile as sf
import numpy as np

def create_noisy_audio(clean_path, noisy_output_path, noise_level = 0.5):
    print("Generating Noisy Audio File")

    # Load clean audio
    clean, sr = librosa.load(clean_path, sr = 16000, mono= True)

    # Generate noisy audio using the clean audio
    noise = np.random.randn(len(clean)) * 0.1
    t = np.linspace(0, len(clean) / sr, len(clean))
    rumble = np.sin(2 * np.pi * 60 * t ) * 0.05
    noise = noise + rumble

    # mix clean audio

    noisy = clean + noise * noise_level

    # Normalize
    noisy = np.clip(noisy, -1.0, 1.0)

    # Save File
    sf.write(noisy_output_path, noisy, sr)
    print(f"Noisy file saved to: {noisy_output_path}")

if __name__ == "__main__":
    create_noisy_audio("data/clean_sample.wav", "data/noisy_sample.wav", noise_level=0.8)