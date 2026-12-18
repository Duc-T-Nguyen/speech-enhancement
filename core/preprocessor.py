import os
import shutil
import subprocess
import tempfile

import librosa
import numpy as np

SUPPORTED_AUDIO_EXTENSIONS = (
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a",
    ".aac",
    ".mp4",
    ".aiff",
    ".aif",
    ".caf",
    ".opus",
    ".webm",
)


def _transcode_to_wav(audio_path: str) -> str:
    """Fallback transcoder using ffmpeg or macOS afconvert for container formats."""
    tmp_wav = tempfile.NamedTemporaryFile(delete=False, suffix=".wav").name
    ffmpeg_bin = shutil.which("ffmpeg")
    afconvert_bin = shutil.which("afconvert")

    try:
        if ffmpeg_bin:
            subprocess.run(
                [ffmpeg_bin, "-y", "-i", audio_path, "-ac", "1", tmp_wav],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            return tmp_wav
        if afconvert_bin:
            subprocess.run(
                [afconvert_bin, "-f", "WAVE", "-d", "LEI16", audio_path, tmp_wav],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            return tmp_wav
    except subprocess.CalledProcessError as exc:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)
        err_msg = exc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"Audio transcoding failed: {err_msg or exc}") from exc

    if os.path.exists(tmp_wav):
        os.remove(tmp_wav)
    raise RuntimeError(
        "Unsupported audio container format on this system. "
        "Please install FFmpeg or convert the file to WAV, MP3, FLAC, or OGG."
    )


def load_and_resample(audio_path: str, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load any standard audio file as mono float32 resampled to `target_sr`."""
    try:
        signal, sr = librosa.load(audio_path, sr=target_sr, mono=True)
        return signal.astype(np.float32), int(sr)
    except Exception as primary_err:
        converted_wav = None
        try:
            converted_wav = _transcode_to_wav(audio_path)
            signal, sr = librosa.load(converted_wav, sr=target_sr, mono=True)
            return signal.astype(np.float32), int(sr)
        except Exception:
            raise primary_err
        finally:
            if converted_wav and os.path.exists(converted_wav):
                try:
                    os.remove(converted_wav)
                except OSError:
                    pass
