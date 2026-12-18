import torch
import librosa
import soundfile
import numpy as np

from pathlib import Path
from vocos import Vocos
from dataclasses import dataclass


@dataclass(frozen=True)
class AudioConfig:
    sr: int = 24000
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 100
    f_min: float = 0.0
    f_max: float = 12000.0
    mel_clip_min: float = 1e-7
    griffin_lim_iter: int = 32

def _check_log_mel(log_mel: np.ndarray, config: AudioConfig) -> None:
    if log_mel.ndim != 2 or log_mel.shape[0] != config.n_mels:
        raise ValueError(f"Expected log_mel of shape ({config.n_mels}, T), got {log_mel.shape}")
    if not np.isfinite(log_mel).all():
        raise ValueError("log_mel contains NaN or Inf")

def _check_waveform(waveform: np.ndarray) -> None:
    if waveform.ndim != 1 or waveform.size == 0:
        raise ValueError(f"Expected non-empty 1D waveform, got shape {waveform.shape}")
    if not np.isfinite(waveform).all():
        raise ValueError("Waveform contains NaN or Inf")

def load_audio(
        path: str | Path,
        sr: int | float = 24000,
        duration: float | None = None
) -> np.ndarray:

    if not Path(path).is_file():
        raise FileNotFoundError(f"File at {path} not found!")
    
    waveform, _ = librosa.load(str(path), sr=sr, mono=True, duration=duration)
    waveform = waveform.astype(np.float32)

    _check_waveform(waveform)
    return waveform


def compute_stft_magnitude(
        waveform: np.ndarray,
        config: AudioConfig = AudioConfig()
) -> np.ndarray:
    _check_waveform(waveform)
    
    stft = librosa.stft(waveform, n_fft=config.n_fft,
                        hop_length=config.hop_length,win_length=config.n_fft,
                        center=True, pad_mode="reflect")
    stft_magnitude = np.abs(stft).astype(np.float32)

    return stft_magnitude


def extract_log_mel(
    waveform: np.ndarray,
    config: AudioConfig = AudioConfig()
) -> np.ndarray:
    mel_filter = librosa.filters.mel(sr=config.sr, n_fft=config.n_fft, n_mels=config.n_mels,
                              fmin=config.f_min, fmax=config.f_max, htk=True, norm=None)
    mag = compute_stft_magnitude(waveform, config)
    mel = mel_filter @ mag
    mel_clamped = np.clip(mel, a_min=config.mel_clip_min, a_max=None)
    log_mel = np.log(mel_clamped)

    return log_mel.astype(np.float32)


def reconstruct_griffinlim(
        log_mel: np.ndarray,
        config: AudioConfig = AudioConfig(),
        seed: int | None = 0
) -> np.ndarray:
    _check_log_mel(log_mel, config)

    mel = np.exp(log_mel)
    stft = librosa.feature.inverse.mel_to_stft(mel, sr=config.sr, n_fft=config.n_fft,
                                        power=1.0, htk = True, norm = None,
                                        fmin = config.f_min, fmax = config.f_max
                                        )
    audio = librosa.griffinlim(stft, n_iter=config.griffin_lim_iter,
                               hop_length=config.hop_length, win_length=config.n_fft,
                               center=True, pad_mode="reflect", rng=seed)
    audio = audio.astype(np.float32)
    return audio

def load_vocos(device: str | torch.device | None = None) -> Vocos:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocos = Vocos.from_pretrained("charactr/vocos-mel-24khz").to(device).eval()
    return vocos

def reconstruct_vocos(
        log_mel: np.ndarray,
        model: Vocos,
        config: AudioConfig = AudioConfig()
) -> np.ndarray:
    _check_log_mel(log_mel, config)

    device = next(model.parameters()).device
    mel_tensor = torch.from_numpy(log_mel).float().unsqueeze(0).to(device)

    with torch.inference_mode():
        audio = model.decode(mel_tensor)
    audio = audio.squeeze(0).cpu().numpy().astype(np.float32)
    return audio


def save_audio(
        path: str | Path,
        waveform: np.ndarray,
        sr: int = 24000
) -> Path:
    _check_waveform(waveform)

    path = Path(path)
    
    path.parent.mkdir(parents=True, exist_ok=True)
    waveform = np.clip(waveform, a_min=-1.0, a_max=1.0).astype(np.float32)

    soundfile.write(str(path), waveform, sr)
    return path