import time
import torch
import argparse
import numpy as np
import librosa.display
import src.dsp.audio as dsp
import matplotlib.pyplot as plt


from pathlib import Path
from src.dsp.audio import AudioConfig
from dataclasses import dataclass

@dataclass
class MelError:
    mae  : float
    rmse : float

@dataclass
class VocoderBenchmark:
    original_path: str | Path
    gl_path: str | Path
    vocos_path: str | Path
    vocos_mae: float
    gl_mae: float
    vocos_rmse: float
    gl_rmse: float
    vocos_time: float
    gl_time: float
    plot_path: str | Path


def sync_with_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def compute_log_mel_error(
        original_mel: np.ndarray,
        recon_mel: np.ndarray
) -> MelError:

    if (original_mel.ndim !=2 or recon_mel.ndim != 2):
        raise ValueError("Invalid shape of mels") 
    min_frames = min(original_mel.shape[1], recon_mel.shape[1])
    
    if (original_mel.shape[0] != recon_mel.shape[0]) or min_frames == 0:
        raise ValueError("Invalid Shape of mels")
    if not (np.isfinite(original_mel).all() and np.isfinite(recon_mel).all()):
        raise ValueError("Mels contain NaN or Inf")

    original_mel = original_mel[:, :min_frames]
    recon_mel = recon_mel[:, :min_frames]

    e = original_mel-recon_mel
    mae = float(np.mean(np.abs(e)))
    rmse = float(np.sqrt(np.mean((e)**2)))
    
    return MelError(
        mae = mae,
        rmse = rmse
    )


def plot_spectrogram_comparison(
       original_mel: np.ndarray,
       gl_mel: np.ndarray,
       vocos_mel: np.ndarray,
       output_path: str | Path,
       cmap: str = "magma", 
       config: AudioConfig = AudioConfig()  
) -> Path:
    output_path = Path(output_path)

    all_mel = [original_mel, gl_mel, vocos_mel]

    for log_mel in all_mel:
        if log_mel.ndim != 2 or log_mel.shape[0] != config.n_mels or not np.isfinite(log_mel).all():
            raise ValueError(f"Invalid dimensions of mel: {log_mel.shape}")

    min_frames = min(m.shape[1] for m in all_mel)
    if min_frames == 0: raise ValueError("Invalid dimension of mel")
    trimmed = [m[:, :min_frames] for m in all_mel]

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True, sharey=True, constrained_layout = True)

    original_mel, gl_mel, vocos_mel = trimmed

    vmin = min(float(m.min()) for m in trimmed)
    vmax = max(float(m.max()) for m in trimmed)
    
    
    for ax, (title, mel) in zip(axes, [("Original", original_mel), ("Griffin-Lim", gl_mel),
                                        ("Vocos", vocos_mel)]):
        ax.set_title(title)
        mesh = librosa.display.specshow(mel, sr = config.sr, hop_length=config.hop_length, n_fft=config.n_fft,
                                win_length=config.n_fft, fmax=config.f_max, fmin=config.f_min, htk=True, 
                                vmin=vmin, vmax=vmax, x_axis="time", y_axis="mel", ax=ax, cmap=cmap)
        ax.label_outer()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.colorbar(mesh, ax=axes, format="%+2.0f", label="Natural Log Amplitude")
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    return output_path


def run_vocoder_benchmark(
        audio_path: str | Path | None = None,
        duration: float = 10.0,
        out_dir: str | Path = Path("scratch/vocoder_bench"),
        plot_path: str | Path | None = None,
        config: AudioConfig = AudioConfig()
) -> VocoderBenchmark:
    out_dir = Path(out_dir)
    vocos = dsp.load_vocos()

    if audio_path is None:
        audio_path = librosa.ex("nutcracker")

    waveform = dsp.load_audio(audio_path, config.sr, duration)
    original_path = dsp.save_audio(out_dir / "original.wav", waveform, config.sr)

    original_mel = dsp.extract_log_mel(waveform, config)


    t0 = time.perf_counter()
    gl_audio = dsp.reconstruct_griffinlim(original_mel, config)
    elapsed_gl = time.perf_counter()-t0

    device = next(vocos.parameters()).device
    # Warmup pass
    _ = dsp.reconstruct_vocos(original_mel, vocos, config)  
    
    # Timed pass
    sync_with_cuda(device)
    t1 = time.perf_counter()
    vocos_audio = dsp.reconstruct_vocos(original_mel, vocos, config)
    sync_with_cuda(device)
    elapsed_vocos = time.perf_counter()-t1

    gl_path = dsp.save_audio(out_dir / "gl.wav", gl_audio, config.sr)
    vocos_path = dsp.save_audio(out_dir / "vocos.wav", vocos_audio, config.sr)

    gl_mel = dsp.extract_log_mel(gl_audio, config)
    vocos_mel = dsp.extract_log_mel(vocos_audio, config)

    if plot_path is None:
        plot_path = Path("artifacts/vocoder_comparison.png")
    plot_path = plot_spectrogram_comparison(original_mel, gl_mel, vocos_mel, plot_path, config=config)

    gl_error = compute_log_mel_error(original_mel, gl_mel)
    vocos_error = compute_log_mel_error(original_mel, vocos_mel)
    
    return VocoderBenchmark(
        original_path = original_path,
        gl_path = gl_path,
        vocos_path = vocos_path,
        vocos_mae = vocos_error.mae,
        gl_mae = gl_error.mae,
        vocos_rmse = vocos_error.rmse,
        gl_rmse = gl_error.rmse,
        vocos_time = elapsed_vocos,
        gl_time = elapsed_gl,
        plot_path = plot_path
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    
    parser.add_argument("--audio_path", help = "Path to audio file")
    parser.add_argument("--duration", default=10.0, type=float, help = "Duration of audio to load")
    parser.add_argument("--out_dir", default=Path("scratch/vocoder_bench"), help = "Path for saving audio")
    parser.add_argument("--plot_path", help = "Path to save comparison plots")

    args = parser.parse_args()

    benchmark = run_vocoder_benchmark(args.audio_path, args.duration, args.out_dir, args.plot_path)

    print(f"""
        Error while reconstructing:
        1. Vocos MAE                        : {benchmark.vocos_mae},
        2. Griffin-lim MAE                  : {benchmark.gl_mae},
        3. Vocos RMSE                       : {benchmark.vocos_rmse},
        4. Griffin-lim RMSE                 : {benchmark.gl_rmse}
        5. Vocos reconstruction time        : {benchmark.vocos_time}
        6. Griffin-lim reconstruction time  : {benchmark.gl_time}
""")