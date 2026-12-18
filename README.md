# Emotionally Classified Music Generation

Tinkering Lab Winter 2026 Project: mapping music onto Russell's 2D Valence–Arousal emotion space (`[-1, 1]`) and generating short, emotionally expressive 5–15s music clips on demand.

## Iterative Plan

1. **Stage 1 — Audio DSP & Emotion Listener (Valence–Arousal)**
   - Convert audio into mono `24 kHz` waveforms, STFT magnitude spectra, and HTK Log-Mel spectrograms (`n_fft=1024`, `hop_length=256`, `n_mels=100`).
   - Run a reconstruction benchmark comparing classical `librosa.griffinlim` against neural `Vocos` (`charactr/vocos-mel-24khz`).
   - Explore the DEAM dataset (strictly split by `song_id` to prevent chunk leakage), visualize high-arousal vs. calm spectrograms, and train/evaluate continuous `(Valence, Arousal)` predictors mapped onto Russell's 2D Circumplex.

2. **Stage 2 — Emotion-Conditioned Music Generator (5–15s)**
   - Generate 5–15s musical sequences conditioned on target emotion quadrants (`Q1`–`Q4`), favoring discrete/symbolic MIDI representations rendered cleanly to `.wav` (rather than raw spectrogram generation, which suffers from phase ringing or vocoder domain artifacts).

3. **Stage 3 — Closed-Loop Verification & Interactive Demo**
   - Pass generated clips back into the Stage 1 emotion analyzer to evaluate alignment on Russell's 2D Circumplex (measuring both cross-domain and in-domain consistency).
   - Package an interactive web UI for audio analysis, emotion-conditioned generation, and benchmark inspection, alongside sample clips and a 2-minute demo video.

## Early Findings (Phase 1A — DSP & Vocoder Benchmark)

Tested 10s Log-Mel reconstruction on `librosa.ex("nutcracker")` (`24 kHz`, RTX 5060 `sm_120` CUDA `12.8`):

| Method | Log-Mel MAE | Log-Mel RMSE | Reconstruction Time | Qualitative Observation |
| --- | --- | --- | --- | --- |
| `librosa.griffinlim` (CPU, 32 iters) | `0.1632` | `0.5397` | `1.5701 s` | Minimizes magnitude error, but iterative phase guessing creates ringing/echo around sharp attacks. |
| `Vocos` (`charactr/vocos-mel-24khz`, GPU) | `0.4566` | `0.7607` | `0.0072 s` | ~217x faster on GPU via single parallel pass, but speech-trained (`LibriTTS`) weights impose vocal-like harmonics onto orchestral transients. |

## Target Environment & Setup (Windows PowerShell 5.1)

- **Python:** `3.12.x` in a dedicated `.venv`
- **GPU / PyTorch:** NVIDIA RTX 5060 Laptop GPU (8 GB VRAM, Blackwell `sm_120`), PyTorch CUDA `12.8` (`cu128`)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Verify environment and run tests from the repository root:

```powershell
pytest                # full suite (includes GPU + Vocos checks)
pytest -m "not vocos" # fast offline DSP + environment checks
```

## Milestones & Deliverables
- [x] Phase 0 & 1A: Python 3.12 / `sm_120` setup, Log-Mel DSP pipeline, and Griffin-Lim vs. Vocos benchmark
- [ ] Phase 1B: DEAM spectrogram EDA & Valence–Arousal emotion classifier
- [ ] Phase 2: Emotion-conditioned music generation pipeline (5–15s clips)
- [ ] Phase 3: Closed-loop verification, interactive demo UI, sample audio clips & 2-minute demo video
