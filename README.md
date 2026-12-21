# Emotionally Classified Music Generation: Proposal

Contributor: `<your-github-Manish95230>`

## Goal

Build a system that

1. **listens** to any 5–15 s music clip and predicts its **arousal** (calm → energetic) and **valence** (sad → happy), each in `[-1, 1]`, and
2. **generates** a new 5–15 s clip for a mood the user picks, then checks it with the classifier from step 1.

Emotion follows Russell's circumplex model: Q1 happy/excited, Q2 angry/tense, Q3 sad, Q4 calm.

## Method

### 1. Data

| Part | Dataset | Labels | Preprocessing |
| --- | --- | --- | --- |
| Classifier | [DEAM](https://cvml.unige.ch/databases/DEAM/) (1,802 songs) | Continuous arousal/valence per 0.5 s | Use seconds 15–45 (dynamic labels start at 15 s), 10 s windows with 5 s hop, average labels per window, rescale to `[-1, 1]`, 128-band log-Mel at 22.05 kHz |
| Generator | EMOPIA (1,087 piano MIDI clips) | Quadrant Q1–Q4 | REMI tokens via `miditok`, transposition augmentation |

Splits are made **by song**, so windows from one song never appear in two splits. Datasets are linked, not committed.

### 2. Emotion classifier

- **Baseline:** handcrafted features (tempo, RMS, spectral centroid, MFCC means) + Ridge regression / Random Forest.
- **Main model:** small 2D CNN (3–4 conv blocks) on log-Mel spectrograms, 2 regression outputs.
- **Metrics:** RMSE, CCC and R² for arousal and valence separately.
- **Deliverable:** `predict_emotion(audio_path) -> (arousal, valence)` for any 5–15 s clip.

### 3. Emotion-conditioned generator

- Symbolic (MIDI) generation, because spectrogram → Griffin-Lim audio sounds robotic and is slow to train on free GPUs.
- Each token sequence starts with an emotion token `<Q1>`…`<Q4>`.
- **Baseline:** 2-layer LSTM language model. **Main model:** small GPT-style Transformer decoder.
- Sampling with temperature and top-k / top-p; generate until 5–15 s, render MIDI → WAV with FluidSynth.

### 4. Evaluation

- Score generated clips with the frozen classifier: per-quadrant accuracy and an arousal/valence scatter plot.
- Small listening test (5–10 people label the mood of shuffled clips).

### 5. Demo

Gradio / Streamlit app with two tabs: upload audio → predicted emotion; pick a mood → generated clip. Deployed on Hugging Face Spaces or Streamlit Community Cloud.

## Plan

Final deadline: **10 January 2027**. Submission (demo video, repo + live link, notes) planned for 9 January.

| Phase | Dates | Work | Milestone |
| --- | --- | --- | --- |
| 0 | 21–22 Dec | Repo setup, environment, this proposal | Branch created |
| 1 | 22–26 Dec | Learn audio DSP; preprocess DEAM and EMOPIA; exploration notebook | Spectrogram + arousal/valence pipeline |
| 2 | 27–31 Dec | Baseline + CNN classifier | `predict_emotion()` scores any 5–15 s clip |
| 3 | 1–5 Jan | LSTM, then Transformer generator; MIDI → WAV | 5+ samples per quadrant |
| 4 | 6–9 Jan | Evaluation, Gradio/Streamlit demo, deployment, 2-minute video, notes | Submitted |

## Stack

Python 3.11, NumPy, Pandas, librosa, soundfile, PyTorch, miditok, pretty_midi, FluidSynth, Matplotlib, Jupyter, Gradio.

## Stretch goals

- Continuous arousal/valence conditioning instead of quadrants.
- Compare against a pretrained text-to-music model (e.g. MusicGen-small) prompted with the mood.
