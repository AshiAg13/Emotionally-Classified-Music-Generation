## Week 1 — Audio Preprocessing and Dataset Exploration

### Dataset

This project uses the DEAM (Database for Emotional Analysis
of Music) dataset containing 1,802 music recordings with
continuous arousal and valence annotations.

Dataset: https://cvml.unige.ch/databases/DEAM/

### Preprocessing Pipeline

1. Load audio recordings and convert them to mono.
2. Resample audio to 22,050 Hz.
3. Extract overlapping 10-second audio segments.
4. Align dynamic emotion annotations using timestamps.
5. Calculate mean arousal and valence for each segment.
6. Generate Log-Mel spectrograms.
7. Split recordings into training, validation and test sets.

### Preprocessing Configuration

| Parameter | Value |
|---|---|
| Sampling rate | 22050 Hz |
| Clip duration | 10 seconds |
| Step size | 5 seconds |
| FFT size | 2048 |
| Hop length | 512 |
| Mel bands | 128 |
| Spectrogram shape | (128, 431) |
| Annotation frequency | 2 Hz |

### Dataset Statistics

| Metric | Value |
|---|---:|
| Original recordings | 1802 |
| Total clips | 11162 |
| Training clips | 8661 |
| Validation clips | 1157 |
| Testing clips | 1344 |
| Missing label-table values | 0 |
| Duplicate filenames | 0 |
| Recordings shared across splits | 0 |
| Arousal-valence correlation | 0.400 |

### Installation

Create and activate a Python virtual environment.

Install dependencies using:

    python -m pip install -r requirements.txt

### Dataset Configuration

Download the DEAM audio and annotation archives from
the official dataset website.

Create a .env file using .env.example as a template.

Set PRIVATE_ROOT to the local private storage directory.

Expected directory structure:

    PRIVATE_ROOT/
        Datasets/
            Deam/
                MEMD_audio/
                annotations/
                    annotations averaged per song/
                        dynamic (per second annotations)/
                metadata/

### Running Preprocessing

Test preprocessing on five recordings:

    python -m src.preprocessing --limit 5

Process the complete dataset:

    python -m src.preprocessing

Generated spectrograms and emotion labels are stored
inside PRIVATE_ROOT/processed/.

### Technologies

- Python
- NumPy
- Pandas
- Librosa
- Matplotlib
- Seaborn
- SciPy

### Current Progress

- [x] Dataset exploration
- [x] Audio signal processing
- [x] Emotion annotation alignment
- [x] Log-Mel spectrogram generation
- [x] Dataset preprocessing and validation
- [ ] CNN emotion prediction
- [ ] Emotion-conditioned music generation
- [ ] Gradio application