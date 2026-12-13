## Week 1 - Audio Signal Processing and Dataset Preparation

### Objective

Develop a preprocessing pipeline that converts music recordings
into Log-Mel spectrograms paired with continuous arousal and
valence emotion labels.

### Dataset

This project uses the DEAM dataset containing 1,802 music
recordings with continuous emotion annotations.

Official dataset:
https://cvml.unige.ch/databases/DEAM/

### Topics Covered

- Digital audio fundamentals
- Waveform analysis
- Audio resampling
- Fast Fourier Transform (FFT)
- Short-Time Fourier Transform (STFT)
- Mel filter banks
- Log-Mel spectrograms
- Audio segmentation
- Emotion annotation alignment
- Dataset validation

### Preprocessing Configuration

| Parameter | Value |
|---|---|
| Sampling rate | 22050 Hz |
| Clip duration | 10 seconds |
| Step size | 5 seconds |
| Overlap | 50% |
| FFT size | 2048 |
| Hop length | 512 |
| Mel bands | 128 |
| Spectrogram dimensions | 128 x 431 |
| Annotation sampling rate | 2 Hz |

### Dataset Statistics

| Metric | Value |
|---|---:|
| Original recordings | 1802 |
| Generated clips | 11162 |
| Training clips | 8661 |
| Validation clips | 1157 |
| Testing clips | 1344 |
| Missing values in labels | 0 |
| Duplicate filenames | 0 |
| Recordings shared across splits | 0 |
| Arousal-valence correlation | 0.400 |

### Installation

Create and activate a Python virtual environment.

Install the required dependencies:

    python -m pip install -r requirements.txt

### Configuration

Download and extract the DEAM audio and annotation archives
from the official dataset website.

Create a .env file using .env.example as a template and
configure PRIVATE_ROOT to point to your local storage directory.

Expected dataset directory structure:

    PRIVATE_ROOT/
        Datasets/
            Deam/
                MEMD_audio/
                annotations/
                    annotations averaged per song/
                        dynamic (per second annotations)/
                metadata/

### Execution

Test the preprocessing pipeline on five recordings:

    python -m src.preprocessing --limit 5

Process the entire dataset:

    python -m src.preprocessing

The pipeline generates spectrograms and corresponding emotion
labels inside the private processed directory.

### Project Progress

- [x] Week 1 - Audio DSP and dataset preprocessing
- [ ] Week 2 - Emotion prediction using CNN
- [ ] Week 3 - Emotion-conditioned music generation
- [ ] Week 4 - Audio synthesis and interactive demo