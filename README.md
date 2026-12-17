# Emotionally Classified Music Generation

An end-to-end **transfer-learning** system that predicts continuous **Valence–Arousal (VA)** emotions from music audio and generates **5s–15s** raw audio clips conditioned on target emotions using pretrained open-source models with built-in audio encoders/decoders.

---

## Project Overview & Approach
1. **Continuous VA Dataset Curation (Week 1 — Done):** Standardize diverse real-music datasets (**DEAM** + **PMEmo**) onto a unified `[-1.0, 1.0]` Valence–Arousal coordinate space and extract Mel-spectrograms paired with VA labels.
2. **Pretrained Emotion Classifier Fine-Tuning (Week 2):** Evaluate and fine-tune open-source audio/music representation models (e.g., MERT, CLAP, AST) for continuous Valence–Arousal prediction across Russell's four quadrants.
3. **Pretrained Direct-Audio Generator Conditioning (Week 3):** Fine-tune/condition open-source music generation models with built-in neural audio codecs/vocoders for 5s–15s emotion-aligned audio synthesis, then benchmark **individual models vs. an ensemble architecture** under free-tier hosting constraints.
4. **Web Application & Deployment (Week 4):** Build and deploy an interactive UI (Streamlit Community Cloud / Hugging Face Spaces) for both audio emotion classification and emotion-conditioned music generation.

> Full 4-week roadmap & checklists: [`implementation.md`](implementation.md)

---

## Repository Guide
```text
├── configs/
│   └── default.yaml                   # Audio DSP, dataset paths, and label config
├── docs/
│   └── WEEK1_DATASET_REPORT.md        # Dataset comparison, inspection & DSP findings
├── notebooks/
│   └── week1_exploration.ipynb        # Executed Week 1 notebook with inline charts
├── src/
│   └── preprocessing/
│       ├── inspect_datasets.py        # Audits audio counts, durations, CSV schemas & VA ranges
│       └── extract_spectrograms.py    # Extracts Mel-spectrogram + VA pairs & generates plots
├── implementation.md                  # 4-week engineering plan & progress checklist
└── requirements.txt                   # Python dependencies
```

*(Large raw audio files in `data/` and generated plots/arrays in `outputs/` are excluded via `.gitignore`.)*

---

## Libraries & Tools Used
- **Audio DSP & Visualization:** `librosa`, `soundfile`, `scipy`, `matplotlib`, `ffmpeg`
- **Data Processing & Config:** `numpy`, `pandas`, `pyyaml`, `tqdm`
- **Environment & Notebooks:** Python `3.11`, Conda, Jupyter Notebook

---

## Setup & Replication Guide

### 1. Clone the Repository
```bash
git clone -b saivashista-23 https://github.com/Ibrahim2750mi/Emotionally-Classified-Music-Generation.git
cd Emotionally-Classified-Music-Generation
```

### 2. Create Environment & Install Dependencies
Using Conda (recommended so `ffmpeg` is included automatically for `.mp3` decoding):
```bash
conda create -n emo-music python=3.11 ffmpeg -c conda-forge -y
conda activate emo-music
pip install -r requirements.txt
```

### 3. Download Datasets (`data/raw/`)
Create the target folders and extract the two continuous Valence–Arousal datasets locally:

1. **DEAM** → `data/raw/deam/`
   - Download `DEAM_audio.zip` and `DEAM_Annotations.zip` from [CVML DEAM](https://cvml.unige.ch/databases/DEAM/) (or [Kaggle DEAM Mirror](https://www.kaggle.com/datasets/imsparsh/deam-mediaeval-dataset-emotional-analysis-in-music)).
2. **PMEmo** → `data/raw/pmemo/`
   - Download `PMEmo2019.zip` via the official [HuiZhangDB/PMEmo](https://github.com/HuiZhangDB/PMEmo) repository.

Extract into `data/raw/deam/` and `data/raw/pmemo/` (e.g., `tar -xf <archive>.zip -C <target_dir>`).

---

## How to Run (Week 1)

### 1. Inspect Datasets
Verifies audio readability, durations, CSV schemas, NaN counts, and raw VA ranges:
```bash
python src/preprocessing/inspect_datasets.py
```

### 2. Extract Mel-Spectrograms Paired with VA Labels & Visualize
Extracts a balanced sample across DEAM + PMEmo and all 4 emotion quadrants (`--max-tracks 240` saves `data/processed/week1_sample_metadata.csv`; omit `--max-tracks` to process all `7,463` candidate 10s clips into `data/processed/metadata.csv`), and writes plots to `outputs/week1/`:
```bash
python src/preprocessing/extract_spectrograms.py --max-tracks 240
```

### 3. View or Re-Run the Interactive Notebook
To inspect all executed tables, waveforms, STFT/Mel-spectrograms, and VA scatter plots directly, open [`notebooks/week1_exploration.ipynb`](notebooks/week1_exploration.ipynb) (viewable directly on GitHub or Google Colab), or run it locally:
```bash
pip install jupyter ipykernel
jupyter notebook notebooks/week1_exploration.ipynb
```

---

## Week 1 Key Findings Summary
- **Combined Pool:** `7,463` labeled 10s candidate clips across `2,569` annotated tracks (`5,397` DEAM + `2,066` PMEmo).
- **Spectral Differences (240-clip balanced audit):** High-arousal tracks (**Q1 Happy/Excited**, **Q2 Angry/Tense**) exhibit higher RMS loudness (`0.205–0.216` vs. `0.166–0.176`) and brighter spectral centroids (`2,116–2,490 Hz` vs. `1,682–1,721 Hz`) with broadband energy extending past `8 kHz`, whereas calm tracks (**Q4**) show sparse harmonic contours concentrated below `2 kHz`.
- Full inspection tables and analysis: [`docs/WEEK1_DATASET_REPORT.md`](docs/WEEK1_DATASET_REPORT.md)
