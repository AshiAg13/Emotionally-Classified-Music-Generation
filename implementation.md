# Emotionally Classified Music Generation — Implementation Plan

## 1. Project Overview
This project builds an end-to-end **Emotionally Classified Music Generation** system using **transfer learning** over open-source pretrained models:
1. **Emotion Classification (Audio → Emotion):** Predict continuous **Valence–Arousal (VA)** scores from music audio (and map them to the four Russell emotion quadrants: *Happy/Excited*, *Angry/Tense*, *Calm/Peaceful*, *Sad/Melancholic*).
2. **Emotion-Conditioned Music Generation (Emotion → Raw Audio):** Generate **5s–15s** music clips conditioned on target Valence–Arousal emotions using **pretrained open-source generators with built-in neural audio encoders/decoders**, producing direct raw audio without building a waveform synthesizer from scratch.
3. **Interactive Web Application:** Provide a free-tier deployable web UI for both emotion classification and emotion-conditioned music generation.

---

## 2. Core Engineering Approach
1. **Dataset Discovery & Inspection:** Survey publicly available music emotion datasets with **continuous Valence–Arousal** labels, inspect audio/annotation quality, standardize VA scales, and document findings.
2. **Pretrained Model Selection:** Research top open-source pretrained models for (a) music representation/classification and (b) direct-audio music generation with built-in audio codecs/vocoders.
3. **Transfer Learning & Fine-Tuning:** Extract features and fine-tune selected models on local GPU hardware (**NVIDIA GeForce RTX 4060 Laptop GPU, 8 GB VRAM**) to match continuous VA targets and 5s–15s generation requirements.
4. **Resource Benchmarking & Architecture Decision:** Measure RAM, CPU/GPU latency, and model footprint against free-tier hosting constraints (**Streamlit Community Cloud** vs. **Hugging Face Spaces**), then decide between serving **individual fine-tuned models** or an **ensemble model** built on top of them.
5. **Web App & Delivery:** Build, test, and deploy the evaluator-ready web interface with clean documentation and reproducible scripts.

---

## 3. Target Standards & Constraints
- **Emotion Representation:** Standardized continuous **Valence–Arousal (VA)** coordinates (normalized to a unified scale such as `[-1, 1]` or `[0, 1]`, plus derived 4-quadrant discrete labels for intuitive UI presets).
- **Generation Length:** **5s–15s** raw audio sequences via pretrained models with built-in audio encoders/decoders (codec/neural vocoder).
- **Training Compute:** Local **NVIDIA GeForce RTX 4060 (8 GB VRAM)** (using mixed precision / LoRA / frozen-backbone feature extraction where needed).
- **Deployment Target:** Free-tier web hosting (**Streamlit Community Cloud** ~1 GB baseline RAM CPU, and/or **Hugging Face Spaces** 16 GB RAM CPU Basic / ZeroGPU).

---

## 4. Weekly Roadmap & Checklists

### Week 1 — Continuous VA Dataset Discovery, DSP & Inspection
**Goal:** Identify the best continuous Valence–Arousal datasets, inspect them thoroughly, complete the DSP spectrogram-extraction milestone, and document findings.

- [x] **Dataset Research:** Survey open emotion-labeled music datasets that provide **continuous Valence–Arousal** annotations (e.g., DEAM, PMEmo, EmoMusic, and related candidates).
- [x] **Dataset Selection & Acquisition:** Select primary dataset(s) based on audio availability, continuous VA label quality, licensing, and suitability for transfer learning.
- [x] **Schema & Audio Inspection:** Inspect file formats, sample rates, clip durations, missing/NaN annotations, and dynamic vs. static VA label alignment.
- [x] **Label Standardization:** Define a unified continuous Valence–Arousal normalization scheme across selected dataset(s).
- [x] **Audio DSP & Visualization:** Compute STFT and Mel-spectrograms (`librosa`) and visualize spectral differences between high-arousal vs. calm tracks.
- [x] **Week 1 Milestone Script:** Build a script that converts dataset audio clips into Mel-spectrograms paired with standardized arousal–valence labels.
- [x] **Documentation:** Record dataset comparison, inspection statistics, and preprocessing decisions in a Week 1 findings document.

---

### Week 2 — Pretrained Music Classifier Research & Fine-Tuning
**Goal:** Research open-source pretrained audio/music encoders, fine-tune/adapt them for continuous VA prediction, and benchmark accuracy vs. deployment footprint.

- [ ] **Model Survey:** Evaluate open-source pretrained music/audio encoders (e.g., MERT, CLAP, AST, PANNs, Wav2Vec2-based music models) for transfer learning.
- [ ] **Baseline Pipeline:** Extract embeddings and train baseline continuous VA regression heads (and 4-quadrant evaluation).
- [ ] **Fine-Tuning Experiments:** Fine-tune top candidate backbone(s) / adapter heads on local RTX 4060 (8 GB VRAM) using standardized train/val/test splits.
- [ ] **Evaluation & Benchmarks:** Measure Valence & Arousal performance (RMSE, MAE, Pearson correlation $r$, $R^2$) and quadrant accuracy.
- [ ] **Resource Profiling:** Record model disk size, peak RAM, and CPU inference latency for free-tier web compatibility.
- [ ] **Documentation:** Log classifier experiment results and shortlist candidate model(s) for Week 3/4.

---

### Week 3 — Pretrained Music Generator Fine-Tuning & Model Architecture Choice
**Goal:** Select and fine-tune/condition an open-source pretrained direct-audio music generator (5s–15s), validate emotional alignment, and finalize the individual vs. ensemble architecture.

- [ ] **Generator Survey:** Research open-source pretrained music generation models with built-in audio encoders/decoders that fit 8 GB VRAM (e.g., MusicGen-small, AudioLDM / MusicLDM, Riffusion, etc.).
- [ ] **Emotion Conditioning & Fine-Tuning:** Adapt/fine-tune the selected generator(s) to condition 5s–15s raw audio synthesis on continuous Valence–Arousal (and/or emotion prompts derived from VA).
- [ ] **Closed-Loop Evaluation:** Run the Week 2 emotion classifier on generated 5s–15s clips to verify emotional alignment alongside audio quality checks.
- [ ] **Resource Availability Check:** Benchmark combined classifier + generator memory and runtime on **Streamlit Community Cloud** vs. **Hugging Face Spaces** free tiers.
- [ ] **Architecture Decision Gate:** Decide whether to deploy **individual fine-tuned models** or an **ensemble model** built on top of the fine-tuned classifiers/generators.
- [ ] **Documentation:** Record generator benchmarks, audio evaluation results, and the final deployment architecture decision.

---

### Week 4 — Web Interface, Deployment & Final Deliverables
**Goal:** Build and deploy an intuitive, reliable web application and finalize all evaluator deliverables.

- [ ] **UI Design:** Design the web interface with:
  - Emotion-conditioned music generator (2D Valence–Arousal pad + emotion presets + duration selector `5s–15s` + audio playback/download).
  - Music emotion classifier (audio upload/sample → predicted Valence/Arousal, emotion quadrant, and spectrogram/VA plot).
- [ ] **Backend Optimization:** Implement model caching, lazy loading, and memory safeguards for free-tier stability.
- [ ] **Testing & Verification:** End-to-end tests for audio preprocessing, classification, generation, and edge cases.
- [ ] **Deployment:** Deploy the working application (Streamlit Community Cloud and/or Hugging Face Spaces) and verify live execution.
- [ ] **Final Deliverables:** Update `README.md` and documentation with setup instructions, architecture overview, results summary, and live app link.

---

## 5. Planned Repository Layout
```text
├── configs/              # Dataset, DSP, training, and inference configs
├── docs/                 # Weekly inspection, experiment, and architecture reports
├── src/
│   ├── preprocessing/    # Dataset inspection, VA standardization, Mel-spectrogram extraction
│   ├── classification/   # Pretrained encoder feature extraction & VA classifier fine-tuning
│   ├── generation/       # Pretrained direct-audio generator conditioning & fine-tuning
│   └── evaluation/       # Metrics, plots, and closed-loop VA verification
├── app/                  # Web interface (Streamlit / HF Spaces)
├── tests/                # Unit and pipeline verification tests
├── implementation.md     # Project roadmap & weekly checklist (this file)
└── requirements.txt      # Python dependencies
```
