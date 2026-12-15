# Emotion-Conditioned Music Classification & Generation

Sound waves are functions of frequency—and music carries emotion. By mapping audio onto two emotion dimensions, **Arousal** (energy/intensity) and **Valence** (happiness/positivity), this project trains deep learning models to **classify and generate short, emotionally expressive music clips (5–15s)** on demand.

It bridges **Digital Signal Processing (DSP)** and **Generative Deep Learning**, exploring architectures like **Conditional VAEs, LSTMs / xLSTMs, or Transformers** to learn musical representations and synthesize audio reflecting a chosen mood.

## Prerequisites & What You'll Learn

- **Prerequisites:** Python and familiarity with ML/DL basics (CNNs, RNNs/LSTMs, or Transformers—or strong willingness to learn them in Week 1).
- **What You'll Learn:** Audio DSP & Mel-spectrograms, arousal–valence emotion modeling, Conditional VAEs, xLSTMs / Transformers for sequence generation, and neural audio synthesis.

## 4-Week Roadmap & To-Do List

### Week 1: Audio DSP & Emotion Dataset Exploration

**YouTube Resources for Week 1**
* **AI & Deep Learning Overview:** [All AI Concepts in One Video (Animated) | Zero to Transformers & LLMs](http://www.youtube.com/watch?v=CLn76c8ESq4) (CodeWithHarry) for neural network and generative AI intuition.
* **Audio DSP & Librosa:** [Extracting Mel Spectrograms with Python](http://www.youtube.com/watch?v=TdnVE5m3o_0) (Valerio Velardo - The Sound of AI), [Audio Data Processing in Python](http://www.youtube.com/watch?v=ZqpSb5p1xQo) (Rob Mulla), and [Mel Spectrograms with Python and Librosa](http://www.youtube.com/watch?v=g8Q452PEXwY) (Cloud Data Science).

**Environment & DSP Basics**
- [ ] Set up a project folder with a virtual environment and install `librosa`, `numpy`, `matplotlib`, `pandas`, and `torch` *(Rob Mulla video)*.
- [ ] Watch Valerio Velardo’s [Extracting Mel Spectrograms with Python](http://www.youtube.com/watch?v=TdnVE5m3o_0) to understand waveforms, STFT, and Mel filter banks.
- [ ] Write a short test script to load a single `.mp3`/`.wav` file with `librosa.load()` and plot its waveform *(Rob Mulla video)*.
- [ ] Compute and plot a Mel-spectrogram (`librosa.feature.melspectrogram`) converted to decibels (`librosa.power_to_db`) *([Mel Spectrograms with Python and Librosa](http://www.youtube.com/watch?v=g8Q452PEXwY))*.

**Dataset Setup & Exploration**
- [ ] Download the **DEAM** (or EmoMusic) dataset—both the audio files and the static/dynamic arousal-valence annotation CSVs.
- [ ] Write a Python script to inspect the CSV files, check for missing values, and understand the scale of arousal and valence ratings.
- [ ] Plot a scatter chart of all songs in the dataset on a 2D Arousal vs. Valence grid to see the distribution across the four emotion quadrants.
- [ ] Select one high-arousal/high-valence track and one low-arousal/low-valence track, plot their Mel-spectrograms side by side, and note visual differences in energy and frequency density.

**Week 1 Milestone: Preprocessing Pipeline**
- [ ] Decide on standard audio parameters (e.g., sample rate = `22050 Hz`, clip duration = `10s`, `n_mels = 128`).
- [ ] Write a reusable function to slice or pad audio clips to the exact target length and convert them into normalized Mel-spectrogram tensors *(Rob Mulla & Valerio Velardo videos)*.
- [ ] Run the preprocessing script across the dataset and save the paired `(spectrogram, [arousal, valence])` data as `.npy` or `.pt` files for fast loading.

---

### Week 2: Emotion Classifier Baseline (Core MVP)

**YouTube Resources for Week 2**
* **Neural Network & DL Foundations:** [All AI Concepts in One Video (Animated) | Zero to Transformers & LLMs](http://www.youtube.com/watch?v=CLn76c8ESq4) (CodeWithHarry).
* **PyTorch Model Building:** [Creating and Training Variational Autoencoders: Pytorch Deep Learning Tutorial](http://www.youtube.com/watch?v=dDJv6DiuqEk) (Luke Ditria) for PyTorch training loop structure and tensor handling.

**Data Loading & Architecture**
- [ ] Set up a Google Colab notebook with GPU runtime enabled and mount Google Drive to access your preprocessed dataset.
- [ ] Split the dataset into training (80%), validation (10%), and test (10%) sets.
- [ ] Build a PyTorch `Dataset` and `DataLoader` to feed batches of spectrograms and `[arousal, valence]` target pairs.
- [ ] Define a baseline 2D CNN architecture (3–4 Conv2D + BatchNorm + ReLU + MaxPool layers, followed by a linear regression head outputting 2 continuous values).

**Training & Evaluation**
- [ ] Set up the training loop using Mean Squared Error (`nn.MSELoss()`) and the Adam optimizer.
- [ ] Train the model for 20–30 epochs while logging training and validation loss to check for overfitting.
- [ ] Evaluate the trained model on the test set and compute the score or Root Mean Squared Error (RMSE) separately for arousal and valence.
- [ ] *(Optional upgrade)* Add a bidirectional LSTM layer after the CNN feature extractor to capture temporal progression across the 10-second clip and compare validation loss.

**Week 2 Milestone: Inference Script**
- [ ] Save the best model weights (`classifier.pth`).
- [ ] Write an inference function `predict_emotion(audio_path)` that takes any raw 5–15s audio file, converts it to a Mel-spectrogram, and prints its predicted arousal and valence scores.

---

### Week 3: Generative Music Model (Tinker Twist)

**YouTube Resources for Week 3**
* **Generative AI & Transformers:** [All AI Concepts in One Video (Animated) | Zero to Transformers & LLMs](http://www.youtube.com/watch?v=CLn76c8ESq4) (CodeWithHarry) and [Generative AI Roadmap For Absolute Beginners](http://www.youtube.com/watch?v=lv7ka-8FscI) (CodeWithHarry).
* **VAE Intuition & Reparameterization:** [Variational Autoencoders | Generative AI Animated](http://www.youtube.com/watch?v=qJeaCHQ1k2w) (Deepia) and [Variational Autoencoder [VAE] from scratch | Intuition + Coding](http://www.youtube.com/watch?v=VUwAGLM6K_8) (Vizuara).
* **PyTorch & Audio VAEs:** [Creating and Training Variational Autoencoders: Pytorch Deep Learning Tutorial](http://www.youtube.com/watch?v=dDJv6DiuqEk) (Luke Ditria) and [Generating Sound Digits with a Variational AutoEncoder](http://www.youtube.com/watch?v=fWSoEqWNh8w) (Valerio Velardo - The Sound of AI).

**Design & Data Formatting**
- [ ] Choose your generation representation: **Spectrogram generation** (simpler end-to-end audio, slightly blurrier sound) or **MIDI/pianoroll generation** (cleaner musical notes, requires MIDI dataset like Lakh/MAESTRO + emotion conditioning). *Stick to Mel-spectrograms if keeping the exact same DEAM dataset.*
- [ ] Quantize or normalize the continuous `[arousal, valence]` labels into conditioning vectors (either 2 continuous floats or 4 one-hot emotion quadrants).
- [ ] Design a **Conditional Variational Autoencoder (CVAE)** in PyTorch *(Deepia & Vizuara videos)*:
  - [ ] Build the **Encoder** (Conv2D layers taking spectrogram + concatenated emotion label $\rightarrow$ latent mean $\mu$ and log-variance $\log\sigma^2$).
  - [ ] Implement the reparameterization trick ($z = \mu + \sigma \odot \epsilon$).
  - [ ] Build the **Decoder** (ConvTranspose2D layers taking latent vector $z$ + concatenated emotion label $\rightarrow$ reconstructed Mel-spectrogram).

**Training & Generation**
- [ ] Implement the CVAE loss function: Reconstruction Loss (MSE or L1) + KL Divergence weighted by a $\beta$ hyperparameter *(Deepia & Vizuara videos)*.
- [ ] Train the CVAE on Google Colab GPU and monitor both reconstruction loss and KL loss (watch out for posterior collapse where KL drops to 0).
- [ ] Visually inspect reconstructed spectrograms vs. original input spectrograms every 10 epochs *(Luke Ditria & Valerio Velardo videos)*.

**Week 3 Milestone: Mood-Conditioned Sampling**
- [ ] Write a generation script that samples random noise, pairs it with a chosen emotion label (e.g., `[High Arousal, High Valence]`), and passes it through the Decoder *(Valerio Velardo video)*.
- [ ] Run your Week 2 Emotion Classifier on the newly generated spectrograms to verify that the classifier recognizes the intended mood.

---

### Week 4: Audio Synthesis, Demo UI & Video

**YouTube Resources for Week 4**
* **Audio Spectrogram & Signal Processing:** [Audio Spectrogram In Python Using Librosa & Matplotlib](http://www.youtube.com/watch?v=6nLx1Zqmkuw) (WolfSound) and [Extracting Mel Spectrograms with Python](http://www.youtube.com/watch?v=TdnVE5m3o_0) (Valerio Velardo).
* **Gradio Demo UI:** [Gradio Crash Course - Fastest way to build & share Machine Learning apps](http://www.youtube.com/watch?v=eE7CamOE-PA) (AssemblyAI) and [Gradio Course - Create User Interfaces for Machine Learning Models](http://www.youtube.com/watch?v=RiCQzBluTxU) (freeCodeCamp.org).

**Audio Synthesis**
- [ ] Convert a generated Mel-spectrogram back into a linear-frequency STFT magnitude spectrogram using `librosa.feature.inverse.mel_to_stft()`.
- [ ] Reconstruct the audio waveform using the Griffin-Lim algorithm (`librosa.griffinlim()`) and save it as a `.wav` file.
- [ ] Listen to the output and tweak parameters (e.g., `n_iter=64` in Griffin-Lim or power scaling) to reduce metallic artifacts, or swap in a pretrained neural vocoder (like HiFi-GAN) if audio quality needs a boost.
- [ ] Generate and save 4–8 curated sample `.wav` clips covering different moods (Happy/Energetic, Calm/Peaceful, Sad/Melancholic, Tense/Aggressive).

**Interactive Demo UI**
- [ ] Create an `app.py` script using **Gradio** (`gr.Interface` or `gr.Blocks`) *([Gradio Crash Course](http://www.youtube.com/watch?v=eE7CamOE-PA))*.
- [ ] Add two interactive sliders for **Arousal** and **Valence** (e.g., `-1.0` to `1.0`), a "Generate Music" button, and an `gr.Audio` output player *(AssemblyAI & freeCodeCamp.org videos)*.
- [ ] *(Bonus)* Add a second tab in Gradio where users can upload their own `.wav`/`.mp3` file to get real-time emotion classification scores from your Week 2 model.
- [ ] Test the app locally end-to-end to ensure generation runs smoothly without crashing.

**Documentation & Showcase**
- [ ] Organize your GitHub repository cleanly (`preprocessing/`, `models/`, `app.py`, `samples/`, `requirements.txt`).
- [ ] Write a clear `README.md` explaining the architecture, dataset, spectrogram examples, and how to run the demo locally.
- [ ] Record a crisp 2-minute screen-capture video demonstrating the Gradio UI generating clips for contrasting moods and explaining how the CVAE + Griffin-Lim pipeline works.

## Additional Learning Resources

- **AI & GenAI Tutorials:** CodeWithHarry — [All AI Concepts in One Video (Animated) | Zero to Transformers & LLMs](http://www.youtube.com/watch?v=CLn76c8ESq4) · [Generative AI Roadmap For Absolute Beginners](http://www.youtube.com/watch?v=lv7ka-8FscI)
- **Audio DSP & Spectrograms:** Valerio Velardo — Audio Signal Processing for ML · Librosa Tutorial
- **DL Architectures (VAE, LSTM, Transformer):** PyTorch Tutorials · Understanding Variational Autoencoders (VAE)
- **Music Emotion Datasets:** DEAM Dataset (MediaEval Emotion in Music)
- **Fast Demo UI:** Gradio Quickstart
