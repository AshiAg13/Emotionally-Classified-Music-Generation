# Emotion-Conditioned Music Generation

*Pick a mood, get a short piece of music that tries to match it.*

---

## What this project is

Music makes people feel things, and that feeling can be described with two numbers. **Arousal** is how energetic or intense a piece sounds (a calm lullaby is low, a drum-heavy workout track is high). **Valence** is how positive it sounds (a sad ballad is low, an upbeat pop song is high).

This project does two things with that idea. First, it trains a model that listens to a 5 to 15 second clip and predicts its arousal and valence. Second, it trains a generative model that goes the other way: you give it a target arousal and valence, and it produces a new clip that should sound like that mood.

I built it over four weeks as a learn-and-build project, so the code is written to be readable and easy to follow rather than squeezed for benchmark scores. Mentor: Mohammad Ibrahim.

## What you can do with it

- Turn raw audio into mel-spectrograms paired with arousal and valence labels.
- Score any short clip for arousal and valence with a trained CNN.
- Generate new clips from a chosen mood, for example high arousal with high valence for something bright and energetic.
- Try it all in a small Gradio web demo, no code needed.

## How it works

The pipeline has four stages. Each one is its own script so you can run or swap out any piece without touching the others.

| Stage | What happens | Tools |
|---|---|---|
| 1. Preprocess | Load audio, cut it into fixed-length clips, compute the STFT, convert to a log-mel spectrogram, and attach the arousal/valence labels. | librosa, numpy |
| 2. Classify | A small CNN (optionally with an LSTM on top) learns to predict arousal and valence from the spectrogram. | PyTorch |
| 3. Generate | A Conditional VAE learns to rebuild spectrograms while being told the emotion label. At inference we sample a latent vector and pass in the mood we want. | PyTorch |
| 4. Synthesize | Turn the generated spectrogram back into a playable .wav using Griffin-Lim (or a vocoder if you want cleaner sound). | librosa, soundfile |

## Dataset

I used **DEAM** (the MediaEval Database for Emotional Analysis of Music). It has a few thousand music excerpts annotated with arousal and valence on a 1 to 9 scale, which I rescaled to the range -1 to 1 so the model outputs are easier to work with. You can get it from the [DEAM page](https://cvml.unige.ch/databases/DEAM/). EmoMusic works too if you prefer it, since the label format is very similar.

The dataset is not included in this repo because of its size and license. Download it yourself and put it in `data/raw/`.

## Project layout

```text
emotion-music/
|-- data/
|   |-- raw/                 # DEAM audio + annotations (not committed)
|   `-- processed/           # spectrograms + labels saved as .npy
|-- notebooks/
|   |-- 01_explore_audio.ipynb
|   `-- 02_train_classifier.ipynb
|-- src/
|   |-- preprocess.py        # audio -> mel-spectrogram + labels
|   |-- classifier.py        # CNN / CNN+LSTM model
|   |-- cvae.py              # conditional VAE
|   |-- train_classifier.py
|   |-- train_cvae.py
|   `-- synthesize.py        # spectrogram -> wav (Griffin-Lim)
|-- app.py                   # Gradio demo
|-- samples/                 # example generated clips
|-- requirements.txt
`-- README.md
```

## Getting started

You need Python 3.9 or newer. A GPU makes training a lot faster, but Google Colab's free one is enough for everything here.

```bash
git clone https://github.com/<your-username>/emotion-music.git
cd emotion-music
pip install -r requirements.txt
```

Main libraries: `torch`, `librosa`, `numpy`, `soundfile`, `matplotlib` and `gradio`.

## Running it

**1. Build the dataset**

```bash
python src/preprocess.py --audio_dir data/raw/audio --labels data/raw/annotations.csv --out data/processed
```

**2. Train the emotion classifier**

```bash
python src/train_classifier.py --data data/processed --epochs 30
```

**3. Train the generator**

```bash
python src/train_cvae.py --data data/processed --epochs 100
```

**4. Generate a clip**

```bash
python src/synthesize.py --arousal 0.8 --valence 0.7 --out samples/happy_energetic.wav
```

**5. Launch the demo**

```bash
python app.py
```

This opens a local page with two sliders (arousal and valence), a Generate button and an audio player. There is also a tab where you can upload your own clip and see what the classifier thinks of it.

## Model notes

**Classifier.** A few convolution blocks (conv, batch norm, ReLU, max-pool) followed by a small fully connected head that outputs two numbers. I trained it with mean squared error since arousal and valence are continuous values, not classes. Adding an LSTM after the convolutions helped a bit on longer clips because it can pick up how the energy changes over time.

**Conditional VAE.** The encoder and decoder both receive the emotion label along with their normal input. The encoder squeezes a spectrogram into a small latent vector, the decoder rebuilds it. Because the label is fed in during training, the decoder learns that, say, low arousal should look smooth and quiet while high arousal should look dense and bright. Loss is reconstruction error plus a KL term, with the KL weight warmed up slowly so the model does not collapse early.

**Turning spectrograms into sound.** A spectrogram has no phase information, so Griffin-Lim estimates it by iterating. It works but sounds a little metallic. A neural vocoder would sound better and is the obvious next step.

## Results

Fill these in with your own numbers once training is done. I left them blank on purpose so nobody copies figures that do not belong to their run.

| Metric | Arousal | Valence |
|---|---|---|
| Test MAE | to be filled | to be filled |
| Test R² | to be filled | to be filled |

For the generator, the best check I found was simple: generate a few clips for each corner of the arousal-valence grid, then run them through the trained classifier and see whether the predicted mood lands near the requested one. Listening to them yourself is just as important, since numbers will not tell you if something sounds bad.

## Things that did not go smoothly

- Valence is much harder to predict than arousal. Energy shows up clearly in a spectrogram, but whether something sounds happy depends on harmony and culture, which a small CNN barely sees.
- DEAM is not huge, so the generator overfits quickly. Short clips and some light augmentation (small pitch shifts, time stretching) helped.
- Generated audio is blurry. VAEs tend to average things out, so the clips capture the overall feel but not crisp notes.
- Griffin-Lim adds a buzzy texture. Increasing the number of iterations reduces it but does not remove it.

## 4-week timeline

| Week | Focus | Milestone |
|---|---|---|
| 1 | Audio DSP basics, STFT, mel-spectrograms, exploring DEAM | Script that saves spectrograms with arousal/valence labels |
| 2 | Train the CNN (and CNN+LSTM) emotion classifier on Colab | Classifier that scores any 5 to 15 s clip |
| 3 | Build the conditional VAE and condition it on emotion | Clips generated for a chosen mood |
| 4 | Griffin-Lim synthesis, Gradio demo, GitHub cleanup, demo video | Working demo and a 2-minute walkthrough |

## Ideas for next time

- Swap Griffin-Lim for a neural vocoder such as HiFi-GAN.
- Try a Transformer or xLSTM that generates MIDI-like note sequences instead of spectrograms.
- Use a bigger dataset or pretrained audio features to improve valence prediction.
- Let the user smoothly morph from one mood to another over the length of a clip.

## Learning resources

- Valerio Velardo, [*Audio Signal Processing for Machine Learning*](https://www.youtube.com/playlist?list=PL-wATfeyAMNqIee7cH3q1bh4QJFAaeNv0) (YouTube playlist)
- [Librosa tutorial](https://librosa.org/doc/latest/tutorial.html)
- [PyTorch tutorials](https://pytorch.org/tutorials/)
- Towards Data Science, [*Understanding Variational Autoencoders*](https://towardsdatascience.com/understanding-variational-autoencoders-vaes-f70510919f73)
- [Gradio quickstart](https://www.gradio.app/guides/quickstart)

## Credits and license

Thanks to my mentor Mohammad Ibrahim for the guidance, and to the DEAM authors for making the dataset available for research. Code in this repo is released under the MIT license. The DEAM data keeps its own license, so please read it before using it for anything beyond learning.
