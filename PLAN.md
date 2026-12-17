# Project Plan: Emotion-Conditioned Symbolic Music Generation

Contributor: [Piyoosh693](https://github.com/Piyoosh693)

## 1. Problem Statement

Given a target emotion, generate a short piano piece (MIDI) that listeners
and an independent classifier perceive as having that emotion.

Emotion is represented with **Russell's valence–arousal model**, split into
four quadrants:

| Quadrant | Valence | Arousal | Example feel        |
|----------|---------|---------|---------------------|
| Q1       | High    | High    | Happy, excited      |
| Q2       | Low     | High    | Angry, tense        |
| Q3       | Low     | Low     | Sad, depressed      |
| Q4       | High    | Low     | Calm, relaxed       |

## 2. Dataset

**Primary: EMOPIA** (Hung et al., ISMIR 2021)
- 1,087 piano clips from 387 songs, each labelled with one of Q1–Q4.
- Available as MIDI transcriptions, so no audio-to-MIDI step is needed.
- Use the official song-level train/val/test split so clips from the same
  song never appear in more than one split (avoids leakage).

**Optional extra data (pretraining):** an unlabelled piano MIDI set (e.g.
POP909 or a piano subset of Lakh MIDI), used to pretrain the generator
before fine-tuning on EMOPIA. EMOPIA alone is small, so pretraining is the
main lever for musical quality.

## 3. Representation

- **Tokenisation:** REMI-style event tokens (via `miditok`):
  `Bar`, `Position`, `Pitch`, `Velocity`, `Duration`, `Tempo`, plus
  special tokens `BOS`, `EOS`, `PAD`.
- **Emotion conditioning token:** each training sequence is prefixed with
  `<Q1>`…`<Q4>` (and `<NONE>` for unlabelled pretraining data).
- **Augmentation:** transpose by −5…+6 semitones and scale tempo by ±10%.
  Transposition keeps arousal mostly unchanged but can shift perceived
  valence slightly, so this is checked as an ablation.
- Sequences are chunked to a fixed context length (e.g. 512–1024 tokens).

## 4. Models

### 4.1 Emotion classifier (evaluator)
- Input: token sequence. Model: small Transformer encoder (4 layers,
  d=256) with mean pooling and a 4-way softmax head.
- Also train two binary heads (valence high/low, arousal high/low), since
  arousal is usually much easier to predict than valence.
- Trained **only on real data** and kept frozen. It is used to score
  generated music, never to train the generator, so the evaluation stays
  independent.
- Baseline to beat: logistic regression on hand-crafted features (note
  density, mean velocity, tempo, major/minor key estimate, pitch range).

### 4.2 Generator
| Model                     | Purpose                                      |
|---------------------------|----------------------------------------------|
| LSTM LM + emotion token   | Simple baseline                              |
| Transformer decoder (GPT-style, 6–8 layers, d=512, relative position) | Main model |

- Conditioning: the emotion token is prepended. A learned emotion embedding
  is also added to every position, so the condition is not forgotten over
  long sequences.
- Training: (1) optional pretraining on unlabelled MIDI with `<NONE>`,
  (2) fine-tune on EMOPIA with quadrant tokens.
- Sampling: top-k / nucleus (top-p) sampling with temperature. A sweep
  over temperature trades off diversity against coherence.

### 4.3 Stretch goals
- **Classifier-free guidance:** randomly drop the emotion token during
  training (p≈0.1), then at sampling time mix conditional and
  unconditional logits to strengthen emotional control.
- **Continuous control:** condition on (valence, arousal) values instead of
  quadrants, allowing interpolation between emotions.

## 5. Evaluation

**Objective**
1. **Emotion accuracy:** the share of generated clips the frozen
   classifier assigns to the intended quadrant (also reported separately
   for valence and arousal).
2. **Musical quality metrics** (compared against real EMOPIA data):
   pitch-class entropy, pitch range, note density, groove consistency,
   empty-bar rate, repetition / self-similarity.
3. **Feature distribution check:** do generated Q1/Q2 clips really have
   higher note density and velocity than Q3/Q4, as real data does?

**Subjective**
- Small listening test (around 10 listeners, 4 clips per quadrant, real
  clips mixed in blind). Listeners pick the perceived quadrant and rate
  quality on a 1–5 scale.

**Ablations**
- With vs without pretraining.
- Prefix-token only vs prefix + per-position embedding.
- With vs without transposition augmentation.
- LSTM vs Transformer.

## 6. Repository Layout (planned)

```
configs/            YAML configs for each experiment
data/               (git-ignored) raw and tokenised datasets
src/
  data/             download, tokenisation, splits, augmentation
  models/           classifier.py, lstm.py, transformer.py
  train_classifier.py
  train_generator.py
  generate.py       emotion -> MIDI
  evaluate.py       classifier accuracy + music metrics
notebooks/          dataset exploration, results plots
samples/            a few generated MIDI files per quadrant
```

## 7. Timeline

| Week | Work                                                                 |
|------|----------------------------------------------------------------------|
| 1    | Literature review; download EMOPIA; exploration notebook (label balance, note density / velocity / key per quadrant) |
| 2    | Tokenisation pipeline, splits, augmentation; feature-based baseline classifier |
| 3    | Transformer emotion classifier; freeze it as the evaluator           |
| 4    | LSTM generator baseline; first generated samples                    |
| 5    | Transformer generator; pretraining on unlabelled MIDI               |
| 6    | Fine-tuning on EMOPIA; sampling sweep; objective evaluation          |
| 7    | Ablations; classifier-free guidance (stretch goal)                  |
| 8    | Listening test; final report, samples and cleanup                    |

## 8. Risks and Mitigations

| Risk | Mitigation |
|------|------------|
| EMOPIA is small, so the generator overfits | Pretrain on unlabelled MIDI; augmentation; dropout; early stopping on val loss |
| Valence is hard to control and to classify | Report valence and arousal separately; try classifier-free guidance |
| The classifier rewards superficial cues (e.g. tempo only) | Compare against the feature baseline; back it up with the listening test |
| Limited GPU | Keep models small (≤ ~20M params); short contexts; Colab/Kaggle GPUs |

## 9. Key References
- Hung et al., *EMOPIA: A Multi-Modal Pop Piano Dataset for Emotion
  Recognition and Emotion-based Music Generation*, ISMIR 2021.
- Huang & Yang, *Pop Music Transformer* (REMI), ACM MM 2020.
- Huang et al., *Music Transformer*, ICLR 2019.
- Ferreira & Whitehead, *Learning to Generate Music with Sentiment*, ISMIR 2019.
- Ho & Salimans, *Classifier-Free Diffusion Guidance*, 2022 (guidance idea).
- Russell, *A Circumplex Model of Affect*, 1980.
