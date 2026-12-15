# Emotionally Classified Music Generation

## Contributor
- GitHub: [Piyoosh693](https://github.com/Piyoosh693)

## Objective
Build a model that generates music conditioned on a target emotion
(e.g. happy, sad, tense, calm), using the valence–arousal space as the
underlying emotion representation.

## Proposed Approach (draft)

### 1. Data
- Use emotion-labelled symbolic music datasets (e.g. EMOPIA, which labels
  piano clips by valence–arousal quadrant).
- Tokenise MIDI into event sequences (note-on, duration, velocity,
  time-shift, tempo) using a REMI-style representation.

### 2. Emotion Classifier
- Train a classifier that predicts the emotion quadrant of a clip.
- This is used both to label extra unlabelled data and to evaluate
  generated music.

### 3. Conditional Generator
- Baseline: LSTM language model over event tokens with an emotion token
  prepended to each sequence.
- Main model: a Transformer decoder conditioned on a learned emotion
  embedding.

### 4. Evaluation
- Emotion accuracy of generated clips, measured by the classifier.
- Musical quality metrics: pitch-class entropy, groove consistency,
  repetition.
- Small listening test for perceived emotion.

## Tools
Python, PyTorch, miditok / pretty_midi, NumPy

## Status
Planning stage. See [PLAN.md](PLAN.md) for the detailed method,
evaluation, timeline and risks.
