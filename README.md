# Emotionally Classified Music Generation

## Contributor
- GitHub: [Sohan023](https://github.com/Sohan023)

## Objective
To develop a deep learning model capable of generating
musical sequences conditioned on a desired emotion,
such as happiness, sadness, excitement or calmness.

## Proposed Approach

### 1. Data Preprocessing
- Explore emotion-labelled music datasets.
- Convert MIDI files into sequences of musical events.
- Extract features such as pitch, duration, velocity
  and tempo.

### 2. Model Architecture
- Establish an LSTM-based baseline for music generation.
- Explore a Transformer-based architecture to capture
  long-range dependencies in musical sequences.
- Incorporate emotion embeddings to condition the
  generation process.

### 3. Music Generation
- Generate musical sequences based on a user-selected
  emotion.
- Convert generated sequences into playable MIDI files.

### 4. Evaluation
- Evaluate emotional consistency using an independent
  emotion classifier.
- Assess musical diversity, coherence and repetition.
- Conduct listening tests to assess perceived emotion.

## Technologies
- Python
- PyTorch
- NumPy
- PrettyMIDI
- Music21

## Current Status
Initial proposal. The methodology will be refined
through literature review and experimentation.
