# Emotion-conditioned music generation

## Goal

I want to generate a short music clip (5-10 seconds) for a mood the user picks. I describe mood with two values: arousal, which is how energetic the music feels, and valence, which is how positive it feels.

I'll also train a model that predicts arousal and valence from an audio clip. I need it to check the generator. If I ask for high-energy, happy music and the predictor hears something calm and sad, the generator isn't working.

## Method

The data is DEAM, a set of music excerpts with arousal and valence annotations. I turn the audio into log-mel spectrograms with librosa (22.05 kHz, 80 mel bands, hop 256). Those settings match the pretrained BigVGAN vocoder, so I can try it later without retraining.

A CNN predicts arousal and valence from the spectrograms. For generation I use a Conditional VAE on the same spectrograms, with arousal and valence as the condition. Generated spectrograms become audio through Griffin-Lim first, and through BigVGAN if there's time. The demo is a Gradio app with two sliders.

DEAM's continuous annotations leave out the first 15 seconds of each clip, so I only use seconds 15-45, cut into windows that each get their own label. Labels are rescaled to between -1 and 1. I split train, validation and test by song, so windows from one song never end up in two splits. I link to the dataset instead of storing it in the repo.

## Schedule

Week 1: learn how STFT and mel-spectrograms work in librosa, read the DEAM manual to see how the labels are stored, and write the preprocessing script (windows, spectrograms, labels, song-level split). I'll also plot calm and high-energy examples side by side.

Week 2: train the CNN on Google Colab and report MAE and R² for arousal and valence separately. Then try one improvement, probably augmentation or a deeper network.

Week 3: build and train the Conditional VAE, plus a version without the mood condition to compare against. Generate clips for a grid of target moods and score them with the Week 2 predictor.

Week 4: convert the spectrograms to .wav and compare Griffin-Lim with BigVGAN. Build the demo, run a listening test with 5-10 people, add sample clips to the repo and record the 2-minute video.

## Evaluation

I'll check MAE and R² for arousal and valence on the validation set, and how closely the predicted mood of generated clips follows the target mood. I'll compare the conditional VAE with the unconditional one, and run the listening test.

## Risks

Valence is harder to predict than arousal, so I'll report them separately and lean on arousal in the demo. If the generated audio is noisy, I'll try the pretrained vocoder and shorter inputs. If the model ignores the mood, I'll change how the label goes in and compare against the unconditional model. The dataset is small, so I'll use augmentation and several windows per clip. If generation on DEAM is too messy, I'll fall back to EMOPIA, a smaller piano-only dataset.

## Deliverables

A preprocessing pipeline for spectrograms and labels, the emotion predictor, the emotion-conditioned generator, a repo with sample generated audio, and a 2-minute demo video.