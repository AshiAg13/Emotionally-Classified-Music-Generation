import argparse
import random

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

from .config import (
    AUDIO_PATH, ANNOTATIONS_PATH,
    PROCESSED_PATH, SPECTROGRAM_PATH, LABELS_PATH,
    SR, CLIP_DURATION, STEP_SIZE, START_TIME,
    ANNOTATION_RATE, N_FFT, HOP_LENGTH,
    N_MELS, RANDOM_SEED
)

def get_annotations(song_id, arousal_df, valence_df):

    emotions = pd.DataFrame({
        "arousal": arousal_df.loc[song_id],
        "valence": valence_df.loc[song_id]
    }).dropna()

    emotions.index = (
        emotions.index
        .str.replace("sample_", "", regex=False)
        .str.replace("ms", "", regex=False)
        .astype(int) / 1000
    )

    return emotions.sort_index()

def segment_audio(y, emotions):

    duration = int(len(y) / SR)

    for start in range(
        START_TIME,
        duration - CLIP_DURATION + 1,
        STEP_SIZE
    ):

        end = start + CLIP_DURATION

        clip = y[start * SR:end * SR]

        timestamps = (
            start
            + np.arange(CLIP_DURATION * ANNOTATION_RATE)
            / ANNOTATION_RATE
        )

        labels = emotions.reindex(timestamps)

        if labels.isna().any().any():
            continue

        arousal = labels["arousal"].mean()
        valence = labels["valence"].mean()

        yield clip, start, end, arousal, valence

def generate_spectrogram(clip):

    mel = librosa.feature.melspectrogram(
        y=clip,
        sr=SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0
    )

    mel_db = librosa.power_to_db(
        mel,
        ref=1.0,
        top_db=None
    )

    return mel_db.astype(np.float32)

def create_splits(song_ids):

    ids = sorted(song_ids)

    random.Random(RANDOM_SEED).shuffle(ids)

    train_end = int(0.8 * len(ids))
    val_end = int(0.9 * len(ids))

    splits = {}

    for song_id in ids[:train_end]:
        splits[song_id] = "train"

    for song_id in ids[train_end:val_end]:
        splits[song_id] = "validation"

    for song_id in ids[val_end:]:
        splits[song_id] = "test"

    return splits

def preprocess(limit=None):

    arousal_df = pd.read_csv(
        ANNOTATIONS_PATH / "arousal.csv",
        index_col="song_id"
    )

    valence_df = pd.read_csv(
        ANNOTATIONS_PATH / "valence.csv",
        index_col="song_id"
    )

    audio_files = sorted(
        AUDIO_PATH.glob("*.mp3"),
        key=lambda file: int(file.stem)
    )

    song_ids = [int(file.stem) for file in audio_files]

    if not (
        set(song_ids) == set(arousal_df.index)
        == set(valence_df.index)
    ):
        raise ValueError("Song IDs do not match")

    splits = create_splits(song_ids)

    if limit is not None:
        audio_files = audio_files[:limit]

    SPECTROGRAM_PATH.mkdir(parents=True, exist_ok=True)

    records = []

    for file in tqdm(audio_files, desc="Processing"):

        song_id = int(file.stem)

        y, _ = librosa.load(file, sr=SR, mono=True)

        emotions = get_annotations(
            song_id, arousal_df, valence_df
        )

        for clip, start, end, a, v in segment_audio(
            y, emotions
        ):

            spectrogram = generate_spectrogram(clip)

            filename = f"{song_id}_{start}_{end}.npy"

            np.save(
                SPECTROGRAM_PATH / filename,
                spectrogram
            )

            records.append({
                "song_id": song_id,
                "filename": filename,
                "start_time": start,
                "end_time": end,
                "arousal": a,
                "valence": v,
                "split": splits[song_id]
            })

    labels_df = pd.DataFrame(records)

    if labels_df.empty:
        raise ValueError("No valid clips generated")

    output = (
        LABELS_PATH if limit is None
        else PROCESSED_PATH / "labels_preview.csv"
    )

    labels_df.to_csv(output, index=False)

    print("Total clips:", len(labels_df))
    print(labels_df["split"].value_counts())

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=None
    )

    args = parser.parse_args()

    preprocess(args.limit)