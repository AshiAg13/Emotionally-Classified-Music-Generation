import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_ROOT / ".env")

PRIVATE_ROOT = Path(os.environ["PRIVATE_ROOT"])

# Dataset paths
DATASET_PATH = PRIVATE_ROOT / "Datasets" / "Deam"

AUDIO_PATH = DATASET_PATH / "MEMD_audio"

ANNOTATIONS_PATH = (
    DATASET_PATH
    / "annotations"
    / "annotations averaged per song"
    / "dynamic (per second annotations)"
)

# Output paths
PROCESSED_PATH = PRIVATE_ROOT / "processed"
SPECTROGRAM_PATH = PROCESSED_PATH / "spectrograms"
LABELS_PATH = PROCESSED_PATH / "labels.csv"

# Audio parameters
SR = 22050
CLIP_DURATION = 10
STEP_SIZE = 5
START_TIME = 15
ANNOTATION_RATE = 2

# Spectrogram parameters
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 128

RANDOM_SEED = 42
