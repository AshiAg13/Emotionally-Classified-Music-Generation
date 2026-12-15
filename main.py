import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd
#import seaborn as sns
from glob import glob 
import IPython.display as ipd


# Librosa includes a built-in sample audio clip ("librosa.example('nutcracker')")
# or replace this path with your own .wav / .mp3 file path


audio_path = librosa.example("humpback")
# ipd.Audio(audio_path)
librosa.read(audio_path)
y,sr=librosa.load(audio_path)
print(y)
# librosa.example()
# y, sr = librosa.load(audio_path, sr=22050, duration=10.0)
# print(f"Loaded samples: {len(y)}, Sample rate: {sr} Hz, Duration: {len(y) / sr:.2f}s")

# plt.figure(figsize=(10, 3))
# librosa.display.waveshow(y, sr=sr)
# plt.title("Waveform (First 10s)")
# plt.xlabel("Time (s)")
# plt.ylabel("Amplitude")
# plt.tight_layout()
# plt.show()