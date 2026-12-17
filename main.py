import librosa
import librosa.display
import matplotlib.pyplot as plt
import numpy as np 
import pandas as pd
#import seaborn as sns
from glob import glob 
import IPython.display as ipd

from pathlib import Path
import zipfile

zip_path = Path("data/archive.zip")  # update with your actual zip filename
extract_dir = Path("data/raw")

extract_dir.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(zip_path, "r") as zf:
  zf.extractall(extract_dir)

print("Extracted files:", list(extract_dir.rglob("*"))[:10])

extract_dir = Path("data/raw")
all_files = sorted(extract_dir.rglob("*"))

print(f"Total items: {len(all_files)}")
for p in all_files[:25]:
#   print("DIR " if p.is_dir() else "FILE", p.relative_to(extract_dir))

  label_files = list(extract_dir.rglob("*.csv")) + list(
    extract_dir.rglob("*.tsv")
)
# print("Label files found:", [p.relative_to(extract_dir) for p in label_files])

for lf in label_files:
  print("\n---", lf.name, "---")
  df = pd.read_csv(lf, sep="\t" if lf.suffix == ".tsv" else ",")
#   print("Shape:", df.shape)
#   print("Columns:", list(df.columns))
#   print(df.head(5))
audio_files = sorted(
    list(extract_dir.rglob("*.mp3")) + list(extract_dir.rglob("*.wav"))
)
print(f"Found {len(audio_files)} audio files.")
print("First 10 audio files:", [p.name for p in audio_files[:10]])

# Preview the first audio file right in the notebook
if audio_files:
  sample_path = audio_files[0]
  y, sr = librosa.load(sample_path, sr=22050, duration=10.0)
#   print(
#       f"Playing: {sample_path.name} | Duration: {len(y) / sr:.2f}s | SR: {sr}"
#   )
#   ipd.display(ipd.Audio(y, rate=sr))

annotations_dir = Path(
    "data/raw/DEAM_Annotations/annotations/annotations averaged per"
    " song/dynamic (per second annotations)"
)
arousal = pd.read_csv(annotations_dir / "arousal.csv").set_index("song_id")
valence = pd.read_csv(annotations_dir / "valence.csv").set_index("song_id")

print("Arousal shape:", arousal.shape)
print("Valence shape:", valence.shape)
rows=[]
for audio_path in audio_files:
    song_id=int(audio_path.stem)
    #print(song_id)
    a_val=float(arousal.loc[song_id].dropna().mean())
    v_val=float(valence.loc[song_id].dropna().mean())
    #print(arousal.loc[10].dropna().head(10))
    #print("Remaining timestamps:", len(arousal.loc[10].dropna()))
    rows.append({"song_id": song_id,"audio_path": str(audio_path),"arousal": a_val,"valence": v_val})
labels=pd.DataFrame(rows)
# print(labels.head(10))
def playaudio(song_id):
    path=rows[song_id]["audio_path"]
    return ipd.Audio(path)
# playaudio(0)
def getaudiodata(song_id):
    return f' "song_id":{rows[song_id]['song_id']} "audio_path":{rows[song_id]['audio_path']} "arousal value":{rows[song_id]['arousal']}"valence value":{rows[song_id]['valence']} '
# getaudiodata(0)
def yandsr(song_id):
    path=rows[song_id]["audio_path"]
    y,sr=librosa.load(path)
    return y,sr
# print(yandsr(0))
def audiograph(song_id):
    path=rows[song_id]["audio_path"]
    y,sr=librosa.load(path)
    pd.Series(y) 
    pd.Series(y).plot(figsize=(50,20),lw=0.1,title="Whale Sounds",color='navy')
    plt.show()
# audiograph(0)
def trimaudiograph(song_id,top_db=60):
    path=rows[song_id]["audio_path"]
    y,sr=librosa.load(path)
    trimmed_y,i=librosa.effects.trim(y,top_db=top_db)
    pd.Series(trimmed_y).plot(figsize=(10,5),lw=0.1,title="Whale Sounds",color='red')
    plt.show()
# trimaudiograph(0,80)
def zoom(song_id,v1,v2):
    path=rows[song_id]["audio_path"]
    y,sr=librosa.load(path)
    pd.Series(y[v1:v2]).plot(figsize=(10,5))
    plt.show()
# zoom(0,330000,340000)
def spectogram(song_id):
    path=rows[song_id]["audio_path"]
    y,sr=librosa.load(path)
    D=librosa.stft(y)
    S_db=librosa.amplitude_to_db(np.abs(D),ref=np.max)
    fig,ax=plt.subplots(figsize=(10,5))
    img=librosa.display.specshow(S_db,ax=ax)
    fig.colorbar(img,ax=ax)

def melspectogram(song_id):
    path=rows[song_id]["audio_path"]
    y,sr=librosa.load(path)
    mel_spectrogram = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_fft=2048,
    hop_length=512,
    n_mels=128,)
    log_mel_spectogram=librosa.power_to_db(mel_spectrogram)
    plt.figure(figsize=(10,5))
    librosa.display.specshow(log_mel_spectogram,sr=sr)
    plt.colorbar()
    plt.show()

# melspectogram(0)
# getaudiodata(0)