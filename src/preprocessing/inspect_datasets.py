"""Day 1 Dataset Inspection Gate for DEAM and VGMIDI.

Inspects raw CSV schemas, numeric annotation ranges, granularity (per-piece vs.
phrase/time-series), license files, MIDI pitch bounds [21, 108], tempo maps,
and empirical 10 s window counts before writing any preprocessing or labeler.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from src.utils import load_config


PIANO_MIN_PITCH = 21
PIANO_MAX_PITCH = 108


def print_header(title: str) -> None:
    """Print a clean section banner."""
    print(f"\n{'=' * 72}\n{title}\n{'=' * 72}")


def inspect_text_files(root: Path, patterns: tuple[str, ...]) -> None:
    """Print filenames and initial lines of license/manual/readme files found."""
    matches = sorted({p for pat in patterns for p in root.rglob(pat) if p.is_file()})
    if not matches:
        print("No license/readme/manual text files found.")
        return
    for path in matches[:6]:
        print(f"\n--- File: {path.relative_to(root)} ---")
        if path.suffix.lower() in {".txt", ".md", ""}:
            text = path.read_text(encoding="utf-8", errors="replace").splitlines()
            print("\n".join(text[:25]))
        else:
            print(f"(Binary/non-text file, size={path.stat().st_size:,} bytes)")


def summarize_csv(csv_path: Path, max_cols: int = 12) -> pd.DataFrame | None:
    """Load a CSV and print shape, columns, NaN totals, and numeric ranges."""
    if not csv_path.exists():
        print(f"Missing CSV: {csv_path}")
        return None
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    print(f"\nCSV: {csv_path.name} | shape={df.shape} | total_nans={int(df.isna().sum().sum())}")
    cols = list(df.columns)
    shown_cols = cols if len(cols) <= max_cols else cols[:6] + ["..."] + cols[-4:]
    print(f"Columns ({len(cols)}): {shown_cols}")
    print("Head(3):")
    print(df.iloc[:3, : min(8, len(cols))].to_string(index=False))

    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in num_cols[:6]:
        vals = df[col].dropna()
        if vals.empty:
            continue
        uniq = vals.nunique()
        extra = f"unique={sorted(vals.unique()[:8].tolist())}" if uniq <= 8 else f"nunique={uniq}"
        print(f"  {col}: min={vals.min():.4f}, median={vals.median():.4f}, max={vals.max():.4f} ({extra})")
    return df


def inspect_deam(deam_dir: Path) -> None:
    """Inspect DEAM audio files, static/dynamic CSVs, and license text."""
    print_header("1. DEAM DATASET INSPECTION")
    if not deam_dir.exists():
        print(f"Directory not found: {deam_dir}")
        return

    inspect_text_files(deam_dir, ("*LICENSE*", "*README*", "*manual*", "*.txt", "*.pdf"))

    mp3_files = sorted(deam_dir.rglob("*.mp3"))
    print(f"\nAudio MP3 files found: {len(mp3_files)}")
    audio_ids = {p.stem for p in mp3_files}

    csv_files = sorted(deam_dir.rglob("*.csv"))
    print(f"CSV files found ({len(csv_files)}): {[p.name for p in csv_files]}")

    static_ids: set[str] = set()
    for csv_path in csv_files:
        name = csv_path.name.lower()
        if any(tag in name for tag in ("static_annotations", "arousal", "valence")):
            df = summarize_csv(csv_path)
            if df is not None and "song_id" in df.columns:
                ids = set(df["song_id"].astype(str).str.strip())
                if "static_annotations" in name:
                    static_ids |= ids

    if audio_ids and static_ids:
        print(f"\nID Match Check -> audio_ids={len(audio_ids)}, static_ids={len(static_ids)}, "
              f"overlap={len(audio_ids & static_ids)}")

    if mp3_files:
        try:
            import librosa

            print("\nSample MP3 audio checks (first 5 files):")
            for mp3 in mp3_files[:5]:
                dur = librosa.get_duration(path=str(mp3))
                print(f"  {mp3.name}: duration={dur:.2f}s")
        except Exception as exc:
            print(f"Audio duration check skipped ({exc})")


def count_windows(duration_sec: float, window_sec: float, hop_sec: float) -> int:
    """Count full fixed-duration windows within a clip duration."""
    if duration_sec < window_sec:
        return 0
    return int(np.floor((duration_sec - window_sec) / hop_sec)) + 1


def inspect_midi_corpus(midi_files: list[Path], window_sec: float) -> None:
    """Scan MIDI durations, tempo maps, [21, 108] pitch bounds, and 10s window counts."""
    from symusic import Score

    valid_durations: list[float] = []
    corrupt_files: list[str] = []
    out_of_range_files = 0
    zero_tempo_files = 0
    tempo_values: list[float] = []
    win_10s_hop = 0
    win_5s_hop = 0

    for path in midi_files:
        try:
            score = Score(str(path)).to("second")
        except Exception:
            corrupt_files.append(path.name)
            continue

        note_starts: list[float] = []
        note_ends: list[float] = []
        has_oor_pitch = False
        for track in score.tracks:
            if track.is_drum or len(track.notes) == 0:
                continue
            arr = track.notes.numpy()
            pitches = arr["pitch"]
            if np.any((pitches < PIANO_MIN_PITCH) | (pitches > PIANO_MAX_PITCH)):
                has_oor_pitch = True
            note_starts.append(float(arr["time"].min()))
            note_ends.append(float((arr["time"] + arr["duration"]).max()))

        if not note_ends:
            corrupt_files.append(path.name)
            continue

        dur = max(note_ends)
        valid_durations.append(dur)
        if has_oor_pitch:
            out_of_range_files += 1
        if len(score.tempos) == 0:
            zero_tempo_files += 1
        else:
            tempo_values.extend(float(t.qpm) for t in score.tempos)

        win_10s_hop += count_windows(dur, window_sec, hop_sec=10.0)
        win_5s_hop += count_windows(dur, window_sec, hop_sec=5.0)

    n_valid = len(valid_durations)
    print(f"\nMIDI Scan: total={len(midi_files)}, valid={n_valid}, corrupt_or_empty={len(corrupt_files)}")
    if n_valid == 0:
        return
    durs = np.array(valid_durations)
    print(f"Duration (sec): min={durs.min():.2f}, median={np.median(durs):.2f}, "
          f"p95={np.percentile(durs, 95):.2f}, max={durs.max():.2f}")
    print(f"Files with notes outside [{PIANO_MIN_PITCH}, {PIANO_MAX_PITCH}]: "
          f"{out_of_range_files}/{n_valid}")
    print(f"Files without tempo events: {zero_tempo_files}/{n_valid}")
    if tempo_values:
        tp = np.array(tempo_values)
        print(f"Tempo BPM range: min={tp.min():.1f}, median={np.median(tp):.1f}, max={tp.max():.1f}")
    print(f"10s Windows (hop=10s non-overlapping): total={win_10s_hop} (avg={win_10s_hop / n_valid:.2f}/file)")
    print(f"10s Windows (hop=5s 50% overlap):     total={win_5s_hop} (avg={win_5s_hop / n_valid:.2f}/file)")


def collect_midi_files(root: Path) -> list[Path]:
    """Collect valid MIDI file paths while skipping macOS __MACOSX resource forks."""
    candidates = set(root.rglob("*.mid")) | set(root.rglob("*.midi"))
    return sorted(
        p for p in candidates if "__MACOSX" not in p.parts and not p.name.startswith("._")
    )


def inspect_vgmidi_raw_json(annotations_dir: Path) -> None:
    """Inspect continuous raw subject annotations inside vgmidi_raw_*.json if present."""
    import json

    json_files = sorted(annotations_dir.glob("vgmidi_raw_*.json"))
    if not json_files:
        return
    arousal_means, valence_means = [], []
    unique_pieces: set[str] = set()
    total_subjects = 0
    for jf in json_files:
        payload = json.loads(jf.read_text(encoding="utf-8"))
        annots = payload.get("annotations", {})
        total_subjects += len(annots)
        for entry in annots.values():
            a_vals = entry.get("arousal", [])
            v_vals = entry.get("valence", [])
            if a_vals and v_vals:
                arousal_means.append(float(np.mean(a_vals)))
                valence_means.append(float(np.mean(v_vals)))
            if "piece" in entry:
                unique_pieces.add(str(entry["piece"]))
            elif "song" in entry:
                unique_pieces.add(str(entry["song"]))
    print(f"\nRaw JSON Annotations ({len(json_files)} files): entries={total_subjects}, "
          f"sample_keys={list(annots[next(iter(annots))].keys()) if annots else []}")
    if arousal_means:
        a_arr, v_arr = np.array(arousal_means), np.array(valence_means)
        print(f"  Per-entry mean arousal: min={a_arr.min():.4f}, median={np.median(a_arr):.4f}, max={a_arr.max():.4f}")
        print(f"  Per-entry mean valence: min={v_arr.min():.4f}, median={np.median(v_arr):.4f}, max={v_arr.max():.4f}")


def inspect_vgmidi(vgmidi_dir: Path, window_sec: float) -> None:
    """Inspect VGMIDI license, CSV schemas, label format, and MIDI statistics."""
    print_header("2. VGMIDI DATASET INSPECTION")
    if not vgmidi_dir.exists():
        print(f"Directory not found: {vgmidi_dir}")
        return

    inspect_text_files(vgmidi_dir, ("*LICENSE*", "*README*"))
    for csv_path in sorted(vgmidi_dir.rglob("*.csv")):
        summarize_csv(csv_path)

    inspect_vgmidi_raw_json(vgmidi_dir / "annotations")

    for subset_name, rel_path in (
        ("labelled/midi (full-tempo)", "labelled/midi"),
        ("labelled/phrases", "labelled/phrases"),
        ("unlabelled/midi", "unlabelled/midi"),
    ):
        subset_dir = vgmidi_dir / rel_path
        subset_midis = collect_midi_files(subset_dir) if subset_dir.exists() else []
        print(f"\n--- VGMIDI Subset: {subset_name} ({len(subset_midis)} MIDI files) ---")
        if subset_midis:
            inspect_midi_corpus(subset_midis, window_sec=window_sec)


def main() -> None:
    """Run inspection across DEAM and VGMIDI directories from default config."""
    cfg = load_config()
    deam_dir = Path(cfg["paths"]["deam_raw_dir"])
    vgmidi_dir = Path(cfg["paths"]["vgmidi_raw_dir"])
    window_sec = float(cfg["symbolic"]["window_seconds"])

    inspect_deam(deam_dir)
    inspect_vgmidi(vgmidi_dir, window_sec=window_sec)


if __name__ == "__main__":
    main()
