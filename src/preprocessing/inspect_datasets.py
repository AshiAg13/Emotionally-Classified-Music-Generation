"""Week 1 Task 1: Inspect DEAM and PMEmo datasets in data/raw/."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a"}


def load_config(config_path: Path | None = None) -> dict:
    """Load YAML configuration relative to repository root."""
    path = config_path or (REPO_ROOT / "configs" / "default.yaml")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_files(root: Path, extensions: set[str]) -> list[Path]:
    """Recursively collect files matching extensions, skipping macOS metadata."""
    if not root.exists():
        return []
    files = [
        p
        for p in root.rglob("*")
        if p.is_file()
        and p.suffix.lower() in extensions
        and "__MACOSX" not in p.parts
        and not p.name.startswith("._")
    ]
    return sorted(files)


def inspect_audio_files(audio_files: list[Path], max_samples: int = 10) -> None:
    """Print count and duration statistics on a sample of audio files."""
    print(f"  Audio files found: {len(audio_files)}")
    if not audio_files:
        return

    ext_counts: dict[str, int] = {}
    for p in audio_files:
        ext = p.suffix.lower()
        ext_counts[ext] = ext_counts.get(ext, 0) + 1
    print(f"  Formats: {ext_counts}")

    step = max(1, len(audio_files) // max_samples)
    sampled = audio_files[::step][:max_samples]
    durations: list[float] = []
    failed = 0
    for p in sampled:
        try:
            durations.append(float(librosa.get_duration(path=str(p))))
        except Exception as exc:
            failed += 1
            print(f"  [WARN] Failed to read {p.name}: {exc}")

    if durations:
        arr = np.array(durations)
        print(
            f"  Sampled durations ({len(durations)} files, {failed} failed): "
            f"min={arr.min():.2f}s, median={np.median(arr):.2f}s, max={arr.max():.2f}s"
        )


def summarize_csv(csv_path: Path, max_numeric_cols: int = 6) -> None:
    """Print shape, NaN count, columns, and numeric ranges for a CSV file."""
    try:
        df = pd.read_csv(csv_path)
    except Exception as exc:
        print(f"  [WARN] Could not read {csv_path.name}: {exc}")
        return

    df.columns = [str(c).strip() for c in df.columns]
    rel = csv_path.relative_to(REPO_ROOT)
    print(f"\n  CSV: {rel} | shape={df.shape} | total_nans={int(df.isna().sum().sum())}")
    cols_preview = df.columns[:12].tolist()
    suffix = "..." if len(df.columns) > 12 else ""
    print(f"  Columns ({len(df.columns)}): {cols_preview}{suffix}")

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols[:max_numeric_cols]:
        series = df[col].dropna()
        if series.empty:
            continue
        print(
            f"    - {col}: min={series.min():.4f}, median={series.median():.4f}, "
            f"max={series.max():.4f}, unique={series.nunique()}"
        )


def summarize_json(json_path: Path) -> None:
    """Print top-level type, size, and sample structure for a JSON file."""
    try:
        with json_path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as exc:
        print(f"  [WARN] Could not read {json_path.name}: {exc}")
        return

    rel = json_path.relative_to(REPO_ROOT)
    if isinstance(data, dict):
        keys = list(data.keys())
        first_val = data[keys[0]] if keys else None
        print(
            f"\n  JSON: {rel} | dict with {len(keys)} keys | "
            f"sample_keys={keys[:5]} | sample_value_type={type(first_val).__name__}"
        )
    elif isinstance(data, list):
        first_item = data[0] if data else None
        print(
            f"\n  JSON: {rel} | list with {len(data)} items | "
            f"item_type={type(first_item).__name__}"
        )


def inspect_dataset(name: str, root_dir: Path) -> None:
    """Inspect audio files, CSVs, and JSON annotations for a single dataset."""
    print(f"\n{'=' * 70}")
    print(f"DATASET: {name.upper()} ({root_dir})")
    print("=" * 70)

    if not root_dir.exists():
        print(f"  [MISSING] Directory does not exist yet: {root_dir}")
        return

    audio_files = collect_files(root_dir, AUDIO_EXTENSIONS)
    inspect_audio_files(audio_files)

    csv_files = collect_files(root_dir, {".csv"})
    print(f"  CSV files found: {len(csv_files)}")
    # Avoid printing thousands of per-track dynamic CSVs individually
    if len(csv_files) <= 10:
        for csv_path in csv_files:
            summarize_csv(csv_path)
    else:
        for csv_path in csv_files[:3]:
            summarize_csv(csv_path)
        print(f"  ... ({len(csv_files) - 3} additional CSV files omitted; likely per-track files)")

    json_files = collect_files(root_dir, {".json"})
    print(f"  JSON files found: {len(json_files)}")
    for json_path in json_files[:5]:
        summarize_json(json_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Week 1 emotion music datasets.")
    parser.add_argument(
        "--dataset",
        choices=["all", "deam", "pmemo"],
        default="all",
        help="Which dataset to inspect (default: all).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config()
    paths = cfg["paths"]

    dataset_dirs = {
        "deam": REPO_ROOT / paths["deam_raw_dir"],
        "pmemo": REPO_ROOT / paths["pmemo_raw_dir"],
    }

    targets: Iterable[str] = dataset_dirs.keys() if args.dataset == "all" else [args.dataset]
    for name in targets:
        inspect_dataset(name, dataset_dirs[name])


if __name__ == "__main__":
    main()
