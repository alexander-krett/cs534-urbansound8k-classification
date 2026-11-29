"""Extract MFCC features from UrbanSound8K audio into a single feature table."""

import argparse
import pathlib

import librosa
import numpy as np
import pandas as pd
from tqdm import tqdm

DEFAULT_DATA_DIR = pathlib.Path("data/UrbanSound8K")
DEFAULT_OUTPUT_PATH = pathlib.Path("features/mfcc_features.csv")

SAMPLE_RATE = 22050
N_MFCC = 40


def extract_features(file_path: pathlib.Path) -> np.ndarray:
    """Compute mean and standard deviation across frames for 40 MFCCs."""
    signal, sr = librosa.load(file_path, sr=SAMPLE_RATE)
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=N_MFCC)
    # Collapse the time axis so each clip becomes one fixed-length feature vector.
    return np.concatenate([mfcc.mean(axis=1), mfcc.std(axis=1)])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Only process the first N clips.")
    args = parser.parse_args()

    metadata_path = args.data_dir / "metadata" / "UrbanSound8K.csv"
    audio_dir = args.data_dir / "audio"
    metadata = pd.read_csv(metadata_path)
    if args.limit:
        metadata = metadata.head(args.limit)

    rows = []
    for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Extracting MFCC features"):
        file_path = audio_dir / f"fold{row['fold']}" / row["slice_file_name"]
        try:
            feature_vector = extract_features(file_path)
        except Exception as exc:
            print(f"Skipping {file_path}: {exc}")
            continue
        rows.append([row["slice_file_name"], row["fold"], row["classID"], row["class"], *feature_vector])

    n_features = len(rows[0]) - 4
    columns = ["slice_file_name", "fold", "classID", "class"] + [f"mfcc_{i}" for i in range(n_features)]
    features_df = pd.DataFrame(rows, columns=columns)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(args.output, index=False)
    print(f"Saved {len(features_df)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
