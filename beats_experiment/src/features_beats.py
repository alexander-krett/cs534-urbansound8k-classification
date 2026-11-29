"""Extract BEATs embeddings from UrbanSound8K audio into a single feature table."""

import argparse
import pathlib
import sys

import librosa
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

sys.path.insert(0, str(pathlib.Path(__file__).parent / "beats"))
from BEATs import BEATs, BEATsConfig  # noqa: E402

EXPERIMENT_DIR = pathlib.Path(__file__).parent.parent
REPO_ROOT = EXPERIMENT_DIR.parent
DEFAULT_DATA_DIR = pathlib.Path("data/UrbanSound8K")
DEFAULT_OUTPUT_PATH = EXPERIMENT_DIR / "features" / "beats_features.csv"
AFM_CHECKPOINT = REPO_ROOT / "checkpoints" / "afm" / "BEATs_iter3_plus_AS2M.pt"
LOCAL_CHECKPOINT = EXPERIMENT_DIR / "models" / "checkpoints" / "BEATs_iter3_plus_AS2M.pt"

SAMPLE_RATE = 16000


def _default_checkpoint() -> pathlib.Path:
    return AFM_CHECKPOINT if AFM_CHECKPOINT.is_file() else LOCAL_CHECKPOINT


def load_model(checkpoint_path: pathlib.Path | None = None, device: torch.device | None = None) -> BEATs:
    """Load the pretrained BEATs model onto the target device."""
    target = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_path = checkpoint_path or _default_checkpoint()
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = BEATsConfig(checkpoint["cfg"])
    model = BEATs(cfg)
    model.load_state_dict(checkpoint["model"])
    model.to(target)
    model.eval()
    return model


def extract_embedding(model: BEATs, file_path: pathlib.Path) -> np.ndarray:
    """Extract a mean-pooled 768-dim BEATs embedding for one clip."""
    device = next(model.parameters()).device
    signal, _ = librosa.load(file_path, sr=SAMPLE_RATE)
    audio = torch.from_numpy(signal).float().unsqueeze(0).to(device)
    padding_mask = torch.zeros(1, audio.shape[1], dtype=torch.bool, device=device)
    with torch.no_grad():
        frame_features = model.extract_features(audio, padding_mask=padding_mask)[0]
    # Collapse the time axis so each clip becomes one fixed-length embedding.
    return frame_features.mean(dim=1).squeeze(0).detach().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=_default_checkpoint())
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N clips (for a quick smoke test before a full run).",
    )
    args = parser.parse_args()

    model = load_model(args.checkpoint)
    metadata_path = args.data_dir / "metadata" / "UrbanSound8K.csv"
    audio_dir = args.data_dir / "audio"
    metadata = pd.read_csv(metadata_path)
    if args.limit:
        metadata = metadata.head(args.limit)

    rows = []
    for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Extracting BEATs embeddings"):
        file_path = audio_dir / f"fold{row['fold']}" / row["slice_file_name"]
        try:
            embedding = extract_embedding(model, file_path)
        except Exception as exc:
            print(f"Skipping {file_path}: {exc}")
            continue
        rows.append([row["slice_file_name"], row["fold"], row["classID"], row["class"], *embedding])

    n_features = len(rows[0]) - 4
    columns = ["slice_file_name", "fold", "classID", "class"] + [f"beats_{i}" for i in range(n_features)]
    features_df = pd.DataFrame(rows, columns=columns)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(args.output, index=False)
    print(f"Saved {len(features_df)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
