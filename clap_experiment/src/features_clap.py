"""Extract CLAP audio embeddings from UrbanSound8K audio into a single feature table."""

import argparse
import inspect
import pathlib

import librosa
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from transformers import ClapModel, ClapProcessor

EXPERIMENT_DIR = pathlib.Path(__file__).parent.parent
DEFAULT_DATA_DIR = pathlib.Path("data/UrbanSound8K")
DEFAULT_OUTPUT_PATH = EXPERIMENT_DIR / "features" / "clap_features.csv"

MODEL_NAME = "laion/clap-htsat-unfused"


def _load_pretrained(cls, model_name: str):
    """Prefer locally cached HuggingFace files so offline compute nodes never fail."""
    try:
        return cls.from_pretrained(model_name, local_files_only=True)
    except OSError:
        return cls.from_pretrained(model_name)


def load_model(device: torch.device | None = None):
    """Load the pretrained CLAP model and processor onto the target device."""
    target = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = _load_pretrained(ClapProcessor, MODEL_NAME)
    model = _load_pretrained(ClapModel, MODEL_NAME).to(target)
    model.eval()
    return model, processor


def extract_embedding(model: ClapModel, processor: ClapProcessor, file_path: pathlib.Path) -> np.ndarray:
    """Extract a 512-dim pooled CLAP audio embedding for one clip."""
    sample_rate = processor.feature_extractor.sampling_rate
    signal, _ = librosa.load(file_path, sr=sample_rate)
    audio_key = "audios" if "audios" in inspect.signature(processor.__call__).parameters else "audio"
    inputs = processor(**{audio_key: signal, "sampling_rate": sample_rate, "return_tensors": "pt"})
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        output = model.get_audio_features(**inputs)
    embedding = output.pooler_output if hasattr(output, "pooler_output") else output
    return embedding.squeeze(0).detach().cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=pathlib.Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only process the first N clips (for a quick smoke test before a full run).",
    )
    args = parser.parse_args()

    model, processor = load_model()
    metadata_path = args.data_dir / "metadata" / "UrbanSound8K.csv"
    audio_dir = args.data_dir / "audio"
    metadata = pd.read_csv(metadata_path)
    if args.limit:
        metadata = metadata.head(args.limit)

    rows = []
    for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Extracting CLAP embeddings"):
        file_path = audio_dir / f"fold{row['fold']}" / row["slice_file_name"]
        try:
            embedding = extract_embedding(model, processor, file_path)
        except Exception as exc:
            print(f"Skipping {file_path}: {exc}")
            continue
        rows.append([row["slice_file_name"], row["fold"], row["classID"], row["class"], *embedding])

    n_features = len(rows[0]) - 4
    columns = ["slice_file_name", "fold", "classID", "class"] + [f"clap_{i}" for i in range(n_features)]
    features_df = pd.DataFrame(rows, columns=columns)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(args.output, index=False)
    print(f"Saved {len(features_df)} feature rows to {args.output}")


if __name__ == "__main__":
    main()
