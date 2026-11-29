"""Synthetic unit tests for combined feature-fusion SVMs and 4-model ensembles."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import combine_methods as cm  # noqa: E402
import train_baselines as tb  # noqa: E402


class CombineMethodsTests(unittest.TestCase):
    def _build_synthetic_workspace(self, root: Path) -> dict[str, Path]:
        import torch

        rng = np.random.default_rng(42)
        meta_dir = root / "data" / "UrbanSound8K" / "metadata"
        meta_dir.mkdir(parents=True)
        models_dir = root / "models"
        models_dir.mkdir()

        meta_rows, mfcc_rows, clap_rows, beats_rows, X_cnn_all = [], [], [], [], []
        labels = ["alpha", "beta"]
        for fold in range(1, 11):
            for class_id, label in enumerate(labels):
                for rep in range(2):
                    name = f"clip_{fold}_{label}_{rep}.wav"
                    meta_rows.append({
                        "slice_file_name": name, "fold": fold,
                        "classID": class_id, "class": label,
                    })
                    offset = 2.0 if class_id == 0 else -2.0
                    mfcc_vec = rng.normal(offset, 0.5, size=4).astype(np.float32)
                    clap_vec = rng.normal(offset, 0.4, size=6).astype(np.float32)
                    beats_vec = rng.normal(offset, 0.3, size=8).astype(np.float32)
                    mfcc_rows.append([name, fold, class_id, label, *mfcc_vec])
                    clap_rows.append([name, fold, class_id, label, *clap_vec])
                    # Drop one clip from BEATs to verify common-subset alignment.
                    if not (fold == 1 and class_id == 0 and rep == 0):
                        beats_rows.append([name, fold, class_id, label, *beats_vec])
                    X_cnn_all.append(np.full((64, 173), 0.2 if class_id == 0 else 0.8, dtype=np.float32))

            model = tb._cnn_class(torch)(len(labels))
            torch.save({"state_dict": model.state_dict(), "selected_epochs": 1},
                       models_dir / f"cnn_fold{fold}.pt")

        pd.DataFrame(meta_rows).to_csv(meta_dir / "UrbanSound8K.csv", index=False)
        mfcc_path = root / "mfcc.csv"
        clap_path = root / "clap.csv"
        beats_path = root / "beats.csv"
        pd.DataFrame(mfcc_rows, columns=["slice_file_name", "fold", "classID", "class"] + [f"mfcc_{i}" for i in range(4)]).to_csv(mfcc_path, index=False)
        pd.DataFrame(clap_rows, columns=["slice_file_name", "fold", "classID", "class"] + [f"clap_{i}" for i in range(6)]).to_csv(clap_path, index=False)
        pd.DataFrame(beats_rows, columns=["slice_file_name", "fold", "classID", "class"] + [f"beats_{i}" for i in range(8)]).to_csv(beats_path, index=False)

        cnn_cache = root / "cnn_features.npz"
        np.savez_compressed(
            cnn_cache,
            X=np.stack(X_cnn_all),
            y=np.asarray([r["class"] for r in meta_rows]),
            folds=np.asarray([r["fold"] for r in meta_rows]),
            signature="synthetic",
        )
        return {
            "mfcc": mfcc_path,
            "clap": clap_path,
            "beats": beats_path,
            "data_dir": root / "data" / "UrbanSound8K",
            "cnn_cache": cnn_cache,
            "cnn_models": models_dir,
            "output_dir": root / "combined_out",
        }

    def test_combined_cli_aligns_common_subset_and_outputs_all_models(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("Combined methods test requires torch")

        with tempfile.TemporaryDirectory() as temporary:
            paths = self._build_synthetic_workspace(Path(temporary))
            env = dict(os.environ, MPLBACKEND="Agg")
            result = subprocess.run([
                sys.executable, str(ROOT / "src" / "combine_methods.py"),
                "--mfcc", str(paths["mfcc"]),
                "--clap", str(paths["clap"]),
                "--beats", str(paths["beats"]),
                "--data-dir", str(paths["data_dir"]),
                "--cnn-cache", str(paths["cnn_cache"]),
                "--cnn-models-dir", str(paths["cnn_models"]),
                "--output-dir", str(paths["output_dir"]),
            ], cwd=ROOT, env=env, text=True, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)

            summary = json.loads((paths["output_dir"] / "summary.json").read_text())
            expected = [
                "fused_beats_clap_svm",
                "fused_beats_clap_mfcc_svm",
                "ensemble_soft_vote",
                "ensemble_stacking",
            ]
            self.assertEqual(list(summary.keys()), expected)
            for name in expected:
                self.assertEqual(summary[name]["config"]["clips"], 39)
                preds = pd.read_csv(paths["output_dir"] / f"{name}_predictions.csv")
                self.assertEqual(len(preds), 39)
                self.assertNotIn("clip_1_alpha_0.wav", set(preds["slice_file_name"]))
                self.assertTrue((paths["output_dir"] / f"{name}_confusion_matrix.png").exists())
            self.assertTrue((paths["output_dir"] / "summary.md").exists())


if __name__ == "__main__":
    unittest.main()
