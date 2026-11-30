"""Unit and smoke tests for Optuna nested-CV tuning and MLflow tracking."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import tune_and_track as tt  # noqa: E402
from test_combine_methods import CombineMethodsTests  # noqa: E402


class TuneAndTrackTests(unittest.TestCase):
    def test_l2_normalize_and_build_fused_features(self):
        rng = np.random.default_rng(7)
        a = rng.normal(size=(10, 8)).astype(np.float32)
        b = rng.normal(size=(10, 4)).astype(np.float32)
        a_norm = tt.l2_normalize_rows(a)
        np.testing.assert_allclose(np.linalg.norm(a_norm, axis=1), np.ones(10), atol=1e-5)

        fused = tt.build_fused_features({"a": a, "b": b}, {"a": 2.0, "b": 0.0}, l2_norm=True)
        self.assertEqual(fused.shape, (10, 8))
        np.testing.assert_allclose(np.linalg.norm(fused, axis=1), np.full(10, 2.0), atol=1e-5)

        with self.assertRaises(ValueError):
            tt.build_fused_features({"a": a}, {"a": 0.0})

    def test_inner_splits_respect_official_folds(self):
        folds = np.repeat(np.arange(1, 10), 4)
        for n_splits in (3, 9):
            splits = tt._make_inner_splits(folds, n_splits)
            self.assertEqual(len(splits), n_splits)
            for tr_idx, va_idx in splits:
                self.assertEqual(set(folds[tr_idx]) & set(folds[va_idx]), set())

    def test_tune_and_track_cli_smoke_with_mlflow(self):
        import mlflow

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            paths = CombineMethodsTests()._build_synthetic_workspace(root)
            out_dir = root / "tuned_out"
            tracking_uri = f"sqlite:///{root / 'mlruns.db'}"

            env = dict(os.environ, MPLBACKEND="Agg")
            result = subprocess.run([
                sys.executable, str(ROOT / "src" / "tune_and_track.py"),
                "--mfcc", str(paths["mfcc"]),
                "--clap", str(paths["clap"]),
                "--beats", str(paths["beats"]),
                "--data-dir", str(paths["data_dir"]),
                "--cnn-cache", str(paths["cnn_cache"]),
                "--cnn-models-dir", str(paths["cnn_models"]),
                "--output-dir", str(out_dir),
                "--tracking-uri", tracking_uri,
                "--experiment-name", "test-tuning",
                "--svm-trials", "2",
                "--mlp-trials", "2",
                "--mlp-max-epochs", "2",
                "--ensemble-trials", "2",
                "--inner-cv-folds", "3",
                "--seed", "42",
            ], cwd=ROOT, env=env, text=True, capture_output=True, timeout=180)
            self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)

            summary = json.loads((out_dir / "summary.json").read_text())
            expected_models = {"tuned_fused_svm", "tuned_fused_mlp", "tuned_soft_vote", "tuned_stacking"}
            self.assertEqual(set(summary.keys()), expected_models)
            for name in expected_models:
                self.assertEqual(summary[name]["config"]["clips"], 39)
                self.assertTrue((out_dir / f"{name}_metrics.json").is_file())
                self.assertTrue((out_dir / f"{name}_predictions.csv").is_file())
                self.assertTrue((out_dir / f"{name}_confusion_matrix.png").is_file())

            client = mlflow.tracking.MlflowClient(tracking_uri=tracking_uri)
            exp = client.get_experiment_by_name("test-tuning")
            self.assertIsNotNone(exp)
            runs = client.search_runs(experiment_ids=[exp.experiment_id])
            self.assertEqual({r.info.run_name for r in runs}, expected_models)


if __name__ == "__main__":
    unittest.main()
