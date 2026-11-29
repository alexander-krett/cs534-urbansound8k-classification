"""Small, dataset-independent end-to-end baseline smoke tests."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_baselines as baselines


class BaselineSmokeTests(unittest.TestCase):
    def make_dataset(self, root: Path) -> None:
        audio = root / "data" / "UrbanSound8K" / "audio"
        meta = root / "data" / "UrbanSound8K" / "metadata"
        meta.mkdir(parents=True)
        rows = []
        rate = 22050
        time = np.arange(rate, dtype=np.float32) / rate
        for fold in range(1, 4):
            (audio / f"fold{fold}").mkdir(parents=True)
            for class_id, (label, freq) in enumerate((("low", 220.), ("high", 880.))):
                name = f"tone_{fold}_{label}.wav"
                signal = .5 * np.sin(2 * np.pi * freq * time).astype(np.float32)
                sf.write(audio / f"fold{fold}" / name, signal, rate)
                rows.append({"slice_file_name": name, "fold": fold,
                             "classID": class_id, "class": label})
        pd.DataFrame(rows).to_csv(meta / "UrbanSound8K.csv", index=False)

    def run_cli(self, root):
        data = root / "data" / "UrbanSound8K"
        output = root / "out"
        cache = root / "cnn.npz"
        clip_list = root / "clip_list.csv"
        metadata = pd.read_csv(data / "metadata" / "UrbanSound8K.csv")
        metadata.loc[metadata["slice_file_name"] != "tone_1_low.wav", ["slice_file_name"]].to_csv(
            clip_list, index=False)
        env = dict(os.environ, MPLBACKEND="Agg")
        result = subprocess.run([
            sys.executable, str(ROOT / "src" / "train_baselines.py"),
            "--model", "cnn", "--data-dir", str(data), "--output-dir", str(output),
            "--cache", str(cache), "--clip-list", str(clip_list),
            "--folds", "1", "--epochs", "1", "--batch-size", "2", "--seed", "122333",
        ], cwd=ROOT, env=env, text=True, capture_output=True, timeout=180)
        self.assertEqual(result.returncode, 0, msg=result.stdout + "\n" + result.stderr)
        metrics = json.loads((output / "cnn_metrics.json").read_text())
        self.assertEqual(metrics["config"]["clips"], 5)
        self.assertEqual(metrics["config"]["clip_list"], str(clip_list))
        self.assertEqual(list(metrics["folds"]), ["1"])
        self.assertEqual(len(metrics["pooled"]["confusion_matrix"]), 2)
        self.assertTrue((output / "cnn_predictions.csv").exists())
        predictions = pd.read_csv(output / "cnn_predictions.csv")
        self.assertTrue(predictions["slice_file_name"].is_unique)
        self.assertEqual(list(predictions["slice_file_name"]), ["tone_1_high.wav"])
        self.assertTrue((predictions["fold"] == 1).all())
        self.assertTrue((output / "cnn_fold1.pt").exists())
        self.assertTrue((output / "cnn_confusion_matrix.png").exists())
        return metrics

    def test_filter_by_clip_list_validates_input_and_drops_excluded_clips(self):
        X = np.arange(6, dtype=np.float32).reshape(3, 2)
        y = np.array(["a", "b", "a"])
        folds = np.array([1, 2, 3])
        frame = pd.DataFrame({
            "slice_file_name": ["c1.wav", "c2.wav", "c3.wav"],
            "fold": [1, 2, 3],
            "class": ["a", "b", "a"],
        })
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(FileNotFoundError):
                baselines._filter_by_clip_list(X, y, folds, frame, root / "missing.csv")
            bad_csv = root / "bad.csv"
            pd.DataFrame({"other": ["c1.wav"]}).to_csv(bad_csv, index=False)
            with self.assertRaises(ValueError):
                baselines._filter_by_clip_list(X, y, folds, frame, bad_csv)
            good_csv = root / "good.csv"
            pd.DataFrame({"slice_file_name": ["c1.wav", "c3.wav"]}).to_csv(good_csv, index=False)
            fx, fy, ff, flabels, fframe = baselines._filter_by_clip_list(X, y, folds, frame, good_csv)
        np.testing.assert_array_equal(fx, X[[0, 2]])
        np.testing.assert_array_equal(fy, np.array(["a", "a"]))
        np.testing.assert_array_equal(ff, np.array([1, 3]))
        self.assertEqual(flabels, ["a"])
        self.assertEqual(list(fframe["slice_file_name"]), ["c1.wav", "c3.wav"])
        self.assertEqual(list(fframe.index), [0, 1])

    def test_cnn_synthetic_dataset_cli(self):
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("CNN smoke test requires torch from requirements.txt")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_dataset(root)
            report = self.run_cli(root)
            self.assertEqual(report["config"]["seed"], 122333)
            self.assertTrue(report["folds"]["1"]["selected_epochs"] >= 1)

    def test_label_order_is_shared_by_metrics_and_confusion_matrix(self):
        result = baselines.metrics(np.array(["a", "b", "a"]),
                                   np.array(["b", "b", "a"]), ["b", "a"])
        self.assertEqual(list(result["per_class"]), ["b", "a"])
        self.assertEqual(result["confusion_matrix"], [[1, 0], [1, 1]])

    def test_logmel_silence_and_short_clip_have_fixed_shape_and_range(self):
        with tempfile.TemporaryDirectory() as temporary:
            silence = Path(temporary) / "silence.wav"
            short = Path(temporary) / "short.wav"
            sf.write(silence, np.zeros(100, dtype=np.float32), 22050)
            sf.write(short, np.ones(1000, dtype=np.float32) * .1, 22050)
            silence_feature = baselines.logmel_image(silence)
            short_feature = baselines.logmel_image(short)
        self.assertEqual(silence_feature.shape, (64, 173))
        self.assertTrue(np.all(silence_feature == 0.))
        self.assertEqual(short_feature.shape, (64, 173))
        self.assertGreaterEqual(float(short_feature.min()), 0.)
        self.assertLessEqual(float(short_feature.max()), 1.)

    def test_cache_reused_then_invalidated_by_source_and_config(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            audio = root / "audio" / "fold1"
            metadata = root / "metadata"
            audio.mkdir(parents=True)
            metadata.mkdir()
            file = audio / "a.wav"
            file.write_bytes(b"one")
            pd.DataFrame([{"fold": 1, "slice_file_name": "a.wav", "class": "a", "classID": 0}]
                         ).to_csv(metadata / "UrbanSound8K.csv", index=False)
            cache = root / "cnn.npz"
            with mock.patch.object(baselines, "logmel_image", return_value=np.ones((64, 173), np.float32)) as extract:
                baselines.load_or_create_data(root, cache)
                baselines.load_or_create_data(root, cache)
                self.assertEqual(extract.call_count, 1)
                file.write_bytes(b"changed source")
                baselines.load_or_create_data(root, cache)
                self.assertEqual(extract.call_count, 2)
                with mock.patch.dict(baselines.CNN_CONFIG, {"n_mels": 65}):
                    baselines.load_or_create_data(root, cache)
                self.assertEqual(extract.call_count, 3)

    def test_cnn_fit_uses_cyclic_validation_then_all_non_test_folds(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CNN protocol test requires torch")
        folds = np.repeat(np.arange(1, 11), 2)
        X = np.arange(20, dtype=np.float32).reshape(-1, 1)
        y = np.tile(np.array(["a", "b"]), 10)
        fake_model = mock.Mock()
        fake_model.parameters.side_effect = lambda: iter([torch.nn.Parameter(torch.zeros(1))])
        calls = []
        def fake_fit(fit_x, fit_y, labels, seed, epochs, batch_size, validation=None):
            calls.append((fit_x.copy(), None if validation is None else validation[0].copy()))
            return fake_model, 3
        with mock.patch.object(baselines, "_fit_cnn", side_effect=fake_fit), \
             mock.patch.object(baselines, "_predict_batched", return_value=np.zeros(2, dtype=int)):
            pred, _, selected = baselines._evaluate_cnn_fold(
                X, y, folds, 1, ["a", "b"], 122333, 30, 64)
        np.testing.assert_array_equal(calls[0][0].ravel(), X[(folds != 1) & (folds != 2)].ravel())
        np.testing.assert_array_equal(calls[0][1].ravel(), X[folds == 2].ravel())
        np.testing.assert_array_equal(calls[1][0].ravel(), X[folds != 1].ravel())
        self.assertEqual(selected, 3)
        self.assertEqual(len(pred), 2)

    def test_cnn_prediction_batches_are_bounded(self):
        try:
            import torch
        except ImportError:
            self.skipTest("CNN batch test requires torch")
        class CountingModel:
            def __init__(self):
                self.sizes = []
            def __call__(self, batch):
                self.sizes.append(len(batch))
                return torch.zeros((len(batch), 2))
        model = CountingModel()
        result = baselines._predict_batched(model, np.zeros((5, 64, 173), np.float32),
                                             torch.device("cpu"), batch_size=2)
        self.assertEqual(model.sizes, [2, 2, 1])
        self.assertEqual(len(result), 5)


if __name__ == "__main__":
    unittest.main()
