"""Evaluate feature-fusion SVMs and 4-model late ensembles on the common clip subset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import compare_svm
import train_baselines as tb


def align_cnn_features(
    clip_names: list[str],
    data_dir: Path,
    cnn_cache: Path,
) -> np.ndarray:
    """Load cached log-Mel spectrograms aligned to the ordered clip_names list."""
    metadata_path = data_dir / "metadata" / "UrbanSound8K.csv"
    metadata = pd.read_csv(metadata_path)
    with np.load(cnn_cache, allow_pickle=False) as cache:
        X_all = cache["X"]
    if len(X_all) != len(metadata):
        raise ValueError(
            f"CNN cache size ({len(X_all)}) does not match metadata ({len(metadata)})"
        )
    name_to_idx = {str(name): idx for idx, name in enumerate(metadata["slice_file_name"])}
    missing = [name for name in clip_names if name not in name_to_idx]
    if missing:
        raise ValueError(f"{len(missing)} common clips missing from {metadata_path}")
    indices = [name_to_idx[name] for name in clip_names]
    return X_all[indices]


def load_aligned_inputs(
    mfcc_path: Path,
    clap_path: Path,
    beats_path: Path,
    data_dir: Path,
    cnn_cache: Path,
) -> dict[str, Any]:
    """Load and align MFCC, CLAP, BEATs, and CNN inputs on the common clip subset."""
    tables = compare_svm.load_common_features(
        {"mfcc": mfcc_path, "clap": clap_path, "beats": beats_path}
    )
    ref_frame = tables["mfcc"][0].sort_values("slice_file_name").reset_index(drop=True)
    clip_names = ref_frame["slice_file_name"].astype(str).tolist()
    y = ref_frame["class"].astype(str).to_numpy()
    folds = ref_frame["fold"].to_numpy(dtype=int)
    labels = sorted(np.unique(y).tolist())

    features = {}
    for name, (frame, cols) in tables.items():
        ordered = frame.sort_values("slice_file_name").reset_index(drop=True)
        features[name] = ordered[cols].to_numpy(dtype=np.float32)

    features["cnn"] = align_cnn_features(clip_names, data_dir, cnn_cache)
    return {
        "clip_names": np.asarray(clip_names),
        "y": y,
        "folds": folds,
        "labels": labels,
        "features": features,
    }


def _reorder_proba(probs: np.ndarray, model_classes: np.ndarray, labels: list[str]) -> np.ndarray:
    class_list = [str(c) for c in model_classes]
    order = [class_list.index(label) for label in labels]
    return probs[:, order]


def _build_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    folds: np.ndarray,
    labels: list[str],
    extra_config: dict[str, Any],
) -> dict[str, Any]:
    fold_reports, fold_acc, fold_mf1, fold_wf1 = {}, [], [], []
    for fold in sorted(np.unique(folds).astype(int).tolist()):
        mask = folds == fold
        fm = tb.metrics(y_true[mask], y_pred[mask], labels)
        fold_reports[str(fold)] = fm
        fold_acc.append(fm["accuracy"])
        fold_mf1.append(fm["macro_f1"])
        fold_wf1.append(fm["weighted_f1"])

    pooled = tb.metrics(y_true, y_pred, labels)
    macro_p = float(np.mean([v["precision"] for v in pooled["per_class"].values()]))
    macro_r = float(np.mean([v["recall"] for v in pooled["per_class"].values()]))
    pooled["macro_precision"] = macro_p
    pooled["macro_recall"] = macro_r

    return {
        "config": {"clips": int(len(y_true)), **extra_config},
        "labels": labels,
        "folds": fold_reports,
        "fold_mean_std": {
            key: {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
            for key, vals in (("accuracy", fold_acc), ("macro_f1", fold_mf1), ("weighted_f1", fold_wf1))
        },
        "pooled": pooled,
    }


def save_model_outputs(
    name: str,
    output_dir: Path,
    clip_names: np.ndarray,
    folds: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    extra_config: dict[str, Any],
) -> dict[str, Any]:
    """Write metrics JSON, predictions CSV, and confusion matrix PNG for one model."""
    output_dir.mkdir(parents=True, exist_ok=True)
    report = _build_report(y_true, y_pred, folds, labels, extra_config)
    (output_dir / f"{name}_metrics.json").write_text(json.dumps(report, indent=2) + "\n")

    preds = pd.DataFrame({
        "slice_file_name": clip_names,
        "fold": folds,
        "true_label": y_true,
        "predicted_label": y_pred,
    })
    preds.to_csv(output_dir / f"{name}_predictions.csv", index=False)

    disp = ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, cmap="viridis", colorbar=True,
        xticks_rotation="vertical", values_format="d",
    )
    disp.figure_.set_size_inches(10, 10)
    disp.figure_.tight_layout()
    disp.figure_.savefig(output_dir / f"{name}_confusion_matrix.png", dpi=100)
    plt.close(disp.figure_)
    return report


def evaluate_feature_fusion_svm(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    labels: list[str],
) -> np.ndarray:
    """Run 10-fold StandardScaler + RBF-SVM on concatenated feature vectors."""
    y_pred = np.empty(len(y), dtype=object)
    for fold in sorted(np.unique(folds).astype(int).tolist()):
        train_mask = folds != fold
        test_mask = folds == fold
        pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale"))
        pipe.fit(X[train_mask], y[train_mask])
        y_pred[test_mask] = pipe.predict(X[test_mask])
    return y_pred.astype(str)


def extract_cnn_probabilities(
    X_cnn: np.ndarray,
    folds: np.ndarray,
    labels: list[str],
    cnn_models_dir: Path,
    batch_size: int = 64,
) -> np.ndarray:
    """Compute held-out softmax probabilities from per-fold CNN checkpoints."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    probs = np.zeros((len(X_cnn), len(labels)), dtype=np.float32)
    for fold in sorted(np.unique(folds).astype(int).tolist()):
        ckpt_path = cnn_models_dir / f"cnn_fold{fold}.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing CNN checkpoint: {ckpt_path}")
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = tb._cnn_class(torch)(len(labels)).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        test_idx = np.flatnonzero(folds == fold)
        fold_probs = []
        with torch.no_grad():
            for start in range(0, len(test_idx), batch_size):
                batch_idx = test_idx[start:start + batch_size]
                xb = torch.from_numpy(X_cnn[batch_idx, None]).to(device)
                logits = model(xb)
                fold_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
        probs[test_idx] = np.concatenate(fold_probs, axis=0)
    return probs


def extract_svm_probabilities(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    labels: list[str],
    seed: int = tb.SEED,
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Return outer held-out probabilities and per-fold inner OOF probabilities."""
    n_samples, n_classes = len(y), len(labels)
    outer_probs = np.zeros((n_samples, n_classes), dtype=np.float32)
    inner_oof_by_fold: dict[int, np.ndarray] = {}

    for fold in sorted(np.unique(folds).astype(int).tolist()):
        train_mask = folds != fold
        test_mask = folds == fold
        pipe = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=seed),
        )
        pipe.fit(X[train_mask], y[train_mask])
        outer_probs[test_mask] = _reorder_proba(
            pipe.predict_proba(X[test_mask]), pipe.classes_, labels
        )

        # Inner CV across the 9 training folds yields leak-free probabilities for stacking.
        inner_cv = PredefinedSplit(folds[train_mask])
        inner_pipe = make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=seed),
        )
        inner_probs = cross_val_predict(
            inner_pipe, X[train_mask], y[train_mask], cv=inner_cv, method="predict_proba"
        )
        inner_classes = np.sort(np.unique(y[train_mask]))
        inner_oof_by_fold[fold] = _reorder_proba(inner_probs, inner_classes, labels)

    return outer_probs, inner_oof_by_fold


def evaluate_late_ensembles(
    cnn_probs: np.ndarray,
    svm_probs: dict[str, np.ndarray],
    svm_inner_oof: dict[str, dict[int, np.ndarray]],
    y: np.ndarray,
    folds: np.ndarray,
    labels: list[str],
    seed: int = tb.SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute equal-weight soft voting and LogisticRegression stacking predictions."""
    label_arr = np.asarray(labels)
    avg_probs = (cnn_probs + svm_probs["mfcc"] + svm_probs["clap"] + svm_probs["beats"]) / 4.0
    soft_pred = label_arr[avg_probs.argmax(axis=1)]

    stack_pred = np.empty(len(y), dtype=object)
    for fold in sorted(np.unique(folds).astype(int).tolist()):
        train_mask = folds != fold
        test_mask = folds == fold
        X_meta_train = np.hstack([
            cnn_probs[train_mask],
            svm_inner_oof["mfcc"][fold],
            svm_inner_oof["clap"][fold],
            svm_inner_oof["beats"][fold],
        ])
        X_meta_test = np.hstack([
            cnn_probs[test_mask],
            svm_probs["mfcc"][test_mask],
            svm_probs["clap"][test_mask],
            svm_probs["beats"][test_mask],
        ])
        meta = LogisticRegression(max_iter=1000, random_state=seed)
        meta.fit(X_meta_train, y[train_mask])
        meta_probs = _reorder_proba(meta.predict_proba(X_meta_test), meta.classes_, labels)
        stack_pred[test_mask] = label_arr[meta_probs.argmax(axis=1)]

    return soft_pred.astype(str), stack_pred.astype(str)


def write_summary(reports: dict[str, dict[str, Any]], output_dir: Path) -> None:
    """Write machine-readable JSON and Markdown comparison summaries."""
    (output_dir / "summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    lines = [
        "| Model | Clips | Accuracy | Macro P | Macro R | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, rep in reports.items():
        acc = rep["fold_mean_std"]["accuracy"]
        pooled = rep["pooled"]
        lines.append(
            f"| {name} | {rep['config']['clips']} | "
            f"{acc['mean']:.4f} +/- {acc['std']:.4f} | "
            f"{pooled['macro_precision']:.4f} | "
            f"{pooled['macro_recall']:.4f} | "
            f"{pooled['macro_f1']:.4f} |"
        )
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mfcc", type=Path, default=Path("features/mfcc_features.csv"))
    parser.add_argument("--clap", type=Path, default=Path("clap_experiment/features/clap_features.csv"))
    parser.add_argument("--beats", type=Path, default=Path("beats_experiment/features/beats_features.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/UrbanSound8K"))
    parser.add_argument("--cnn-cache", type=Path, default=Path("features/cnn_features.npz"))
    parser.add_argument("--cnn-models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/combined"))
    parser.add_argument("--seed", type=int, default=tb.SEED)
    args = parser.parse_args()

    data = load_aligned_inputs(args.mfcc, args.clap, args.beats, args.data_dir, args.cnn_cache)
    clip_names = data["clip_names"]
    y = data["y"]
    folds = data["folds"]
    labels = data["labels"]
    feats = data["features"]
    print(f"Aligned {len(y)} common clips across MFCC, CLAP, BEATs, and CNN")

    reports: dict[str, dict[str, Any]] = {}

    fusion_specs = {
        "fused_beats_clap_svm": (
            np.hstack([feats["beats"], feats["clap"]]),
            "StandardScaler + RBF-SVM (C=10, gamma=scale) on BEATs (768) + CLAP (512)",
        ),
        "fused_beats_clap_mfcc_svm": (
            np.hstack([feats["beats"], feats["clap"], feats["mfcc"]]),
            "StandardScaler + RBF-SVM (C=10, gamma=scale) on BEATs (768) + CLAP (512) + MFCC (80)",
        ),
    }
    for name, (X_fused, desc) in fusion_specs.items():
        print(f"Evaluating {name} (dim={X_fused.shape[1]})...")
        y_pred = evaluate_feature_fusion_svm(X_fused, y, folds, labels)
        reports[name] = save_model_outputs(
            name, args.output_dir, clip_names, folds, y, y_pred, labels,
            {"method": desc, "feature_dim": int(X_fused.shape[1])},
        )

    print("Extracting 4-model probabilities (CNN + MFCC + CLAP + BEATs)...")
    cnn_probs = extract_cnn_probabilities(feats["cnn"], folds, labels, args.cnn_models_dir)
    svm_probs, svm_inner_oof = {}, {}
    for mod in ("mfcc", "clap", "beats"):
        svm_probs[mod], svm_inner_oof[mod] = extract_svm_probabilities(
            feats[mod], y, folds, labels, seed=args.seed
        )

    soft_pred, stack_pred = evaluate_late_ensembles(
        cnn_probs, svm_probs, svm_inner_oof, y, folds, labels, seed=args.seed
    )
    reports["ensemble_soft_vote"] = save_model_outputs(
        "ensemble_soft_vote", args.output_dir, clip_names, folds, y, soft_pred, labels,
        {"method": "Equal-weight soft voting across Log-Mel CNN, MFCC+SVM, CLAP+SVM, and BEATs+SVM"},
    )
    reports["ensemble_stacking"] = save_model_outputs(
        "ensemble_stacking", args.output_dir, clip_names, folds, y, stack_pred, labels,
        {"method": "LogisticRegression stacking on 10-class probabilities from CNN, MFCC+SVM, CLAP+SVM, and BEATs+SVM"},
    )

    write_summary(reports, args.output_dir)
    print((args.output_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
