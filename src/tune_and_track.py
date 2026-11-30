"""Nested-CV Optuna hyperparameter tuning with MLflow tracking on UrbanSound8K."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, PredefinedSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import combine_methods as cm
import train_baselines as tb

optuna.logging.set_verbosity(optuna.logging.WARNING)


def l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """L2-normalize each sample row so modalities have comparable norms."""
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, eps)


def build_fused_features(
    modalities: dict[str, np.ndarray],
    weights: dict[str, float],
    l2_norm: bool = True,
) -> np.ndarray:
    """Concatenate modality feature matrices with optional per-modality L2 norm and scaling."""
    blocks = []
    for name, X in modalities.items():
        w = float(weights.get(name, 1.0))
        if w <= 0.0:
            continue
        block = l2_normalize_rows(X) if l2_norm else X
        blocks.append((w * block).astype(np.float32))
    if not blocks:
        raise ValueError("At least one modality must have a positive weight")
    return np.hstack(blocks)


def _make_inner_splits(
    inner_folds: np.ndarray,
    n_splits: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create leak-free inner train/val index splits respecting official folds."""
    unique_folds = np.unique(inner_folds)
    if n_splits <= 0 or n_splits >= len(unique_folds):
        cv = PredefinedSplit(inner_folds)
        return list(cv.split())
    gkf = GroupKFold(n_splits=n_splits)
    dummy = np.zeros(len(inner_folds), dtype=np.int8)
    return list(gkf.split(dummy, dummy, groups=inner_folds))


def _suggest_modality_weights(trial: optuna.Trial, use_mfcc: bool = True) -> dict[str, float]:
    return {
        "beats": trial.suggest_float("w_beats", 0.5, 2.0),
        "clap": trial.suggest_float("w_clap", 0.5, 2.0),
        "mfcc": trial.suggest_float("w_mfcc", 0.0, 1.5) if use_mfcc else 0.0,
    }


def _make_svm_pipeline(params: dict[str, Any], probability: bool, seed: int):
    svc_kwargs: dict[str, Any] = {
        "C": params["C"],
        "kernel": params["kernel"],
        "probability": probability,
        "random_state": seed,
    }
    if params["kernel"] == "rbf":
        svc_kwargs["gamma"] = params["gamma"]
    return make_pipeline(StandardScaler(), SVC(**svc_kwargs))


def evaluate_tuned_fusion_svm(
    modalities: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    labels: list[str],
    n_trials: int = 25,
    inner_cv_folds: int = 3,
    seed: int = tb.SEED,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], list[dict[str, Any]]]:
    """Run nested 10-fold Optuna tuning for L2-normalized weighted-fusion SVM."""
    n_samples, n_classes = len(y), len(labels)
    y_pred = np.empty(n_samples, dtype=object)
    outer_probs = np.zeros((n_samples, n_classes), dtype=np.float32)
    inner_oof_by_fold: dict[int, np.ndarray] = {}
    fold_configs: list[dict[str, Any]] = []

    for fold in sorted(np.unique(folds).astype(int).tolist()):
        train_mask = folds != fold
        test_mask = folds == fold
        train_mods = {k: v[train_mask] for k, v in modalities.items()}
        y_train = y[train_mask]
        inner_folds = folds[train_mask]
        splits = _make_inner_splits(inner_folds, inner_cv_folds)

        def objective(trial: optuna.Trial) -> float:
            weights = _suggest_modality_weights(trial)
            kernel = trial.suggest_categorical("kernel", ["rbf", "linear"])
            params: dict[str, Any] = {
                "C": trial.suggest_float("C", 0.1, 100.0, log=True),
                "kernel": kernel,
                "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]) if kernel == "rbf" else "scale",
            }
            X_fused = build_fused_features(train_mods, weights, l2_norm=True)

            def _fit_split(tr_idx: np.ndarray, va_idx: np.ndarray) -> float:
                pipe = _make_svm_pipeline(params, probability=False, seed=seed)
                pipe.fit(X_fused[tr_idx], y_train[tr_idx])
                return float(accuracy_score(y_train[va_idx], pipe.predict(X_fused[va_idx])))

            accs = Parallel(n_jobs=-1)(delayed(_fit_split)(tr_idx, va_idx) for tr_idx, va_idx in splits)
            return float(np.mean(accs))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + fold))
        study.optimize(objective, n_trials=n_trials)
        best = study.best_params
        best_weights = {"beats": best["w_beats"], "clap": best["w_clap"], "mfcc": best["w_mfcc"]}
        X_all = build_fused_features(modalities, best_weights, l2_norm=True)

        pipe = _make_svm_pipeline(best, probability=True, seed=seed)
        pipe.fit(X_all[train_mask], y_train)
        probs = cm._reorder_proba(pipe.predict_proba(X_all[test_mask]), pipe.classes_, labels)
        outer_probs[test_mask] = probs
        y_pred[test_mask] = np.asarray(labels)[probs.argmax(axis=1)]

        inner_cv = PredefinedSplit(inner_folds)
        inner_pipe = _make_svm_pipeline(best, probability=True, seed=seed)
        inner_probs = cross_val_predict(
            inner_pipe, X_all[train_mask], y_train, cv=inner_cv, method="predict_proba", n_jobs=-1
        )
        inner_oof_by_fold[fold] = cm._reorder_proba(inner_probs, np.sort(np.unique(y_train)), labels)
        fold_acc = float(accuracy_score(y[test_mask], y_pred[test_mask]))
        print(f"  [SVM] Fold {fold}/10: acc={fold_acc:.4f} (inner={study.best_value:.4f})", flush=True)

        fold_configs.append({"fold": fold, "inner_acc": study.best_value, **best})

    return y_pred.astype(str), outer_probs, inner_oof_by_fold, fold_configs


class ResidualMLP(nn.Module):
    """Residual MLP classifier for fused audio embeddings."""

    def __init__(self, in_dim: int, num_classes: int, hidden_dim: int, num_blocks: int, dropout: float):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Dropout(dropout),
            )
            for _ in range(num_blocks)
        ])
        self.head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        for block in self.blocks:
            h = h + block(h)
        return self.head(h)


def _train_predict_mlp(
    X_train: np.ndarray,
    y_train_idx: np.ndarray,
    X_eval: np.ndarray,
    num_classes: int,
    params: dict[str, Any],
    seed: int,
    device: torch.device,
) -> np.ndarray:
    """Standardize features, train ResidualMLP on X_train, and return softmax probs on X_eval."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_train).astype(np.float32)
    X_ev = scaler.transform(X_eval).astype(np.float32)

    model = ResidualMLP(
        in_dim=X_tr.shape[1],
        num_classes=num_classes,
        hidden_dim=int(params["hidden_dim"]),
        num_blocks=int(params["num_blocks"]),
        dropout=float(params["dropout"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(params["lr"]), weight_decay=float(params["weight_decay"])
    )
    epochs = int(params["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    criterion = nn.CrossEntropyLoss(label_smoothing=float(params["label_smoothing"]))

    ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_train_idx))
    loader = DataLoader(ds, batch_size=int(params.get("batch_size", 128)), shuffle=True)
    mixup_alpha = float(params["mixup_alpha"])

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            if mixup_alpha > 0.0 and len(xb) > 1:
                lam = float(rng.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(len(xb), device=device)
                mixed_x = lam * xb + (1.0 - lam) * xb[perm]
                logits = model(mixed_x)
                loss = lam * criterion(logits, yb) + (1.0 - lam) * criterion(logits, yb[perm])
            else:
                loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    probs = []
    with torch.no_grad():
        ev_tensor = torch.from_numpy(X_ev)
        for start in range(0, len(ev_tensor), 256):
            xb = ev_tensor[start:start + 256].to(device)
            probs.append(torch.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(probs, axis=0).astype(np.float32)


def evaluate_tuned_fusion_mlp(
    modalities: dict[str, np.ndarray],
    y: np.ndarray,
    folds: np.ndarray,
    labels: list[str],
    n_trials: int = 20,
    inner_cv_folds: int = 3,
    max_epochs: int = 35,
    seed: int = tb.SEED,
) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], list[dict[str, Any]]]:
    """Run nested 10-fold Optuna tuning for a PyTorch ResidualMLP on fused embeddings."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    y_idx = np.asarray([label_to_idx[str(lbl)] for lbl in y], dtype=np.int64)
    n_samples, n_classes = len(y), len(labels)

    y_pred = np.empty(n_samples, dtype=object)
    outer_probs = np.zeros((n_samples, n_classes), dtype=np.float32)
    inner_oof_by_fold: dict[int, np.ndarray] = {}
    fold_configs: list[dict[str, Any]] = []

    for fold in sorted(np.unique(folds).astype(int).tolist()):
        train_mask = folds != fold
        test_mask = folds == fold
        train_mods = {k: v[train_mask] for k, v in modalities.items()}
        y_tr_idx = y_idx[train_mask]
        inner_folds = folds[train_mask]
        splits = _make_inner_splits(inner_folds, inner_cv_folds)

        def objective(trial: optuna.Trial) -> float:
            weights = _suggest_modality_weights(trial)
            params = {
                "hidden_dim": trial.suggest_categorical("hidden_dim", [256, 384, 512]),
                "num_blocks": trial.suggest_int("num_blocks", 1, 2),
                "dropout": trial.suggest_float("dropout", 0.2, 0.5),
                "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
                "weight_decay": trial.suggest_float("weight_decay", 1e-4, 1e-2, log=True),
                "label_smoothing": trial.suggest_float("label_smoothing", 0.0, 0.15),
                "mixup_alpha": trial.suggest_float("mixup_alpha", 0.0, 0.4),
                "epochs": trial.suggest_int("epochs", min(15, max_epochs), max_epochs),
            }
            X_fused = build_fused_features(train_mods, weights, l2_norm=True)
            accs = []
            for split_id, (tr_idx, va_idx) in enumerate(splits):
                probs = _train_predict_mlp(
                    X_fused[tr_idx], y_tr_idx[tr_idx], X_fused[va_idx],
                    n_classes, params, seed + fold * 100 + split_id, device,
                )
                accs.append(accuracy_score(y_tr_idx[va_idx], probs.argmax(axis=1)))
            return float(np.mean(accs))

        study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 1000 + fold))
        study.optimize(objective, n_trials=n_trials)
        best = study.best_params
        best_weights = {"beats": best["w_beats"], "clap": best["w_clap"], "mfcc": best["w_mfcc"]}
        X_all = build_fused_features(modalities, best_weights, l2_norm=True)

        probs = _train_predict_mlp(X_all[train_mask], y_tr_idx, X_all[test_mask], n_classes, best, seed + fold, device)
        outer_probs[test_mask] = probs
        y_pred[test_mask] = np.asarray(labels)[probs.argmax(axis=1)]

        # Full 9-fold inner OOF for downstream stacking meta-learner.
        inner_oof = np.zeros((int(train_mask.sum()), n_classes), dtype=np.float32)
        for tr_idx, va_idx in PredefinedSplit(inner_folds).split():
            inner_oof[va_idx] = _train_predict_mlp(
                X_all[train_mask][tr_idx], y_tr_idx[tr_idx], X_all[train_mask][va_idx],
                n_classes, best, seed + fold, device,
            )
        inner_oof_by_fold[fold] = inner_oof
        fold_acc = float(accuracy_score(y[test_mask], y_pred[test_mask]))
        print(f"  [MLP] Fold {fold}/10: acc={fold_acc:.4f} (inner={study.best_value:.4f})", flush=True)
        fold_configs.append({"fold": fold, "inner_acc": study.best_value, **best})

    return y_pred.astype(str), outer_probs, inner_oof_by_fold, fold_configs


def evaluate_tuned_ensembles(
    model_outer_probs: dict[str, np.ndarray],
    model_inner_oof: dict[str, dict[int, np.ndarray]],
    cnn_probs: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    labels: list[str],
    n_trials: int = 40,
    seed: int = tb.SEED,
) -> tuple[np.ndarray, np.ndarray]:
    """Tune weighted soft-voting and regularized LogisticRegression stacking via inner CV."""
    label_arr = np.asarray(labels)
    soft_pred = np.empty(len(y), dtype=object)
    stack_pred = np.empty(len(y), dtype=object)
    model_names = ["cnn", *sorted(model_outer_probs.keys())]

    for fold in sorted(np.unique(folds).astype(int).tolist()):
        train_mask = folds != fold
        test_mask = folds == fold
        y_train = y[train_mask]
        inner_folds = folds[train_mask]

        train_prob_list = [cnn_probs[train_mask]] + [model_inner_oof[m][fold] for m in model_names[1:]]
        test_prob_list = [cnn_probs[test_mask]] + [model_outer_probs[m][test_mask] for m in model_names[1:]]

        def vote_obj(trial: optuna.Trial) -> float:
            ws = [trial.suggest_float(f"w_{m}", 0.0, 2.0) for m in model_names]
            if sum(ws) <= 0.0:
                return 0.0
            blended = sum(w * p for w, p in zip(ws, train_prob_list))
            return float(accuracy_score(y_train, label_arr[blended.argmax(axis=1)]))

        vote_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 2000 + fold))
        vote_study.optimize(vote_obj, n_trials=n_trials)
        best_ws = [vote_study.best_params[f"w_{m}"] for m in model_names]
        blended_test = sum(w * p for w, p in zip(best_ws, test_prob_list))
        soft_pred[test_mask] = label_arr[blended_test.argmax(axis=1)]

        X_meta_train = np.hstack(train_prob_list)
        X_meta_test = np.hstack(test_prob_list)
        inner_cv = PredefinedSplit(inner_folds)

        def stack_obj(trial: optuna.Trial) -> float:
            c_val = trial.suggest_float("C", 1e-3, 20.0, log=True)
            meta = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
            oof = cross_val_predict(meta, X_meta_train, y_train, cv=inner_cv, method="predict")
            return float(accuracy_score(y_train, oof))

        stack_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed + 3000 + fold))
        stack_study.optimize(stack_obj, n_trials=max(15, n_trials // 2))
        meta = LogisticRegression(C=stack_study.best_params["C"], max_iter=1000, random_state=seed)
        meta.fit(X_meta_train, y_train)
        meta_probs = cm._reorder_proba(meta.predict_proba(X_meta_test), meta.classes_, labels)
        stack_pred[test_mask] = label_arr[meta_probs.argmax(axis=1)]

    return soft_pred.astype(str), stack_pred.astype(str)


def _log_to_mlflow(
    name: str,
    report: dict[str, Any],
    output_dir: Path,
    params: dict[str, Any],
) -> None:
    """Log run parameters, fold/pooled metrics, and saved artifacts to MLflow."""
    with mlflow.start_run(run_name=name):
        mlflow.log_params({k: v for k, v in params.items() if v is not None})
        acc = report["fold_mean_std"]["accuracy"]
        mf1 = report["fold_mean_std"]["macro_f1"]
        pooled = report["pooled"]
        mlflow.log_metrics({
            "accuracy_mean": acc["mean"],
            "accuracy_std": acc["std"],
            "macro_f1_mean": mf1["mean"],
            "macro_precision": pooled["macro_precision"],
            "macro_recall": pooled["macro_recall"],
            "pooled_macro_f1": pooled["macro_f1"],
        })
        for fold_id, fm in report["folds"].items():
            mlflow.log_metric(f"fold_{fold_id}_accuracy", fm["accuracy"])
        for suffix in ("_metrics.json", "_predictions.csv", "_confusion_matrix.png"):
            path = output_dir / f"{name}{suffix}"
            if path.is_file():
                mlflow.log_artifact(str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mfcc", type=Path, default=Path("features/mfcc_features.csv"))
    parser.add_argument("--clap", type=Path, default=Path("clap_experiment/features/clap_features.csv"))
    parser.add_argument("--beats", type=Path, default=Path("beats_experiment/features/beats_features.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/UrbanSound8K"))
    parser.add_argument("--cnn-cache", type=Path, default=Path("features/cnn_features.npz"))
    parser.add_argument("--cnn-models-dir", type=Path, default=Path("models"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/tuned"))
    parser.add_argument("--tracking-uri", type=str, default="sqlite:///mlruns.db")
    parser.add_argument("--experiment-name", type=str, default="urbansound8k-tuning")
    parser.add_argument("--svm-trials", type=int, default=25)
    parser.add_argument("--mlp-trials", type=int, default=20)
    parser.add_argument("--mlp-max-epochs", type=int, default=35)
    parser.add_argument("--ensemble-trials", type=int, default=40)
    parser.add_argument("--inner-cv-folds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=tb.SEED)
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment_name)

    data = cm.load_aligned_inputs(args.mfcc, args.clap, args.beats, args.data_dir, args.cnn_cache)
    clip_names, y, folds, labels, feats = (
        data["clip_names"], data["y"], data["folds"], data["labels"], data["features"]
    )
    fusion_modalities = {"beats": feats["beats"], "clap": feats["clap"], "mfcc": feats["mfcc"]}
    reports: dict[str, dict[str, Any]] = {}

    print(f"Tuning SVM on {len(y)} aligned clips (svm_trials={args.svm_trials})...")
    svm_pred, svm_fused_probs, svm_fused_oof, svm_cfgs = evaluate_tuned_fusion_svm(
        fusion_modalities, y, folds, labels, args.svm_trials, args.inner_cv_folds, args.seed
    )
    reports["tuned_fused_svm"] = cm.save_model_outputs(
        "tuned_fused_svm", args.output_dir, clip_names, folds, y, svm_pred, labels,
        {"method": "Nested-CV Optuna-tuned L2-normalized weighted fusion SVM", "fold_configs": svm_cfgs},
    )
    _log_to_mlflow("tuned_fused_svm", reports["tuned_fused_svm"], args.output_dir,
                   {"model_family": "svm", "trials": args.svm_trials, "inner_cv_folds": args.inner_cv_folds, "seed": args.seed})

    print(f"Tuning ResidualMLP on {len(y)} aligned clips (mlp_trials={args.mlp_trials})...")
    mlp_pred, mlp_fused_probs, mlp_fused_oof, mlp_cfgs = evaluate_tuned_fusion_mlp(
        fusion_modalities, y, folds, labels, args.mlp_trials, args.inner_cv_folds, args.mlp_max_epochs, args.seed
    )
    reports["tuned_fused_mlp"] = cm.save_model_outputs(
        "tuned_fused_mlp", args.output_dir, clip_names, folds, y, mlp_pred, labels,
        {"method": "Nested-CV Optuna-tuned ResidualMLP with Mixup on fused embeddings", "fold_configs": mlp_cfgs},
    )
    _log_to_mlflow("tuned_fused_mlp", reports["tuned_fused_mlp"], args.output_dir,
                   {"model_family": "residual_mlp", "trials": args.mlp_trials, "inner_cv_folds": args.inner_cv_folds, "seed": args.seed})

    print("Extracting base probabilities and tuning late ensembles...")
    cnn_probs = cm.extract_cnn_probabilities(feats["cnn"], folds, labels, args.cnn_models_dir)
    base_outer: dict[str, np.ndarray] = {"fused_svm": svm_fused_probs, "fused_mlp": mlp_fused_probs}
    base_inner: dict[str, dict[int, np.ndarray]] = {"fused_svm": svm_fused_oof, "fused_mlp": mlp_fused_oof}
    for mod in ("mfcc", "clap", "beats"):
        base_outer[f"{mod}_svm"], base_inner[f"{mod}_svm"] = cm.extract_svm_probabilities(
            feats[mod], y, folds, labels, seed=args.seed
        )

    soft_pred, stack_pred = evaluate_tuned_ensembles(
        base_outer, base_inner, cnn_probs, y, folds, labels, args.ensemble_trials, args.seed
    )
    for name, pred, desc in (
        ("tuned_soft_vote", soft_pred, "Optuna-weighted soft voting across CNN, MFCC/CLAP/BEATs SVMs, Fused SVM, and Fused MLP"),
        ("tuned_stacking", stack_pred, "Optuna-regularized LogisticRegression stacking across all 6 models"),
    ):
        reports[name] = cm.save_model_outputs(
            name, args.output_dir, clip_names, folds, y, pred, labels, {"method": desc}
        )
        _log_to_mlflow(name, reports[name], args.output_dir,
                       {"model_family": name, "trials": args.ensemble_trials, "seed": args.seed})

    cm.write_summary(reports, args.output_dir)
    print((args.output_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
