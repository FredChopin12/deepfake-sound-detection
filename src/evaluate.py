"""S5 - Evaluate every trained model on the TEST split (speakers never seen in training).

The decision threshold comes from VALIDATION (its EER point), never from test.

Run:  python -m src.evaluate --all            (every checkpoint in models/)
      python -m src.evaluate --runs mel_cnn fusion
Out:  results/metrics/{run}_test.json, {run}_test_predictions.csv, comparison.csv,
      mcnemar.csv, duration_baseline.json, seed_summary.csv (if several seeds)
      results/figures/roc_test.png, det_test.png, confusion_matrices.png, training_curves.png
"""
import argparse


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import det_curve, roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader

from src.config import PROJECT_ROOT, load_config
from src.datasets import USES_ACOUSTIC, build_datasets, load_manifest, load_scaler, split_rows
from src.metrics import bootstrap_ci, compute_eer, mcnemar, threshold_metrics
from src.models import build_model, count_parameters
from src.train import predict
from src.utils import get_device, rel, save_json

MAIN_RUNS = ["mel_cnn", "acoustic_mlp", "fusion"]
LABELS = {"mel_cnn": "A: MelCNN", "acoustic_mlp": "B: AcousticMLP", "fusion": "C: FusionNet"}


def load_run(cfg, run, device):
    """Rebuild a model from its checkpoint (plus the scaler fitted on train)."""
    models_dir = cfg["paths"]["models_dir"]
    ckpt = torch.load(models_dir / f"{run}.pt", map_location=device, weights_only=False)
    model = build_model(ckpt["model"], ckpt["n_features"], ckpt["dropout"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = load_scaler(models_dir / f"{run}_scaler.joblib") if USES_ACOUSTIC[ckpt["model"]] else None
    return ckpt, model, scaler


def score_run(cfg, run, device):
    """Scores on val and test for one run."""
    ckpt, model, scaler = load_run(cfg, run, device)
    datasets, rows, _, _ = build_datasets(cfg, ckpt["model"], ckpt["groups"], scaler=scaler,
                                          splits=["val", "test"])
    out = {}
    for split in ("val", "test"):
        loader = DataLoader(datasets[split], batch_size=256, shuffle=False, num_workers=0)
        y, scores, _ = predict(model, loader, nn.BCEWithLogitsLoss(), device)
        out[split] = (y.astype(int), scores)
    return ckpt, model, rows, out


def evaluate_run(cfg, run, device):
    ckpt, model, rows, scored = score_run(cfg, run, device)
    y_val, s_val = scored["val"]
    y_test, s_test = scored["test"]

    val_eer, threshold = compute_eer(y_val, s_val)
    test_eer, _ = compute_eer(y_test, s_test)
    result = {
        "run": run, "model": ckpt["model"], "groups": ckpt["groups"],
        "best_epoch": ckpt["epoch"], "n_parameters": count_parameters(model),
        "val_eer": val_eer, "threshold_from_val": threshold,
        "test_eer": test_eer, "test_auc": roc_auc_score(y_test, s_test),
        **threshold_metrics(y_test, s_test, threshold),
        **bootstrap_ci(y_test, s_test, cfg["evaluate"]["n_bootstrap"], cfg["seed"]),
        "n_test": len(y_test),
    }
    preds = rows["test"][["file", "speaker", "y", "duration_s"]].copy()
    preds.insert(0, "idx", np.arange(len(preds)))  # row in mel_test.npy
    preds["score"] = s_test
    preds["pred"] = (s_test >= threshold).astype(int)

    metrics_dir = cfg["paths"]["metrics_dir"]
    save_json(result, metrics_dir / f"{run}_test.json")
    preds.to_csv(metrics_dir / f"{run}_test_predictions.csv", index=False)
    return result, preds


def duration_baseline(cfg):
    """Sanity check: how well does clip duration ALONE predict the label?"""
    manifest = load_manifest(cfg)
    data = {s: split_rows(manifest, s) for s in ("train", "val", "test")}
    clf = LogisticRegression().fit(data["train"][["duration_s"]], data["train"]["y"])
    score = {s: clf.decision_function(data[s][["duration_s"]]) for s in data}
    _, threshold = compute_eer(data["val"]["y"], score["val"])
    y_test = data["test"]["y"].to_numpy()
    result = {"test_auc": roc_auc_score(y_test, score["test"]),
              "test_eer": compute_eer(y_test, score["test"])[0],
              **threshold_metrics(y_test, score["test"], threshold),
              "coef": float(clf.coef_[0, 0]), "intercept": float(clf.intercept_[0])}
    save_json(result, cfg["paths"]["metrics_dir"] / "duration_baseline.json")
    return result, y_test, score["test"]


def plot_roc_det(preds, duration, fig_dir):
    fig, ax = plt.subplots(figsize=(6, 6))
    for run, p in preds.items():
        fpr, tpr, _ = roc_curve(p["y"], p["score"])
        auc = roc_auc_score(p["y"], p["score"])
        ax.plot(fpr, tpr, label=f"{LABELS[run]} (AUC {auc:.4f})")
    y_d, s_d = duration
    fpr, tpr, _ = roc_curve(y_d, s_d)
    ax.plot(fpr, tpr, "k--", lw=1, label=f"duration only (AUC {roc_auc_score(y_d, s_d):.4f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=0.5)
    ax.set(xlabel="False positive rate (bona-fide flagged as spoof)",
           ylabel="True positive rate (spoof detected)", title="ROC - test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(fig_dir / "roc_test.png", dpi=150)
    plt.close(fig)

    # DET curve: both error rates on a probit (normal-deviate) scale, standard in anti-spoofing.
    ticks = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    fig, ax = plt.subplots(figsize=(6, 6))
    for run, p in preds.items():
        fpr, fnr, _ = det_curve(p["y"], p["score"])
        eps = 1e-4
        ax.plot(norm.ppf(np.clip(fpr, eps, 1 - eps)), norm.ppf(np.clip(fnr, eps, 1 - eps)),
                label=LABELS[run])
    ax.plot(norm.ppf([0.001, 0.5]), norm.ppf([0.001, 0.5]), color="grey", lw=0.5, label="EER line")
    ax.set_xticks(norm.ppf(ticks), [f"{t:.1%}" for t in ticks])
    ax.set_yticks(norm.ppf(ticks), [f"{t:.1%}" for t in ticks])
    ax.set(xlim=norm.ppf([0.001, 0.5]), ylim=norm.ppf([0.001, 0.5]),
           xlabel="False positive rate", ylabel="False negative rate (spoof missed)",
           title="DET - test set")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "det_test.png", dpi=150)
    plt.close(fig)


def plot_confusions(results, fig_dir):
    fig, axes = plt.subplots(1, len(results), figsize=(4.5 * len(results), 4))
    axes = np.atleast_1d(axes)
    for ax, (run, r) in zip(axes, results.items()):
        cm = r["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
        sns.heatmap(mat, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["bona-fide", "spoof"], yticklabels=["bona-fide", "spoof"])
        ax.set(xlabel="predicted", ylabel="true", title=LABELS[run])
    fig.tight_layout()
    fig.savefig(fig_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)


def plot_training_curves(cfg, runs, fig_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for i, run in enumerate(runs):
        h = pd.read_csv(cfg["paths"]["logs_dir"] / f"{run}_history.csv")
        color = f"C{i}"
        axes[0].plot(h["epoch"], h["train_loss"], color=color, label=f"{LABELS[run]} train")
        axes[0].plot(h["epoch"], h["val_loss"], color=color, ls="--", label=f"{LABELS[run]} val")
        axes[1].plot(h["epoch"], h["val_eer"], color=color, marker="o", ms=3, label=LABELS[run])
    axes[0].set(xlabel="epoch", ylabel="BCE loss (weighted)", title="Loss")
    axes[1].set(xlabel="epoch", ylabel="EER", title="Validation EER")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def comparison_row(r):
    return {"run": r["run"], "model": r["model"], "groups": "+".join(r["groups"]),
            "test_eer": r["test_eer"], "eer_ci_low": r["eer_ci"][0], "eer_ci_high": r["eer_ci"][1],
            "test_auc": r["test_auc"], "auc_ci_low": r["auc_ci"][0], "auc_ci_high": r["auc_ci"][1],
            "f1_macro": r["f1_macro"], "accuracy": r["accuracy"],
            "balanced_accuracy": r["balanced_accuracy"], "val_eer": r["val_eer"],
            "threshold_from_val": r["threshold_from_val"], "best_epoch": r["best_epoch"],
            "n_parameters": r["n_parameters"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="evaluate every checkpoint in models/")
    parser.add_argument("--runs", nargs="+", default=MAIN_RUNS)
    args = parser.parse_args()

    cfg = load_config()
    device = get_device()
    metrics_dir, fig_dir = cfg["paths"]["metrics_dir"], cfg["paths"]["figures_dir"]
    runs = sorted(p.stem for p in cfg["paths"]["models_dir"].glob("*.pt")) if args.all else args.runs

    results, preds = {}, {}
    for run in runs:
        print(f"Evaluating {run} ...")
        results[run], preds[run] = evaluate_run(cfg, run, device)

    dur, y_dur, s_dur = duration_baseline(cfg)
    rows = [comparison_row(results[r]) for r in runs]
    rows.append({"run": "duration_only (sanity check)", "model": "logistic_regression",
                 "groups": "duration_s", "test_eer": dur["test_eer"], "test_auc": dur["test_auc"],
                 "f1_macro": dur["f1_macro"], "accuracy": dur["accuracy"],
                 "balanced_accuracy": dur["balanced_accuracy"]})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(metrics_dir / "comparison.csv", index=False)

    main_runs = [r for r in MAIN_RUNS if r in results]
    pairs = [(a, b) for i, a in enumerate(main_runs) for b in main_runs[i + 1:]]
    mc_rows = []
    for a, b in pairs:
        pa, pb = preds[a], preds[b]
        mc_rows.append({"model_a": a, "model_b": b,
                        **mcnemar(pa["y"].to_numpy(), pa["pred"].to_numpy(), pb["pred"].to_numpy())})
    if mc_rows:
        pd.DataFrame(mc_rows).to_csv(metrics_dir / "mcnemar.csv", index=False)

    # Mean +- std over seeds for runs trained with several seeds (e.g. mel_cnn, mel_cnn_s43, ...).
    base = comparison[comparison["run"].isin(results)].assign(
        base=lambda d: d["run"].str.replace(r"_s\d+$", "", regex=True))
    seeds = base.groupby("base").agg(n_seeds=("run", "size"),
                                     eer_mean=("test_eer", "mean"), eer_std=("test_eer", "std"),
                                     auc_mean=("test_auc", "mean"), auc_std=("test_auc", "std"),
                                     f1_mean=("f1_macro", "mean"), f1_std=("f1_macro", "std"))
    seeds = seeds[seeds["n_seeds"] > 1]
    if len(seeds):
        seeds.to_csv(metrics_dir / "seed_summary.csv")

    if main_runs:
        plot_roc_det({r: preds[r] for r in main_runs}, (y_dur, s_dur), fig_dir)
        plot_confusions({r: results[r] for r in main_runs}, fig_dir)
        plot_training_curves(cfg, main_runs, fig_dir)

    print("\n=== S5 summary (test set, threshold from validation) ===")
    show = comparison[["run", "test_eer", "eer_ci_low", "eer_ci_high", "test_auc", "f1_macro",
                       "accuracy", "balanced_accuracy"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if mc_rows:
        print("\nMcNemar:")
        print(pd.DataFrame(mc_rows).to_string(index=False))
    if len(seeds):
        print("\nSeeds:")
        print(seeds.to_string(float_format=lambda v: f"{v:.4f}"))
    print(f"\nSaved metrics to {rel(metrics_dir, PROJECT_ROOT)}/, figures to {rel(fig_dir, PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
