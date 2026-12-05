"""S6 - What do the models look at?

  * Grad-CAM on MelCNN: which time-frequency regions drive the decision.
  * Permutation importance on AcousticMLP: which feature groups / features matter.
  * Per-speaker performance on the test set for every main model.

Run after S5:  python -m src.explain
Out:  results/figures/gradcam_correct.png, gradcam_wrong.png, gradcam_freq_profile.png,
      perm_importance.png, per_speaker.png
      results/metrics/gradcam_freq_profile.csv, perm_importance_groups.csv,
      perm_importance_features.csv, per_speaker.csv
"""
import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.config import PROJECT_ROOT, load_config
from src.datasets import FEATURE_GROUPS, build_datasets
from src.evaluate import LABELS, MAIN_RUNS, load_run
from src.metrics import compute_eer
from src.utils import get_device, load_json, rel


# ---------------------------------------------------------------- Grad-CAM
def gradcam(model, mel, threshold):
    """Grad-CAM on the last conv block of MelCNN.

    For each clip we explain the class the model predicted: the spoof logit if it
    said "spoof", the negative logit if it said "bona-fide".
    Returns maps of shape (B, n_mels, T) scaled to [0, 1] per clip.
    """
    store = {}

    def hook(_module, _inp, out):
        out.retain_grad()
        store["act"] = out

    target_layer = model.blocks[-1][2]  # ReLU of the 4th block (before its MaxPool)
    handle = target_layer.register_forward_hook(hook)
    with torch.enable_grad():
        model.zero_grad()
        logits = model(mel)
        sign = torch.where(logits >= threshold, 1.0, -1.0)
        (sign * logits).sum().backward()
    handle.remove()

    act, grad = store["act"], store["act"].grad           # (B, 256, 10, 50)
    weights = grad.mean(dim=(2, 3), keepdim=True)          # importance of each filter
    cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (B, 1, 10, 50)
    cam = F.interpolate(cam, size=mel.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    cam_max = cam.flatten(1).max(dim=1).values.clamp(min=1e-8)[:, None, None]
    return (cam / cam_max).detach(), logits.detach()


def plot_cams(examples, mel_raw, cams, title, path, cfg):
    hop_s = cfg["mel"]["hop_length"] / cfg["audio"]["sample_rate"]
    fig, axes = plt.subplots(len(examples), 1, figsize=(10, 2.6 * len(examples)))
    for ax, (_, r), cam in zip(np.atleast_1d(axes), examples.iterrows(), cams):
        spec = mel_raw[int(r["idx"])].astype(np.float32)
        extent = [0, spec.shape[1] * hop_s, 0, spec.shape[0]]
        ax.imshow(spec, origin="lower", aspect="auto", cmap="gray", extent=extent)
        ax.imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.45, extent=extent)
        true = "spoof" if r["y"] else "bona-fide"
        pred = "spoof" if r["pred"] else "bona-fide"
        ax.set_title(f"{r['file']} | {r['speaker']} | true: {true} | predicted: {pred} "
                     f"| score {r['score']:.2f}", fontsize=9)
        ax.set_ylabel("mel band")
    np.atleast_1d(axes)[-1].set_xlabel("time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pick_examples(preds):
    """Most confident correct and most confident wrong predictions (2 per kind)."""
    def top(df, by, ascending):
        return df.sort_values(by, ascending=ascending).head(2)

    tn = preds[(preds.y == 0) & (preds.pred == 0)]
    tp = preds[(preds.y == 1) & (preds.pred == 1)]
    fp = preds[(preds.y == 0) & (preds.pred == 1)]
    fn = preds[(preds.y == 1) & (preds.pred == 0)]
    correct = pd.concat([top(tn, "score", True), top(tp, "score", False)])
    wrong = pd.concat([top(fp, "score", False), top(fn, "score", True)])
    return correct, wrong


def run_gradcam(cfg, device):
    metrics_dir, fig_dir = cfg["paths"]["metrics_dir"], cfg["paths"]["figures_dir"]
    ckpt, model, _ = load_run(cfg, "mel_cnn", device)
    threshold = load_json(metrics_dir / "mel_cnn_test.json")["threshold_from_val"]
    preds = pd.read_csv(metrics_dir / "mel_cnn_test_predictions.csv")
    datasets, _, _, _ = build_datasets(cfg, "mel_cnn", splits=["test"])
    test = datasets["test"]
    mel_raw = test.mel  # un-normalised dB values, for display

    # 1) Example maps
    correct, wrong = pick_examples(preds)
    for examples, name, title in ((correct, "gradcam_correct.png", "Grad-CAM: correct predictions"),
                                  (wrong, "gradcam_wrong.png", "Grad-CAM: wrong predictions")):
        if len(examples) == 0:
            continue
        mel = torch.stack([test[int(i)]["mel"] for i in examples["idx"]]).to(device)
        cams, _ = gradcam(model, mel, threshold)
        plot_cams(examples, mel_raw, cams.cpu().numpy(), title, fig_dir / name, cfg)

    # 2) Average Grad-CAM per frequency band over the whole test set, per true class.
    loader = DataLoader(test, batch_size=64, shuffle=False, num_workers=0)
    profiles = []
    for batch in loader:
        cams, _ = gradcam(model, batch["mel"].to(device), threshold)
        profiles.append(cams.mean(dim=2).cpu().numpy())  # average over time -> (B, n_mels)
    profiles = np.concatenate(profiles)
    m = cfg["mel"]
    # torchaudio uses the HTK mel scale; n_mels + 2 edges -> centre frequency of each band.
    centres = librosa.mel_frequencies(m["n_mels"] + 2, fmin=m["f_min"], fmax=m["f_max"], htk=True)[1:-1]
    y = preds["y"].to_numpy()
    prof = pd.DataFrame({"mel_band": np.arange(m["n_mels"]), "centre_hz": centres,
                         "bona_fide": profiles[y == 0].mean(0), "spoof": profiles[y == 1].mean(0)})
    prof.to_csv(metrics_dir / "gradcam_freq_profile.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(prof["centre_hz"], prof["bona_fide"], label="true bona-fide clips")
    ax.plot(prof["centre_hz"], prof["spoof"], label="true spoof clips")
    ax.set(xlabel="frequency (Hz, centre of mel band)", ylabel="mean Grad-CAM (0-1)",
           title="MelCNN: where in the spectrum does the model look? (test set)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "gradcam_freq_profile.png", dpi=150)
    plt.close(fig)
    print("Grad-CAM done")


# ------------------------------------------------- Permutation importance
@torch.no_grad()
def mlp_auc(model, X, y, device):
    scores = model(torch.from_numpy(X).to(device)).float().cpu().numpy()
    return roc_auc_score(y, scores)


def run_permutation_importance(cfg, device):
    """Shuffle a feature (or a whole group) across test clips and measure the AUC drop.
    A big drop means the model relies on that information."""
    metrics_dir, fig_dir = cfg["paths"]["metrics_dir"], cfg["paths"]["figures_dir"]
    ckpt, model, scaler = load_run(cfg, "acoustic_mlp", device)
    datasets, _, _, cols = build_datasets(cfg, "acoustic_mlp", ckpt["groups"], scaler=scaler,
                                          splits=["test"])
    X, y = datasets["test"].acoustic, datasets["test"].y.astype(int)
    base_auc = mlp_auc(model, X, y, device)
    rng = np.random.default_rng(cfg["seed"])
    n_rep = cfg["explain"]["n_permutation_repeats"]

    def importance(col_idx):
        drops = []
        for _ in range(n_rep):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, col_idx] = X[perm][:, col_idx]  # same shuffle for all columns of a group
            drops.append(base_auc - mlp_auc(model, Xp, y, device))
        return np.mean(drops), np.std(drops)

    group_rows = []
    for g in FEATURE_GROUPS:
        idx = [i for i, c in enumerate(cols) if c.startswith(g + "_")]
        mean, std = importance(idx)
        group_rows.append({"group": g, "n_features": len(idx), "auc_drop_mean": mean,
                           "auc_drop_std": std})
    groups = pd.DataFrame(group_rows)
    groups.to_csv(metrics_dir / "perm_importance_groups.csv", index=False)

    feat_rows = []
    for i, c in enumerate(cols):
        mean, std = importance([i])
        feat_rows.append({"feature": c, "auc_drop_mean": mean, "auc_drop_std": std})
    feats = pd.DataFrame(feat_rows).sort_values("auc_drop_mean", ascending=False)
    feats.to_csv(metrics_dir / "perm_importance_features.csv", index=False)

    k = cfg["explain"]["top_k_features"]
    top = feats.head(k).iloc[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 2]})
    axes[0].bar(groups["group"], groups["auc_drop_mean"], yerr=groups["auc_drop_std"], capsize=4,
                color=["C0", "C1", "C2"])
    axes[0].set(ylabel="AUC drop when shuffled", title="Feature groups")
    axes[1].barh(top["feature"], top["auc_drop_mean"], xerr=top["auc_drop_std"], capsize=3)
    axes[1].set(xlabel="AUC drop when shuffled", title=f"Top {k} single features")
    fig.suptitle(f"AcousticMLP permutation importance (test AUC {base_auc:.4f})")
    fig.tight_layout()
    fig.savefig(fig_dir / "perm_importance.png", dpi=150)
    plt.close(fig)
    print("Permutation importance done")
    return groups, feats.head(k)


# ------------------------------------------------------ Per-speaker results
def run_per_speaker(cfg):
    metrics_dir, fig_dir = cfg["paths"]["metrics_dir"], cfg["paths"]["figures_dir"]
    rows = []
    for run in MAIN_RUNS:
        path = metrics_dir / f"{run}_test_predictions.csv"
        if not path.exists():
            continue
        preds = pd.read_csv(path)
        for spk, d in preds.groupby("speaker"):
            both = d["y"].nunique() == 2
            rows.append({
                "model": run, "speaker": spk, "n_clips": len(d),
                "n_bona_fide": int((d.y == 0).sum()), "n_spoof": int((d.y == 1).sum()),
                "accuracy": (d.y == d.pred).mean(),
                "bona_fide_acc": (d[d.y == 0].pred == 0).mean() if (d.y == 0).any() else np.nan,
                "spoof_acc": (d[d.y == 1].pred == 1).mean() if (d.y == 1).any() else np.nan,
                "eer": compute_eer(d.y.to_numpy(), d.score.to_numpy())[0] if both else np.nan,
            })
    table = pd.DataFrame(rows)
    table.to_csv(metrics_dir / "per_speaker.csv", index=False)

    pivot = table.pivot(index="speaker", columns="model", values="accuracy")
    pivot = pivot[[r for r in MAIN_RUNS if r in pivot.columns]].rename(columns=LABELS)
    counts = table.drop_duplicates("speaker").set_index("speaker")["n_clips"]
    pivot.index = [f"{s} (n={counts[s]})" for s in pivot.index]
    ax = pivot.sort_values(pivot.columns[0]).plot.barh(figsize=(9, 6))
    ax.set(xlabel="accuracy (threshold from validation)", title="Per-speaker accuracy - test set")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    plt.tight_layout()
    plt.savefig(fig_dir / "per_speaker.png", dpi=150)
    plt.close()
    print("Per-speaker table done")
    return table


def main():
    cfg = load_config()
    device = get_device()
    run_gradcam(cfg, device)
    groups, top = run_permutation_importance(cfg, device)
    table = run_per_speaker(cfg)

    print("\n=== S6 summary ===")
    print("Permutation importance per group (AUC drop):")
    print(groups.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nTop features:")
    print(top.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\nPer-speaker accuracy:")
    print(table.pivot(index="speaker", columns="model", values="accuracy")
          .to_string(float_format=lambda v: f"{v:.3f}"))
    print(f"\nSaved figures to {rel(cfg['paths']['figures_dir'], PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
