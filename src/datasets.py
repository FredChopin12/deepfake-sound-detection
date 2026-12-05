"""PyTorch datasets for the mel, acoustic and fusion models."""
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from src.utils import load_json

SPLITS = ["train", "val", "test"]
FEATURE_GROUPS = ["mfcc", "fmt", "vq"]
USES_MEL = {"mel_cnn": True, "acoustic_mlp": False, "fusion": True}
USES_ACOUSTIC = {"mel_cnn": False, "acoustic_mlp": True, "fusion": True}


def load_manifest(cfg):
    return pd.read_csv(cfg["paths"]["processed_dir"] / "manifest.csv")


def split_rows(manifest, split):
    """Rows of one split, in the same order as the cached mel .npy file."""
    return manifest[manifest["split"] == split].reset_index(drop=True)


def feature_columns(columns, groups):
    prefixes = tuple(g + "_" for g in groups)
    return [c for c in columns if c.startswith(prefixes)]


def load_acoustic(cfg, rows, groups):
    """Acoustic feature matrix aligned with `rows` (NaN kept; imputed later)."""
    feats = pd.read_csv(cfg["paths"]["processed_dir"] / "acoustic_features.csv")
    cols = feature_columns(feats.columns, groups)
    aligned = rows[["file"]].merge(feats, on="file", how="left")
    return aligned[cols].to_numpy(dtype=np.float32), cols


def fit_scaler(X_train):
    """Median imputation + standardisation, fitted on TRAIN only (no leakage)."""
    scaler = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                           StandardScaler())
    return scaler.fit(X_train)


def transform_acoustic(scaler, X, clip_z):
    # Clipping limits the effect of rare extreme values (e.g. HNR on near-silent clips).
    return np.clip(scaler.transform(X), -clip_z, clip_z).astype(np.float32)


class DeepfakeDataset(Dataset):
    """Returns a dict with "y" and, depending on the model, "mel" and/or "acoustic"."""

    def __init__(self, y, mel=None, mel_mean=None, mel_std=None, acoustic=None):
        self.y = y.astype(np.float32)
        self.mel = mel                  # memory-mapped (N, n_mels, T) float16, or None
        self.mel_mean = mel_mean        # (n_mels, 1) from train
        self.mel_std = mel_std
        self.acoustic = acoustic        # (N, n_features) float32, or None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        item = {"y": torch.tensor(self.y[i])}
        if self.mel is not None:
            m = (self.mel[i].astype(np.float32) - self.mel_mean) / self.mel_std
            item["mel"] = torch.from_numpy(m).unsqueeze(0)  # (1, n_mels, T): one "image channel"
        if self.acoustic is not None:
            item["acoustic"] = torch.from_numpy(self.acoustic[i])
        return item


def build_datasets(cfg, model_name, groups=FEATURE_GROUPS, scaler=None, splits=SPLITS):
    """Datasets for the requested splits. If `scaler` is None it is fitted on train.

    Returns (datasets dict, rows dict, scaler, feature column names).
    """
    processed = cfg["paths"]["processed_dir"]
    manifest = load_manifest(cfg)
    rows = {s: split_rows(manifest, s) for s in SPLITS}

    mel_mean = mel_std = None
    if USES_MEL[model_name]:
        stats = load_json(processed / "mel_stats.json")
        mel_mean = np.array(stats["mean"], dtype=np.float32)[:, None]
        mel_std = np.array(stats["std"], dtype=np.float32)[:, None]

    cols = None
    acoustic = {}
    if USES_ACOUSTIC[model_name]:
        raw = {}
        for s in SPLITS:
            raw[s], cols = load_acoustic(cfg, rows[s], groups)
        if scaler is None:
            scaler = fit_scaler(raw["train"])
        acoustic = {s: transform_acoustic(scaler, raw[s], cfg["acoustic"]["clip_z"]) for s in SPLITS}

    datasets = {}
    for s in splits:
        mel = np.load(processed / f"mel_{s}.npy", mmap_mode="r") if USES_MEL[model_name] else None
        datasets[s] = DeepfakeDataset(rows[s]["y"].to_numpy(), mel, mel_mean, mel_std,
                                      acoustic.get(s))
    return datasets, rows, scaler, cols


def save_scaler(scaler, path):
    joblib.dump(scaler, path)


def load_scaler(path):
    return joblib.load(path)
