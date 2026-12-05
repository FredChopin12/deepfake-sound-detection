"""S2 - Turn every clip into a fixed-size log-mel spectrogram and cache it.

Run:  python -m src.cache_mel          (add --force to rebuild existing files)
Out:  data/processed/mel_{train,val,test}.npy  (float16, shape (N, 80, 401))
      data/processed/mel_stats.json            (per-frequency mean/std of TRAIN)
      results/figures/mel_examples.png
"""
import argparse
import os
import shutil
from concurrent.futures import ThreadPoolExecutor

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torchaudio
from tqdm import tqdm

from src.audio import fixed_length, load_audio
from src.config import PROJECT_ROOT, load_config
from src.utils import Timer, get_device, rel, save_json

SPLITS = ["train", "val", "test"]


def build_mel(cfg, device):
    m = cfg["mel"]
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg["audio"]["sample_rate"], n_fft=m["n_fft"],
        win_length=m["win_length"], hop_length=m["hop_length"],
        f_min=m["f_min"], f_max=m["f_max"], n_mels=m["n_mels"], power=2.0,
    ).to(device)


def power_to_db(spec, top_db):
    """10*log10(power), then clip each clip to [its max - top_db, its max].

    Done by hand so the top_db clipping is per clip, not per batch.
    """
    db = 10.0 * torch.log10(torch.clamp(spec, min=1e-10))
    max_db = db.amax(dim=(-2, -1), keepdim=True)
    return torch.maximum(db, max_db - top_db)


def load_fixed(path, cfg):
    sr = cfg["audio"]["sample_rate"]
    n = int(round(cfg["audio"]["clip_seconds"] * sr))
    return fixed_length(load_audio(PROJECT_ROOT / path, sr), n)


def cache_split(rows, out_path, mel, cfg, device, pool):
    """Write the log-mel of every row to a .npy file. Returns per-frequency sums for stats."""
    n_samples = int(round(cfg["audio"]["clip_seconds"] * cfg["audio"]["sample_rate"]))
    n_frames = mel(torch.zeros(1, n_samples, device=device)).shape[-1]
    shape = (len(rows), cfg["mel"]["n_mels"], n_frames)

    # Write to a temporary name first so a crash never leaves a "finished-looking" file.
    tmp_path = out_path.with_name(out_path.stem + ".partial.npy")
    out = np.lib.format.open_memmap(tmp_path, mode="w+", dtype=np.float16, shape=shape)

    n_mels = cfg["mel"]["n_mels"]
    sums = np.zeros(n_mels, dtype=np.float64)
    sq_sums = np.zeros(n_mels, dtype=np.float64)
    bs = cfg["mel"]["batch_size"]
    paths = rows["path"].tolist()

    for start in tqdm(range(0, len(paths), bs), desc=out_path.stem):
        batch_paths = paths[start:start + bs]
        audio = np.stack(list(pool.map(lambda p: load_fixed(p, cfg), batch_paths)))
        with torch.no_grad():
            spec = power_to_db(mel(torch.from_numpy(audio).to(device)), cfg["mel"]["top_db"])
        assert torch.isfinite(spec).all(), f"NaN/Inf in batch starting at {start}"
        spec = spec.cpu().numpy()
        out[start:start + len(batch_paths)] = spec.astype(np.float16)
        # Sums over clips and time, per frequency band (float64 avoids rounding problems).
        sums += spec.sum(axis=(0, 2), dtype=np.float64)
        sq_sums += (spec.astype(np.float64) ** 2).sum(axis=(0, 2))

    out.flush()
    del out
    os.replace(tmp_path, out_path)
    return sums, sq_sums, len(rows) * n_frames, shape


def plot_examples(rows, mel_path, fig_path, cfg):
    """Two bona-fide and two spoof spectrograms from the train split."""
    data = np.load(mel_path, mmap_mode="r")
    rng = np.random.default_rng(cfg["seed"])
    picks = []
    for y in (0, 1):
        idx = np.flatnonzero(rows["y"].values == y)
        picks += list(rng.choice(idx, size=2, replace=False))

    hop_s = cfg["mel"]["hop_length"] / cfg["audio"]["sample_rate"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6), constrained_layout=True)
    for ax, i in zip(axes.ravel(), picks):
        spec = data[i].astype(np.float32)
        im = ax.imshow(spec, origin="lower", aspect="auto", cmap="magma",
                       extent=[0, spec.shape[1] * hop_s, 0, spec.shape[0]])
        r = rows.iloc[i]
        ax.set_title(f"{r['label']} | {r['speaker']} | {r['file']} | orig {r['duration_s']:.1f} s")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("mel band")
        fig.colorbar(im, ax=ax, label="dB")
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="rebuild existing cache files")
    args = parser.parse_args()

    cfg = load_config()
    processed = cfg["paths"]["processed_dir"]
    manifest = pd.read_csv(processed / "manifest.csv")
    device = get_device()
    mel = build_mel(cfg, device)
    stats_path = processed / "mel_stats.json"

    # Check free disk space before writing ~2 GB.
    n_samples = int(round(cfg["audio"]["clip_seconds"] * cfg["audio"]["sample_rate"]))
    n_frames = 1 + n_samples // cfg["mel"]["hop_length"]
    needed = len(manifest) * cfg["mel"]["n_mels"] * n_frames * 2
    free = shutil.disk_usage(processed).free
    print(f"Cache needs ~{needed / 1e9:.2f} GB, free: {free / 1e9:.2f} GB, device: {device}")

    with Timer() as t, ThreadPoolExecutor(cfg["mel"]["io_threads"]) as pool:
        for split in SPLITS:
            rows = manifest[manifest["split"] == split].reset_index(drop=True)
            out_path = processed / f"mel_{split}.npy"
            need_stats = split == "train" and (args.force or not stats_path.exists())
            if out_path.exists() and not args.force and not need_stats:
                print(f"{rel(out_path, PROJECT_ROOT)} exists, skipping")
                continue
            split_bytes = len(rows) * cfg["mel"]["n_mels"] * n_frames * 2  # float16 = 2 bytes
            if shutil.disk_usage(processed).free < split_bytes * 1.05:
                raise SystemExit("Not enough disk space for the mel cache. Free up space first.")

            sums, sq_sums, count, shape = cache_split(rows, out_path, mel, cfg, device, pool)
            print(f"{split}: shape {shape}")
            if split == "train":
                # Normalisation statistics come from TRAIN only (no information from val/test).
                mean = sums / count
                std = np.sqrt(sq_sums / count - mean ** 2)
                save_json({"mean": mean, "std": std, "n_values_per_band": count}, stats_path)

    train_rows = manifest[manifest["split"] == "train"].reset_index(drop=True)
    fig_path = cfg["paths"]["figures_dir"] / "mel_examples.png"
    plot_examples(train_rows, processed / "mel_train.npy", fig_path, cfg)

    print("\n=== S2 summary ===")
    for split in SPLITS:
        arr = np.load(processed / f"mel_{split}.npy", mmap_mode="r")
        print(f"  {split:5s}: {arr.shape}, {arr.dtype}, "
              f"{(processed / f'mel_{split}.npy').stat().st_size / 1e9:.2f} GB")
    print(f"Time: {t.seconds / 60:.1f} min")
    print(f"Saved: {rel(stats_path, PROJECT_ROOT)}, {rel(fig_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
