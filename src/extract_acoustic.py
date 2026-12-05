"""S3 - Hand-crafted acoustic features: MFCC, formants, voice quality ("COVAREP-like").

One vector of 142 numbers per clip:
  mfcc_*  120  20 MFCC + delta + delta-delta, mean and std of each   (spectral shape / timbre)
  fmt_*    12  F1-F3 mean/std/median on voiced frames + B1-B3 mean    (vocal-tract resonances)
  vq_*     10  F0 stats, voiced fraction, jitter, shimmer, HNR        (vocal-fold behaviour)

Run:  python -m src.extract_acoustic          (resumes automatically if interrupted)
Out:  data/processed/acoustic_features.csv
      results/metrics/acoustic_nan_report.csv, results/metrics/acoustic_extraction.json
"""
import time
import warnings

import librosa
import numpy as np
import pandas as pd
import parselmouth
from joblib import Parallel, delayed
from parselmouth.praat import call
from tqdm import tqdm

from src.audio import center_crop, load_audio
from src.config import PROJECT_ROOT, load_config
from src.utils import rel, save_json


def mfcc_features(x, sr, cfg):
    """20 MFCC + deltas, summarised by mean and std over time."""
    m = cfg["mel"]
    mfcc = librosa.feature.mfcc(y=x, sr=sr, n_mfcc=cfg["acoustic"]["n_mfcc"],
                                n_fft=m["n_fft"], win_length=m["win_length"],
                                hop_length=m["hop_length"], n_mels=cfg["acoustic"]["mfcc_n_mels"],
                                fmin=m["f_min"], fmax=m["f_max"])
    n_frames = mfcc.shape[1]
    # The delta window must be odd and not longer than the clip.
    width = min(cfg["acoustic"]["delta_width"], n_frames if n_frames % 2 else n_frames - 1)
    if width >= 3:
        d1 = librosa.feature.delta(mfcc, width=width, order=1, mode="nearest")
        d2 = librosa.feature.delta(mfcc, width=width, order=2, mode="nearest")
    else:  # clip too short for deltas
        d1 = d2 = np.full_like(mfcc, np.nan)

    feats = {}
    for name, mat in (("c", mfcc), ("d", d1), ("dd", d2)):
        for i in range(mat.shape[0]):
            feats[f"mfcc_{name}{i + 1:02d}_mean"] = float(np.mean(mat[i]))
            feats[f"mfcc_{name}{i + 1:02d}_std"] = float(np.std(mat[i]))
    return feats


def safe_stat(fn, values):
    """Statistic that returns NaN (instead of crashing) when there are no valid values."""
    values = values[np.isfinite(values)]
    return float(fn(values)) if len(values) else np.nan


def praat_value(*args):
    """Praat call that returns NaN when Praat cannot compute the value."""
    try:
        return float(call(*args))
    except Exception:
        return np.nan


def formant_and_voice_features(x, sr, cfg):
    ac = cfg["acoustic"]
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    p = ac["pitch"]

    # --- Pitch (F0) and voiced frames ---
    pitch = snd.to_pitch(time_step=p["time_step"], pitch_floor=p["floor"], pitch_ceiling=p["ceiling"])
    f0 = pitch.selected_array["frequency"]
    voiced = f0 > 0  # Praat marks unvoiced frames with 0 Hz
    voiced_times = pitch.xs()[voiced]
    f0v = f0[voiced]

    # --- Formants (Burg method), measured only on voiced frames ---
    f = ac["formant"]
    formant = snd.to_formant_burg(time_step=f["time_step"],
                                  max_number_of_formants=f["max_number_of_formants"],
                                  maximum_formant=f["maximum_formant"])
    feats = {}
    for k in (1, 2, 3):
        freqs = np.array([formant.get_value_at_time(k, t) for t in voiced_times])
        feats[f"fmt_F{k}_mean"] = safe_stat(np.mean, freqs)
        feats[f"fmt_F{k}_std"] = safe_stat(np.std, freqs)
        feats[f"fmt_F{k}_median"] = safe_stat(np.median, freqs)
    for k in (1, 2, 3):
        bws = np.array([formant.get_bandwidth_at_time(k, t) for t in voiced_times])
        feats[f"fmt_B{k}_mean"] = safe_stat(np.mean, bws)

    # --- Voice quality and prosody ---
    feats["vq_f0_mean"] = safe_stat(np.mean, f0v)
    feats["vq_f0_std"] = safe_stat(np.std, f0v)
    feats["vq_f0_min"] = safe_stat(np.min, f0v)
    feats["vq_f0_max"] = safe_stat(np.max, f0v)
    feats["vq_voiced_frac"] = float(voiced.mean()) if len(voiced) else np.nan

    # Standard Praat settings for jitter/shimmer (period 0.1-20 ms, max factor 1.3 / 1.6).
    try:
        pp = call(snd, "To PointProcess (periodic, cc)", p["floor"], p["ceiling"])
    except Exception:
        pp = None
    if pp is not None:
        feats["vq_jitter_local"] = praat_value(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
        feats["vq_jitter_rap"] = praat_value(pp, "Get jitter (rap)", 0, 0, 0.0001, 0.02, 1.3)
        feats["vq_shimmer_local"] = praat_value([snd, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
        feats["vq_shimmer_apq3"] = praat_value([snd, pp], "Get shimmer (apq3)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    else:
        for k in ("jitter_local", "jitter_rap", "shimmer_local", "shimmer_apq3"):
            feats[f"vq_{k}"] = np.nan

    try:
        harm = call(snd, "To Harmonicity (cc)", p["time_step"], p["floor"], 0.1, 1.0)
        feats["vq_hnr_mean"] = praat_value(harm, "Get mean", 0, 0)
    except Exception:
        feats["vq_hnr_mean"] = np.nan
    return feats


def extract_one(path, cfg):
    """All 142 features for one clip."""
    warnings.filterwarnings("ignore")
    sr = cfg["audio"]["sample_rate"]
    x = load_audio(PROJECT_ROOT / path, sr)
    # Same 4 s centre segment as S2, but NO repeat-padding: repeating the audio
    # would create fake periodicity and distort jitter, shimmer and formant tracks.
    x = center_crop(x, int(round(cfg["audio"]["clip_seconds"] * sr)))
    feats = mfcc_features(x, sr, cfg)
    feats.update(formant_and_voice_features(x, sr, cfg))
    return feats


def main():
    cfg = load_config()
    processed = cfg["paths"]["processed_dir"]
    manifest = pd.read_csv(processed / "manifest.csv")
    out_path = processed / "acoustic_features.csv"
    partial_path = processed / "acoustic_features.partial.csv"

    # Resume: skip files that are already in the partial CSV.
    done = set(pd.read_csv(partial_path, usecols=["file"])["file"]) if partial_path.exists() else set()
    todo = manifest[~manifest["file"].isin(done)]
    print(f"{len(done)} clips already done, {len(todo)} to go")

    # When this file runs as __main__, joblib would copy the function *by value*
    # (including Praat objects that cannot be pickled). Importing it by module name
    # lets the worker processes import it themselves instead.
    from src.extract_acoustic import extract_one as worker

    start = time.perf_counter()
    chunk = cfg["acoustic"]["chunk_size"]
    with Parallel(n_jobs=cfg["acoustic"]["n_jobs"]) as parallel, tqdm(total=len(todo), desc="Acoustic features") as bar:
        for i in range(0, len(todo), chunk):
            rows = todo.iloc[i:i + chunk]
            results = parallel(delayed(worker)(p, cfg) for p in rows["path"])
            df = pd.DataFrame(results)
            df.insert(0, "file", rows["file"].values)
            df.to_csv(partial_path, mode="a", header=not partial_path.exists(), index=False)
            bar.update(len(rows))
    elapsed = time.perf_counter() - start

    # Put rows in manifest order and write the final file.
    feats = pd.read_csv(partial_path).drop_duplicates("file")
    feats = manifest[["file"]].merge(feats, on="file", how="left")
    assert len(feats) == len(manifest)
    feats.to_csv(out_path, index=False)
    partial_path.unlink()

    feature_cols = [c for c in feats.columns if c != "file"]
    nan_pct = (feats[feature_cols].isna().mean() * 100).round(3)
    nan_report = nan_pct.rename("nan_pct").reset_index().rename(columns={"index": "feature"})
    metrics_dir = cfg["paths"]["metrics_dir"]
    nan_report.to_csv(metrics_dir / "acoustic_nan_report.csv", index=False)
    groups = {g: sum(c.startswith(g + "_") for c in feature_cols) for g in ("mfcc", "fmt", "vq")}
    save_json({"n_rows": len(feats), "n_features": len(feature_cols), "features_per_group": groups,
               "extraction_time_s_this_run": round(elapsed, 1), "clips_this_run": len(todo),
               "n_jobs": cfg["acoustic"]["n_jobs"]}, metrics_dir / "acoustic_extraction.json")

    print("\n=== S3 summary ===")
    print(f"Rows: {len(feats)}  Features: {len(feature_cols)}  {groups}")
    print(f"Time this run: {elapsed / 60:.1f} min for {len(todo)} clips")
    print("Columns with NaN:")
    print(nan_report[nan_report["nan_pct"] > 0].to_string(index=False) or "  none")
    print(f"Saved: {rel(out_path, PROJECT_ROOT)}, results/metrics/acoustic_nan_report.csv")


if __name__ == "__main__":
    main()
