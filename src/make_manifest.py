"""S1 - Build the manifest (one row per clip) and a speaker-disjoint split.

Run:  python -m src.make_manifest
Out:  data/processed/manifest.csv, results/metrics/split_summary.json
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf
from tqdm import tqdm

from src.config import PROJECT_ROOT, load_config
from src.utils import Timer, rel, save_json

SPLITS = ["train", "val", "test"]


def read_duration(path):
    """Duration from the WAV header only (fast, the audio is not loaded)."""
    info = sf.info(str(path))
    return info.frames / info.samplerate


def assign_speakers(clip_counts, fractions, rng):
    """Greedy split: shuffle the speakers, then give each speaker to the split
    that is currently furthest below its target number of clips."""
    speakers = list(clip_counts.index)
    rng.shuffle(speakers)
    total = clip_counts.sum()
    target = {s: fractions[s] * total for s in SPLITS}
    current = dict.fromkeys(SPLITS, 0)
    assignment = {}
    for spk in speakers:
        split = max(SPLITS, key=lambda s: (target[s] - current[s]) / target[s])
        assignment[spk] = split
        current[split] += clip_counts[spk]
    return assignment


def split_quality(df, fractions):
    """Return (size error, spoof gap); both should be small for a good split."""
    size = df["split"].value_counts(normalize=True)
    size_err = max(abs(size.get(s, 0) - fractions[s]) for s in SPLITS)
    spoof = df.groupby("split")["y"].mean()
    spoof_gap = spoof.max() - spoof.min()
    return size_err, spoof_gap


def choose_split(df, cfg):
    """Try many seeds. Among splits whose sizes are close to 70/15/15
    (size error <= max_size_error), keep the one with the most similar spoof share."""
    fractions = cfg["split"]["fractions"]
    clip_counts = df.groupby("speaker").size()
    best = None
    for seed in range(cfg["seed"], cfg["seed"] + cfg["split"]["n_candidate_seeds"]):
        assignment = assign_speakers(clip_counts, fractions, np.random.default_rng(seed))
        trial = df.assign(split=df["speaker"].map(assignment))
        size_err, spoof_gap = split_quality(trial, fractions)
        if size_err > cfg["split"]["max_size_error"]:
            continue
        if best is None or spoof_gap < best[3]:
            best = (seed, assignment, size_err, spoof_gap)
    assert best is not None, "No candidate split met the size tolerance"
    return best


def summarise(df):
    summary = {}
    for s in SPLITS:
        part = df[df["split"] == s]
        summary[s] = {
            "n_clips": len(part),
            "clip_fraction": round(len(part) / len(df), 4),
            "n_speakers": part["speaker"].nunique(),
            "n_bona_fide": int((part["y"] == 0).sum()),
            "n_spoof": int((part["y"] == 1).sum()),
            "spoof_pct": round(100 * part["y"].mean(), 2),
            "speakers": sorted(part["speaker"].unique()),
        }
    return summary


def main():
    cfg = load_config()
    raw_dir = cfg["paths"]["raw_dir"]

    with Timer() as t:
        meta = pd.read_csv(raw_dir / "meta.csv")
        meta["path"] = [rel(raw_dir / f, PROJECT_ROOT) for f in meta["file"]]
        meta["y"] = (meta["label"] == "spoof").astype(int)  # 1 = spoof (positive class)

        # Reading headers is I/O bound, so a few threads speed it up.
        with ThreadPoolExecutor(max_workers=8) as pool:
            paths = [PROJECT_ROOT / p for p in meta["path"]]
            meta["duration_s"] = list(tqdm(pool.map(read_duration, paths),
                                           total=len(paths), desc="Reading WAV headers"))

        seed, assignment, size_err, spoof_gap = choose_split(meta, cfg)
        meta["split"] = meta["speaker"].map(assignment)

    # A speaker must never appear in two splits.
    speakers_per_split = {s: set(meta.loc[meta["split"] == s, "speaker"]) for s in SPLITS}
    for a in SPLITS:
        for b in SPLITS:
            if a < b:
                overlap = speakers_per_split[a] & speakers_per_split[b]
                assert not overlap, f"Speaker leak between {a} and {b}: {overlap}"

    if spoof_gap > cfg["split"]["max_spoof_gap"]:
        print(f"WARNING: spoof gap {spoof_gap:.3f} is above the limit "
              f"{cfg['split']['max_spoof_gap']}")

    manifest = meta[["file", "path", "speaker", "label", "y", "duration_s", "split"]]
    out_path = cfg["paths"]["processed_dir"] / "manifest.csv"
    manifest.to_csv(out_path, index=False)

    summary = {
        "chosen_seed": seed,
        "max_size_error": round(size_err, 4),
        "spoof_gap": round(spoof_gap, 4),
        "total_clips": len(manifest),
        "total_speakers": manifest["speaker"].nunique(),
        "splits": summarise(manifest),
    }
    summary_path = cfg["paths"]["metrics_dir"] / "split_summary.json"
    save_json(summary, summary_path)

    print("\n=== S1 summary ===")
    print(f"Clips: {len(manifest)}  Speakers: {summary['total_speakers']}  "
          f"chosen split seed: {seed}")
    for s in SPLITS:
        info = summary["splits"][s]
        print(f"  {s:5s}: {info['n_clips']:6d} clips ({info['clip_fraction']:.1%}), "
              f"{info['n_speakers']:2d} speakers, spoof {info['spoof_pct']:.1f}%")
    print(f"Spoof gap: {spoof_gap:.3f}  Max size error: {size_err:.3f}")
    print(f"Time: {t.seconds:.1f} s")
    print(f"Saved: {rel(out_path, PROJECT_ROOT)}, {rel(summary_path, PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
