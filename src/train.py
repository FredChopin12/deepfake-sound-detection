"""S4 - Train one model with the shared training recipe.

Run:  python -m src.train --model mel_cnn
      python -m src.train --model acoustic_mlp
      python -m src.train --model fusion
Optional: --seed 43 (repeat with another seed), --groups mfcc (feature-group ablation)

Out:  models/{run}.pt (+ {run}_scaler.joblib for models that use acoustic features)
      results/logs/{run}_history.csv, results/logs/{run}_config.json
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.metrics import f1_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader

from src.config import PROJECT_ROOT, load_config
from src.datasets import FEATURE_GROUPS, USES_ACOUSTIC, USES_MEL, build_datasets, save_scaler
from src.metrics import compute_eer
from src.models import build_model, count_parameters, run_model
from src.utils import get_device, rel, save_json, set_seed


def run_name(model, groups, seed, default_seed):
    name = model
    if sorted(groups) != sorted(FEATURE_GROUPS):
        name += "_" + "+".join(groups)
    if seed != default_seed:
        name += f"_s{seed}"
    return name


def spec_augment(cfg):
    """SpecAugment: hide one random frequency band and one random time span per clip.
    The masked value is 0, which after normalisation equals the train mean."""
    t = cfg["train"]
    return nn.Sequential(
        torchaudio.transforms.FrequencyMasking(t["freq_mask"], iid_masks=True),
        torchaudio.transforms.TimeMasking(t["time_mask"], iid_masks=True),
    )


@torch.no_grad()
def predict(model, loader, criterion, device):
    """Scores (logits) and mean loss on a whole split."""
    model.eval()
    scores, labels, losses = [], [], []
    for batch in loader:
        y = batch["y"].to(device)
        logits = run_model(model, batch, device).float()
        losses.append(criterion(logits, y).item() * len(y))
        scores.append(logits.cpu().numpy())
        labels.append(batch["y"].numpy())
    y = np.concatenate(labels)
    return y, np.concatenate(scores), sum(losses) / len(y)


def train_one_epoch(model, loader, criterion, optimizer, scaler, device, augment, use_amp):
    model.train()
    total, n = 0.0, 0
    for batch in loader:
        if augment is not None:
            batch["mel"] = augment(batch["mel"].to(device))
        y = batch["y"].to(device)
        optimizer.zero_grad(set_to_none=True)
        # Mixed precision: most maths in float16 (faster on GPU), loss scaling avoids underflow.
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = run_model(model, batch, device)
            loss = criterion(logits.float(), y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["mel_cnn", "acoustic_mlp", "fusion"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--groups", nargs="+", default=FEATURE_GROUPS, choices=FEATURE_GROUPS,
                        help="acoustic feature groups to use (ablation)")
    parser.add_argument("--max-epochs", type=int, default=None, help="override for quick tests")
    args = parser.parse_args()

    cfg = load_config()
    t = cfg["train"]
    seed = cfg["seed"] if args.seed is None else args.seed
    max_epochs = args.max_epochs or t["max_epochs"]
    run = run_name(args.model, args.groups, seed, cfg["seed"])
    set_seed(seed)
    device = get_device()
    use_amp = t["mixed_precision"] and device.type == "cuda"

    datasets, rows, scaler_obj, cols = build_datasets(cfg, args.model, args.groups,
                                                      splits=["train", "val"])
    g = torch.Generator().manual_seed(seed)  # reproducible shuffling
    train_loader = DataLoader(datasets["train"], batch_size=t["batch_size"], shuffle=True,
                              num_workers=t["num_workers"], generator=g)
    val_loader = DataLoader(datasets["val"], batch_size=256, shuffle=False,
                            num_workers=t["num_workers"])

    model = build_model(args.model, len(cols) if cols else None, t["dropout"]).to(device)

    # pos_weight = n_bona / n_spoof makes the rarer spoof class count as much as bona-fide.
    y_train = rows["train"]["y"].to_numpy()
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
    # Lower the learning rate when val EER stops improving.
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min",
                                                           factor=t["lr_factor"],
                                                           patience=t["lr_patience"])
    grad_scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    augment = spec_augment(cfg).to(device) if USES_MEL[args.model] else None

    models_dir = cfg["paths"]["models_dir"]
    logs_dir = cfg["paths"]["logs_dir"]
    ckpt_path = models_dir / f"{run}.pt"
    if USES_ACOUSTIC[args.model]:
        save_scaler(scaler_obj, models_dir / f"{run}_scaler.joblib")

    run_config = {"run": run, "model": args.model, "seed": seed, "groups": args.groups,
                  "n_features": len(cols) if cols else None, "feature_columns": cols,
                  "n_parameters": count_parameters(model), "pos_weight": float(pos_weight),
                  "n_train": len(y_train), "n_val": len(rows["val"]), "device": str(device),
                  "max_epochs": max_epochs, "train": t, "mel": cfg["mel"], "audio": cfg["audio"]}
    print(f"Run {run}: {run_config['n_parameters']:,} parameters, pos_weight {pos_weight:.3f}, "
          f"device {device}")

    history, best_eer, best_epoch, bad_epochs = [], np.inf, 0, 0
    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, grad_scaler,
                                     device, augment, use_amp)
        y_val, s_val, val_loss = predict(model, val_loader, criterion, device)
        val_eer, val_thr = compute_eer(y_val, s_val)
        val_auc = roc_auc_score(y_val, s_val)
        val_f1 = f1_score(y_val, (s_val >= val_thr).astype(int), average="macro")
        lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_eer)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_eer": val_eer, "val_auc": val_auc, "val_f1": val_f1, "lr": lr,
                        "time_s": time.perf_counter() - t0})
        pd.DataFrame(history).to_csv(logs_dir / f"{run}_history.csv", index=False)

        improved = val_eer < best_eer
        if improved:  # keep the weights of the best epoch on VALIDATION
            best_eer, best_epoch, bad_epochs = val_eer, epoch, 0
            torch.save({"run": run, "model": args.model, "groups": args.groups,
                        "n_features": run_config["n_features"], "feature_columns": cols,
                        "dropout": t["dropout"], "epoch": epoch, "val_eer": val_eer,
                        "state_dict": model.state_dict()}, ckpt_path)
        else:
            bad_epochs += 1
        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
              f"val EER {val_eer:.4f} | AUC {val_auc:.4f} | lr {lr:.1e} | "
              f"{history[-1]['time_s']:.0f}s {'*' if improved else ''}")
        if bad_epochs >= t["early_stop_patience"]:
            print(f"Early stopping: no val EER improvement for {bad_epochs} epochs")
            break

    run_config.update({"best_epoch": best_epoch, "best_val_eer": best_eer,
                       "epochs_run": len(history),
                       "train_time_min": (time.perf_counter() - start) / 60})
    save_json(run_config, logs_dir / f"{run}_config.json")

    print(f"\n=== S4 summary ({run}) ===")
    print(f"Best epoch {best_epoch} with val EER {best_eer:.4f} "
          f"({len(history)} epochs, {run_config['train_time_min']:.1f} min)")
    print(f"Saved: {rel(ckpt_path, PROJECT_ROOT)}, results/logs/{run}_history.csv, "
          f"results/logs/{run}_config.json")


if __name__ == "__main__":
    main()
