"""Generate high-resolution workflow and model-architecture diagrams.

Run:  python -m src.make_diagrams
Out:  docs/diagrams/workflow_pipeline.{png,svg}
      docs/diagrams/model_architectures.{png,svg}
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.config import PROJECT_ROOT, load_config
from src.utils import rel

# Muted colour palette shared across both diagrams
C_NAVY = "#1E3A5F"
C_SLATE = "#475569"
C_BLUE_BG = "#EFF6FF"
C_BLUE_BD = "#3B82F6"
C_TEAL_BG = "#F0FDFA"
C_TEAL_BD = "#0D9488"
C_AMBER_BG = "#FFFBEB"
C_AMBER_BD = "#D97706"
C_PURPLE_BG = "#F5F3FF"
C_PURPLE_BD = "#7C3AED"
C_GREEN_BG = "#F0FDF4"
C_GREEN_BD = "#16A34A"
C_GRAY_BG = "#F8FAFC"
C_GRAY_BD = "#94A3B8"
C_ROSE_BG = "#FFF1F2"
C_ROSE_BD = "#E11D48"


def draw_box(ax, x, y, w, h, title=None, body="", fc="#FFFFFF", ec="#334155",
             lw=1.4, title_fs=10, body_fs=8.5, pad=0.06, title_color="#0F172A",
             body_color="#1E293B", radius=0.14, header_only=False):
    """Draw a rounded rectangle with an optional bold header and body text."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=2,
    )
    ax.add_patch(box)

    cx = x + w / 2.0
    if title and (body or header_only):
        # Place title near the top of the box and body in the remaining area.
        n_title = title.count("\n") + 1
        top_offset = 0.22 + 0.19 * n_title
        ax.text(cx, y + h - 0.14, title, ha="center", va="top",
                fontsize=title_fs, fontweight="bold", color=title_color,
                linespacing=1.25, zorder=3)
        ax.plot([x + 0.12, x + w - 0.12], [y + h - top_offset - 0.04, y + h - top_offset - 0.04],
                color=ec, linewidth=0.7, alpha=0.45, zorder=3)
        if body:
            body_cy = y + (h - top_offset - 0.06) / 2.0
            ax.text(cx, body_cy, body, ha="center", va="center",
                    fontsize=body_fs, color=body_color, linespacing=1.32, zorder=3)
    elif title:
        ax.text(cx, y + h / 2.0, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color,
                linespacing=1.25, zorder=3)
    else:
        ax.text(cx, y + h / 2.0, body, ha="center", va="center",
                fontsize=body_fs, color=body_color, linespacing=1.28, zorder=3)
    return box


def draw_arrow(ax, p1, p2, color="#334155", lw=1.4, rad=0.0):
    arrow = FancyArrowPatch(
        p1, p2,
        arrowstyle="-|>,head_length=6,head_width=3.6",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, zorder=4,
    )
    ax.add_patch(arrow)


def save_figure(fig, out_dir, stem):
    for ext in ("png", "svg"):
        path = out_dir / f"{stem}.{ext}"
        kwargs = {"bbox_inches": "tight", "facecolor": "white"}
        if ext == "png":
            kwargs["dpi"] = 300
        fig.savefig(path, **kwargs)
    plt.close(fig)


def make_workflow_diagram(out_dir):
    fig, ax = plt.subplots(figsize=(16.5, 9.4))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 9.4)
    ax.axis("off")

    ax.text(8.25, 9.05, "Experimental Workflow: Audio Deepfake Detection Pipeline (S1 – S6)",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color=C_NAVY)
    ax.text(8.25, 8.66, "Dataset: In-the-Wild (Müller et al., 2022)  |  Speaker-Disjoint Evaluation  |  Config: configs/config.yaml",
            ha="center", va="center", fontsize=10, color=C_SLATE)

    # Column 1: Raw Dataset
    draw_box(
        ax, 0.35, 2.75, 2.35, 4.30,
        title="Raw Dataset\n(In-the-Wild)",
        body=(
            "31,779 WAV clips\n"
            "(16 kHz, mono, float32)\n\n"
            "19,963 bona-fide (62.8%)\n"
            "11,816 spoof (37.2%)\n\n"
            "54 speakers (meta.csv)\n"
            "Note: HF card states 58"
        ),
        fc=C_GRAY_BG, ec=C_GRAY_BD, title_fs=10.5, body_fs=8.5,
    )

    # Column 2: S1
    draw_box(
        ax, 3.10, 2.40, 2.75, 5.00,
        title="S1: Manifest & Split\nsrc/make_manifest.py",
        body=(
            "Read WAV header durations\n"
            "Greedy speaker-disjoint split\n"
            "(chosen seed = 440)\n\n"
            "Train: 35 spk | 22,421 (70.6%)\n"
            "Val:   10 spk |  4,625 (14.6%)\n"
            "Test:   9 spk |  4,733 (14.9%)\n\n"
            "Max spoof gap: 4.19 pp\n"
            "0 shared speakers (asserted)"
        ),
        fc=C_BLUE_BG, ec=C_BLUE_BD, title_fs=10, body_fs=8.4,
    )

    # Column 3 (Top): S2 Log-Mel
    draw_box(
        ax, 6.20, 5.00, 3.40, 3.15,
        title="S2: Log-Mel Cache\nsrc/cache_mel.py",
        body=(
            "Fixed 4.0 s (64,000 samples):\n"
            "centre-crop + repeat-pad\n"
            "STFT: n_fft=512, win=400, hop=160\n"
            "80 mel bands (20–8000 Hz, top_db=80)\n"
            "Shape: (N, 80, 401) float16 .npy\n"
            "Per-band mean/std from TRAIN only"
        ),
        fc=C_TEAL_BG, ec=C_TEAL_BD, title_fs=10, body_fs=8.3,
    )

    # Column 3 (Bottom): S3 Acoustic Features
    draw_box(
        ax, 6.20, 1.45, 3.40, 3.25,
        title="S3: Acoustic Features\nsrc/extract_acoustic.py",
        body=(
            "4.0 s centre-crop (no repeat-pad)\n"
            "142 hand-crafted features per clip:\n"
            "• 120 MFCC (20 + Δ + ΔΔ, mean & std)\n"
            "• 12 Formants (Burg F1–F3, B1–B3)\n"
            "• 10 Voice Quality (F0, jitter, shimmer, HNR)\n"
            "TRAIN median impute + StandardScaler"
        ),
        fc=C_AMBER_BG, ec=C_AMBER_BD, title_fs=10, body_fs=8.0,
    )

    # Column 4: S4 Model Training container + sub-cards
    draw_box(
        ax, 10.00, 1.45, 3.30, 6.70,
        title="S4: Model Training\nsrc/train.py",
        body="",
        fc=C_PURPLE_BG, ec=C_PURPLE_BD, title_fs=10.2, header_only=True,
    )

    draw_box(
        ax, 10.18, 6.12, 2.94, 1.15,
        title="Model A: MelCNN (388,577 params)",
        body="Input: S2 Log-Mel\n+ SpecAugment (F=15, T=40)",
        fc="#FFFFFF", ec=C_TEAL_BD, lw=1.2, title_fs=7.5, body_fs=7.8, radius=0.10,
    )
    draw_box(
        ax, 10.18, 4.74, 2.94, 1.15,
        title="Model B: AcousticMLP (70,401 params)",
        body="Input: S3 142 features\n(+ mfcc / fmt / vq ablations)",
        fc="#FFFFFF", ec=C_AMBER_BD, lw=1.2, title_fs=7.5, body_fs=7.8, radius=0.10,
    )
    draw_box(
        ax, 10.18, 3.36, 2.94, 1.15,
        title="Model C: FusionNet (508,387 params)",
        body="Input: S2 + S3 branches\nJoint end-to-end training",
        fc="#FFFFFF", ec=C_PURPLE_BD, lw=1.2, title_fs=7.5, body_fs=7.8, radius=0.10,
    )
    draw_box(
        ax, 10.18, 1.65, 2.94, 1.48,
        body=(
            "Shared Recipe:\n"
            "BCEWithLogits (pos_weight=1.77), AMP\n"
            "AdamW (lr=1e-3, wd=1e-4)\n"
            "Early stop & LR decay on Val EER\n"
            "Repeated on 3 seeds (42, 43, 44)"
        ),
        fc="#FAF5FF", ec=C_PURPLE_BD, lw=1.0, body_fs=7.7, radius=0.10,
    )

    # Column 5 (Top): S5 Evaluation
    draw_box(
        ax, 13.70, 4.95, 2.45, 3.20,
        title="S5: Evaluation\nsrc/evaluate.py",
        body=(
            "Unseen TEST speakers (9)\n"
            "Threshold from VAL EER\n\n"
            "EER, ROC-AUC, DET,\n"
            "F1-macro, Acc, Bal-Acc\n"
            "1,000x Bootstrap 95% CI\n"
            "McNemar & Duration check"
        ),
        fc=C_GREEN_BG, ec=C_GREEN_BD, title_fs=10, body_fs=8.2,
    )

    # Column 5 (Bottom): S6 Explainability
    draw_box(
        ax, 13.70, 1.45, 2.45, 3.15,
        title="S6: Explainability\nsrc/explain.py",
        body=(
            "MelCNN Grad-CAM maps\n"
            "& frequency band profile\n\n"
            "AcousticMLP permutation\n"
            "importance (group & feature)\n\n"
            "Per-speaker Acc & EER"
        ),
        fc=C_ROSE_BG, ec=C_ROSE_BD, title_fs=10, body_fs=8.2,
    )

    # Footer anti-leakage banner
    draw_box(
        ax, 0.35, 0.25, 15.80, 0.85,
        body=(
            "Anti-Leakage Safeguards:  (1) Speaker-disjoint split (0 shared speakers)   |   "
            "(2) Fixed 4.0 s repeat-padding + duration-only sanity check (AUC 0.622, EER 41.75%)\n"
            "(3) Per-band normalization, median imputation, scaling & EER threshold selected strictly on TRAIN/VAL"
        ),
        fc="#F1F5F9", ec="#64748B", lw=1.1, body_fs=8.6, radius=0.10,
    )

    # Arrows
    draw_arrow(ax, (2.76, 4.90), (3.04, 4.90))
    draw_arrow(ax, (5.91, 5.85), (6.14, 6.45))
    draw_arrow(ax, (5.91, 3.95), (6.14, 3.20))

    draw_arrow(ax, (9.66, 6.70), (10.12, 6.70), color=C_TEAL_BD)
    draw_arrow(ax, (9.66, 5.50), (10.12, 4.10), color=C_TEAL_BD)
    draw_arrow(ax, (9.66, 3.90), (10.12, 5.20), color=C_AMBER_BD)
    draw_arrow(ax, (9.66, 2.95), (10.12, 3.78), color=C_AMBER_BD)

    draw_arrow(ax, (13.36, 6.55), (13.64, 6.55), color=C_PURPLE_BD)
    draw_arrow(ax, (13.36, 3.25), (13.64, 3.25), color=C_PURPLE_BD)
    draw_arrow(ax, (14.92, 4.89), (14.92, 4.66), color=C_SLATE)

    save_figure(fig, out_dir, "workflow_pipeline")


def make_architecture_diagram(out_dir):
    fig, ax = plt.subplots(figsize=(16.5, 11.4))
    ax.set_xlim(0, 16.5)
    ax.set_ylim(0, 11.4)
    ax.axis("off")

    ax.text(8.25, 11.02, "Model Architectures: MelCNN, AcousticMLP, and FusionNet",
            ha="center", va="center", fontsize=15.5, fontweight="bold", color=C_NAVY)
    ax.text(8.25, 10.64, "Exact layer specifications, tensor shapes (B = batch size), and trainable parameter counts from src/models.py",
            ha="center", va="center", fontsize=10, color=C_SLATE)

    # Outer column panels
    draw_box(ax, 0.35, 0.35, 4.85, 9.95, fc="#F8FAFC", ec=C_TEAL_BD, lw=1.6, radius=0.16)
    ax.text(2.775, 10.02, "Model A: MelCNN", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#0F766E")
    ax.text(2.775, 9.72, "388,577 trainable parameters", ha="center", va="center",
            fontsize=9, color=C_SLATE)

    draw_box(ax, 5.55, 0.35, 4.55, 9.95, fc="#F8FAFC", ec=C_AMBER_BD, lw=1.6, radius=0.16)
    ax.text(7.825, 10.02, "Model B: AcousticMLP", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#B45309")
    ax.text(7.825, 9.72, "70,401 trainable parameters", ha="center", va="center",
            fontsize=9, color=C_SLATE)

    draw_box(ax, 10.45, 0.35, 5.70, 9.95, fc="#F8FAFC", ec=C_PURPLE_BD, lw=1.6, radius=0.16)
    ax.text(13.30, 10.02, "Model C: FusionNet (End-to-End)", ha="center", va="center",
            fontsize=12, fontweight="bold", color="#6D28D9")
    ax.text(13.30, 9.72, "508,387 trainable parameters (388,577 + 70,401 + 49,409)", ha="center", va="center",
            fontsize=9, color=C_SLATE)

    # ---------------- Panel A: MelCNN ----------------
    cnn_layers = [
        (8.50, 0.85, "Input: Log-Mel Spectrogram", "(B, 1, 80, 401) | SpecAugment (F=15, T=40) in train", C_GRAY_BG, C_GRAY_BD),
        (7.25, 0.85, "Conv Block 1", "Conv2d(1→32, 3×3, p=1) + BN2d + ReLU + MaxPool2d(2)\nOutput: (B, 32, 40, 200)", C_TEAL_BG, C_TEAL_BD),
        (6.00, 0.85, "Conv Block 2", "Conv2d(32→64, 3×3, p=1) + BN2d + ReLU + MaxPool2d(2)\nOutput: (B, 64, 20, 100)", C_TEAL_BG, C_TEAL_BD),
        (4.75, 0.85, "Conv Block 3", "Conv2d(64→128, 3×3, p=1) + BN2d + ReLU + MaxPool2d(2)\nOutput: (B, 128, 10, 50)", C_TEAL_BG, C_TEAL_BD),
        (3.40, 0.95, "Conv Block 4 (Grad-CAM target)", "Conv2d(128→256, 3×3, p=1) + BN2d + ReLU [256×10×50]\n+ MaxPool2d(2)  →  Output: (B, 256, 5, 25)", "#CCFBF1", "#0F766E"),
        (2.15, 0.85, "Global Average Pooling", "AdaptiveAvgPool2d(1×1) + Flatten\nEmbedding z_cnn: (B, 256)", "#E0F2FE", C_BLUE_BD),
        (0.85, 0.85, "Classification Head", "Dropout(0.3) → Linear(256 → 1)\nOutput: Spoof Logit (B,)", "#EFF6FF", C_NAVY),
    ]
    for idx, (y, h, title, body, fc, ec) in enumerate(cnn_layers):
        draw_box(ax, 0.60, y, 4.35, h, title=title, body=body, fc=fc, ec=ec,
                 lw=1.3, title_fs=8.8, body_fs=7.7, radius=0.10)
        if idx > 0:
            prev_y = cnn_layers[idx - 1][0]
            draw_arrow(ax, (2.775, prev_y - 0.06), (2.775, y + h + 0.06), color="#0F766E")

    # ---------------- Panel B: AcousticMLP ----------------
    mlp_layers = [
        (8.15, 1.15, "Input: Acoustic Feature Vector", "Shape: (B, 142)\n[120 MFCC+Δ+ΔΔ | 12 Formants | 10 VQ]\nMedian-imputed & z-standardized", C_GRAY_BG, C_GRAY_BD),
        (6.05, 1.25, "Hidden Layer 1", "Linear(142 → 256) + BatchNorm1d(256)\n+ ReLU + Dropout(0.3)\nOutput: (B, 256)", C_AMBER_BG, C_AMBER_BD),
        (3.95, 1.25, "Hidden Layer 2", "Linear(256 → 128) + BatchNorm1d(128)\n+ ReLU + Dropout(0.3)\nEmbedding z_mlp: (B, 128)", C_AMBER_BG, C_AMBER_BD),
        (1.85, 1.15, "Classification Head", "Linear(128 → 1)\nOutput: Spoof Logit (B,)", "#EFF6FF", C_NAVY),
    ]
    for idx, (y, h, title, body, fc, ec) in enumerate(mlp_layers):
        draw_box(ax, 5.82, y, 4.01, h, title=title, body=body, fc=fc, ec=ec,
                 lw=1.3, title_fs=9.0, body_fs=8.0, radius=0.10)
        if idx > 0:
            prev_y = mlp_layers[idx - 1][0]
            draw_arrow(ax, (7.825, prev_y - 0.06), (7.825, y + h + 0.06), color="#B45309")

    # ---------------- Panel C: FusionNet ----------------
    # Left sub-branch (CNN)
    draw_box(ax, 10.70, 8.35, 2.45, 0.95,
             title="Log-Mel Input", body="(B, 1, 80, 401)\n(+ SpecAugment)",
             fc=C_GRAY_BG, ec=C_GRAY_BD, lw=1.2, title_fs=8.8, body_fs=7.9, radius=0.10)
    draw_box(ax, 10.70, 6.45, 2.45, 1.35,
             title="CNN Branch", body="MelCNN.embed:\n4 Conv Blocks\n+ AdaptiveAvgPool\n(388,320 params)",
             fc=C_TEAL_BG, ec=C_TEAL_BD, lw=1.2, title_fs=8.8, body_fs=7.9, radius=0.10)
    draw_box(ax, 10.70, 5.25, 2.45, 0.72,
             body="Embedding z_cnn\n(B, 256)",
             fc="#E0F2FE", ec=C_BLUE_BD, lw=1.2, body_fs=8.2, radius=0.10)

    # Right sub-branch (MLP)
    draw_box(ax, 13.45, 8.35, 2.45, 0.95,
             title="Acoustic Input", body="(B, 142)\n[MFCC + Fmt + VQ]",
             fc=C_GRAY_BG, ec=C_GRAY_BD, lw=1.2, title_fs=8.8, body_fs=7.9, radius=0.10)
    draw_box(ax, 13.45, 6.45, 2.45, 1.35,
             title="MLP Branch", body="AcousticMLP.embed:\nLinear(142→256→128)\n+ BN1d + ReLU + Drop\n(70,272 params)",
             fc=C_AMBER_BG, ec=C_AMBER_BD, lw=1.2, title_fs=8.8, body_fs=7.9, radius=0.10)
    draw_box(ax, 13.45, 5.25, 2.45, 0.72,
             body="Embedding z_mlp\n(B, 128)",
             fc="#FEF3C7", ec=C_AMBER_BD, lw=1.2, body_fs=8.2, radius=0.10)

    # Merge + Fusion head
    draw_box(ax, 10.95, 3.85, 4.70, 0.90,
             title="Concatenation", body="torch.cat([z_cnn, z_mlp], dim=1)  →  (B, 384)",
             fc=C_PURPLE_BG, ec=C_PURPLE_BD, lw=1.3, title_fs=9.0, body_fs=8.2, radius=0.10)
    draw_box(ax, 10.95, 2.40, 4.70, 1.00,
             title="Fusion Hidden Layer", body="Linear(384 → 128) + ReLU + Dropout(0.3)\nOutput: (B, 128)",
             fc=C_PURPLE_BG, ec=C_PURPLE_BD, lw=1.3, title_fs=9.0, body_fs=8.2, radius=0.10)
    draw_box(ax, 10.95, 0.95, 4.70, 1.00,
             title="Classification Head", body="Linear(128 → 1)\nOutput: Spoof Logit (B,)",
             fc="#EFF6FF", ec=C_NAVY, lw=1.3, title_fs=9.0, body_fs=8.2, radius=0.10)

    ax.text(13.30, 0.56, "Both branches trained jointly from scratch (49,409 fusion-head params)",
            ha="center", va="center", fontsize=8.1, style="italic", color=C_SLATE)

    # Arrows for Panel C
    draw_arrow(ax, (11.925, 8.29), (11.925, 7.86), color=C_TEAL_BD)
    draw_arrow(ax, (11.925, 6.39), (11.925, 6.03), color=C_TEAL_BD)
    draw_arrow(ax, (14.675, 8.29), (14.675, 7.86), color=C_AMBER_BD)
    draw_arrow(ax, (14.675, 6.39), (14.675, 6.03), color=C_AMBER_BD)

    draw_arrow(ax, (11.925, 5.19), (12.60, 4.81), color=C_PURPLE_BD)
    draw_arrow(ax, (14.675, 5.19), (14.00, 4.81), color=C_PURPLE_BD)
    draw_arrow(ax, (13.30, 3.79), (13.30, 3.46), color=C_PURPLE_BD)
    draw_arrow(ax, (13.30, 2.34), (13.30, 2.01), color=C_NAVY)

    save_figure(fig, out_dir, "model_architectures")


def main():
    _ = load_config()
    out_dir = PROJECT_ROOT / "docs" / "diagrams"
    out_dir.mkdir(parents=True, exist_ok=True)
    make_workflow_diagram(out_dir)
    make_architecture_diagram(out_dir)
    print(f"Saved diagrams to {rel(out_dir, PROJECT_ROOT)}/:")
    for name in ("workflow_pipeline.png", "workflow_pipeline.svg",
                 "model_architectures.png", "model_architectures.svg"):
        p = out_dir / name
        print(f"  {p.name} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
