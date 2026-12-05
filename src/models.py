"""The three models: MelCNN (baseline), AcousticMLP and FusionNet.

Every model outputs ONE logit per clip: > threshold means "spoof".
"""
import torch
from torch import nn


def conv_block(c_in, c_out):
    # 3x3 conv finds local time-frequency patterns, BatchNorm stabilises training,
    # MaxPool halves the resolution so deeper layers see larger regions.
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class MelCNN(nn.Module):
    """Model A: reads the log-mel spectrogram (1 x 80 x 401) like an image."""

    out_dim = 256

    def __init__(self, dropout=0.3):
        super().__init__()
        self.blocks = nn.Sequential(conv_block(1, 32), conv_block(32, 64),
                                    conv_block(64, 128), conv_block(128, 256))
        # Global average pooling: one number per filter, independent of where
        # in time/frequency the pattern appeared.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(self.out_dim, 1)

    def embed(self, mel):
        return self.pool(self.blocks(mel)).flatten(1)  # (B, 256)

    def forward(self, mel):
        return self.head(self.dropout(self.embed(mel))).squeeze(1)


class AcousticMLP(nn.Module):
    """Model B: small MLP on the 142 hand-crafted acoustic features."""

    out_dim = 128

    def __init__(self, n_features, dropout=0.3):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_features, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
        )
        self.head = nn.Linear(self.out_dim, 1)

    def embed(self, x):
        return self.body(x)  # (B, 128)

    def forward(self, x):
        return self.head(self.embed(x)).squeeze(1)


class FusionNet(nn.Module):
    """Model C: CNN branch (256) + MLP branch (128) -> concat (384) -> classifier.

    Both branches are trained together (end-to-end) from scratch.
    """

    def __init__(self, n_features, dropout=0.3):
        super().__init__()
        self.cnn = MelCNN(dropout)
        self.mlp = AcousticMLP(n_features, dropout)
        self.head = nn.Sequential(
            nn.Linear(MelCNN.out_dim + AcousticMLP.out_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def forward(self, mel, x):
        z = torch.cat([self.cnn.embed(mel), self.mlp.embed(x)], dim=1)
        return self.head(z).squeeze(1)


def build_model(name, n_features=None, dropout=0.3):
    if name == "mel_cnn":
        return MelCNN(dropout)
    if name == "acoustic_mlp":
        return AcousticMLP(n_features, dropout)
    if name == "fusion":
        return FusionNet(n_features, dropout)
    raise ValueError(f"Unknown model {name}")


def run_model(model, batch, device):
    """Feed a batch dict to any of the three models."""
    if isinstance(model, FusionNet):
        return model(batch["mel"].to(device), batch["acoustic"].to(device))
    if isinstance(model, MelCNN):
        return model(batch["mel"].to(device))
    return model(batch["acoustic"].to(device))


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
