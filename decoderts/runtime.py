"""Utilities for one training run and checkpoint-based inference."""
import math
import random

import numpy as np
import torch
from torch import nn

from .model import DecoderTS, ModelConfig


def choose_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_worker_id):
    seed = torch.initial_seed() % (2 ** 32)
    random.seed(seed)
    np.random.seed(seed)


class ForecastLoss(nn.Module):
    """The original arctangent-weighted MAE forecasting objective."""

    def __init__(self, pred_len):
        super().__init__()
        ratios = [-math.atan(i + 1) + math.pi / 4 + 1 for i in range(pred_len)]
        self.register_buffer("weights", torch.tensor(ratios, dtype=torch.float64).view(1, -1, 1))

    def forward(self, prediction, target):
        return nn.functional.l1_loss(prediction * self.weights, target * self.weights)


@torch.no_grad()
def evaluate(model, loader, device, criterion):
    model.eval()
    absolute, squared, weighted, count = 0.0, 0.0, 0.0, 0
    for x, y, hour in loader:
        x, y, hour = x.to(device), y.to(device), hour.to(device)
        prediction = model(x, hour)
        error = (prediction - y).double()
        absolute += error.abs().sum().item()
        squared += error.square().sum().item()
        weighted += criterion(prediction, y).item() * y.numel()
        count += y.numel()
    if not count:
        raise ValueError("Evaluation loader contains no samples")
    scores = {"mse": squared / count, "mae": absolute / count, "weighted_mae": weighted / count}
    if not all(math.isfinite(v) for v in scores.values()):
        raise RuntimeError("Non-finite evaluation metrics; check the data and optimization settings")
    return scores


def load_checkpoint(path, device):
    # Tensor/primitive-only checkpoints avoid unrestricted pickle deserialization.
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format; use a checkpoint saved by train.py")
    config = ModelConfig(**saved["model_config"])
    model = DecoderTS(config)
    model.load_state_dict(saved["model_state"], strict=True)
    model.to(device).eval()
    return model, saved
