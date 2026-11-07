"""Chronological CSV loading and training-only standardization."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def read_csv(path, date_column="date", columns=None):
    frame = pd.read_csv(Path(path))
    if date_column not in frame:
        raise ValueError(f"CSV must contain the timestamp column {date_column!r}")
    dates = pd.to_datetime(frame[date_column], errors="raise")
    if dates.isna().any() or not dates.is_monotonic_increasing or dates.duplicated().any():
        raise ValueError("Timestamps must be valid, strictly increasing, and unique")
    if columns is None:
        columns = [name for name in frame.columns if name != date_column]
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Provide at least one distinct numeric feature column")
    if date_column in columns:
        raise ValueError("The timestamp column cannot be used as a numeric feature")
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"CSV is missing feature columns: {sorted(missing)}")
    values = frame.loc[:, columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Input features must be finite; handle missing values before training")
    return values, dates, list(columns)


def split_ends(length, split, train_ratio=0.7, test_ratio=0.2):
    if split in ("etth", "ettm"):
        scale = 4 if split == "ettm" else 1
        unit = 30 * 24 * scale
        ends = [12 * unit, 16 * unit, 20 * unit]
        if length < ends[-1]:
            raise ValueError(f"{split} requires at least {ends[-1]} rows")
        return ends
    if split != "custom":
        raise ValueError("split must be custom, etth, or ettm")
    if not (0 < train_ratio < 1 and 0 < test_ratio < 1 and train_ratio + test_ratio < 1):
        raise ValueError("Train/test ratios must be positive and sum to less than 1")
    return [int(length * train_ratio), length - int(length * test_ratio), length]


def fit_scaler(values, train_end):
    scaler = StandardScaler().fit(values[:train_end])
    state = {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    return transform(values, state), state


def transform(values, state):
    return ((values - np.asarray(state["mean"])) / np.asarray(state["scale"])).astype(np.float32)


def inverse_transform(values, state):
    return values * np.asarray(state["scale"]) + np.asarray(state["mean"])


class ForecastDataset(Dataset):
    """Sliding windows whose prediction targets stay entirely within a split."""

    def __init__(self, values, hours, seq_len, pred_len, target_start, target_end):
        self.values = values
        self.hours = np.asarray(hours, dtype=np.int64)
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.target_start = max(target_start, seq_len)
        self.target_end = target_end
        self.length = target_end - self.target_start - pred_len + 1
        if self.length < 1:
            raise ValueError("A split is too short for seq_len/pred_len; adjust the data or lengths")

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if not 0 <= index < self.length:
            raise IndexError(index)
        origin = self.target_start + index
        return (self.values[origin - self.seq_len:origin],
                self.values[origin:origin + self.pred_len], self.hours[origin])


def make_datasets(values, dates, config, ends):
    train_end, val_end, test_end = ends
    hours = dates.dt.hour.to_numpy()
    boundaries = ((config.seq_len, train_end), (train_end, val_end), (val_end, test_end))
    return tuple(ForecastDataset(values, hours, config.seq_len, config.pred_len, start, end)
                 for start, end in boundaries)
