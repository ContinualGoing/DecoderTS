"""Forecast the next horizon from a CSV history using a saved DecoderTS model."""
import argparse
from pathlib import Path

import pandas as pd
import torch

from decoderts.data import inverse_transform, read_csv, transform
from decoderts.runtime import choose_device, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="History CSV with the training feature names")
    parser.add_argument("--freq", help="Sampling interval, e.g. 10min, 15min, h, D; inferred if omitted")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default="runs/forecast.csv")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new --output")
    device = choose_device(args.device)
    model, saved = load_checkpoint(args.checkpoint, device)
    data_state = saved["data"]
    raw, dates, columns = read_csv(args.data, data_state["date_column"], data_state["columns"])
    if len(raw) < model.config.seq_len:
        raise ValueError(f"History must contain at least {model.config.seq_len} rows")
    frequency = args.freq or (pd.infer_freq(dates) if len(dates) >= 3 else None)
    if frequency is None:
        raise ValueError("Could not infer a regular interval; provide --freq explicitly")
    offset = pd.tseries.frequencies.to_offset(frequency)
    if dates.iloc[-1] + offset <= dates.iloc[-1]:
        raise ValueError("--freq must advance the timestamp")
    future = pd.date_range(start=dates.iloc[-1] + offset, periods=model.config.pred_len, freq=offset)
    history = transform(raw[-model.config.seq_len:], data_state["scaler"])
    x = torch.from_numpy(history).unsqueeze(0).to(device)
    hour = torch.tensor([future[0].hour], dtype=torch.long, device=device)
    with torch.no_grad():
        prediction = model(x, hour).squeeze(0).cpu().numpy()
    prediction = inverse_transform(prediction, data_state["scaler"])
    frame = pd.DataFrame(prediction, columns=columns)
    frame.insert(0, data_state["date_column"], future)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)
    print(f"Saved {len(frame)} forecast steps in original data units to {output}")


if __name__ == "__main__":
    main()
