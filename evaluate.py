"""Evaluate a saved DecoderTS checkpoint on its original chronological test split."""
import argparse
import hashlib
import json
from pathlib import Path

from torch.utils.data import DataLoader

from decoderts.data import make_datasets, read_csv, transform
from decoderts.runtime import ForecastLoss, choose_device, evaluate, load_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="The same CSV used for training")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    device = choose_device(args.device)
    model, saved = load_checkpoint(args.checkpoint, device)
    state = saved["data"]
    if hashlib.sha256(Path(args.data).read_bytes()).hexdigest() != state["sha256"]:
        raise ValueError("CSV differs from the training dataset; use predict.py for a new history")
    raw, dates, _ = read_csv(args.data, state["date_column"], state["columns"])
    values = transform(raw, state["scaler"])
    _, _, test_set = make_datasets(values, dates, model.config, state["split_ends"])
    batch_size = saved["training_config"]["batch_size"]
    loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, drop_last=False,
                        num_workers=args.num_workers)
    scores = evaluate(model, loader, device, ForecastLoss(model.config.pred_len).to(device))
    print(json.dumps({"metric_space": "training-standardized", "batch_size": batch_size,
                      "test": scores}, indent=2))


if __name__ == "__main__":
    main()
