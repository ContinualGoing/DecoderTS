"""Train a single complete DecoderTS model and evaluate its best checkpoint."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from decoderts import DecoderTS, ModelConfig
from decoderts.data import fit_scaler, make_datasets, read_csv, split_ends
from decoderts.runtime import ForecastLoss, choose_device, evaluate, load_checkpoint, seed_everything, seed_worker


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="CSV with a timestamp and numeric columns")
    parser.add_argument("--date-column", default="date")
    parser.add_argument("--columns", nargs="+", help="Feature names in the desired order; default: all numeric columns")
    parser.add_argument("--split", choices=("custom", "etth", "ettm"), default="custom")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--test-ratio", type=float, default=0.2)
    parser.add_argument("--seq-len", type=int, default=96)
    parser.add_argument("--pred-len", type=int, default=96)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--e-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--moving-avg", type=int, default=49)
    parser.add_argument("--ot-eps", type=float, default=0.1)
    parser.add_argument("--ot-iters", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    parser.add_argument("--output", default="runs/decoderts", help="A new or empty output directory")
    args = parser.parse_args()
    for name in ("batch_size", "epochs", "patience"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.num_workers < 0 or not args.learning_rate > 0 or not args.weight_decay >= 0:
        parser.error("Invalid worker count, learning rate, or weight decay")
    return args


def main():
    args = parse_args()
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Output directory is not empty: {output}; choose a new --output")
    seed_everything(args.seed)
    device = choose_device(args.device)
    raw, dates, columns = read_csv(args.data, args.date_column, args.columns)
    config = ModelConfig(
        seq_len=args.seq_len, pred_len=args.pred_len, enc_in=len(columns),
        d_model=args.d_model, e_layers=args.e_layers, drop_out=args.dropout,
        moving_avg=args.moving_avg, ot_eps=args.ot_eps, ot_iters=args.ot_iters,
    )
    ends = split_ends(len(raw), args.split, args.train_ratio, args.test_ratio)
    values, scaler = fit_scaler(raw, ends[0])
    train_set, val_set, test_set = make_datasets(values, dates, config, ends)
    if len(train_set) < args.batch_size:
        raise ValueError("Training uses drop_last=True; reduce --batch-size for this dataset")
    generator = torch.Generator().manual_seed(args.seed)
    common = dict(batch_size=args.batch_size, num_workers=args.num_workers,
                  pin_memory=device.type == "cuda", worker_init_fn=seed_worker)
    train_loader = DataLoader(train_set, shuffle=True, drop_last=True, generator=generator, **common)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_set, shuffle=False, drop_last=False, **common)
    model = DecoderTS(config).to(device)
    criterion = ForecastLoss(config.pred_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    data_state = {
        "columns": columns, "date_column": args.date_column, "scaler": scaler,
        "split_ends": ends, "rows": len(raw),
        "sha256": hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
    }
    checkpoint = output / "checkpoint.pt"
    best, stale = float("inf"), 0
    print(f"Device: {device}; variables: {len(columns)}; windows: {len(train_set)}/{len(val_set)}/{len(test_set)}")
    for epoch in range(1, args.epochs + 1):
        # Equivalent to the original type3 schedule, applied at epoch start.
        lr = args.learning_rate * (0.9 ** max(0, epoch - 4))
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        total, batches = 0.0, 0
        for x, y, hour in train_loader:
            x, y, hour = x.to(device), y.to(device), hour.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x, hour), y)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss; inspect data or lower --learning-rate")
            loss.backward()
            optimizer.step()
            total += loss.item()
            batches += 1
        validation = evaluate(model, val_loader, device, criterion)
        record = {"epoch": epoch, "learning_rate": lr, "train_loss": total / batches,
                  "validation": validation}
        print(json.dumps(record))
        with (output / "history.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        if validation["weighted_mae"] < best:
            best, stale = validation["weighted_mae"], 0
            torch.save({
                "format_version": 1, "model_config": asdict(config),
                "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
                "data": data_state, "training_config": vars(args),
                "epoch": epoch, "validation": validation,
            }, checkpoint)
        else:
            stale += 1
            if stale >= args.patience:
                break
    best_model, saved = load_checkpoint(checkpoint, device)
    result = {"best_epoch": saved["epoch"], "metric_space": "training-standardized",
              "batch_size": args.batch_size, "test": evaluate(best_model, test_loader, device, criterion)}
    (output / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved model: {checkpoint}")


if __name__ == "__main__":
    main()
