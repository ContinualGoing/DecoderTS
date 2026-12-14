"""DecoderTS training, evaluation and hyperparameter search."""
import argparse
import copy
import itertools
import json
import os
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parent

# Only the original search command uses this grid.
SEARCH_SPACE = {
    "learning_rate": [0.01],
    "batch_size": [128],
    "e_layers": [2],
    "d_model": [128],
    "drop_out": [0.1],
    "lradj": ["type3"],
}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--model", choices=["DecoderTS"], default="DecoderTS")
    p.add_argument("--model_id", help="Defaults to the dataset, horizon and experiment name")
    p.add_argument("--is_training", type=int, choices=[0, 1], help=(
        "Legacy CLI: 0 tests a checkpoint, 1 runs the search grid when no model "
        "dimensions are supplied. Dataset scripts supply a fixed configuration."
    ))
    p.add_argument("--data", required=True)
    p.add_argument("--data_path")
    p.add_argument("--root_path")
    p.add_argument("--checkpoints")
    p.add_argument("--ma_type")
    p.add_argument("--features", default="M")
    p.add_argument("--target", default="OT")
    p.add_argument("--embed", default="timeF")
    p.add_argument("--freq", default="h")
    p.add_argument("--seq_len", type=int, default=96)
    p.add_argument("--label_len", type=int, default=48)
    p.add_argument("--pred_len", type=int, default=96)
    p.add_argument("--enc_in", type=int, default=7)
    p.add_argument("--train_epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch_size", type=int)
    p.add_argument("--learning_rate", type=float)
    p.add_argument("--lradj")
    p.add_argument("--e_layers", type=int)
    p.add_argument("--d_model", type=int)
    p.add_argument("--drop_out", type=float)
    p.add_argument("--num_workers", type=int, default=10)
    p.add_argument("--seed", type=int, default=2021)
    p.add_argument("--des")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Print arguments only")
    mode.add_argument("--check", action="store_true", help="Check the data and model without training")
    # Additional options accepted by existing commands.
    p.add_argument('--train_only', type=bool, required=False, default=False, help='perform training on full input dataset without validation and testing')
    p.add_argument('--patch_len', type=int, default=16, help='patch length')
    p.add_argument('--stride', type=int, default=8, help='stride')
    p.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    p.add_argument('--alpha', type=float, default=0.3, help='alpha')
    p.add_argument('--beta', type=float, default=0.3, help='beta')
    p.add_argument('--itr', type=int, default=1, help='experiments times')
    p.add_argument('--loss', type=str, default='mse', help='loss function')
    p.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)
    p.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
    p.add_argument('--weight_decay', type=float, default=1e-5)
    p.add_argument('--use_gpu', type=int, default=1, help='use gpu (1/0)')
    p.add_argument('--gpu', type=int, default=0, help='gpu')
    p.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    p.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')
    p.add_argument('--test_flop', action='store_true', default=False, help='See utils/tools for usage')
    p.add_argument('--hour_length', type=int, default=24, help='embedding length of hour index')
    p.add_argument('--day_length', type=int, default=7, help='embedding length of day index')
    p.add_argument('--layers', type=float, default=2)
    p.add_argument('--use_hour_index', type=int, default=1, help='1: use hour_index or 0: no use')
    p.add_argument('--use_day_index', type=int, default=0, help='1: use day_index or 0: no use')
    p.add_argument('--channel_independence', type=int, default=0, help='1: use day_index or 0: no use')

    args = p.parse_args(argv)
    if args.num_workers < 0 or args.train_epochs <= 0:
        p.error("num_workers must be nonnegative and train_epochs must be positive")
    model_args = (args.e_layers, args.d_model, args.drop_out)
    args.search = args.is_training == 1 and all(v is None for v in model_args)
    if args.search or args.is_training == 0:
        if not args.model_id:
            p.error("Legacy search and evaluation require --model_id")
        args.data_path = args.data_path or "ETTh1.csv"
        args.root_path = args.root_path or "./dataset"
        args.checkpoints = args.checkpoints or "./checkpoints/"
        args.ma_type = args.ma_type or "ema"
        args.des = args.des or "test"
        if args.check:
            p.error("--check requires a fixed training configuration")
        for field in ("e_layers", "d_model", "drop_out"):
            if getattr(args, field) is None:
                setattr(args, field, SEARCH_SPACE[field][0])
        # Evaluation targets a search checkpoint, so unset optimization
        # fields take the search values to rebuild its setting name.
        for field in ("learning_rate", "batch_size", "lradj"):
            if getattr(args, field) is None:
                setattr(args, field, SEARCH_SPACE[field][0])
        return args

    args.learning_rate = 0.0001 if args.learning_rate is None else args.learning_rate
    args.batch_size = 32 if args.batch_size is None else args.batch_size
    args.lradj = "type1" if args.lradj is None else args.lradj
    if not args.data_path or any(v is None for v in model_args):
        p.error("A fixed run requires --data_path, --e_layers, --d_model and --drop_out")
    args.root_path = str(Path(args.root_path or ROOT / "dataset").expanduser().resolve())
    args.checkpoints = str(Path(args.checkpoints or ROOT / "checkpoints" / "kaileot").expanduser().resolve())
    args.ma_type = args.ma_type or "kaileot"
    args.des = args.des or "Exp"
    args.model_id = args.model_id or f"{Path(args.data_path).stem}_{args.pred_len}_{args.ma_type}"
    return args


def hyperparameter_search(base_args, experiment):
    """Run the legacy parameter grid without modifying the caller's configuration."""
    import torch

    keys = list(SEARCH_SPACE)
    combinations = list(itertools.product(*SEARCH_SPACE.values()))
    print(f"[Info] Total combinations to run: {len(combinations)}")
    best_mse, best_mae, best_params = float("inf"), float("inf"), {}
    for i, values in enumerate(combinations, 1):
        config = copy.deepcopy(base_args)
        params = dict(zip(keys, values))
        vars(config).update(params)
        suffix = "".join(f"_{key}{value}" for key, value in params.items())
        setting = (f"{config.model_id}_{config.model}_{config.data}_ft{config.features}"
                   f"_sl{config.seq_len}_ll{config.label_len}_pl{config.pred_len}_{config.des}{suffix}")
        print(f">>> Run {i}/{len(combinations)}: " +
              ", ".join(f"{key}={value}" for key, value in params.items()) + ", <<<")
        try:
            exp = experiment(config)
            print(f">>>>>>> Start Training : {setting} >>>>>>>>>>>>>>>>>>>>>>>>>>")
            exp.train(setting)
            print(f">>>>>>> Start Testing : {setting} >>>>>>>>>>>>>>>>>>>>>>>>>>")
            mse, mae = exp.test(setting)
            print(f"Result -> MSE: {mse:.6f}, MAE: {mae:.6f}")
            if mse < best_mse:
                best_mse, best_mae, best_params = mse, mae, params
                print("*** New Best Found! ***")
        except Exception as exc:
            print(f"Error occurred: {exc}")
        torch.cuda.empty_cache()
    if not best_params:
        raise RuntimeError("No search trial completed successfully")
    print("Search Completed!")
    print(f"Best Params: {best_params}")
    print(f"Best MSE: {best_mse}")
    print(f"Best MAE: {best_mae}")
    return best_params


def execute(args):
    if args.dry_run:
        print(json.dumps(vars(args), sort_keys=True))
        return
    source = Path(args.root_path) / args.data_path
    if not args.search and args.is_training != 0 and not source.is_file():
        raise FileNotFoundError(f"{source} missing. Set DATA_ROOT to the CSV directory.")
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    from exp.exp_main import Exp_Main

    class FixedExperiment(Exp_Main):
        def _get_data(self, flag):
            dataset, loader = super()._get_data(flag)
            # Exchange 720 has only 41 validation windows for batch size 256.
            # Preserve the training batch size and retain the only validation batch.
            if flag == "val" and 0 < len(dataset) < self.args.batch_size:
                loader = DataLoader(dataset, batch_size=self.args.batch_size, shuffle=False,
                                    num_workers=self.args.num_workers, drop_last=False)
                print(f"Validation: keeping all {len(dataset)} windows in one short batch.")
            if len(loader) == 0:
                raise ValueError(f"{flag}: no batches available for {source.name}")
            if dataset.data_x.shape[1] != self.args.enc_in:
                raise ValueError(f"{source.name}: expected {self.args.enc_in} variables, "
                                 f"got {dataset.data_x.shape[1]}")
            return dataset, loader

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.use_gpu = args.use_gpu and torch.cuda.is_available()
    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(" ", "")
        args.device_ids = [int(device) for device in args.devices.split(",")]
        args.gpu = args.device_ids[0]
    if args.search:
        return hyperparameter_search(args, Exp_Main)
    if args.is_training == 0:
        # Rebuild the search run's setting name so its checkpoint is found.
        suffix = (f"_learning_rate{args.learning_rate}_batch_size{args.batch_size}"
                  f"_e_layers{args.e_layers}_d_model{args.d_model}"
                  f"_drop_out{args.drop_out}_lradj{args.lradj}")
        setting = (f"{args.model_id}_{args.model}_{args.data}_ft{args.features}"
                   f"_sl{args.seq_len}_ll{args.label_len}_pl{args.pred_len}_{args.des}{suffix}")
        return Exp_Main(args).test(setting, test=1)

    setting = (f"{args.model_id}_{args.model}_sl{args.seq_len}_pl{args.pred_len}"
               f"_lr{args.learning_rate}_bs{args.batch_size}_el{args.e_layers}"
               f"_dm{args.d_model}_do{args.drop_out}_{args.lradj}")
    print(setting)
    exp = FixedExperiment(args)
    if args.check:
        from torch.utils.data import default_collate
        exp.model.eval()
        counts = {}
        for split in ("train", "val", "test"):
            dataset, loader = exp._get_data(split)
            counts[split] = len(dataset)
            if not np.isfinite(dataset.data_x).all():
                raise ValueError(f"Non-finite data in {source.name}, split={split}")
            batch = default_collate([dataset[0], dataset[len(dataset) - 1]])
            x, _, _, _, hour, day = batch
            with torch.no_grad():
                y = exp.model(x.float().to(exp.device), hour.to(exp.device), day.to(exp.device))
            if tuple(y.shape) != (2, args.pred_len, args.enc_in) or not torch.isfinite(y).all():
                raise ValueError(f"Invalid forward pass for {source.name}, split={split}")
        print("CHECK OK", args.model_id, counts)
        return
    run_dir = Path(args.checkpoints) / setting
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2), encoding="utf8")
    os.chdir(ROOT)
    exp.train(setting)
    mse, mae = exp.test(setting)
    print(f"Result -> MSE: {mse:.6f}, MAE: {mae:.6f}")


if __name__ == "__main__":
    execute(parse_args())
