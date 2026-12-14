# DecoderTS

PyTorch implementation of **Beyond Linear Decoders: Dynamic Expert-Coupled Optimal Decoding for Time Series Forecasting**.

This repository contains the model code and its training and evaluation pipeline. **No datasets and no pretrained model weights are distributed**, so there is no ready-to-run inference: prepare data, train a model, and only then evaluate the checkpoint your training run saved. Generated experiment artifacts are likewise not included.

## Installation

Use Python 3.10 or newer in a virtual environment:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For GPU execution, install the appropriate PyTorch build for your platform from the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). CUDA is used automatically when available; pass `--use_gpu 0` to force CPU execution.

## Data preparation

Place CSV files in `./dataset/`. Each CSV contains a `date` column followed by one or more numeric feature columns:

```csv
date,variable_1,variable_2
2020-01-01 00:00:00,1.2,3.4
2020-01-01 01:00:00,1.3,3.6
2020-01-01 02:00:00,1.1,3.5
```

The `--data` argument selects the dataset loader: `ETTh1`, `ETTh2`, `ETTm1`, `ETTm2`, `Weather`, `Solar`, `PEMS`, `GLA`, or `custom`. ETT datasets use the conventional first 12/4/4-month train/validation/test split; `custom` uses a chronological 70%/10%/20% split. Standardization statistics are fitted on the training split only. `--features` selects the forecasting task (`M`: multivariate to multivariate, `S`: univariate to univariate, `MS`: multivariate to univariate), and `--target` names the target column for `S`/`MS`. Set `--enc_in` to the number of input variables.

## Training

### Dataset scripts

The `scripts/` directory contains one script per dataset with the selected hyperparameters for each forecast horizon. Train and test ETTh1 at horizon 96:

```bash
bash scripts/ETTh1.sh 96
```

Omit the horizon to run every listed horizon in sequence. Before a full run, `--dry-run` prints the resolved arguments without loading data, and `--check` verifies the data splits and a model forward pass without training:

```bash
bash scripts/ETTh1.sh 96 --dry-run
bash scripts/ETTh1.sh 96 --check
```

Scripts read CSVs from `./dataset/` by default; set `DATA_ROOT` to the CSV directory when the data lives elsewhere. `PYTHON` selects the interpreter, `NUM_WORKERS` the data-loading workers, and `TRAIN_EPOCHS` overrides the epoch cap for a quick trial, for example `TRAIN_EPOCHS=1 NUM_WORKERS=0 bash scripts/ETTh1.sh 96`. See [scripts/README.md](scripts/README.md) for the available horizons per dataset and how the configurations were selected.

Training uses AdamW with an MAE objective plus a small router balance term. Early stopping (`--patience`, default 5) selects the checkpoint by validation MAE, and the test split is evaluated at the end of the run. Each run writes:

- `checkpoints/kaileot/<setting>/checkpoint.pth`: best model weights.
- `checkpoints/kaileot/<setting>/config.json`: the full resolved configuration.
- `checkpoints/kaileot/<setting>/metrics_log.csv`: per-epoch training, validation, and test losses.
- `result.txt`: one summary entry per run with the setting and test MSE/MAE.

Re-running the same configuration updates the weights in the same directory.

### Direct runs

`run.py` trains a single fixed configuration. `--data_path`, `--e_layers`, `--d_model`, and `--drop_out` are required:

```bash
python run.py --data ETTh1 --data_path ETTh1.csv --features M --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --learning_rate 0.0005 --batch_size 256 --e_layers 2 --d_model 512 --drop_out 0.1 --lradj type3
```

`--root_path` defaults to `./dataset`, `--checkpoints` to `./checkpoints/kaileot`, and `--model_id` to `<dataset>_<pred_len>_<ma_type>`. The same `--check` and `--dry-run` modes are available directly. If data loading fails on your platform, retry with `--num_workers 0`.

## Evaluating a trained model

Evaluation loads a checkpoint saved by one of your own training runs; without a prior training run there is nothing to load. Pass `--is_training 0` together with the same hyperparameters used for training, so the run setting — and therefore the checkpoint path — matches. For example, to re-evaluate the ETTh1 horizon-96 script configuration after training it:

```bash
python run.py --is_training 0 --data ETTh1 --data_path ETTh1.csv --ma_type diushilv1_youlosspingheng --features M --target OT --freq h --embed timeF --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --learning_rate 0.0005 --batch_size 256 --e_layers 2 --d_model 512 --drop_out 0.1 --lradj type3
```

This loads `checkpoints/kaileot/<setting>/checkpoint.pth`, evaluates the test split, and appends the metrics to `result.txt`. The `config.json` in each run directory records the exact configuration a checkpoint was trained with. If the checkpoint is not found, the command stops and reports the path it expected.

The script configurations are selected starting points for each dataset and horizon, not a claim of one universal configuration reproducing every result in the paper.

## Repository layout

```
models/
  DecoderTS.py     complete DecoderTS model: encoder, experts, OT router
layers/
  decomp.py        moving-average decomposition
  ema.py, dema.py  exponential moving-average variants
  revin.py         reversible instance normalization
data_provider/
  data_loader.py   dataset classes and window sampling
  data_factory.py  dataset registry and DataLoader construction
exp/
  exp_basic.py     experiment base: device and model construction
  exp_main.py      training, validation, and testing loop
utils/
  metrics.py       MSE/MAE and related metrics
  tools.py         early stopping, learning-rate schedules, plotting
  timefeatures.py  calendar time features
  polynomial.py    polynomial basis utilities
run.py             command-line entry point for training and evaluation
dataset/           place CSV data files here
scripts/           per-dataset training scripts with selected hyperparameters
requirements.txt
```

## Citation

If you use DecoderTS in your research, please cite:

```bibtex
@inproceedings{wang2026decoderts,
  title={Beyond Linear Decoders: Dynamic Expert-Coupled Optimal Decoding for Time Series Forecasting},
  author={Wang, Binwu and Liu, Zhipeng and Zhou, Zhengyang and Wang, Pengkun and Wang, Yang},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026}
}
```

## License and acknowledgments

The code is released under the [MIT License](LICENSE). Reversible instance normalization is adapted from [RevIN](https://github.com/ts-kim/RevIN), and moving-average decomposition follows [Autoformer](https://github.com/thuml/Autoformer). Their copyright and license notices are retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
