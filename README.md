# DecoderTS

PyTorch implementation of **Beyond Linear Decoders: Dynamic Expert-Coupled Optimal Decoding for Time Series Forecasting**.

**Binwu Wang, Zhipeng Liu, Zhengyang Zhou, Pengkun Wang, Yang Wang**

DecoderTS combines a latent time-series encoder with three complementary forecasting experts: a linear trend expert, a convolutional local expert, and an MLP global expert. A Sinkhorn optimal-transport router combines their predictions, followed by cross-variable refinement and reversible normalization.

This repository contains the complete model and a single-run training, evaluation, and inference pipeline. Research-only variants, parameter-search scripts, case studies, comparison models, datasets, and generated experiment artifacts are not distributed.

## Installation

Use Python 3.10 or newer in a virtual environment:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For GPU execution, install the appropriate PyTorch build for your platform from the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/). CPU execution is supported with `--device cpu`.

## Data format

Prepare a CSV containing a `date` column and one or more numeric feature columns:

```csv
date,variable_1,variable_2
2020-01-01 00:00:00,1.2,3.4
2020-01-01 01:00:00,1.3,3.6
2020-01-01 02:00:00,1.1,3.5
```

The small snippet illustrates the format; training requires enough rows for the input window, forecast horizon, and chronological splits. Timestamps must be unique and increasing. Numeric features must not contain missing or infinite values. Use `--date-column` for another timestamp column name and `--columns name1 name2` to select features. The model forecasts all selected variables. Convert array-format datasets to this timestamped CSV format before using the command-line pipeline.

The default `custom` split uses 70% for training, 10% for validation, and 20% for testing. `--train-ratio` and `--test-ratio` change these proportions. The `etth` and `ettm` options use the conventional first 12/4/4 months, treating each month as 30 days and using hourly/15-minute sampling respectively. Standardization statistics are fitted only on the training portion and saved in the checkpoint. Validation and test windows can use preceding history, but every forecast target stays within its own split.

## Train

Run one complete model on your CSV:

```bash
python train.py --data dataset/my_series.csv --seq-len 96 --pred-len 12 --batch-size 128 --output runs/my_series
```

For hourly ETT data:

```bash
python train.py --data dataset/ETTh1.csv --split etth --seq-len 96 --pred-len 96 --output runs/etth1
```

The output directory must be new or empty. Each invocation trains a single model. Standard settings such as learning rate, window length, model width, and batch size can be supplied as scalar command-line arguments; `python train.py --help` lists them.

Training uses AdamW, the arctangent-weighted MAE objective, and the original `type3` learning-rate schedule: the initial rate is used for epochs 1--4, followed by a factor of 0.9 per epoch. Early stopping selects checkpoints using validation weighted MAE. The held-out test split is evaluated once after checkpoint selection. Training drops incomplete batches; validation and test evaluation retain every window. Reduce the batch size if the training split contains fewer windows than one batch.

Each run saves the following local files, which are excluded from Git:

- `checkpoint.pt`: best model weights, model configuration, feature order, scaling statistics, and split boundaries.
- `config.json`: the single-run command-line settings.
- `history.jsonl`: training and validation history.
- `metrics.json`: final test MSE, MAE, and weighted MAE in training-standardized units.

The supplied defaults are an executable starting configuration taken from the complete model implementation. They are not a claim of one universal configuration reproducing every dataset in the paper. No pretrained weights or paper-result tables are included.

## Evaluate a saved model

```bash
python evaluate.py --checkpoint runs/my_series/checkpoint.pt --data dataset/my_series.csv
```

Evaluation reuses the saved split, scaling statistics, feature order, and batch size. The CSV must match the training file; its hash is checked to prevent evaluating a different split by accident.

## Forecast future values

Supply a history CSV containing at least `seq_len` observations and the same feature names as the training data:

```bash
python predict.py --checkpoint runs/my_series/checkpoint.pt --data dataset/latest_history.csv --freq 10min --output runs/forecast.csv
```

The latest input window is used to forecast the next `pred_len` timestamps. The saved training scaler is reused, and the output CSV contains predictions in the original data units. `--freq` accepts pandas frequency strings, for example `10min`, `15min`, `h`, or `D`; omit it to infer a regular interval from the history. The first forecast timestamp provides the hour-of-day embedding index.

## Use the model directly

```python
import torch
from decoderts import DecoderTS, ModelConfig

config = ModelConfig(seq_len=96, pred_len=12, enc_in=7)
model = DecoderTS(config).eval()
history = torch.randn(2, 96, 7)      # [batch, input length, variables]
forecast_hour = torch.tensor([8, 9]) # hour at the first forecast timestamp
with torch.no_grad():
    forecast = model(history, forecast_hour)
print(forecast.shape)               # torch.Size([2, 12, 7])
```

This example demonstrates the tensor interface with random weights; meaningful forecasts require training. Tensor inputs and the model must be on the same device. When loading a trained model, reuse its saved scaler and feature order, as `predict.py` does.

The released architecture always uses all three experts and OT routing. The router solves a transport problem over the flattened batch-variable dimension, with uniform expert-capacity targets. Finite Sinkhorn iterations are followed by per-token normalization; exact expert marginal equality is not guaranteed after this step. Consequently, batch composition can affect predictions. Keep batching fixed when comparing evaluations; future forecasting in `predict.py` uses a single history window.

## Repository layout

```text
decoderts/
  components.py   normalization, decomposition, encoder, and three experts
  model.py        complete DecoderTS model and OT router
  data.py         CSV loading, chronological windows, and scaling
  runtime.py      loss, checkpoint loading, and evaluation utilities
train.py          one training run with validation-based checkpoint selection
evaluate.py       evaluate a saved checkpoint
predict.py        forecast the next horizon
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
