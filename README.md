# DecoderTS

PyTorch implementation of **Beyond Linear Decoders: Dynamic Expert-Coupled Optimal Decoding for Time Series Forecasting**.

**Binwu Wang, Zhipeng Liu, Zhengyang Zhou, Pengkun Wang, Yang Wang**

DecoderTS normalizes each input window with RevIN and decomposes it with a moving-average trend/seasonal split. A latent time-series encoder with cross-variable mixing and phase/hour embeddings produces the representation that conditions three complementary forecasting experts: a linear trend expert, a convolutional local expert, and an MLP global expert. A Sinkhorn optimal-transport router combines the expert predictions with learned, capacity-balanced weights.

This repository contains the complete model with its training and testing pipeline. Datasets, pretrained weights, and generated experiment artifacts are not distributed.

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

Train and test DecoderTS on ETTh1 with a 96-step input window and a 96-step forecast horizon:

```bash
python run.py --is_training 1 --model_id ETTh1_96_96 --model DecoderTS --data ETTh1 --root_path ./dataset --data_path ETTh1.csv --features M --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7 --train_epochs 50
```

Training runs the configuration defined by `search_space` in `run.py`. As released it contains a single combination (learning rate 0.01, batch size 128, `e_layers` 2, `d_model` 128, dropout 0.1, `lradj` type3); extend the lists in `search_space` to sweep hyperparameters, and the best combination by test MSE is reported at the end. Optimization uses AdamW with an MAE objective plus a small router balance term, and early stopping (`--patience`, default 5) selects the checkpoint by validation MAE.

Each run writes:

- `checkpoints/<setting>/checkpoint.pth`: best model weights.
- `checkpoints/<setting>/metrics_log.csv`: per-epoch training, validation, and test losses.
- `result.txt`: one summary entry per run with the setting and test MSE/MAE.

If data loading fails on your platform, retry with `--num_workers 0`.

## Testing a trained model

Re-run with `--is_training 0` and the same arguments used for training, so the checkpoint path matches:

```bash
python run.py --is_training 0 --model_id ETTh1_96_96 --model DecoderTS --data ETTh1 --root_path ./dataset --data_path ETTh1.csv --features M --seq_len 96 --label_len 48 --pred_len 96 --enc_in 7
```

This loads `checkpoints/<setting>/checkpoint.pth`, evaluates the test split, and appends the metrics to `result.txt`.

The released defaults are an executable starting configuration, not a claim of one universal configuration reproducing every dataset in the paper.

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
run.py             command-line entry point
dataset/           place CSV data files here
scripts/           experiment scripts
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
