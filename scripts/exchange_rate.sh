#!/usr/bin/env bash
# DecoderTS, kaileot. Logged selections and explicitly specified configurations.
# Usage: bash scripts/exchange_rate.sh [96|192|336|720] [--check|--dry-run]
# Without a horizon, run all the listed configurations in sequence.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
data_root="${DATA_ROOT:-${script_dir}/../dataset}"
python_bin="${PYTHON:-python}"
selected=""
mode=()
for arg in "$@"; do
    case "$arg" in
        --check|--dry-run) mode=("$arg") ;;
        96|192|336|720) selected="$arg" ;;
        *) echo "Usage: bash scripts/exchange_rate.sh [96|192|336|720] [--check|--dry-run]" >&2; exit 2 ;;
    esac
done

run() {
    local horizon="$1"
    shift
    if [[ -n "$selected" && "$selected" != "$horizon" ]]; then
        return 0
    fi
    "$python_bin" -u "$script_dir/../run.py" \
        --model DecoderTS --data custom --data_path exchange_rate.csv \
        --root_path "$data_root" --features M --target OT --freq h --embed timeF \
        --seq_len 96 --label_len 48 --pred_len "$horizon" --enc_in 8 \
        --train_epochs "${TRAIN_EPOCHS:-50}" --patience 5 \
        --num_workers "${NUM_WORKERS:-10}" --seed 2021 \
        "$@" "${mode[@]}"
}

# xPatch_exchange_96_96.log  run 60/108  final MSE=0.08102009  MAE=0.19893666
run 96 --learning_rate 0.0005 --batch_size 64 \
    --e_layers 1 --d_model 256 --drop_out 0.3 --lradj type3

# Horizon 192 uses the same hyperparameters as horizon 96.
run 192 --learning_rate 0.0005 --batch_size 64 \
    --e_layers 1 --d_model 256 --drop_out 0.3 --lradj type3

# xPatch_exchange_96_336.log  run 20/108  final MSE=0.31907445  MAE=0.41132870
run 336 --learning_rate 0.0001 --batch_size 128 \
    --e_layers 1 --d_model 512 --drop_out 0.3 --lradj type3

# xPatch_exchange_96_720.log  run 49/108  final MSE=0.79478359  MAE=0.67080998
# Incomplete search. Best observed across 70 completed trials.
# Historical validation loss was NaN. The launcher retains the short validation batch.
run 720 --learning_rate 0.0001 --batch_size 256 \
    --e_layers 3 --d_model 512 --drop_out 0.1 --lradj type3
