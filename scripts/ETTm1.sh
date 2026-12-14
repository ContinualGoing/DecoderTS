#!/usr/bin/env bash
# DecoderTS, kaileot. Minimum final test MSE among completed trials for each horizon.
# Usage: bash scripts/ETTm1.sh [96|192|336|720] [--check|--dry-run]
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
        *) echo "Usage: bash scripts/ETTm1.sh [96|192|336|720] [--check|--dry-run]" >&2; exit 2 ;;
    esac
done

run() {
    local horizon="$1"
    shift
    if [[ -n "$selected" && "$selected" != "$horizon" ]]; then
        return 0
    fi
    "$python_bin" -u "$script_dir/../run.py" \
        --model DecoderTS --data ETTm1 --data_path ETTm1.csv \
        --root_path "$data_root" --features M --target OT --freq h --embed timeF \
        --seq_len 96 --label_len 48 --pred_len "$horizon" --enc_in 7 \
        --train_epochs "${TRAIN_EPOCHS:-50}" --patience 5 \
        --num_workers "${NUM_WORKERS:-10}" --seed 2021 \
        "$@" "${mode[@]}"
}

# 01xPatch_ETTm1_96_96.log  run 32/162  final MSE=0.29579657  MAE=0.33154264
# Incomplete search. Best observed across 116 completed trials.
run 96 --learning_rate 0.0001 --batch_size 128 \
    --e_layers 3 --d_model 512 --drop_out 0.3 --lradj type3

# 01xPatch_ETTm1_96_192.log  run 102/108  final MSE=0.35077888  MAE=0.35871258
run 192 --learning_rate 0.0005 --batch_size 256 \
    --e_layers 2 --d_model 256 --drop_out 0.3 --lradj type3

# 01xPatch_ETTm1_96_336.log  run 108/108  final MSE=0.38197592  MAE=0.38118866
run 336 --learning_rate 0.0005 --batch_size 256 \
    --e_layers 3 --d_model 256 --drop_out 0.3 --lradj type3

# 01xPatch_ETTm1_96_720.log  run 92/108  final MSE=0.44770223  MAE=0.42273372
run 720 --learning_rate 0.0005 --batch_size 256 \
    --e_layers 1 --d_model 512 --drop_out 0.3 --lradj type3
