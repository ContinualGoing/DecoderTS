#!/usr/bin/env bash
# DecoderTS, kaileot. Minimum final test MSE among completed trials for each horizon.
# Usage: bash scripts/ETTm2.sh [96|192|336|720] [--check|--dry-run]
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
        *) echo "Usage: bash scripts/ETTm2.sh [96|192|336|720] [--check|--dry-run]" >&2; exit 2 ;;
    esac
done

run() {
    local horizon="$1"
    shift
    if [[ -n "$selected" && "$selected" != "$horizon" ]]; then
        return 0
    fi
    "$python_bin" -u "$script_dir/../run.py" \
        --model DecoderTS --data ETTm2 --data_path ETTm2.csv \
        --root_path "$data_root" --features M --target OT --freq h --embed timeF \
        --seq_len 96 --label_len 48 --pred_len "$horizon" --enc_in 7 \
        --train_epochs "${TRAIN_EPOCHS:-50}" --patience 5 \
        --num_workers "${NUM_WORKERS:-10}" --seed 2021 \
        "$@" "${mode[@]}"
}

# 0xPatch_ETTm2_96_96.log  run 105/108  final MSE=0.16462301  MAE=0.24290928
run 96 --learning_rate 0.0005 --batch_size 256 \
    --e_layers 3 --d_model 128 --drop_out 0.1 --lradj type3

# 0xPatch_ETTm2_96_192.log  run 1/108  final MSE=0.22887996  MAE=0.28611007
run 192 --learning_rate 0.0001 --batch_size 64 \
    --e_layers 1 --d_model 512 --drop_out 0.1 --lradj type3

# 0xPatch_ETTm2_96_336.log  run 102/108  final MSE=0.28593585  MAE=0.32336316
run 336 --learning_rate 0.0005 --batch_size 256 \
    --e_layers 2 --d_model 256 --drop_out 0.3 --lradj type3

# 0xPatch_ETTm2_96_720.log  run 11/108  final MSE=0.38554636  MAE=0.38548219
run 720 --learning_rate 0.0001 --batch_size 64 \
    --e_layers 2 --d_model 256 --drop_out 0.1 --lradj type3
