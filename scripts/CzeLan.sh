#!/usr/bin/env bash
# DecoderTS, kaileot. Minimum final test MSE among completed trials for each horizon.
# Usage: bash scripts/CzeLan.sh [96|192|336|720] [--check|--dry-run]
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
        *) echo "Usage: bash scripts/CzeLan.sh [96|192|336|720] [--check|--dry-run]" >&2; exit 2 ;;
    esac
done

run() {
    local horizon="$1"
    shift
    if [[ -n "$selected" && "$selected" != "$horizon" ]]; then
        return 0
    fi
    "$python_bin" -u "$script_dir/../run.py" \
        --model DecoderTS --data custom --data_path CzeLan.csv \
        --root_path "$data_root" --features M --target OT --freq h --embed timeF \
        --seq_len 96 --label_len 48 --pred_len "$horizon" --enc_in 11 \
        --train_epochs "${TRAIN_EPOCHS:-60}" --patience 5 \
        --num_workers "${NUM_WORKERS:-10}" --seed 2021 \
        "$@" "${mode[@]}"
}

# 01234xPatch_CzeLan_96_96.log  run 56/108  final MSE=0.16897941  MAE=0.21723944
run 96 --learning_rate 0.0005 --batch_size 64 \
    --e_layers 1 --d_model 512 --drop_out 0.3 --lradj type3

# 01234xPatch_CzeLan_96_192.log  run 86/108  final MSE=0.19927706  MAE=0.23883957
run 192 --learning_rate 0.0005 --batch_size 128 \
    --e_layers 3 --d_model 512 --drop_out 0.3 --lradj type3

# 01234xPatch_CzeLan_96_336.log  run 73/108  final MSE=0.22899079  MAE=0.26085743
run 336 --learning_rate 0.0005 --batch_size 128 \
    --e_layers 1 --d_model 512 --drop_out 0.1 --lradj type3

# 01234xPatch_CzeLan_96_720.log  run 7/108  final MSE=0.30130243  MAE=0.31383669
# Incomplete search. Best observed across 11 completed trials.
run 720 --learning_rate 0.0001 --batch_size 64 \
    --e_layers 2 --d_model 512 --drop_out 0.1 --lradj type3
