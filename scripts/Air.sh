#!/usr/bin/env bash
# DecoderTS, kaileot. Logged selections and explicitly specified configurations.
# Usage: bash scripts/Air.sh [12|24|48] [--check|--dry-run]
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
        12|24|48) selected="$arg" ;;
        *) echo "Usage: bash scripts/Air.sh [12|24|48] [--check|--dry-run]" >&2; exit 2 ;;
    esac
done

run() {
    local horizon="$1"
    shift
    if [[ -n "$selected" && "$selected" != "$horizon" ]]; then
        return 0
    fi
    "$python_bin" -u "$script_dir/../run.py" \
        --model DecoderTS --data custom --data_path Air.csv \
        --root_path "$data_root" --features M --target OT --freq h --embed timeF \
        --seq_len 96 --label_len 48 --pred_len "$horizon" --enc_in 184 \
        --train_epochs "${TRAIN_EPOCHS:-60}" --patience 5 \
        --num_workers "${NUM_WORKERS:-10}" --seed 2021 \
        "$@" "${mode[@]}"
}

# xuexilvxPatch_air_96_12.log  run 14/162  final MSE=0.63595605  MAE=0.59960860
# Incomplete search. Best observed across 138 completed trials.
run 12 --learning_rate 0.005 --batch_size 64 \
    --e_layers 4 --d_model 512 --drop_out 0.1 --lradj type3

# xuexilvxPatch_aira_96_24.log  run 43/144  final MSE=0.81624615  MAE=0.69074392
# Incomplete search. Best observed across 122 completed trials.
run 24 --learning_rate 0.005 --batch_size 64 \
    --e_layers 3 --d_model 512 --drop_out 0.1 --lradj type3

# Specified configuration for Air, horizon 48.
run 48 --learning_rate 0.005 --batch_size 64 \
    --e_layers 3 --d_model 512 --drop_out 0.1 --lradj type3
