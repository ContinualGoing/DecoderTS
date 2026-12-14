#!/usr/bin/env bash
# DecoderTS, kaileot. Minimum final test MSE among completed trials for each horizon.
# Usage: bash scripts/AQWan.sh [96|192|336|720] [--check|--dry-run]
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
        *) echo "Usage: bash scripts/AQWan.sh [96|192|336|720] [--check|--dry-run]" >&2; exit 2 ;;
    esac
done

run() {
    local horizon="$1"
    shift
    if [[ -n "$selected" && "$selected" != "$horizon" ]]; then
        return 0
    fi
    "$python_bin" -u "$script_dir/../run.py" \
        --model DecoderTS --data custom --data_path AQWan.csv \
        --root_path "$data_root" --features M --target OT --freq h --embed timeF \
        --seq_len 96 --label_len 48 --pred_len "$horizon" --enc_in 11 \
        --train_epochs "${TRAIN_EPOCHS:-60}" --patience 5 \
        --num_workers "${NUM_WORKERS:-10}" --seed 2021 \
        "$@" "${mode[@]}"
}

# 01234xPatch_AQWan_96_96.log  run 58/108  final MSE=0.78831369  MAE=0.46215937
run 96 --learning_rate 0.0005 --batch_size 64 \
    --e_layers 1 --d_model 128 --drop_out 0.3 --lradj type3

# 01234xPatch_AQWan_96_192.log  run 107/108  final MSE=0.83515304  MAE=0.48765239
run 192 --learning_rate 0.0005 --batch_size 256 \
    --e_layers 3 --d_model 256 --drop_out 0.1 --lradj type3

# 01234xPatch_AQWan_96_336.log  run 13/108  final MSE=0.85263425  MAE=0.49864963
run 336 --learning_rate 0.0001 --batch_size 64 \
    --e_layers 3 --d_model 512 --drop_out 0.1 --lradj type3

# 01234xPatch_AQWan_96_720.log  run 86/108  final MSE=0.90791166  MAE=0.51755220
run 720 --learning_rate 0.0005 --batch_size 128 \
    --e_layers 3 --d_model 512 --drop_out 0.3 --lradj type3
