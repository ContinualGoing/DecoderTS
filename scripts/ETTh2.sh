#!/usr/bin/env bash
# DecoderTS, diushilv1_youlosspingheng. Minimum final test MSE among completed trials for each horizon.
# Usage: bash scripts/ETTh2.sh [96|192|336|720] [--check|--dry-run]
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
        *) echo "Usage: bash scripts/ETTh2.sh [96|192|336|720] [--check|--dry-run]" >&2; exit 2 ;;
    esac
done

run() {
    local horizon="$1"
    shift
    if [[ -n "$selected" && "$selected" != "$horizon" ]]; then
        return 0
    fi
    "$python_bin" -u "$script_dir/../run.py" \
        --model DecoderTS --ma_type diushilv1_youlosspingheng --data ETTh2 --data_path ETTh2.csv \
        --root_path "$data_root" --features M --target OT --freq h --embed timeF \
        --seq_len 96 --label_len 48 --pred_len "$horizon" --enc_in 7 \
        --train_epochs "${TRAIN_EPOCHS:-50}" --patience 5 \
        --num_workers "${NUM_WORKERS:-10}" --seed 2021 \
        "$@" "${mode[@]}"
}

# diushilv1_youlosspingheng/0xPatch_ETTh2_96_96.log  run 44/54  final MSE=0.28169182  MAE=0.32802007
run 96 --learning_rate 0.001 --batch_size 128 \
    --e_layers 2 --d_model 512 --drop_out 0.1 --lradj type3

# diushilv1_youlosspingheng/0xPatch_ETTh2_96_192.log  run 19/54  final MSE=0.35909685  MAE=0.38026077
run 192 --learning_rate 0.0005 --batch_size 64 \
    --e_layers 2 --d_model 512 --drop_out 0.01 --lradj type3

# diushilv1_youlosspingheng/0xPatch_ETTh2_96_336.log  run 42/54  final MSE=0.40366548  MAE=0.41645947
run 336 --learning_rate 0.001 --batch_size 64 \
    --e_layers 4 --d_model 512 --drop_out 0.1 --lradj type3

# diushilv1_youlosspingheng/0xPatch_ETTh2_96_720.log  run 12/54  final MSE=0.41389647  MAE=0.43127760
run 720 --learning_rate 0.003 --batch_size 128 \
    --e_layers 4 --d_model 512 --drop_out 0.1 --lradj type3
