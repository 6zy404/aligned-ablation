#!/usr/bin/env bash
set -euo pipefail

root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${PYTHON:-python}"
data="${1:-$root/../data/cifar10/cifar-10-batches-py}"
extra=()
if [[ "${SAVE_PREDS:-0}" == "1" ]]; then
    extra+=(--save_preds)
fi

"$python_bin" "$root/gate_test.py" --data "$data"
for seed in {0..15}; do
    for arm in base plain init stream full; do
        "$python_bin" "$root/run_one.py" --data "$data" --arm "$arm" \
            --seed "$seed" "${extra[@]}"
    done
done
"$python_bin" "$root/analyze_b2.py"
