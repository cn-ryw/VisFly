#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0

scripts_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
run_dir=$(realpath -m -- "${1:?Provide an absolute run directory}")
archive_dir=$(realpath -- "${2:-${VISFLY_ARCHIVE:-paper-crossing-20261123}}")
python_bin=${VISFLY_PYTHON:-python}
export PYTHONPATH="$archive_dir/setup/renderer-lib"
export MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet PYTHONDONTWRITEBYTECODE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

mkdir -p -- "$run_dir"
if [[ -e "$run_dir/train" || -e "$run_dir/pipeline.exit" ]]; then
    echo "This directory already contains a formal run. Use a fresh directory." >&2
    exit 1
fi
"$python_bin" -c 'import torch; assert torch.ones(1, device="cuda").sum().item() == 1'
cp -- "$scripts_dir/protocol.json" "$run_dir/protocol.json"
trap 'printf "%s\n" "$?" > "$run_dir/pipeline.exit"' EXIT
"$python_bin" -u "$scripts_dir/train.py" "$run_dir/train" --archive "$archive_dir" "${@:3}" > "$run_dir/train.log" 2>&1
"$python_bin" -u "$scripts_dir/evaluate.py" "$run_dir" --archive "$archive_dir" > "$run_dir/evaluate.log" 2>&1
"$python_bin" -u "$scripts_dir/replay.py" "$run_dir" --archive "$archive_dir" > "$run_dir/replay.log" 2>&1
"$python_bin" -u "$scripts_dir/report.py" "$run_dir" --archive "$archive_dir" > "$run_dir/report.log" 2>&1
