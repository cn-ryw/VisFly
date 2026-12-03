#!/usr/bin/env bash
set -euo pipefail

run=${1:?Provide the formal training directory}
protocol=${2:?Provide the frozen validation directory}
unit=${3:?Provide the systemd user training unit}
score_script=${4:?Provide the frozen scoring script}
python_bin=${VISFLY_PYTHON:-python}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
validator=$here/residual_validation.py

"$python_bin" "$validator" "$run" "$protocol" --split prepare
frozen=$("$python_bin" - "$protocol/validation-protocol.json" <<'PY'
import json
import sys
from pathlib import Path

for checkpoint in json.loads(Path(sys.argv[1]).read_text())["frozen_checkpoints"]:
    print(checkpoint)
PY
)
mapfile -t steps <<< "$frozen"
for count in "${steps[@]}"; do
    printf -v checkpoint '%s/checkpoints/steps_%08d.json' "$run" "$count"
    while [[ ! -f "$checkpoint" ]]; do
        if ! systemctl --user is-active --quiet "$unit" && [[ ! -f "$checkpoint" ]]; then
            printf 'Training unit %s ended before checkpoint %s\n' "$unit" "$count" >&2
            exit 1
        fi
        sleep 20
    done
    "$python_bin" "$validator" "$run" "$protocol" --split development --steps "$count" \
        --jobs 2 --score-script "$score_script"
    "$python_bin" "$validator" "$run" "$protocol" --split plot
done

"$python_bin" "$validator" "$run" "$protocol" --split holdout --jobs 6 --score-script "$score_script"
"$python_bin" "$validator" "$run" "$protocol" --split replay
"$python_bin" "$validator" "$run" "$protocol" --split plot
