#!/usr/bin/env bash
set -euo pipefail

run=${1:?Provide the formal training directory}
training_code=${2:?Provide the frozen training scripts directory}
protocol=${3:?Provide the frozen validation protocol JSON}
validator_unit=${4:?Provide the systemd user validation unit}
original=${5:?Provide the original PPO training directory}
demonstration=${6:?Provide the demonstration-initialized PPO training directory}
python_bin=${VISFLY_PYTHON:-python}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
last=$("$python_bin" - "$protocol" <<'PY'
import json
import sys
from pathlib import Path

print(json.loads(Path(sys.argv[1]).read_text())["frozen_checkpoints"][-1])
PY
)
holdout=$run/evaluation/holdout/$last/summary.json
printf 'Waiting for frozen holdout results at %s\n' "$holdout"
while [[ ! -f "$holdout" ]]; do
    if ! systemctl --user is-active --quiet "$validator_unit" && [[ ! -f "$holdout" ]]; then
        printf 'Validation unit %s ended before publishing the holdout summary\n' "$validator_unit" >&2
        exit 1
    fi
    sleep 20
done
exec "$python_bin" "$here/residual_study_report.py" "$run" "$training_code" --protocol "$protocol" \
    --original-ppo "$original" --demonstration-ppo "$demonstration"
