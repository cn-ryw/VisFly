"""Read two completed archives. No policy inference or training is performed."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(condition, message):
    if not condition:
        raise ValueError(message)


def overlap(run, diff):
    frozen = read(diff / 'frozen.json')
    recorded = read(run / 'evaluation/holdout/baseline/steps_10008576/summary.json')
    check(sha(run / 'setup/protocol.json') == frozen['protocol_sha256'] == recorded['protocol_sha256'],
          'Protocol mismatch')
    check(frozen['checkpoint_sha256'] == recorded['checkpoint_sha256'], 'Baseline mismatch')
    source = diff / 'holdout/ppo'
    target = run / 'evaluation/holdout/baseline/steps_10008576'
    with (diff / 'holdout/paired/episodes.csv').open() as stream:
        previous = {int(r['seed']): r['ppo_outcome'] for r in csv.DictReader(stream)}
    with (target / 'episodes.csv').open() as stream:
        current = {int(r['seed']): r['strict_outcome'] for r in csv.DictReader(stream)}
    check(set(previous) == set(current) == set(range(30000, 30100)), 'Holdout range mismatch')
    matches = Counter()
    for seed in sorted(previous):
        a, b = [read(p / f'seed_{seed}.json') for p in (source, target)]
        for field in ['initial_observations_sha256', 'trajectory_sha256', 'depth_sha256', 'actions_sha256']:
            matches[field] += a[field] == b[field]
        matches['outcome'] += previous[seed] == current[seed]
        matches['npz_bytes'] += sha(source / f'seed_{seed}.npz') == sha(target / f'seed_{seed}.npz')
    return dict(first=30000, last=30099, baseline_sha256=frozen['checkpoint_sha256'],
                protocol_sha256=frozen['protocol_sha256'], matches=matches)


def section(points, x):
    # Interpolate the first forward crossing only. A terminated flight has no later samples.
    hits = np.flatnonzero((points[:-1, 0] < x) & (points[1:, 0] >= x))
    if not len(hits):
        return None
    k = hits[0]
    start, end = points[k:k+2]
    t = (x - start[0]) / (end[0] - start[0])
    z = start[2] + t * (end[2] - start[2])
    return dict(center_z_m=round(float(z), 4), segment_vz_m_s=round(float((end[2]-start[2])/.0025), 4))


def ground_cases(run):
    def relevant(r):
        return r['split'] == 'development' and r['agent_steps'] == '10008576'
    with (run / 'results/episodes.csv').open() as stream:
        rows = {(r['seed'], r['arm']): r for r in csv.DictReader(stream) if relevant(r)}
    with (run / 'results/ground-contacts.csv').open() as stream:
        hits = [r for r in csv.DictReader(stream) if relevant(r) and r['arm'] == 'peer']
    check({r['seed'] for r in hits} == {s for (s, arm), r in rows.items()
            if arm == 'peer' and 'stage_Plane' in r['first_objects']}, 'Incomplete floor contacts')
    cases = []
    for hit in hits:
        seed, drone = hit['seed'], int(hit['drone'])
        case = dict(seed=int(seed), drone=drone, contact_x_m=round(float(hit['x_m']), 4))
        for arm in ('control', 'peer', 'baseline'):
            row = rows[seed, arm]
            check(row['first_observation_sha256'] == rows[seed, 'peer']['first_observation_sha256'],
                  'Unpaired observation')
            path = run / f'evaluation/development/{arm}/steps_10008576/seed_{seed}.npz'
            with np.load(path, allow_pickle=False) as data:
                raw = data['substep_xyz']
            check(hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest() == row['trajectory_sha256'],
                  f'Changed trajectory: {path}')
            points = raw[:, drone-1].astype(np.float64)
            case[arm] = dict(outcome=row['strict_outcome'], first=row['first_objects'],
                             sections={str(x): section(points, x) for x in [4, 6, 8]})
        cases.append(case)
    return cases


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('peer_run', type=Path)
    parser.add_argument('diff_results', type=Path)
    args = parser.parse_args()
    print(json.dumps(dict(diff_ppo_overlap=overlap(args.peer_run, args.diff_results),
                          development_floor_cases=ground_cases(args.peer_run)), indent=2, allow_nan=False))
