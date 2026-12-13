"""Audit every aircraft before classifying contacts. Use substep data, never extrapolate."""
import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "2026-12-12-review"))
from review import section, read, check, hashlib
from run_evaluation import publish


def extract(folder):
    summary = read(folder / "summary.json")
    records = []
    for seed in range(summary['first'], summary['last'] + 1):
        with np.load(folder / f'seed_{seed}.npz', allow_pickle=False) as d:
            xyz = d['substep_xyz']
        digest = hashlib.sha256(np.ascontiguousarray(xyz).tobytes()).hexdigest()
        for i in range(3):
            p = xyz[:, i].astype(float)
            row = dict(seed=seed, drone=i+1, start_z_m=float(p[0, 2]), trajectory_sha256=digest)
            for x in [4, 6, 8]:
                value = section(p, x)
                row[f'z{x}_m'] = value['center_z_m'] if value else None
                row[f'vz{x}_m_s'] = value['segment_vz_m_s'] if value else None
            records.append(row)
    geo = {g['seed']: g for g in read(folder / 'geometry.json')}
    with (folder / 'episodes.csv').open() as stream:
        episodes = {int(e['seed']): e for e in csv.DictReader(stream)}
    for row in records:
        ep = episodes[row['seed']]
        check(ep['trajectory_sha256'] == row['trajectory_sha256'], 'trajectory changed')
        first = geo[row['seed']]['first_contact'] or {}
        floor = any(h['object'] == 'stage_Plane' and row['drone'] in h['drones']
                    for h in first.get('details', []))
        row.update(outcome=ep['strict_outcome'], execution=ep['execution_outcome'],
                   first=ep['first_objects'], floor=int(floor),
                   missing_reason='' if row['z8_m'] is not None else ep['first_objects'] or ep['strict_outcome'])
    return records


def describe(rows):
    data = dict(aircraft=len(rows))
    for x in (4, 6, 8):
        missing = [r for r in rows if r[f'z{x}_m'] is None]
        data[f'missing{x}'] = dict(Counter(r['missing_reason'] for r in missing))
    for key in ['start_z_m','z4_m','z6_m','vz6_m_s','z8_m']:
        vals = [r[key] for r in rows if r[key] is not None]
        data[key] = np.round(np.percentile(vals, [25,50,75]), 4).tolist() if vals else []
    return data


def analyze(root):
    groups = {}
    for path in sorted(root.glob('evaluation/*/*/steps_*/summary.json')):
        split, arm, step = path.parent.parts[-3:]
        groups[split, arm, step] = extract(path.parent)
    output = []
    summaries = {}
    for key, rows in groups.items():
        split, arm, step = key
        for row in rows:
            output.append(dict(split=split, arm=arm, agent_steps=int(step[6:]), **row))
        hits = [r for r in rows if r['floor']]
        group = dict(all=describe(rows), floor=describe(hits),
                     success=describe([r for r in rows if r['outcome']=='success']))
        if arm == 'peer' and (split, 'control', step) in groups:
            control = {(r['seed'],r['drone']): r for r in groups[split,'control',step]}
            pairs = [(r,control[r['seed'],r['drone']]) for r in hits]
            matched = [(a,b) for a,b in pairs if None not in (a['z6_m'], b['z6_m'])]
            group['matched'] = dict(n=len(matched), control=describe([b for _,b in matched]),
                peer=describe([a for a,_ in matched]),
                control_successes=sum(b['outcome']=='success' for a,b in matched),
                lower_and_descending_faster=sum(a['z6_m'] < b['z6_m'] and
                    a['vz6_m_s'] < min(0,b['vz6_m_s']) for a,b in matched))
        summaries['/'.join(key)] = group
    target = root / 'evaluation/sections.csv'
    with target.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=output[0], lineterminator='\n')
        writer.writeheader()
        writer.writerows(output)
    publish(target.with_suffix('.json'), dict(percentiles=[25,50,75], groups=summaries))
    print(target, len(output))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    args = parser.parse_args()
    analyze(args.root)
