"""Verify all paired cohorts across training seeds and export the strict outcome ledger."""
import argparse
import csv
import numpy as np
from pathlib import Path

from run_evaluation import read, publish, sha256
from section_diagnostics import analyze


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(root, archive):
    old = archive / 'peer-clearance-20261125'
    prior = [archive / 'paper-crossing-20261123/evaluation/held-out/PPO_10008576',
             old / 'evaluation/holdout/baseline/steps_10008576']
    states = {read(p)['initial_observations_sha256']['state'] for d in prior for p in d.glob('seed_*.json')}
    assert len(states) == 200
    all_rows, results, marks, conflicts = [], [], {}, []
    for seed in (43,42):
        run = root / f'seed{seed}-continuous'
        proof = read(run / 'training-verification.json')
        assert proof['protocol_sha256'] == sha256(run / 'setup/protocol.json')
        for arm, value in proof['arms'].items():
            assert value['rollouts'] == 543 and not value['restart']
            assert value['checkpoints'][-1]['adam_updates_per_parameter'] == 130320
            assert value['final_parity']['policy_and_optimizer_identical']
            assert value['starts_and_peer_terminations']['min_accepted_m'] >= .2
            assert value['tensorboard_and_team_events']['native_success_samples'] == 543
            assert read(run / 'train' / arm / 'condition.json')['environment_seed'] == seed
            assert read(run / 'train' / arm / 'effective.json')['seed'] == seed
        assert read(run / 'evaluation/complete.json')['selection_sha256'] == sha256(run / 'selection.json')
        assert read(run / 'references/comparison.json')['require_continuous42'] == (seed == 43)
        sources = [(f'continuous{seed}',run), ('resumed42',run/'references'/old.name)]
        if seed == 42:
            sources.append(('continuous43', run/'references/seed43-continuous'))
        for label, path in sources:
            analyze(path)
            selections = read(path / 'selection.json')['holdout_weights']
            expected = {(e['arm'],e['step']): e['sha256'] for e in selections}
            folders = sorted(path.glob('evaluation/*/*/steps_*/summary.json'))
            if path != run:
                folders = [p for p in folders if p.parent.parent.name != "baseline"]
            assert len(folders) == len(expected) + (8 if run == path else 0)
            for f in folders:
                cohort = f.parent
                s = read(f)
                arm, split, step = s['arm'],s['split'],s['agent_steps']
                if split == 'holdout':
                    assert expected[arm, step] == s['checkpoint_sha256']
                    assert (path / 'selection.json').stat().st_mtime_ns <= (cohort/'manifest.json').stat().st_mtime_ns
                assert sha256(Path(s['checkpoint'])) == s['checkpoint_sha256']
                assert s['protocol_sha256'] == proof['protocol_sha256']
                assert s['paired_initial_observations'] == 100 and s['minimum_start_m'] >= .2
                with (cohort/'episodes.csv').open() as handle:
                    rows = list(csv.DictReader(handle))
                assert len(rows) == 100
                assert sum(r['strict_outcome']=='success' for r in rows) == s['strict_successes']
                key = dict(round_seed=seed,split=split,first=s['first'],training=label if arm!='baseline' else 'historical',
                           arm=arm,steps=step)
                for i,r in enumerate(rows,s['first']):
                    assert i == int(r['seed'])
                    obs = read(cohort/f'seed_{i}.json')['initial_observations_sha256']
                    assert set(obs) == {'state','depth','target','swarm'} and marks.setdefault(i,obs)==obs
                    assert obs['state'] == r['first_observation_sha256']
                    if r['strict_outcome']=='success':
                        assert float(r['min_peer_center_m']) >= .2-1e-12
                        assert float(r['min_wall_surface_clearance_m']) >= -1e-12
                    if r['execution_outcome']=='success' and r['strict_outcome']!='success':
                        with np.load(cohort / f'seed_{i}.npz',allow_pickle=False) as d:
                            for j in range(3):
                                conflicts.append(dict(**key,seed=i,drone=j+1,objects=r['first_objects'],
                                    first_step=r['first_control_step'],last_step=r['control_steps'],
                                    end_z_m=float(d['control_xyz'][-1,j,2]),
                                    collision=bool(d['native_collision'][-1,j]),
                                    success=bool(d['official_success'][j]),
                                    reward=float(d['reward'][-1,j])))
                    all_rows.append(dict(**key,**r))
                counts = s['counts']
                results.append(dict(**key,passed=s['strict_successes'],peer_first=s['peer_first'],
                    floor=sum('stage_Plane' in r['first_objects'] for r in rows),
                    wall=sum('wall' in r['first_groups'] for r in rows),
                    collision=counts.get('collision',0),timeout=counts.get('timeout',0),
                    other=counts.get('incomplete',0)+counts.get('bypass',0),
                    runtime_pass=s['execution_counts'].get('success',0),mean_steps=s['mean_control_steps'],
                    median_min_cm=round(100*s['min_peer_quantiles_m']['0.5'],2),
                    ci95_low=s['strict_success_wilson95'][0],ci95_high=s['strict_success_wilson95'][1],
                    weight_sha256=s['checkpoint_sha256']))
    assert len(marks)==300 and len({v['state'] for v in marks.values()} | states)==500
    write(root/'conflicts.csv',conflicts)
    write(root/'teams.csv',all_rows)
    write(root/'summary.csv',results)
    publish(root/'verified.json', dict(episodes=len(all_rows),cohorts=len(results),matched_starts=len(marks),
            disjoint_from_prior_200=True,summary_sha256=sha256(root/'summary.csv'),teams_sha256=sha256(root/'teams.csv')))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('archive',type=Path)
    options=parser.parse_args()
    main(options.root.resolve(),options.archive.resolve())
