"""Pair measured state, depth and action frames at the same control time."""
import argparse
import csv
from pathlib import Path

import numpy as np

from present_results import configure_plot, swept_distances


def plot(run, seed, drone):
    i = drone - 1
    data = []
    for arm in ['control', 'peer']:
        with np.load(run / f'evaluation/development/{arm}/steps_10008576/seed_{seed}.npz') as archive:
            data.append({k: archive[k].astype(float) for k in ('state','depth','action','substep_xyz')})
    a, b = data
    for key in ['state','depth']:
        np.testing.assert_array_equal(a[key][0], b[key][0])
    n = min(len(d['action']) for d in data)
    steps = np.arange(n)
    dz = b['state'][:n,i,2] - a['state'][:n,i,2]
    act = abs(b['action'][:n,i] - a['action'][:n,i]).max(axis=1)
    depth = abs(b['depth'][:n,i] - a['depth'][:n,i]).mean(axis=(1,2,3))
    t = int(np.flatnonzero(abs(dz) >= .1)[0])
    print(seed, 'drone', drone, 'first action change >1e-5', np.flatnonzero(act>1e-5)[0],
          'first dz >=10 cm', t, 'depth MAE', depth[t], 'action delta', act[t])
    out = run / f'figures/trace-{seed}'
    plt = configure_plot()
    fig, axes = plt.subplots(2,3, figsize=(13.6,7.7), layout='constrained')
    fig.suptitle(f'同一起点的动作与高度分离    开发种子 {seed}，{drone} 号机',fontsize=17)
    rows = []
    for j,(d,label,color,ls) in enumerate(zip(data,['对照组','机间终止组'],['#146999','#b54a12'],['-','--'])):
        z = d['state'][:,i,2]
        gap = swept_distances(d['substep_xyz'])
        limits = np.arange(len(z))*8
        gap = np.r_[gap[0],gap[1:].reshape(-1,8).min(axis=1)]
        assert len(gap)==len(limits)
        axes[0,0].plot(z,ls,color=color,label=label)
        axes[0,1].plot(gap*100,ls,color=color)
        for k,s in enumerate([0,t,max(0,n-1)]):
            ax = axes[1,k] if j==0 else None
            if j==0:
                image = ax.imshow(np.hstack([v['depth'][s,i,0] for v in data]),vmin=0,vmax=18,cmap='viridis')
                ax.axvline(63.5,color='white',lw=2)
                ax.set_title(f'第 {s} 步观测',fontsize=12)
                ax.set_xlabel('对照组             机间终止组')
                ax.set_xticks([])
                ax.set_yticks([])
        for s in steps:
            rows.append([label,s,s*.02,*d['state'][s,i,:3],*d['action'][s,i],gap[s],depth[s],act[s],dz[s]])
    with out.with_suffix('.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow('组别 控制时刻 仿真秒 x_m y_m z_m action0 action1 action2 action3 团队步内最小中心距_m 深度平均绝对差_m 动作最大绝对差 高度差_m'.split())
        writer.writerows(rows)
    axes[0,2].plot(steps,act,color='#593e88')
    axes[0,1].axhline(20,color='#303030',ls=':')
    axes[0,0].axhline(.1,color='#303030',ls=':')
    axes[0,0].legend(frameon=False)
    for ax,y in zip(axes[0],['中心高度 (m)','三对中最小中心距 (cm)','四维动作最大绝对差']):
        ax.set_xlabel('控制时刻（步）')
        ax.set_ylabel(y)
        ax.axvline(t,color='#555555',ls=':')
        ax.grid(alpha=.2)
    fig.colorbar(image,ax=axes[1,:],shrink=.7,label='深度 (m)')
    fig.supxlabel(f'竖虚线为高度差首次达到 10 cm 的时刻（第 {t} 步）。每步 20 ms，深度显示范围为 0 至 18 m。',fontsize=11)
    for ext in ['.png','.svg','.pdf']:
        fig.savefig(out.with_suffix(ext),dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    args=parser.parse_args()
    plot(args.run,1002,1)
    plot(args.run,1031,2)
