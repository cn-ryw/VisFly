"""Plot observed first-contact counts and paired heights without pooling training runs."""
import argparse
import csv
from pathlib import Path
import numpy as np
from present_results import configure_plot


def figure(root):
    plt = configure_plot()
    with (root/'summary.csv').open() as stream:
        rows = {(r['training'],r['arm']):r for r in csv.DictReader(stream) if r['first']=='62000'}
    fig,(left,right) = plt.subplots(1,2,figsize=(14,6.5),gridspec_kw={'width_ratios':[1.42,1]})
    fig.subplots_adjust(left=.115,right=.975,wspace=.29,top=.81,bottom=.21)
    fig.suptitle('三机穿缝连续复训    同一批新起点上的安全性',fontsize=18,y=.965)
    fig.text(.115,.877,'评估种子 62000–62099    每份末权重各 100 队    三机全程无接触并全部穿缝越线才通过',fontsize=12)
    order = [('historical','baseline')]+[(k,a) for k in ['resumed42','continuous42','continuous43'] for a in ['control','peer']]
    y = np.array([0,1.5,2.5,4,5,6.5,7.5])
    labels=['历史基线']+[f'{k} · {a}' for k in ['恢复 42','连续 42','连续 43'] for a in ['对照','机间终止']]
    offset=np.zeros(len(order))
    for name,label,color,hatch in [('passed','通过','#215d82',''),('peer_first','机间首碰','#df8430','//'),
                                   ('floor','地面首碰','#a33156',''),('wall','墙面首碰','#58626a','xx')]:
        values=np.array([int(rows[k][name]) for k in order])
        left.barh(y,values,left=offset,height=.75,label=label,color=color,edgecolor='white',lw=.6,hatch=hatch)
        for pos,base,v in zip(y,offset,values):
            if v >= 5:
                left.text(base+v/2,pos,str(v),color='white' if name!='peer_first' else 'black',
                          ha='center',va='center',weight='bold',bbox=dict(facecolor=color,pad=.2,edgecolor='none'))
        offset+=values
    assert np.all(offset==100)
    left.set_yticks(y,labels,fontsize=11)
    left.invert_yaxis()
    left.set_xlim(0,100)
    left.set_xlabel('团队数')
    left.legend(ncol=4,loc='upper center',bbox_to_anchor=(.5,-.14),frameon=False,columnspacing=1.2)
    left.set_title('通过与失败组成',pad=10)
    with (root/'seed42-continuous/evaluation/sections.csv').open() as stream:
        records={(r['arm'],r['seed'],r['drone']):r for r in csv.DictReader(stream)
                 if r['split']=='holdout' and r['agent_steps']=='10008576'}
    cases=[(s,i) for (a,s,i),r in records.items() if a=='peer' and r['floor']=='1']
    pairs=[[float(records[a,s,i]['z6_m']) for a in ['control','peer']] for s,i in cases
           if all(records[a,s,i]['z6_m'] for a in ['control','peer'])]
    assert len(pairs)==29
    for pair in pairs:
        right.plot([0,1],pair,lw=1,color='#778690',alpha=.55)
    for x,c in enumerate(['#215d82','#a33156']):
        right.scatter([x]*len(pairs),np.array(pairs)[:,x],s=17,color=c,zorder=4)
    right.set_xticks([0,1],['对照','机间终止'])
    right.set_ylabel('距墙缝 2 m 时的中心高度 (m)')
    right.set_xlim(-.24,1.24)
    right.set_ylim(bottom=0)
    right.set_title('连续 42    触地机与同编号对照机',pad=10)
    right.grid(axis='y',alpha=.2)
    fig.text(.59,.07,'每条线连接同一起点的两架对应飞机。30 次触地中，\n29 对均飞至该截面，另 1 对未配齐。',fontsize=10)
    for ext in ['pdf','svg','png']:
        fig.savefig(root/f'comparison-62000.{ext}',dpi=300)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    figure(parser.parse_args().root)
