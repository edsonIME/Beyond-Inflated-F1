"""Regenerate the two figures from archived summaries without new fitting."""
from pathlib import Path
import json
import zipfile
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import argparse
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-dir', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
args = parser.parse_args()
root = args.data_dir
out = args.out
out.mkdir(parents=True, exist_ok=True)
# Use exactly the canonical benchmark order of Table 4.
names = json.loads((root / 'order.json').read_text())
ids = ['synthetic','pqc','pqc_shift','tqhc2','tqhc2_loto_A','tqhc2_loto_B','tqhc2_loto_C','tqhc2_loto_D','hikari','hikari_loco_bruteforce','hikari_loco_probing','hikari_loco_miner','doh_strat','doh','doh_loro_adguard','doh_loro_cloudflare','doh_loro_google','doh_loro_quad9','bccc_udp','bccc_quic']
assert len(names) == len(ids) == 20
assert names[10] == 'HIKARI LOCO probing' and names[12] == 'DoH Stratified'
dec = pd.read_csv(root / 'decomposition.csv')
lev = pd.read_csv(root / 'levels_constant_baseline.csv')
q = pd.read_csv(root / 'figure_quantiles.csv')
# Match exact IDs, allowing capitalization only for LOT-O identifiers.
for frame in (dec,lev,q):
    frame['benchmark'] = frame['benchmark'].str.lower()
ids = [x.lower() for x in ids]
assert set(ids)==set(q.benchmark)==set(dec.benchmark)==set(lev.benchmark)
y = np.arange(len(ids))
plt.rcParams.update({'font.size':8.8,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
fig, ax = plt.subplots(figsize=(5.0,5.7))
for scope,off,mark in [('A reported',-.23,'o'),('B reported',0,'s'),('B held-out',.23,'^')]:
    v=q[q.scope.eq(scope)].set_index('benchmark').loc[ids]
    assert ((v.q05<=v['median'])&(v['median']<=v.q95)&(v.q95<=1+1e-12)&(v.q05>=0)).all()
    ax.errorbar(v['median'],y+off,xerr=[v['median']-v.q05,v.q95-v['median']],fmt=mark,markersize=3,capsize=1.6,linewidth=.8,label=scope)
const=lev.groupby('benchmark').constant.mean().loc[ids]
ax.scatter(const,y+.23,marker='D',s=15,facecolors='none',edgecolors='black',label='Constant (held-out)')
ax.set(yticks=y,yticklabels=names,xlim=(0,1.025),xlabel='Macro-F1');ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.015),ncol=2,frameon=False)
fig.tight_layout();fig.savefig(out/'fig_overview_quantiles.pdf',bbox_inches='tight');plt.close(fig)
# Stacked signed components, with independent positive and negative origins.
g=dec.groupby(['pipeline','benchmark'])[['prior_component','synthetic_component','residual_component','optimism']].mean()
fig,axs=plt.subplots(1,2,figsize=(5.0,5.6),sharey=True,sharex=True)
for ax,pipeline in zip(axs,['A','B']):
    v=g.loc[pipeline].loc[ids]
    assert np.allclose(v[['prior_component','synthetic_component','residual_component']].sum(axis=1),v.optimism)
    positive=np.zeros(len(ids));negative=np.zeros(len(ids))
    for col,label in [('prior_component','Prevalence'),('synthetic_component','Synthetic rows'),('residual_component','Residual')]:
        vals=v[col].to_numpy(); left=np.where(vals>=0,positive,negative)
        ax.barh(y,vals,left=left,height=.63,label=label)
        positive+=np.maximum(vals,0);negative+=np.minimum(vals,0)
    ax.scatter(v.optimism,y,marker='D',s=12,c='black',label='Total',zorder=3)
    ax.axvline(0,color='gray',lw=.6);ax.set_title('Pipeline '+pipeline);ax.set_xlabel('Macro-F1 difference');ax.grid(axis='x',alpha=.15)
axs[0].set(yticks=y,yticklabels=names);axs[0].invert_yaxis()
handles,labels=axs[0].get_legend_handles_labels();fig.legend(handles,labels,loc='lower center',ncol=2,frameon=False);fig.tight_layout(rect=(0,.09,1,1));fig.savefig(out/'fig_decomposition_revision.pdf',bbox_inches='tight');plt.close(fig)
