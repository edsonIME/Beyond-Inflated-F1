"""Recompute the reviewer follow-up diagnostics from frozen CSV records.

Set DATA_ROOT below to the directory containing the original result archive
and the advisor_revision_results directory. No model is fitted or modified.
"""
import pandas as pd,numpy as np
from pathlib import Path
from zipfile import ZipFile
from scipy.stats import t
import io
DATA_ROOT = Path.home() / 'Doutorado'
r = DATA_ROOT / 'advisor_revision_vm_20261204_v3'; a=pd.read_csv(r/'all_tests.csv'); l=pd.read_csv(r/'levels_constant_baseline.csv'); g=pd.read_csv(r/'block_s_control_gaps.csv'); print(a.columns.tolist()); print(l.columns.tolist()); h=a[(a.family=='primary')&(a.metric=='macro_f1')]; b=l[l.pipeline=='B'].copy(); b['below']=b.external<b.constant; print('below',b.below.sum(),b[b.below].groupby('benchmark').size()); x=h[(h.pipeline=='A')&(h.quantity=='rep')]; print('signif below',x.merge(b,on=['benchmark','model']).query('below and corrected_significant').shape); print('other delta',h[(h.pipeline=='A')&(h.quantity=='ext')].merge(b,on=['benchmark','model']).query('not below').mean_diff.mean()); print('RF gaps',g[g.model=='rf'].delta_external.abs().gt(.01).sum()); print('RF rep gaps',g[g.model=='rf'].delta_reported.abs().gt(.01).sum());
for p,q in [('A','rep'),('B+ID','ext'),('ID-ONLY','ext')]:
 s=h[(h.pipeline==p)&(h.quantity==q)&h.corrected_significant]; print(p,q,len(s),s.mean_diff.abs().gt(.01).sum(),s.model.isin(['rf','xgb']).sum(),s.mean_diff.max())
# Recompute all p-values at rho=.5; variance coefficient 1/N + rho/(1-rho).
for c in [1.,.5]:
 a['sensitivity_p']=1.; ok=a.inference_status.eq('approximate'); a.loc[ok,'sensitivity_p']=2*t.sf(abs(a.loc[ok,'mean_diff'])/(a.loc[ok,'sd_diff']*np.sqrt(1/30+c)),29)
 for _,idx in a.groupby(['benchmark','family']).groups.items():
  v=a.loc[idx,'sensitivity_p'].to_numpy(); order=np.argsort(v); adj=np.empty(len(v));adj[order]=np.minimum(1,np.maximum.accumulate(v[order]*np.arange(len(v),0,-1)));a.loc[idx,'sensitivity_holm']=adj
 print('c=',c,[(p,len(a[(a.pipeline==p)&(a.quantity==q)&(a.metric=='macro_f1')&(a.sensitivity_holm<.05)])) for p,q in [('A','rep'),('B+ID','ext'),('ID-ONLY','ext')]])
mins=[]
with ZipFile(DATA_ROOT / 'Beyond-Inflated-F1/results/main/FINAL_RESULTS_20261202_124936_NO_PAPER.zip') as z:
 for (b,m),s in a[a.corrected_significant].groupby(['benchmark','model']):
  df=pd.read_csv(io.BytesIO(z.read(f'results/{b}/{m}/runs.csv'))); d={p:r.sort_values('seed') for p,r in df.groupby('pipeline')}
  for _,r in s.iterrows():
   def score(p):
    if r.quantity=='opt':return d[p]['rep_'+r.metric].to_numpy()-d[p]['ext_'+r.metric].to_numpy()
    return d[p][r.quantity+'_'+r.metric].to_numpy()
   v=(score('A+ID')-score('B+ID'))-(score('A')-score('B')) if r.pipeline=='INTERACTION' else score(r.pipeline)-score('B'); mins.append((int((np.sign(v)==np.sign(r.mean_diff)).sum()),b,m,r.pipeline,r.quantity,r.metric))
print('minimum signs',sorted(mins)[:5]); print('old,new',a.groupby('family')[['old_robust','corrected_significant']].sum()); print('new only',((~a.old_robust)&a.corrected_significant).sum()); print('H5 full',h[(h.pipeline=='B+SMOTE')&(h.quantity=='rep')].groupby('benchmark').corrected_significant.sum().loc[lambda x:x==5]); print('max A sig',x[x.corrected_significant].mean_diff.max())
