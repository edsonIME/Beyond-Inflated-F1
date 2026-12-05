"""Reanalyse frozen IDS run records without training or modifying the archives.

The corrected resampled t procedure remains approximate. Holm adjustment
is performed separately for the existing primary (290) and secondary (70)
families per benchmark. Additional prevalence summaries are descriptive.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats

PIPELINES = {'A', 'B', 'A+ID', 'B+ID', 'B+PREP', 'B+SMOTE', 'B+ROWSPLIT', 'ID-ONLY'}
MODELS = {'logreg', 'rf', 'xgb', 'mlp', 'cnn'}


def holm(p: np.ndarray) -> np.ndarray:
    """Adjust a complete family of p-values by Holm's step-down method."""
    order = np.argsort(p)
    out = np.empty_like(p)
    out[order] = np.minimum(1., np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def release(benchmark: str) -> str:
    """Group alternative configurations of the same data release."""
    return benchmark.split('_')[0]


def macro_f1(tpr: np.ndarray, tnr: np.ndarray, prior: float) -> np.ndarray:
    """Compute Macro-F1 at a specified prior, keeping decisions fixed."""
    tp, fn = prior * tpr, prior * (1 - tpr)
    tn, fp = (1 - prior) * tnr, (1 - prior) * (1 - tnr)
    return (2 * tp / (2 * tp + fp + fn) + 2 * tn / (2 * tn + fp + fn)) / 2


def baseline(prior: float) -> float:
    """Best deterministic constant classifier at a nondegenerate prior."""
    return max((1-prior)/(2-prior), prior/(1+prior))


def corrected(diff: np.ndarray, ratio: float) -> dict:
    """Calculate pointwise approximate corrected CI and two-sided p-value.

    Nonzero zero-variance differences cannot support a finite estimated
    t statistic. Retain them conservatively with p=1 and undefined bounds.
    """
    n = len(diff)
    mean, sd = float(diff.mean()), float(diff.std(ddof=1))
    if np.allclose(diff, 0.0):
        return dict(mean_diff=mean, sd_diff=sd, corrected_p=1., ci_low=np.nan,
                    ci_high=np.nan, inference_status='near_zero_historical_rule')
    if sd <= 1e-12:
        return dict(mean_diff=mean, sd_diff=sd, corrected_p=1., ci_low=np.nan,
                    ci_high=np.nan, inference_status='variance_degenerate')
    se = np.sqrt((1/n + ratio) * sd**2)
    half = stats.t.ppf(.975, n-1) * se
    return dict(mean_diff=mean, sd_diff=sd, corrected_p=2*stats.t.sf(abs(mean/se), n-1),
                ci_low=mean-half, ci_high=mean+half, inference_status='approximate')


def load_runs(z: ZipFile, name: str) -> pd.DataFrame:
    """Load one run table and enforce unique seed-pipeline keys."""
    df = pd.read_csv(io.BytesIO(z.read(name)))
    assert not df.duplicated(['seed', 'pipeline']).any(), name
    return df


def main() -> None:
    """Create separate, auditable revision outputs from the frozen archives."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--main', required=True, type=Path)
    parser.add_argument('--complement', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    tests, levels, prev, components, controls, audit = [], [], [], [], [], []
    primary = {}
    with ZipFile(args.main) as z:
        names = sorted(n for n in z.namelist() if n.startswith('results/') and n.endswith('/runs.csv'))
        assert len(names) == 100
        for name in names:
            _, b, m, _ = name.split('/')
            df = load_runs(z, name)
            assert len(df) == 240 and set(df.pipeline) == PIPELINES
            assert set(df.seed) == set(range(42, 72))
            s = json.loads(z.read(name.replace('runs.csv', 'summary.json')))
            pi = s['reference_prevalence']
            ratio = s['config']['test_frac']/s['config']['train_frac']
            q = {p: df[df.pipeline == p].sort_values('seed').set_index('seed') for p in PIPELINES}
            primary[b,m] = q
            for p, r in q.items():
                assert len(r) == 30 and np.isfinite(r[['rep_macro_f1','ext_macro_f1','real_tpr','real_tnr','ext_tpr','ext_tnr']]).all().all()
                assert np.allclose(macro_f1(r.ext_tpr, r.ext_tnr, pi), r.ext_macro_f1, atol=1e-10)
                levels.append(dict(benchmark=b, model=m, pipeline=p, prior=pi, constant=baseline(pi), external=r.ext_macro_f1.mean(), reported=r.rep_macro_f1.mean()))
                components.append(dict(benchmark=b, model=m, pipeline=p, prior_component=(r.rep_macro_f1-r.int_macro_f1).mean(), synthetic_component=(r.int_macro_f1-r.real_macro_f1).mean(), residual_component=(r.real_macro_f1-r.ext_macro_f1).mean(), optimism=(r.rep_macro_f1-r.ext_macro_f1).mean()))
                for field in ['test_synth_frac','train_synth_eval_parent_frac','test_synth_train_parent_frac','test_rows_from_train_sessions']:
                    audit.append(dict(benchmark=b, model=m, pipeline=p, field=field, mean=r[field].mean(), valid=int(r[field].notna().sum())))
                for scope in ['real','ext']:
                    for prior in [.01,.10,pi]:
                        f=macro_f1(r[scope+'_tpr'],r[scope+'_tnr'],prior)
                        fb=macro_f1(q['B'][scope+'_tpr'],q['B'][scope+'_tnr'],prior)
                        prev.append(dict(benchmark=b, model=m, pipeline=p, scope=scope, prior=prior, constant=baseline(prior), mean_f1=f.mean(), mean_delta_b=(f-fb).mean()))
            # Recover every originally planned test, not merely significant results.
            for kind in ['comparisons','interaction','secondary']:
                for old in s['analysis'][kind]:
                    metric, qty = old['metric'], old['quantity']
                    def scores(p: str) -> np.ndarray:
                        r=q[p]
                        if qty=='opt': return (r['rep_'+metric]-r['ext_'+metric]).to_numpy()
                        return r[qty+'_'+metric].to_numpy()
                    p=old.get('pipeline','INTERACTION')
                    diff=(scores('A+ID')-scores('B+ID'))-(scores('A')-scores('B')) if kind=='interaction' else scores(p)-scores('B')
                    row=corrected(diff,ratio)
                    assert np.isclose(row['mean_diff'],old['mean_diff'],atol=1e-12)
                    assert np.isclose(row['sd_diff'],old['sd_diff'],atol=1e-12)
                    tests.append(dict(benchmark=b,model=m,pipeline=p,quantity=qty,metric=metric,family='secondary' if kind=='secondary' else 'primary',archived_model_robust=old['robust'],archived_model_holm=old['p_holm'],old_p=old['p_value'],old_corrected_p=old['corrected_p'],cohens_dz=old['cohens_dz'],rank_biserial=old['rank_biserial'],**row))
    t=pd.DataFrame(tests)
    for (b,f),idx in t.groupby(['benchmark','family']).groups.items():
        assert len(idx)==(290 if f=='primary' else 70)
        t.loc[idx,'corrected_holm']=holm(t.loc[idx,'corrected_p'].to_numpy())
        t.loc[idx,'old_holm']=holm(t.loc[idx,'old_p'].to_numpy())
    # Historical reporting widened Holm to all five families.
    t['old_robust']=(t.old_holm<.05) & (t.old_corrected_p<.05)
    t['corrected_significant']=t.corrected_holm<.05
    t['release']=t.benchmark.map(release)
    # Export every test and compact, signed ranges for each hypothesis/scope.
    t.to_csv(args.out/'all_tests.csv',index=False)
    h=t[(t.family=='primary') & (t.metric=='macro_f1')].copy()
    hypothesis={('A','rep'):'H1',('A','opt'):'H2',('A','ext'):'H2 companion',('B+ID','rep'):'H3',('B+ID','ext'):'H3',('INTERACTION','rep'):'H4',('INTERACTION','ext'):'H4',('B+PREP','rep'):'H5',('B+SMOTE','rep'):'H5',('B+ROWSPLIT','rep'):'H5',('ID-ONLY','rep'):'H6',('ID-ONLY','ext'):'H6'}
    h['hypothesis']=[hypothesis.get((p,q)) for p,q in zip(h.pipeline,h.quantity)]
    h=h.dropna(subset=['hypothesis'])
    h['positive_significant']=h.corrected_significant & (h.mean_diff>0)
    h['negative_significant']=h.corrected_significant & (h.mean_diff<0)
    h['above_001']=h.mean_diff>.01
    h['below_minus_001']=h.mean_diff<-.01
    for key in ['benchmark','release']:
        h.groupby([key,'hypothesis','pipeline','quantity']).agg(n=('mean_diff','size'),minimum=('mean_diff','min'),maximum=('mean_diff','max'),mean=('mean_diff','mean'),above_001=('above_001','sum'),below_minus_001=('below_minus_001','sum'),historical_robust=('old_robust','sum'),corrected_positive=('positive_significant','sum'),corrected_negative=('negative_significant','sum')).reset_index().to_csv(args.out/f'hypotheses_by_{key}.csv',index=False)
    # A compact manuscript table selects one explicitly named scope per H.
    # The complete scope-by-scope ranges remain in hypotheses_by_benchmark.csv.
    choices=[('A','rep'),('A','opt'),('B+ID','ext'),('INTERACTION','rep'),('B+SMOTE','rep'),('ID-ONLY','ext')]
    labels={'synthetic':'Synthetic', 'pqc':'PQC ordered', 'pqc_shift':'PQC shift', 'bccc_udp':'BCCC UDP','bccc_quic':'BCCC QUIC','hikari':'HIKARI','hikari_loco_bruteforce':'HIKARI BF','hikari_loco_miner':'HIKARI miner','hikari_loco_probing':'HIKARI probing','doh':'DoH temporal','doh_strat':'DoH stratified', 'tqhc2':'TQH-C2 cells'}
    labels.update({f'doh_loro_{r}':f'DoH {r.capitalize()}' for r in ('adguard','cloudflare','google','quad9')})
    labels.update({f'tqhc2_loto_{r}':f'TQH-C2 {r}' for r in 'ABCD'})
    lines=[r'\begin{tabular}{@{}lrrrrrrr@{}}',r'\toprule',r'Benchmark & Constant & H1 & H2 & H3 & H4 & H5 & H6 \\',r'\midrule']
    lev=pd.DataFrame(levels)
    for b in sorted(lev.benchmark.unique()):
        row=[labels[b],f'{lev[lev.benchmark==b].constant.iloc[0]:.3f}']
        for pipe,qty in choices:
            sel=h[(h.benchmark==b)&(h.pipeline==pipe)&(h.quantity==qty)]
            assert len(sel)==5
            lo,hi=sel.mean_diff.min(),sel.mean_diff.max()
            row.append(f'${lo:+.2f},{hi:+.2f}$ ({sel.corrected_significant.sum()})')
        lines.append(' & '.join(row)+r' \\')
    lines += [r'\bottomrule',r'\end{tabular}']
    (args.out/'hypotheses_compact.tex').write_text('\n'.join(lines)+'\n')
    lev.to_csv(args.out/'levels_constant_baseline.csv',index=False)
    pr=pd.DataFrame(prev); pr.to_csv(args.out/'prevalence_sensitivity.csv',index=False)
    pr[pr.prior.isin([.01,.10])].groupby(['pipeline','scope','prior'])[['mean_f1','mean_delta_b']].mean().reset_index().to_csv(args.out/'prevalence_grid_means.csv',index=False)
    comp=pd.DataFrame(components); comp.to_csv(args.out/'decomposition.csv',index=False)
    pd.DataFrame(audit).to_csv(args.out/'lineage_audit.csv',index=False)
    # Block S changes the candidate schema. Compare its actual B control
    # to the frozen main B, rather than assuming equal tree search spaces.
    with ZipFile(args.complement) as z:
        names=[n for n in z.namelist() if n.startswith('block_S/results/') and n.endswith('/runs.csv')]
        assert len(names)==186
        for name in names:
            _,_,b,arm,m,_=name.split('/')
            r=load_runs(z,name); a=r[r.pipeline=='B'].sort_values('seed').set_index('seed'); old=primary[b,m]['B']
            assert a.index.equals(old.index)
            controls.append(dict(benchmark=b,arm=arm,model=m,delta_reported=(a.rep_macro_f1-old.rep_macro_f1).mean(),delta_external=(a.ext_macro_f1-old.ext_macro_f1).mean(),max_abs_seed_external=(a.ext_macro_f1-old.ext_macro_f1).abs().max()))
    pd.DataFrame(controls).to_csv(args.out/'block_s_control_gaps.csv',index=False)
    # Signed components cannot be presented as an unsigned pie chart.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    g=comp[comp.pipeline.isin(['A','B'])].groupby(['benchmark','pipeline']).mean(numeric_only=True)
    fields=['prior_component','synthetic_component','residual_component']
    fig,axes=plt.subplots(1,2,figsize=(11,8),sharey=True,sharex=True)
    for ax,p in zip(axes,['A','B']):
        frame=g.xs(p,level='pipeline'); y=np.arange(len(frame)); pos=np.zeros(len(y)); neg=pos.copy()
        for field in fields:
            v=frame[field].to_numpy(); ax.barh(y,v,left=np.where(v>=0,pos,neg),label=field.replace('_component','')); pos+=np.maximum(v,0); neg+=np.minimum(v,0)
        ax.scatter(frame.optimism,y,marker='D',s=14,label='total optimism'); ax.axvline(0,linewidth=.7); ax.set_yticks(y,[labels[b] for b in frame.index]); ax.set_title(f'Pipeline {p}'); ax.set_xlabel('Macro-F1 difference'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(args.out/'decomposition.png',dpi=300); plt.close(fig)
    provenance={'main_sha256':hashlib.sha256(args.main.read_bytes()).hexdigest(),'complement_sha256':hashlib.sha256(args.complement.read_bytes()).hexdigest(),'main_rows':24000,'tests':len(t),'scope':'post-hoc revision; corrected inference approximate; prevalence fixed decisions; no refits','degenerate':t.inference_status.value_counts().to_dict()}
    (args.out/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    print(t.groupby('family')[['old_robust','corrected_significant']].sum())
    print('Finished:',args.out)


if __name__=='__main__':
    main()
