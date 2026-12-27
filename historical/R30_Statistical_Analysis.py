from pathlib import Path
import argparse, itertools, json, hashlib
import numpy as np
import pandas as pd


def main(root):
    rev=root/'12_Major_Revision'; src=rev/'R29_Nonlinear_Sensitivity/Full'; out=rev/'R30_Statistical_Analysis'; out.mkdir(parents=True,exist_ok=True)
    p=src/'All_Results.csv'; D=pd.read_csv(p); report=json.loads((src/'Report.json').read_text()); assert report['status']=='PASS' and len(D)==504000
    models=['FCLS','Shade_FCLS','Restricted_MESMA','Expanded_MESMA']; scenarios=[('LMM',0),('GBM',.25),('GBM',.5),('GBM',1),('PPNMM',.1),('PPNMM',.3),('PPNMM',.5)]
    groups=['Kaolinite','Muscovite_Illite','Chlorite','Calcite','Iron_Oxides','Soil_Rock','Vegetation']; key=['repeat','row']; sk=['mixing','coefficient','model']; assert not D.duplicated(key+sk).any()
    assert D.groupby(key).size().eq(28).all() and D[key].drop_duplicates().shape[0]==18000
    assert set(D.accepted.unique())<= {True,False}; common=D.groupby(key).accepted.transform('all'); assert np.array_equal(common,D.common)
    C=D[common].copy(); assert C[key].drop_duplicates().shape[0]==report['common_observations']==17824
    errors=['error_'+g+'_pp' for g in groups]; assert np.isfinite(C[errors+['mae_pp','mse_pp2']]).all().all()
    assert np.allclose(C[errors].abs().mean(axis=1),C.mae_pp) and np.allclose((C[errors]**2).mean(axis=1),C.mse_pp2)
    meta=C[key+['mixture','illumination','noise','active_groups']].drop_duplicates(); assert not meta.duplicated(key).any(); meta=meta.set_index(key).sort_index(); C=C.set_index(key)
    # Cluster weights shared across all paired comparisons; resample mixtures within each fixed fold.
    clusters=meta.reset_index()[['repeat','mixture']].drop_duplicates().sort_values(['repeat','mixture']); ci=pd.MultiIndex.from_frame(clusters); idx=ci.get_indexer(pd.MultiIndex.from_arrays([meta.index.get_level_values('repeat'),meta.mixture])); assert (idx>=0).all()
    rng=np.random.default_rng(20261216); B=5000; W=np.zeros((B,len(ci)),dtype=np.float64)
    for rep in sorted(clusters.repeat.unique()):
        j=np.flatnonzero(clusters.repeat.to_numpy()==rep); W[:,j]=rng.multinomial(len(j),np.ones(len(j))/len(j),size=B)
    A={}; Q={}
    for s in scenarios:
        for m in models:
            x=C[(C.mixing==s[0])&(C.coefficient==s[1])&(C.model==m)].sort_index(); assert x.index.equals(meta.index)
            A[s,m]=x.mae_pp.to_numpy(); Q[s,m]=x.mse_pp2.to_numpy()
    def sums(x,mask): return np.bincount(idx[mask],weights=x[mask],minlength=len(ci))
    def compare(a,b,qa,qb,mask):
        n=sums(np.ones(len(meta)),mask); den=W@n; valid=den>0; den=den[valid]; w=W[valid]; assert len(den)>=4900
        sa,sb,sqa,sqb=[sums(x,mask) for x in (a,b,qa,qb)]
        d=(w@(sa-sb))/den; r=np.sqrt((w@sqa)/den)-np.sqrt((w@sqb)/den); point=(sa-sb).sum()/n.sum(); rp=np.sqrt(sqa.sum()/n.sum())-np.sqrt(sqb.sum()/n.sum()); lo,hi=np.quantile(d,[.025,.975]); rl,rh=np.quantile(r,[.025,.975]); pv=(1+np.count_nonzero(np.abs(d-point)>=abs(point)))/(len(d)+1)
        return dict(observations=int(n.sum()),clusters=int((n>0).sum()),delta_MAE_pp=point,MAE_CI_low=lo,MAE_CI_high=hi,delta_RMSE_pp=rp,RMSE_CI_low=rl,RMSE_CI_high=rh,p_bootstrap_centered=pv)
    mask=np.ones(len(meta),bool); rows=[]
    for s in scenarios:
        for a,b in itertools.combinations(models,2):
            rows.append(dict(mixing=s[0],coefficient=s[1],model_A=a,model_B=b,**compare(A[s,a],A[s,b],Q[s,a],Q[s,b],mask)))
    for s in scenarios[1:]:
        for m in models:
            base=scenarios[0]; rows.append(dict(mixing=s[0],coefficient=s[1],model_A=m,model_B=m+'_LMM',**compare(A[s,m],A[base,m],Q[s,m],Q[base,m],mask)))
    T=pd.DataFrame(rows); order=np.argsort(T.p_bootstrap_centered.to_numpy()); adj=np.empty(len(T)); adj[order]=np.minimum(1,np.maximum.accumulate(T.p_bootstrap_centered.to_numpy()[order]*(len(T)-np.arange(len(T))))); T['p_Holm']=adj; T.to_csv(out/'01_Paired_Comparisons.csv',index=False)
    # Descriptive subgroup summaries, no additional hypothesis tests.
    C=C.reset_index(); C['mixture_type']=np.where(C.active_groups==1,'Pure','Mixed')
    for name,cols in [('02_Conditions',sk+['illumination','noise']),('03_Mixture_Type',sk+['mixture_type']),('04_Overall',sk)]:
        t=C.groupby(cols).agg(observations=('mae_pp','size'),MAE_pp=('mae_pp','mean'),MSE=('mse_pp2','mean'),**{g+'_MAE_pp':('error_'+g+'_pp',lambda x:x.abs().mean()) for g in groups}).reset_index(); t['RMSE_pp']=np.sqrt(t.pop('MSE')); t.to_csv(out/(name+'.csv'),index=False)
    D.groupby(sk).agg(observations=('accepted','size'),acceptance=('accepted','mean'),outside_fraction=('outside_fraction','mean'),delta_rms=('delta_rms','mean')).reset_index().to_csv(out/'05_Acceptance.csv',index=False)
    info=dict(status='PASS',evaluations=len(D),common_observations=len(meta),clusters=len(ci),bootstrap=B,seed=20261216,holm_tests=len(T),input_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),method='Within-fold paired mixture cluster bootstrap; percentile marginal intervals; centered approximate two-sided MAE tests, Holm across all 66 comparisons',limitations='Conditional on fixed folds and common accepted support; no field validation; subgroup tables descriptive; RMSE intervals not simultaneous')
    (out/'06_Report.json').write_text(json.dumps(info,indent=2)); print(json.dumps(info,indent=2)); print(T[(T.model_A=='Restricted_MESMA')&(T.model_B=='Expanded_MESMA')].to_string(index=False)); print('R30 R29 STATISTICS COMPLETED',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',default=r'D:\dade\Hyperspectral_NW_Iran'); main(Path(p.parse_args().root))
