from pathlib import Path
import numpy as np, pandas as pd, scipy, json, hashlib, time, argparse, itertools, os, shutil
from scipy.optimize import nnls, minimize
P=argparse.ArgumentParser(); P.add_argument('--root',default=r'D:\dade\Hyperspectral_NW_Iran'); P.add_argument('--full',action='store_true'); args=P.parse_args()
root=Path(args.root); rev=root/'12_Major_Revision'; out=rev/'R29_Nonlinear_Sensitivity'/('Full' if args.full else 'Pilot'); out.mkdir(parents=True,exist_ok=True)
lib=root/'02_Spectral_Library/USGS_EMIT_Resampled_Library.npz'; split=root/'06_Validation/Grouped_Validation_Splits.csv'; files=sorted((rev/'R18_Expanded_MESMA').glob('R18_Inputs_*.npz')); assert len(files)==10
G=['Kaolinite','Muscovite_Illite','Chlorite','Calcite','Iron_Oxides','Soil_Rock','Vegetation']; models=['FCLS','Shade_FCLS','Restricted_MESMA','Expanded_MESMA']; scenarios=[('LMM',0),*[('GBM',x) for x in [.25,.5,1]],*[('PPNMM',x) for x in [.1,.3,.5]]]
with np.load(lib,allow_pickle=False) as d: E=d['spectra'].astype(float); keys=d['sample_keys'].astype(str); mat=d['materials'].astype(str)
assert E.shape==(33,248) and np.isfinite(E).all()
mat=np.array([{'Goethite':'Iron_Oxides','Hematite':'Iron_Oxides','Rock_Background':'Soil_Rock','Soil':'Soil_Rock'}.get(x,x) for x in mat]); splits=pd.read_csv(split)
prefixes=['Chlorite_HS179','Illite_GDS4','Illite_IMt-1','Muscovite_GDS113','Muscovite_GDS116','Muscovite_HS146','Quartz_HS32','Sand_DWO-3-DEL2']; fam=np.array([next((p for p in prefixes if k.startswith(p)),k) for k in keys]); assert len(set(fam))==20
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
protocol=dict(inputs={str(p):sha(p) for p in [lib,split,*files]},script=sha(Path(__file__)),numpy=np.__version__,scipy=scipy.__version__,pandas=pd.__version__,groups=G,scenarios=scenarios,threshold=.2,starts=2,sweeps=4,pilot=not args.full,seed=20261216)
protocol=json.loads(json.dumps(protocol)); pp=out/'Protocol.json'
if pp.exists():
    previous=json.loads(pp.read_text())
    if previous != protocol:
        expected=dict(protocol,script='cd131fce86d29381ee53dfd1515cf9520452ea7ba656aefa4369319b84659476')
        assert previous==expected, 'Unexpected protocol mismatch; no migration'
        backup=out/'Before_V2'; backup.mkdir(exist_ok=True)
        for path in [pp,*out.glob('Fold_*.csv')]:
            target=backup/path.name
            if target.exists(): assert target.read_bytes()==path.read_bytes()
            else: shutil.copy2(path,target)
        tmp=pp.with_suffix('.tmp'); tmp.write_text(json.dumps(protocol,indent=2)); os.replace(tmp,pp)
        print('PROTOCOL MIGRATED; EXISTING FOLDS PRESERVED',flush=True)
else: pp.write_text(json.dumps(protocol,indent=2))

def simplex_fallback(y,M):
    # Enumerate all nonempty active faces of the seven-dimensional simplex.
    best=None; best_obj=np.inf
    for k in range(1,8):
        for ids in itertools.combinations(range(7),k):
            B=M[list(ids)]
            if k==1: v=np.ones(1)
            else:
                z=np.linalg.lstsq((B[:-1]-B[-1]).T,y-B[-1],rcond=None)[0]
                v=np.r_[z,1-z.sum()]
            if v.min() < -1e-10: continue
            v=np.maximum(v,0); v/=v.sum()
            a=np.zeros(7); a[list(ids)]=v
            obj=.5*np.sum((a@M-y)**2)
            if obj<best_obj: best,best_obj=a,obj
    assert best is not None
    g=M@(best@M-y)
    gap=float(best@g-g.min())
    if not np.isfinite(gap) or gap>1e-8:
        raise RuntimeError(f'Fallback optimality certificate failed: {gap}')
    print('SIMPLEX FALLBACK PASS | objective gap bound:',gap,flush=True)
    return best

def fit(y,M,shade=True):
    a=nnls(M.T,y,maxiter=1000)[0] if shade else np.ones(7)/7
    if not shade or a.sum()>1:
        x=a/a.sum() if a.sum()>0 else np.ones(7)/7
        r=minimize(lambda v: .5*np.sum((v@M-y)**2),x,jac=lambda v:M@(v@M-y),method='SLSQP',bounds=[(0,1)]*7,constraints=[dict(type='eq',fun=lambda v:v.sum()-1,jac=lambda v:np.ones(7))],options=dict(ftol=1e-12,maxiter=300))
        if not r.success:
            a=simplex_fallback(y,M)
        else:
            a=r.x
    assert np.isfinite(a).all() and a.min()>=-1e-7 and a.sum()<=1+1e-6
    if not shade: assert abs(a.sum()-1)<1e-6
    a=np.maximum(a,0); return a,float(np.sqrt(np.mean((a@M-y)**2)))
def predict(y,opts):
    base=tuple([0]*7); M=np.array([o[0] for o in opts]); fcls=fit(y,M,False); cache={}
    def get(s):
        if s not in cache: cache[s]=fit(y,np.array([opts[j][k] for j,k in enumerate(s)]))
        return cache[s]
    restricted=[base]+[tuple(k if i==j else 0 for i in range(7)) for j in range(7) for k in range(1,len(opts[j]))]; ranked=sorted(restricted,key=lambda s:get(s)[1]); best=ranked[0]; res=[fcls,get(base),get(best)]
    for start in ranked[:2]:
        s=start
        for sweep in range(4):
            prev=s
            for j in (range(7) if sweep%2==0 else range(6,-1,-1)):
                for k in range(len(opts[j])):
                    t=s[:j]+(k,)+s[j+1:]
                    if get(t)[1]<get(s)[1]-1e-10: s=t
            if s==prev: break
        if get(s)[1]<get(best)[1]: best=s
    return res+[get(best)],len(cache)
# Validate all folds before starting any fit.
inputs=[]
for rep,p in enumerate(files,1):
    with np.load(p,allow_pickle=False) as d: d={k:d[k] for k in d.files}
    a=d['truth']; ids=d['spectral_ids']; L=d['illumination']; N=d['noise_scale']; Y=d['observed']; mix=d['mixture']; assert a.shape==ids.shape==(1800,7) and Y.shape==(1800,248); assert np.isfinite(a).all() and np.isfinite(Y).all() and a.min()>=0 and np.allclose(a.sum(1),1) and ids.min()>=0 and ids.max()<33
    assert set(np.round(L,6))=={.4,.7,1.} and set(N)=={0,.5,1.}; opts=[]
    for j,g in enumerate(G):
        row=splits[(splits.repeat==rep)&(splits.group==g)]; assert len(row)==1; row=row.iloc[0]; train=row.training_families.split('|'); held=row.heldout_family
        assert held not in train and set(train)|{held}==set(fam[mat==g]); assert np.all(mat[ids[:,j]]==g) and np.all(fam[ids[:,j]]==held)
        means=np.array([E[(fam==f)&(mat==g)].mean(0) for f in train]); opts.append(np.vstack([means.mean(0),means]))
    weighted=a[:,:,None]*E[ids]; s=weighted.sum(1); cross=sum(weighted[:,i]*weighted[:,j] for i in range(7) for j in range(i+1,7)); assert np.max(np.abs(Y[N==0]-L[N==0,None]*s[N==0]))<2e-6,'Noiseless reconstruction mismatch'
    unique=np.unique(mix); assert len(unique)==200
    for m in unique:
        ix=np.flatnonzero(mix==m); assert len(ix)==9 and len(set(zip(L[ix],N[ix])))==9 and np.allclose(a[ix],a[ix[0]]) and np.all(ids[ix]==ids[ix[0]])
    chosen=unique if args.full else np.random.default_rng(20261216+rep).choice(unique,2,replace=False)
    inputs.append((rep,d,opts,s,cross,np.flatnonzero(np.isin(mix,chosen))))
print('INPUT AND LEAKAGE CHECK: PASS',flush=True); start=time.time(); new=0; paths=[]
for rep,d,opts,s,cross,indices in inputs:
    for typ,coef in scenarios:
        path=out/f'Fold_{rep:02d}_{typ}_{coef:g}.csv'; paths.append(path)
        if path.exists():
            old=pd.read_csv(path); assert len(old)==len(indices)*4 and not old.duplicated(['row','model']).any() and set(old.row)==set(indices) and set(old.model)==set(models); continue
        rows=[]
        for i in indices:
            delta=np.zeros(248) if typ=='LMM' else coef*(cross[i] if typ=='GBM' else s[i]**2)*d['illumination'][i]; y=d['observed'][i]+delta
            pred,count=predict(y,opts)
            for model,(a,r) in zip(models,pred):
                b=float(a.sum()); ok=b>=.2; f=a/b if ok else np.full(7,np.nan); truth=d['truth'][i]; err=100*(f-truth)
                rows.append(dict(repeat=rep,row=i,mixture=d['mixture'][i],mixing=typ,coefficient=coef,illumination=d['illumination'][i],noise=d['noise_scale'][i],active_groups=int(np.count_nonzero(truth)),model=model,brightness=b,accepted=ok,spectral_rmse=r,mae_pp=np.mean(abs(err)),mse_pp2=np.mean(err**2),delta_rms=np.sqrt(np.mean(delta**2)),outside_fraction=np.mean((y<0)|(y>1)),expanded_candidates=count,**{f'error_{g}_pp':v for g,v in zip(G,err)}))
            new+=1
        tmp=path.with_suffix('.tmp'); pd.DataFrame(rows).to_csv(tmp,index=False); os.replace(tmp,path); print('SAVED',path.name,'elapsed min',round((time.time()-start)/60,2),flush=True)
D=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True); expected=sum(len(x[-1]) for x in inputs)*7*4; assert len(D)==expected and not D.duplicated(['repeat','row','mixing','coefficient','model']).any()
# Fixed support across all 28 model/scenario combinations.
D['common']=D.groupby(['repeat','row']).accepted.transform('all'); D.to_csv(out/'All_Results.csv',index=False)
keys=['mixing','coefficient','model']; summary=D.groupby(keys).agg(observations=('accepted','size'),acceptance=('accepted','mean'),spectral_rmse=('spectral_rmse','mean'),outside_fraction=('outside_fraction','mean'),delta_rms=('delta_rms','mean')).reset_index(); summary.to_csv(out/'Acceptance.csv',index=False)
C=D[D.common].copy(); assert len(C)>0
for name,cols in [('Summary',keys),('By_Condition',keys+['illumination','noise']),('By_Mixture_Type',keys+['active_groups'])]:
    T=C.groupby(cols).agg(observations=('mae_pp','size'),MAE_pp=('mae_pp','mean'),MSE=('mse_pp2','mean'),**{f'MAE_{g}_pp':(f'error_{g}_pp',lambda x:x.abs().mean()) for g in G}).reset_index(); T['RMSE_pp']=np.sqrt(T.pop('MSE')); T.to_csv(out/(name+'.csv'),index=False)
report=dict(status='PASS',evaluations=len(D),common_observations=int(C[['repeat','row']].drop_duplicates().shape[0]),new_spectra=new,elapsed_seconds=time.time()-start); (out/'Report.json').write_text(json.dumps(report,indent=2)); print(json.dumps(report,indent=2)); print(pd.read_csv(out/'Summary.csv').iloc[:,:5].to_string(index=False)); print('R29 COMPLETED',out)
