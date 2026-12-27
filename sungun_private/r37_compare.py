import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import io,time,json,zipfile,numpy as np,pandas as pd
from pathlib import Path
from rasterio.io import MemoryFile
from sklearn.metrics import roc_auc_score,average_precision_score
from scipy.stats import spearmanr
from r37_solver import Fit
from collections import defaultdict
w=Path('sungun_private')
z=zipfile.ZipFile(w/'input/Sungun_Final_Revised_Results.zip')
p=np.load('upload/R35_L2B_Compact.npz',allow_pickle=False)
r=np.load(w/'r36_scene_internal.npz',allow_pickle=False)
l=np.load(w/'Sungun_Seven_Group_Candidates.npz',allow_pickle=False)
assert np.array_equal(p['source_keys'],r['source_keys'])
fold=r['fold'];n=len(fold);keys=p['source_keys']
mask=p['valid_mask'];inv=p['source_inverse'];_,first=np.unique(inv,return_index=True)
def get(nm):
 with MemoryFile(z.read('07_Maps/'+nm)) as mf,mf.open() as ds:
  a=ds.read(masked=True).filled(np.nan).transpose(1,2,0)[mask]
  assert np.array_equal(a,a[first][inv],equal_nan=True)
  return a[first].astype(float)
X=get('Sungun_Reflectance_60m.tif');U=get('Sungun_Uncertainty_60m.tif')
assert X.shape==(18712,248)
L=l['spectra'];lg=l['groups'];S=r['scene_spectra']
F=pd.read_csv(io.BytesIO(z.read('02_Spectral_Library/Physical_Family_Inventory.csv')))
assert np.array_equal(F['sample'],l['sample_keys'])
families=F['physical_family'].unique()
Fspec=np.stack([L[F.physical_family==g].mean(0) for g in families])
Fg=np.array([F.loc[F.physical_family==g,'group'].iloc[0] for g in families])
assert len(Fspec)==20
R=pd.read_csv(w/'r36_candidates_internal.csv')
groups=['Kaolinite','Muscovite_Illite','Chlorite','Calcite','Iron_Oxides','Soil_Rock','Vegetation','Unassigned']
# R36 nearest-group labels are *not* mineral labels. A strict proxy only, for exploratory scoring.
# Calcite candidates fail the R36 diagnostic absorption test and are left unassigned.
ok=(R.sam<=10)&(R.intergroup_margin>=1)&(R.nearest_group!='Calcite')
R['proxy']=R.nearest_group.where(ok,'Unassigned')
models=['A33_Library','B33_Scene','C33_Hybrid','A20_Family_Control','C66_Union_Control']
sizes=dict(zip(models,[33,33,33,20,66]))
res={name:{'rmse':np.zeros(n),'sam':np.zeros(n),'brightness':np.zeros(n),'kkt':np.zeros(n),'nz':np.zeros(n,dtype='int16'),'library_group':np.zeros((n,8)),'proxy_group':np.zeros((n,8)),'scene_raw':np.zeros(n)} for name in models}
stability=defaultdict(list);foldrows=[];cover=defaultdict(list)
start=time.time()
def grp(A,labels):
 return np.stack([A[:,labels==g].sum(1) for g in groups],axis=1)
def rmse(Y,P):return np.sqrt(np.mean((Y-P)**2,axis=1))
def sam(Y,P):
 c=np.sum(Y*P,axis=1)/np.maximum(np.linalg.norm(Y,axis=1)*np.linalg.norm(P,axis=1),1e-12)
 return np.degrees(np.arccos(np.clip(c,-1,1)))
for f in range(5):
 te=np.flatnonzero(fold==f)
 assert np.all(fold[r['scene_indices'][f]]!=f)
 sr=R[R.fold==f].sort_values('candidate')
 assert np.array_equal(sr.source_index.to_numpy(),r['scene_indices'][f])
 proxy=sr.proxy.to_numpy()
 unknown=np.repeat('Unassigned',33)
 D={
 'A33_Library':(L,lg,lg,0),
 'B33_Scene':(S[f],unknown,proxy,33),
 'C33_Hybrid':(np.vstack([Fspec,S[f,:13]]),np.r_[Fg,unknown[:13]],np.r_[Fg,proxy[:13]],13),
 'A20_Family_Control':(Fspec,Fg,Fg,0),
 'C66_Union_Control':(np.vstack([L,S[f]]),np.r_[lg,unknown],np.r_[lg,proxy],33)}
 # Fixed 40 per fold and 20 perturbations per point across primary models.
 rng=np.random.default_rng(20261227+f)
 sub=rng.choice(te,40,replace=False)
 Ynoise=(X[sub,None,:]+rng.standard_normal((40,20,248))*U[sub,None,:]).reshape(-1,248)
 for name,(E,known,lab,ns) in D.items():
  ft=Fit(E);a,k,pred=ft.batch(X[te]);bri=a.sum(1)
  assert np.min(a)>=-1e-10 and np.max(bri)<=1+1e-8 and np.max(k)<1e-4
  re=res[name];re['rmse'][te]=rmse(X[te],pred);re['sam'][te]=sam(X[te],pred);re['brightness'][te]=bri;re['kkt'][te]=k;re['nz'][te]=(a>1e-6).sum(1)
  re['library_group'][te]=grp(a,known);re['proxy_group'][te]=grp(a,lab)
  re['scene_raw'][te]=a[:,-ns:].sum(1) if ns else 0
  cover[name].append([g for g in groups[:-1] if g in lab])
  if name in models[:3]:
   an,kn,pn=ft.batch(Ynoise);assert np.max(kn)<1e-4
   orig=a[np.searchsorted(te,sub)]
   assert np.array_equal(te[np.searchsorted(te,sub)],sub)
   # Coefficients include shade as final component; total variation distance in [0,1].
   aa=np.c_[orig,1-orig.sum(1)]
   nn=np.c_[an,1-an.sum(1)].reshape(40,20,-1)
   tv=.5*np.abs(nn-aa[:,None,:]).sum(2)
   # Library-group scores plus unknown scene and shade, no physical labels forced.
   gg=np.c_[grp(orig,known),1-orig.sum(1)]
   gn=np.c_[grp(an,known),1-an.sum(1)].reshape(40,20,-1)
   tvg=.5*np.abs(gn-gg[:,None,:]).sum(2)
   rstd=np.std(rmse(Ynoise,pn).reshape(40,20),axis=1)
   stability[name].append((tv,tvg,rstd))
  fr=dict(fold=f,model=name,n=int(len(te)),median_rmse=float(np.median(re['rmse'][te])),mean_rmse=float(re['rmse'][te].mean()),median_sam=float(np.median(re['sam'][te])),coverage=float(np.mean(bri>=.2)),kkt_max=float(np.max(k)),fallbacks=ft.fallbacks)
  foldrows.append(fr);print(fr,'elapsed',round(time.time()-start,1),flush=True)
 # save incremental scratch checkpoint after each fold
 np.savez_compressed(w/'r37_checkpoint_internal.npz',fold=fold,completed_fold=f,**{name+'__'+k:v for name,d in res.items() for k,v in d.items()})
common=np.logical_and.reduce([res[nm]['brightness']>=.2 for nm in models[:3]])
print('COMMON primary accepted',int(common.sum()),'grid',int(common[inv].sum()),'pct',common.mean(),flush=True)
summary=[]
for name in models:
 re=res[name];b=re['brightness'];active=b>=.2
 q={'model':name,'N':n,'count_refs':sizes[name],'mean_rmse':float(re['rmse'].mean()),'median_rmse':float(np.median(re['rmse'])),'p95_rmse':float(np.percentile(re['rmse'],95)), 'median_sam':float(np.median(re['sam'])),'p95_sam':float(np.percentile(re['sam'],95)),
  'coverage':float(active.mean()),'mean_brightness':float(b.mean()),'median_active_coeff':float(np.median(re['nz'])),
  'common_mean_rmse':float(re['rmse'][common].mean()),'common_median_sam':float(np.median(re['sam'][common])),
  'mean_scene_fraction_common':float(np.mean(re['scene_raw'][common]/b[common])),
  'mean_proxy_unassigned_fraction_common':float(np.mean(re['proxy_group'][common,7]/b[common])),'max_kkt':float(re['kkt'].max()),'paired_win_vs_A':float(np.mean(re['rmse']<res['A33_Library']['rmse']-1e-10))}
 if name in models[:3]:
  a,b2,c=[np.concatenate([v[k] for v in stability[name]],axis=0) for k in range(3)]
  q.update(tv_coeff_median=float(np.median(a)),tv_coeff_p95=float(np.percentile(a,95)),tv_group_median=float(np.median(b2)),tv_group_p95=float(np.percentile(b2,95)),perturbed_rmse_sd_median=float(np.median(c)))
 summary.append(q)
print('MODEL SUMMARY\n',pd.DataFrame(summary).to_string(index=False),flush=True)
# nested sanity checks; A20 family means are within convex hull of A33 raw spectra;
# C33 includes A20 as subset; C66 includes A33 and B33.
for new,old in [('A33_Library','A20_Family_Control'),('C33_Hybrid','A20_Family_Control'),('C66_Union_Control','A33_Library'),('C66_Union_Control','B33_Scene')]:
 diff=res[new]['rmse']-res[old]['rmse'];print('NESTED',new,old,'violations',int((diff>1e-7).sum()),'max',diff.max())
# L2B reference-label agreement only. Same support and group mapping as R35.
m=pd.read_csv(w/'mineral_grouping_matrix.csv').set_index('Index')
targetdict={'Kaolinite':['Kaolinite'],'Muscovite_Illite':['Illite+Muscovite'],'Chlorite':['Chlorite'],'Calcite':['Calcite'],'Iron_Oxides':['Hematite','Goethite']}
aucs=[]
for g,cols in targetdict.items():
 gr=1 if g=='Iron_Oxides' else 2
 ids=p[f'group_{gr}_mineral_id'].astype(int);bd=p[f'group_{gr}_band_depth']
 flags=m.reindex(ids)[cols].to_numpy(float)
 pos=(flags>0).any(1);amb=(flags<0).any(1)&~pos
 q=common&(ids>0)&np.isfinite(bd)&(bd>0)&~amb
 ix=groups.index(g);yp=pos[q]
 row={'group':g,'positive':int(yp.sum()),'negative':int((~yp).sum())}
 for nm in models:
  d=res[nm];score=d['library_group'][:,ix]/np.maximum(d['brightness'],1e-12)
  if nm=='B33_Scene':
   # If target proxy absent in any fold, no comparable pooled AUC.
   if not all(g in gg for gg in cover[nm]):row[nm]=None;continue
   score=d['proxy_group'][:,ix]/np.maximum(d['brightness'],1e-12)
  row[nm]=float(roc_auc_score(yp,score[q]))
  if nm=='C33_Hybrid':
   pp=d['proxy_group'][:,ix]/np.maximum(d['brightness'],1e-12)
   row['C33_with_strict_proxy']=float(roc_auc_score(yp,pp[q]))
  if nm in models[:3] and nm!='B33_Scene':
   row[nm+'_zero_positive_pct']=float(100*np.mean(score[q&pos]==0))
 aucs.append(row)
print('L2B AUC COMMON\n',pd.DataFrame(aucs).to_string(index=False))
print('PROXY presence',cover['B33_Scene'])
(w/'r37_summary_internal.json').write_text(json.dumps({'model_summary':summary,'fold_rows':foldrows,'common':int(common.sum()),'auc':aucs,'proxy_presence':cover},indent=2))
print('R37 DONE',time.time()-start)
