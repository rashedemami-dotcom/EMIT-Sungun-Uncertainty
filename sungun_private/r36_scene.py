import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import io,zipfile,json,hashlib
import numpy as np,pandas as pd
from rasterio.io import MemoryFile
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from pathlib import Path
wdir=Path('sungun_private')
z=zipfile.ZipFile(wdir/'input/Sungun_Final_Revised_Results.zip')
p=np.load('upload/R35_L2B_Compact.npz',allow_pickle=False)
lib=np.load(wdir/'Sungun_Seven_Group_Candidates.npz',allow_pickle=False)
keys=p['source_keys']; mask=p['valid_mask']; inv=p['source_inverse']; ids,first=np.unique(inv,return_index=True)
assert np.array_equal(ids,np.arange(len(keys)))
def read_map(name):
 with MemoryFile(z.read(name)) as mf,mf.open() as ds:
  x=ds.read(masked=True).filled(np.nan).transpose(1,2,0)[mask]
  assert np.array_equal(x,x[first][inv],equal_nan=True)
  return x[first].astype('float64'),ds.descriptions
X,descr=read_map('07_Maps/Sungun_Reflectance_60m.tif')
U,_=read_map('07_Maps/Sungun_Uncertainty_60m.tif')
wl=lib['wavelengths'];L=lib['spectra'];lg=lib['groups'];ln=lib['sample_keys']
assert np.allclose([float(s.split()[0]) for s in descr],wl,atol=.001)
inventory=pd.read_csv(io.BytesIO(z.read('02_Spectral_Library/Final_Endmember_Candidate_Inventory.csv')))
assert np.array_equal(inventory.sample_key,ln) and np.array_equal(inventory.model_group,lg)
assert X.shape==(18712,248) and L.shape==(33,248)
# Fixed central band window for retrieval. All 248 bands retained in candidate spectra.
band=(wl>=450)&(wl<=2450)
def unit(x):
 return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
def angle(a,b):
 return np.degrees(np.arccos(np.clip(unit(a)@unit(b).T,-1,1)))
Y=unit(X[:,band]);Lb=L[:,band]
# Train candidate SNR control; no test exclusions on brightness or SNR.
snr=np.median(X[:,band]/np.maximum(U[:,band],1e-9),axis=1)
assert np.all(np.isfinite(snr))
blocks,bi=np.unique(keys//16,axis=0,return_inverse=True)
rng=np.random.default_rng(20261227)
# assign whole native blocks to 5 balanced folds (random seed, no labels)
perm=rng.permutation(len(blocks)); fblock=np.empty(len(blocks),int)
for j,b in enumerate(perm):fblock[b]=j%5
fold=fblock[bi]
N=18712
pred_scene=np.full(N,np.nan);pred_scene_full=np.full(N,np.nan)
pred_lib=angle(X[:,band],Lb).min(1)
pred_lib_full=angle(X,L).min(1)
scene_all=[]; row_all=[]; safety=[]
groups_order=['Kaolinite','Muscovite_Illite','Chlorite','Calcite','Iron_Oxides','Soil_Rock','Vegetation']
local_calc=(wl>=2180)&(wl<=2420)
left=(wl>=2165)&(wl<=2195);right=(wl>=2405)&(wl<=2435);center=(wl>=2300)&(wl<=2380)
local=(wl>=2200)&(wl<=2400)
def feature(A):
 l=A[:,left].mean(1);r=A[:,right].mean(1)
 cont=l[:,None]+(r-l)[:,None]*(wl[None,:]-wl[left].mean())/(wl[right].mean()-wl[left].mean())
 valid=(cont[:,local]>0).all(1)&(cont[:,center]>0).all(1)
 depth=np.full((len(A),len(wl)),np.nan)
 depth[valid]=1-A[valid]/np.maximum(cont[valid],1e-12)
 mshift=np.full(len(A),np.nan);dm=np.full(len(A),np.nan)
 if valid.any():
  dd=depth[valid][:,center]; ix=np.argmax(dd,axis=1);mshift[valid]=wl[center][ix];dm[valid]=dd[np.arange(len(dd)),ix]
 return depth,valid,mshift,dm
DF,vf,cwl,dep=feature(X);DT,vt,tl,td=feature(L)
assert vt.all()
# calcite local shape score: cosine between positive continuum-removed depths,
# abstain if absorption vector norm too small (zero only, no fitted threshold).
def local_sim(A,B):
 aa=np.maximum(A[:,local],0);bb=np.maximum(B[:,local],0)
 valid=np.isfinite(aa).all(1)&(np.linalg.norm(np.nan_to_num(aa),axis=1)>1e-10)
 out=np.full((len(aa),len(bb)),np.nan)
 out[valid]=unit(aa[valid])@unit(bb).T
 return out
LS=local_sim(DF,DT)
calc=np.flatnonzero(lg=='Calcite');lib_all_angles=angle(X[:,band],Lb)
for f in range(5):
 te=np.flatnonzero(fold==f);tr0=np.flatnonzero(fold!=f)
 dist=cKDTree(keys[te]).query(keys[tr0],k=1,p=np.inf)[0]
 tr=tr0[dist>2];eligible=tr[snr[tr]>=5]
 assert len(eligible)>1000 and not np.intersect1d(te,eligible).size
 # PCA fit on eligible training pixels, 12 PCs, no whitening.
 pca=PCA(n_components=12,svd_solver='randomized',random_state=20261227+f)
 P=pca.fit_transform(Y[eligible])
 # Remove isolated spectral outliers via 8-neighbor distance in PC space.
 nn=cKDTree(P).query(P,k=9)[0][:,-1]
 good=nn<=np.percentile(nn,95)
 poolids=np.flatnonzero(good);M=P[good]
 # PPI-inspired quantile extremes: 0.5% tails of 512 deterministic random directions.
 rng2=np.random.default_rng(20261227+f)
 dirs=unit(rng2.standard_normal((512,12)))
 votes=np.zeros(len(M),int);k=max(1,int(np.ceil(.005*len(M))))
 for lo in range(0,len(dirs),64):
  pr=M@dirs[lo:lo+64].T
  low=np.argpartition(pr,k-1,axis=0)[:k]
  high=np.argpartition(pr,len(M)-k,axis=0)[-k:]
  votes+=np.bincount(np.r_[low.ravel(),high.ravel()],minlength=len(M))
 pool=np.flatnonzero(votes>0)
 # Diversity in PC space among extreme candidates: max-min distance, tie by vote.
 Z=M[pool]; vv=votes[pool]
 chosen=[int(np.argmax(vv))]; mind=np.sum((Z-Z[chosen[0]])**2,axis=1)
 for j in range(1,33):
  mind[chosen]=-1
  i=int(np.argmax(mind));chosen.append(i);mind=np.minimum(mind,np.sum((Z-Z[i])**2,axis=1))
 jj=pool[np.array(chosen)];ii=eligible[poolids[jj]]
 assert len(np.unique(ii))==33 and np.all(fold[ii]!=f)
 S=X[ii]
 A=angle(S[:,band],Lb); AF=angle(S,L)
 idx=A.argmin(1);best=A.min(1)
 # margin to best different group, not just another spectrum of same class.
 margin=np.array([A[j,lg!=lg[ir]].min()-best[j] for j,ir in enumerate(idx)])
 Ss=angle(X[te][:,band],S[:,band]);pred_scene[te]=Ss.min(1)
 pred_scene_full[te]=angle(X[te],S).min(1)
 sub=local_sim(DF[ii],DT)
 for j,i in enumerate(ii):
  row_all.append(dict(fold=f,candidate=j,source_row=int(keys[i,0]),source_col=int(keys[i,1]),
   source_index=int(i),ppi_votes=int(votes[jj[j]]),snr=float(snr[i]),nearest_group=str(lg[idx[j]]),
   reference=str(ln[idx[j]]),sam=float(best[j]),full_sam=float(AF[j].min()),
   intergroup_margin=float(margin[j]),calcite_depth=float(dep[i]),calcite_center_nm=float(cwl[i]),
   calcite_local_score=float(np.nanmax(sub[j,calc])) if np.isfinite(sub[j,calc]).any() else None))
 scene_all.append(ii)
 print('FOLD',f,'test',len(te),'train',len(tr),'eligible',len(eligible),'pool',len(pool),'PCA variance',pca.explained_variance_ratio_.sum(),'guard min',float(dist[dist>2].min()),'nearest labels',dict(zip(*np.unique(lg[idx],return_counts=True))),'median SAM scene/lib',np.median(pred_scene[te]),np.median(pred_lib[te]),flush=True)
 safety.append(dict(fold=f,train=int(len(tr)),eligible=int(len(eligible)),test=int(len(te)),pool=int(len(pool)),pc_var=float(pca.explained_variance_ratio_.sum()),minimum_guard=float(dist[dist>2].min())))
assert np.isfinite(pred_scene).all()
def summ(x):return [float(t) for t in np.percentile(x,[25,50,75,90,95])]
print('HOLDOUT central angles scene',summ(pred_scene),'library',summ(pred_lib),'scene wins',np.mean(pred_scene<pred_lib))
print('HOLDOUT FULL angles scene',summ(pred_scene_full),'library',summ(pred_lib_full),'scene wins',np.mean(pred_scene_full<pred_lib_full))
R=pd.DataFrame(row_all)
print('candidate counts',R.groupby('nearest_group').agg(count=('sam','size'),median_sam=('sam','median'),margin=('intergroup_margin','median'),folds=('fold','nunique')).to_string())
print('unique extracted:',R.source_index.nunique(),'median library SAM',R.sam.median(),'median class gap',R.intergroup_margin.median())
# Diagnostic: L2B ID 215 is specific calcite reference; all comparison after scene extraction.
m=pd.read_csv(wdir/'mineral_grouping_matrix.csv').set_index('Index')
ids2=p['group_2_mineral_id'].astype(int);has=ids2>0
mapped=m.reindex(ids2)['Calcite'].to_numpy()>0
base='12_Major_Revision/R19_Real_Expanded_MESMA/Maps/'
old,_=read_map('07_Maps/MESMA_Normalized_Abundances.tif');new,_=read_map(base+'Expanded_Abundance_Percent.tif')
common=np.isfinite(old).all(1)&np.isfinite(new).all(1)&p['aligned_mask']
nearest=np.argmin(lib_all_angles,axis=1)
calc_sam=lib_all_angles[:,calc].min(1)
lc=np.full(N,np.nan);lv=np.isfinite(LS[:,calc]).all(1);lc[lv]=LS[lv][:,calc].max(1)
def diag(label,sel):
 q=common&sel
 print(label,'N',q.sum(),'calc nearest%',100*np.mean(lg[nearest[q]]=='Calcite'),'SAM median',np.median(calc_sam[q]),
       'continuum depth median',np.nanmedian(dep[q]),'min center median',np.nanmedian(cwl[q]),'local sim median',np.nanmedian(lc[q]),
       'old zero%',100*np.mean(old[q,3]==0),'new zero%',100*np.mean(new[q,3]==0),
       'near class',dict(zip(*np.unique(lg[nearest[q]],return_counts=True))))
 return dict(label=label,n=int(q.sum()),nearest_calcite_pct=float(100*np.mean(lg[nearest[q]]=='Calcite')),
   median_calcite_sam=float(np.median(calc_sam[q])),median_depth=float(np.nanmedian(dep[q])),
   median_center_nm=float(np.nanmedian(cwl[q])),median_local_similarity=float(np.nanmedian(lc[q])),
   old_zero_pct=float(100*np.mean(old[q,3]==0)),new_zero_pct=float(100*np.mean(new[q,3]==0)))
diags=[diag('L2B_calcite_associated',mapped&has),diag('L2B_ID215_Calcite_WS272',ids2==215),diag('L2B_other_detected',has&~mapped)]
print('calcite library feature',[(str(ln[i]),float(tl[i]),float(td[i])) for i in calc])
for name,score in [('full central window SAM to calcite',-calc_sam),('local absorption shape similarity',lc),('local depth',dep)]:
 q=common&has&np.isfinite(score)
 print('calcite diagnostic AUC',name,q.sum(),roc_auc_score(mapped[q],score[q]))
# nearest model difference only; R37 performs matched unmixing.
print('scene calcite nearest candidates',R[R.nearest_group=='Calcite'].to_string(index=False))
np.savez_compressed(wdir/'r36_scene_internal.npz',source_keys=keys,fold=fold,scene_indices=np.array(scene_all),scene_spectra=X[np.array(scene_all)],wavelengths=wl,heldout_sam_scene=pred_scene,heldout_sam_library=pred_lib,heldout_sam_scene_full=pred_scene_full,heldout_sam_library_full=pred_lib_full)
R.to_csv(wdir/'r36_candidates_internal.csv',index=False)
(wdir/'r36_summary_internal.json').write_text(json.dumps({'folds':safety,'diagnostics':diags,'scene_angles':summ(pred_scene),'library_angles':summ(pred_lib),'scene_full_angles':summ(pred_scene_full),'library_full_angles':summ(pred_lib_full),'wins':float(np.mean(pred_scene<pred_lib))},indent=2))
