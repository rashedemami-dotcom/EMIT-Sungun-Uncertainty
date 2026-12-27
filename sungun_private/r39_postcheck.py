import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import numpy as np,pandas as pd,zipfile,json
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from rasterio.io import MemoryFile
from pathlib import Path
w=Path('sungun_private')
s=json.loads((w/'r39_summary_internal.json').read_text())
p=np.load('upload/R35_L2B_Compact.npz');r=np.load(w/'r36_scene_internal.npz');ter=np.load(w/'r39_terrain_internal.npz');corr=np.load(w/'r39_correction_internal.npz');raw=np.load(w/'r37_checkpoint_internal.npz');l=np.load(w/'Sungun_Seven_Group_Candidates.npz'); fold=r['fold'];key=p['source_keys'];q=corr['common'];inv=p['source_inverse'];mask=p['valid_mask'];_,fi=np.unique(inv,return_index=True)
assert np.array_equal(key,corr['source_keys']) and np.array_equal(key,ter['source_keys'])
z=zipfile.ZipFile(w/'input/Sungun_Final_Revised_Results.zip')
with MemoryFile(z.read('07_Maps/Sungun_Reflectance_60m.tif')) as mf,mf.open() as ds:X=ds.read(masked=True).filled(np.nan).transpose(1,2,0)[mask][fi].astype(float)
mods=[x['model'] for x in s['metrics'] if x['model']!='Raw_A33']
xi=(l['wavelengths']>=450)&(l['wavelengths']<=2450)
r0=raw['A33_Library__rmse'];g0=raw['A33_Library__library_group']/np.maximum(raw['A33_Library__brightness'][:,None],1e-12)
def rho(x,y):return float(spearmanr(x,y).statistic)
blocks,bi=np.unique(key//16,axis=0,return_inverse=True); b=np.unique(bi[q]);rng=np.random.default_rng(20261227)
weights=np.stack([np.bincount(rng.choice(b,len(b),replace=True),minlength=len(blocks)) for _ in range(500)])
wg=weights@np.bincount(bi[q],minlength=len(blocks))
print('common N',q.sum(),'grid',q[inv].sum(),'blocks',len(b))
mat=pd.read_csv(w/'mineral_grouping_matrix.csv').set_index('Index')
targetdict={'Kaolinite':['Kaolinite'],'Muscovite_Illite':['Illite+Muscovite'],'Chlorite':['Chlorite'],'Calcite':['Calcite'],'Iron_Oxides':['Hematite','Goethite']}
def boot_auc_delta(y,a,c,bids):
 def pre(s):
  o=np.argsort(s,kind='stable')
  return o,np.r_[0,np.flatnonzero(np.diff(s[o]))+1]
 pa,pb=pre(a),pre(c)
 def calc(ww,prep):
  o,st=prep; yy=y[o]; w=ww[o]
  pp=np.add.reduceat(w*yy,st);nn=np.add.reduceat(w*~yy,st)
  return float((pp*(np.cumsum(nn)-.5*nn)).sum()/(pp.sum()*nn.sum()))
 vals=[]
 for k in weights:
  ww=k[bids].astype(float)
  if ww[y].sum() and ww[~y].sum():vals.append(calc(ww,pb)-calc(ww,pa))
 return [float(v) for v in np.percentile(vals,[2.5,50,97.5])],len(vals)
rows=[]
for nm in mods:
 dem,method=nm.split('_');i=ter[dem+'__inc'];cz=ter[dem+'__cz'];eligible=i>=.2;mean=np.full(len(i),np.nan);shift=np.full(len(i),np.nan);C_all=[]
 for f in range(5):
  te0=np.flatnonzero(fold==f);tr0=np.flatnonzero((fold!=f)&eligible);tr=tr0[cKDTree(key[te0]).query(key[tr0],p=np.inf)[0]>2];te=te0[eligible[te0]]
  Y=X[tr][:,xi].mean(1,keepdims=True) if method=='broadband' else X[tr]
  c=i[tr]-i[tr].mean(); yc=Y-Y.mean(0); a=c@yc/(c@c); b=Y.mean(0)-a*i[tr].mean();R2=(c@yc)**2/np.maximum((c@c)*np.sum(yc**2,axis=0),1e-30)
  good=(a>0)&(b>=0)&(R2>=.02);C=b[good]/a[good];factor=np.ones((len(te),len(a)));factor[:,good]=(cz[te,None]+C)/(i[te,None]+C);factor=np.clip(factor,.5,2)
  assert np.max(np.abs(factor.mean(1)-corr[nm+'__fmean'][te]))<1e-10
  facC=np.full(len(a),np.nan);facC[good]=C;C_all.append(facC)
  v=X[te]*factor;mean[te]=v.mean(1)
  shift[te]=np.degrees(np.arccos(np.clip((X[te]*v).sum(1)/np.maximum(np.linalg.norm(X[te],axis=1)*np.linalg.norm(v,axis=1),1e-12),-1,1)))
 g=corr[nm+'__group']/np.maximum(corr[nm+'__brightness'][:,None],1e-12)
 tv=.5*np.abs(g-g0).sum(1);delta=corr[nm+'__rmse']-r0;boots=(weights@np.bincount(bi[q],weights=delta[q],minlength=len(blocks)))/wg
 row={'model':nm,'rho_reflectance_raw_same_support':rho(i[eligible],X.mean(1)[eligible]),'rho_reflectance_corrected_same_support':rho(i[eligible],mean[eligible]),'spectral_shape_shift_deg_p50_p95':np.percentile(shift[q],[50,95]).tolist(),'group_TV_gt_0.05_pct':float(100*np.mean(tv[q]>.05)),'group_TV_gt_0.10_pct':float(100*np.mean(tv[q]>.10)),'rmse_delta_blockboot_2p5_50_97p5':np.percentile(boots,[2.5,50,97.5]).tolist(),'auc_delta_blockboot':{}}
 for j,(gname,cols) in enumerate(targetdict.items()):
  gr=1 if gname=='Iron_Oxides' else 2
  ids=p[f'group_{gr}_mineral_id'].astype(int);bd=p[f'group_{gr}_band_depth'];flags=mat.reindex(ids)[cols].to_numpy(float); pos=(flags>0).any(1);amb=(flags<0).any(1)&~pos
  sel=q&(ids>0)&np.isfinite(bd)&(bd>0)&~amb
  row['auc_delta_blockboot'][gname]=boot_auc_delta(pos[sel],g0[sel,j],g[sel,j],bi[sel])
 rows.append(row);np.save(w/(nm+'_C_folds_internal.npy'),np.asarray(C_all))
 print(json.dumps(row),flush=True)
s['postcheck']={'block_size_native':16,'replicates':500,'common_grid_count':int(q[inv].sum()),'common_blocks':len(b),'rows':rows}
(w/'r39_summary_internal.json').write_text(json.dumps(s,indent=2))
