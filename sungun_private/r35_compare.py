import zipfile, json, numpy as np, pandas as pd, hashlib
from rasterio.io import MemoryFile
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, average_precision_score
from pathlib import Path
w=Path('sungun_private')
z=zipfile.ZipFile(w/'input/Sungun_Final_Revised_Results.zip')
p=np.load('upload/R35_L2B_Compact.npz',allow_pickle=False)
mat=pd.read_csv(w/'mineral_grouping_matrix.csv').set_index('Index')
m=json.loads(str(p['metadata_json']))
assert np.array_equal(mat.index,m['index']) and np.array_equal(mat.Group,m['group'])
assert np.array_equal(mat.Name,m['name']) and np.array_equal(mat.Record,m['record'])
mask=p['valid_mask']; inv=p['source_inverse']; keys=p['source_keys']; unique,first=np.unique(inv,return_index=True)
assert np.array_equal(unique,np.arange(len(keys))) and len(keys)==18712 and mask.sum()==25855
def read(f):
 with MemoryFile(z.read(f)) as mf,mf.open() as ds:
  return ds.read(masked=True),ds.transform,ds.crs,ds.descriptions
base='12_Major_Revision/R19_Real_Expanded_MESMA/Maps/'
v,t,crs,_=read('07_Maps/Sungun_Valid_Mask_60m.tif')
assert np.array_equal(v[0].filled(0).astype(bool),mask)
def extract(f,scale):
 a,tt,cc,desc=read(f);assert tt==t and cc==crs
 a=a.filled(np.nan).transpose(1,2,0)[mask]*scale
 assert np.array_equal(a,a[first][inv],equal_nan=True)
 return a[first],desc
a,desc=extract('07_Maps/MESMA_Normalized_Abundances.tif',100)
b,desc2=extract(base+'Expanded_Abundance_Percent.tif',1)
assert desc==desc2
ca=np.isfinite(a).all(1);cb=np.isfinite(b).all(1)
common=ca&cb&p['aligned_mask']
acc,_=extract(base+'Expanded_Acceptance.tif',1)
assert np.array_equal(cb,acc[:,0]==1)
print('SHAPE:',len(keys),'COMMON UNIQUE:',common.sum(),'COMMON GRID:',common[inv].sum(),'ACCEPT:',ca.sum(),cb.sum())
print('SUMS check:', np.max(np.abs(a[ca].sum(1)-100)),np.max(np.abs(b[cb].sum(1)-100)))
print('matrix sha256',hashlib.sha256((w/'mineral_grouping_matrix.csv').read_bytes()).hexdigest())
cores=['Calcite','Chlorite','Dolomite','Goethite','Gypsum','Hematite','Illite+Muscovite','Kaolinite','Montmorillonite','Vermiculite']
targetdict={'Kaolinite':['Kaolinite'],'Muscovite_Illite':['Illite+Muscovite'],'Chlorite':['Chlorite'],'Calcite':['Calcite'],'Iron_Oxides':['Hematite','Goethite']}
def make(gr):
 ids=p[f'group_{gr}_mineral_id'];depth=p[f'group_{gr}_band_depth'];unc=p[f'unc_group_{gr}_band_depth_unc'];fit=p[f'unc_group_{gr}_fit']*2
 identified=np.isfinite(ids)&(ids>0)&np.isfinite(depth)&(depth>0)
 assert np.all(ids[identified]==ids[identified].astype(int))
 assert np.all(mat.loc[ids[identified].astype(int),'Group']==gr)
 # zero ID means no detection, never considered a negative
 flags=mat.reindex(ids.astype(int))[cores].to_numpy(float)
 ncore=(flags>0).sum(axis=1)
 strong=identified&np.isfinite(fit)&(fit>=.8)&np.isfinite(unc)&(unc>0)&(depth>=3*unc)
 return ids,depth,unc,fit,identified,flags,ncore,strong
gs={g:make(g) for g in [1,2]}
for gr,(ids,d,u,f,identified,flags,ncore,strong) in gs.items():
 print('GROUP',gr, 'detected',identified.sum(),'identified common', (identified&common).sum(),'strong common',(strong&common).sum(),'zero ids', (ids==0).sum(), 'common core',(common&identified&(ncore>0)).sum())
print('BOTH GROUPS:',(gs[1][4]&gs[2][4]).sum(),'COMMON BOTH:',(common&gs[1][4]&gs[2][4]).sum(),'NEITHER:',(~gs[1][4]&~gs[2][4]).sum())
# 16 x 16 native source pixel blocks, approx 0.96km nominal, 500 shared block bootstrap draws.
# block IDs from absolute native index; for sensitivity samples use same resampling scheme.
blocks,bi=np.unique(keys//16,axis=0,return_inverse=True)
N=len(blocks)
covered=np.unique(bi[common]);print('BLOCKS total, common:',N,len(covered))
rng=np.random.default_rng(20261227)
weights=np.zeros((500,N),np.int16)
for j in range(len(weights)):
 weights[j]=np.bincount(rng.choice(covered,len(covered),replace=True),minlength=N)
def get_auc(y,s):
 return roc_auc_score(y,s) if np.unique(y).size==2 else np.nan
def rho(y,s):
 return float(spearmanr(y,s).statistic) if len(y)>2 and np.ptp(s)>0 and np.ptp(y)>0 else np.nan
def boot_delta(ys,aa,bb,bids):
 # pair on same block sample. pre-sort scores and aggregate tied ranks for weighted AUC.
 def pre(s):
  order=np.argsort(s,kind='stable')
  st=np.r_[0,np.flatnonzero(np.diff(s[order]))+1]
  return order,st
 pa,pb=pre(aa),pre(bb)
 def aucw(w,prep):
  order,st=prep; yy=ys[order]; ww=w[order]
  pp=np.add.reduceat(ww*yy,st); nn=np.add.reduceat(ww*(~yy),st)
  return (pp*(np.cumsum(nn)-.5*nn)).sum()/(pp.sum()*nn.sum())
 vals=[]
 for wts in weights:
  ww=wts[bids].astype(float)
  if ww[ys].sum() and ww[~ys].sum(): vals.append(aucw(ww,pb)-aucw(ww,pa))
 return (np.percentile(vals,[2.5,50,97.5]).tolist() if vals else [None]*3,len(vals))
rows=[];sens=[]
for name,cols in targetdict.items():
 gr=1 if name=='Iron_Oxides' else 2
 ids,d,u,f,identified,flags,ncore,strong=gs[gr]
 idx=desc.index(name); c=[cores.index(x) for x in cols]
 pos=(flags[:,c]>0).any(1)
 ambiguous=((flags[:,c]<0).any(1))&~pos
 # Non-target winner means not tagged as target, NOT proof target absent.
 q=common&identified&~ambiguous
 print('TARGET',name,'All pos', (identified&pos).sum(),'common pos', (q&pos).sum(),'ambiguous common', (common&identified&ambiguous).sum(), 'core single', (q&pos&(ncore==1)).sum())
 for variant,sel in [('all_identified',q),('high_fit_depth',q&strong),('other_core_only',q&(ncore>0)),('single_core_positive',q&((~pos)|(ncore==1)))]:
  y=pos[sel]; aa=a[sel,idx];bb=b[sel,idx]; pp=sel&pos
  n=int(y.sum());neg=int((~y).sum())
  if not(n and neg):
   continue
  rec=dict(group=name,variant=variant,n=n,negative=neg,blocks_pos=len(np.unique(bi[pp])),blocks_neg=len(np.unique(bi[sel&~pos])),
    auc_limited=get_auc(y,aa),auc_expanded=get_auc(y,bb),
    ap_limited=average_precision_score(y,aa),ap_expanded=average_precision_score(y,bb),
    rho_limited=rho(d[pp],a[pp,idx]),rho_expanded=rho(d[pp],b[pp,idx]),
    median_pos_limited=np.median(a[pp,idx]),median_pos_expanded=np.median(b[pp,idx]),
    median_neg_limited=np.median(a[sel&~pos,idx]),median_neg_expanded=np.median(b[sel&~pos,idx]),
    median_depth=np.median(d[pp]),median_fit=np.median(f[pp]),
    zero_pos_limited=(a[pp,idx]==0).mean(),zero_pos_expanded=(b[pp,idx]==0).mean())
  if variant=='all_identified':
   rec['delta_auc']=rec['auc_expanded']-rec['auc_limited']
   rec['delta_block_boot_quantiles'],rec['boot_valid']=boot_delta(y,aa,bb,bi[sel])
   rows.append(rec)
  else:sens.append(rec)
  if variant=='all_identified':
   uu,cc=np.unique(ids[pp].astype(int),return_counts=True); order=np.argsort(-cc)
   print('  TOP POS IDS:', [(int(x),int(c)) for x,c in zip(uu[order[:5]],cc[order[:5]])])
   for ii in uu[order[:1]]:
    iq=pp&(ids==ii)
    print('  WITHIN TOP ID',ii,iq.sum(),'rho',rho(d[iq],a[iq,idx]),rho(d[iq],b[iq,idx]))
print('PRIMARY')
print(pd.DataFrame(rows).to_string(index=False))
print('SENSITIVITIES')
print(pd.DataFrame(sens).to_string(index=False))
(w/'r35_compare_internal.json').write_text(json.dumps({'primary':rows,'sensitivity':sens},default=lambda x:x.item() if hasattr(x,'item') else str(x),indent=2))
