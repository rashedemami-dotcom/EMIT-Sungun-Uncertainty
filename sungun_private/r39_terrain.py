import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='2'
import numpy as np,pandas as pd, rasterio,zipfile, json, calendar, datetime, time
from rasterio.io import MemoryFile
from rasterio.warp import reproject,Resampling
from rasterio.transform import Affine
from pyproj import Transformer,Geod
from pathlib import Path
from scipy.stats import spearmanr
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from r37_solver import Fit
w=Path('sungun_private')
z=zipfile.ZipFile(w/'input/Sungun_Final_Revised_Results.zip')
p=np.load('upload/R35_L2B_Compact.npz',allow_pickle=False)
r=np.load(w/'r36_scene_internal.npz'); l=np.load(w/'Sungun_Seven_Group_Candidates.npz'); old=np.load(w/'r37_checkpoint_internal.npz')
keys=p['source_keys'];fold=r['fold'];n=len(keys)
assert np.array_equal(keys,r['source_keys']) and np.array_equal(fold,old['fold']) and old['completed_fold']==4
mask=p['valid_mask'];inv=p['source_inverse'];ui,first=np.unique(inv,return_index=True); assert np.array_equal(ui,np.arange(n))
def get(nm):
 with MemoryFile(z.read(nm)) as mf,mf.open() as ds:
  a=ds.read(masked=True).filled(np.nan).transpose(1,2,0)[mask]
  assert np.array_equal(a,a[first][inv],equal_nan=True),nm
  return a[first].astype(float), ds.transform,ds.crs,ds.descriptions
X,t,crs,_=get('07_Maps/Sungun_Reflectance_60m.tif')
assert X.shape==(18712,248) and np.isfinite(X).all()
L=l['spectra'];lg=l['groups']
groups=['Kaolinite','Muscovite_Illite','Chlorite','Calcite','Iron_Oxides','Soil_Rock','Vegetation','Unassigned']
base='12_Major_Revision/R19_Real_Expanded_MESMA/Maps/'
ab,_,_,descr=get(base+'Expanded_Abundance_Percent.tif'); br=get(base+'Expanded_Brightness.tif')[0][:,0]; rm=get(base+'Expanded_Reconstruction_RMSE.tif')[0][:,0]
ab0=get('07_Maps/MESMA_Normalized_Abundances.tif')[0];acc=np.isfinite(ab).all(1);mcommon=acc&np.isfinite(ab0).all(1)
print('R19 map support',acc.sum(),mcommon.sum(),'brightness',np.isfinite(br).sum(),'rmse',np.isfinite(rm).sum(),flush=True)
transform=Transformer.from_crs(crs,4326,always_xy=True); back=Transformer.from_crs(4326,crs,always_xy=True);geod=Geod(ellps='WGS84')
# NOAA geometric sun, evaluated for each target grid cell, exact time midpoint of granule
rr,cc=np.indices(mask.shape); xx=t.c+(cc+.5)*t.a; yy=t.f+(rr+.5)*t.e
lon,lat=transform.transform(xx,yy); dt=datetime.datetime(2024,10,8,6,3,39,tzinfo=datetime.timezone.utc)
def solar(lon,lat,dt):
 h=dt.hour+dt.minute/60+dt.second/3600
 g=2*np.pi/(366 if calendar.isleap(dt.year) else 365)*(dt.timetuple().tm_yday-1+(h-12)/24)
 eq=229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))
 decl=.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
 H=np.deg2rad((60*h+eq+4*lon)/4-180); phi=np.deg2rad(lat)
 cz=np.sin(phi)*np.sin(decl)+np.cos(phi)*np.cos(decl)*np.cos(H)
 az=(np.degrees(np.arctan2(-np.sin(H)*np.cos(decl),np.sin(decl)*np.cos(phi)-np.cos(decl)*np.sin(phi)*np.cos(H)))+360)%360
 return cz, az
cz,az=solar(lon,lat,dt)
l2,b2,_=geod.fwd(lon,lat,az,np.full(lon.shape,100.));xe,yn=back.transform(l2,b2)
azgrid=np.arctan2(xe-xx,yn-yy)
sun={'zenith_deg_minmax':np.degrees(np.arccos(cz[mask])).min().item(),'zenith_max':np.degrees(np.arccos(cz[mask])).max().item(),'azimuth_deg_min':az[mask].min().item(),'azimuth_deg_max':az[mask].max().item(),'grid_convergence_median_deg':float(np.median((az-np.degrees(azgrid))[mask])),'time_utc':dt.isoformat()}
print('SUN:',sun,flush=True)
def agg(a):
 v=a[mask];assert np.isfinite(v).all()
 return np.bincount(inv,weights=v,minlength=n)/np.bincount(inv,minlength=n)
def rho(x,y,s=None):
 q=np.isfinite(x)&np.isfinite(y)
 if s is not None:q&=s
 return float(spearmanr(x[q],y[q]).statistic) if q.sum()>2 and np.ptp(x[q])>0 and np.ptp(y[q])>0 else None
def quant(v):return [float(x) for x in np.percentile(v,[0,5,25,50,75,95,100])]
terrain={};rows=[];dempaths={'Mapzen30':w/'N38E046.hgt','Copernicus90':w/'R39_Copernicus90_N38E046.tif'}
for name,path in dempaths.items():
 # Use buffered 60m DEM, aggregating four 30m subpixel elevation samples for Mapzen.
 pad=4; scale=2 if name=='Mapzen30' else 1
 tt=t*Affine.translation(-pad,-pad)*Affine.scale(1/scale,1/scale)
 shape=tuple((a+2*pad)*scale for a in mask.shape);buf=np.full(shape,np.nan)
 with rasterio.open(path) as ds:
  reproject(source=rasterio.band(ds,1),destination=buf,src_transform=ds.transform,src_crs=ds.crs,src_nodata=ds.nodata,dst_transform=tt,dst_crs=crs,dst_nodata=np.nan,resampling=Resampling.bilinear)
 assert np.isfinite(buf).all()
 if scale==2:buf=buf.reshape(shape[0]//2,2,shape[1]//2,2).mean((1,3))
 dy,dx=np.gradient(buf,60,60);dy=-dy
 sub=np.s_[pad:-pad,pad:-pad];dx=dx[sub];dy=dy[sub];e=buf[sub]
 slope=np.arctan(np.hypot(dx,dy)); aspect=np.arctan2(-dx,-dy)
 inc=cz*np.cos(slope)+np.sqrt(1-cz**2)*np.sin(slope)*np.cos(azgrid-aspect)
 assert np.min(inc)>=-1-1e-8 and np.max(inc)<=1+1e-8
 v=agg(inc);sl=agg(np.degrees(slope));el=agg(e); cs=agg(cz)
 std=np.sqrt(np.maximum(agg(inc**2)-v**2,0))
 terrain[name]={'inc':v,'elevation':el,'slope':sl,'cz':cs,'grid_inc':inc,'grid_slope':np.degrees(slope),'grid_elev':e}
 row=dict(dem=name,elev_q=quant(el),slope_q=quant(sl),inc_q=quant(v),shadow_pct=float(np.mean(v<=0)*100),low_pct=float(np.mean(v<.2)*100),steep30_pct=float(np.mean(sl>30)*100),duplicated_inc_sd_p95=float(np.percentile(std,95)),rho_inc_R19_brightness=rho(v,br),rho_inc_R19_rmse=rho(v,rm),rho_slope_R19_rmse=rho(sl,rm),rho_inc_reflectance=rho(v,X.mean(1)),rho_inc_R19_brightness_common=rho(v,br,mcommon),rho_inc_R19_rmse_common=rho(v,rm,mcommon),rho_inc_group={d:rho(v,ab[:,i],mcommon) for i,d in enumerate(descr)})
 row['quartile_rows']=[]
 for i,inds in enumerate(np.array_split(np.argsort(v),4)):
  q=inds[mcommon[inds]]
  row['quartile_rows'].append(dict(q=i+1,count=len(inds),common=len(q),median_inc=float(np.median(v[inds])),median_brightness=float(np.nanmedian(br[inds])),median_rmse=float(np.nanmedian(rm[inds])),median_reflectance=float(np.median(X[inds].mean(1)))))
 rows.append(row); print('DEM',json.dumps(row),flush=True)
inter={'rho_inc':rho(terrain['Mapzen30']['inc'],terrain['Copernicus90']['inc']),'abs_inc_diff_q':quant(np.abs(terrain['Mapzen30']['inc']-terrain['Copernicus90']['inc'])),'rho_slope':rho(terrain['Mapzen30']['slope'],terrain['Copernicus90']['slope']),'both_eligible':int(((terrain['Mapzen30']['inc']>=.2)&(terrain['Copernicus90']['inc']>=.2)).sum())}
print('DEMs cross-check',inter,flush=True)
np.savez_compressed(w/'r39_terrain_internal.npz',source_keys=keys,fold=fold,**{name+'__'+k:a for name,d in terrain.items() for k,a in d.items()})
summary={'solar':sun,'terrain':rows,'inter_dem':inter,'correction_protocol':'five spatial folds, train-only with Chebyshev guard >2 native pixels; cosi >=0.20; positive slope, intercept >=0, R2 >=0.02; invalid bands identity; factors limited to [0.5,2]; same fixed USGS 33 spectra; raw-space reconstruction errors for paired comparison; no L2B labels during fitting'}
def sam(Y,P):
 c=np.sum(Y*P,axis=1)/np.maximum(np.linalg.norm(Y,axis=1)*np.linalg.norm(P,axis=1),1e-12)
 return np.degrees(np.arccos(np.clip(c,-1,1)))
def reg(i,Y):
 m=i.mean();yc=Y-Y.mean(0);c=i-m
 a=c@yc/(c@c); b=Y.mean(0)-a*m
 r2=(c@yc)**2/np.maximum((c@c)*np.sum(yc**2,axis=0),1e-30)
 good=(a>0)&(b>=0)&(r2>=.02)
 C=np.full_like(a,np.nan);C[good]=b[good]/a[good]
 return a,b,r2,C,good
def rawget(k):return old['A33_Library__'+k].copy()
raw=dict(rmse=rawget('rmse'),sam=rawget('sam'),brightness=rawget('brightness'),group=rawget('library_group'))
results={};fitrows=[];start=time.time()
wl=l['wavelengths']; broad=(wl>=450)&(wl<=2450)
for demname,d in terrain.items():
 inc=d['inc']; eligible=inc>=.2
 for method in ['broadband','bandwise']:
  name=demname+'_'+method
  o={k:v.copy() for k,v in raw.items()};cor_rmse=np.full(n,np.nan);cor_sam=np.full(n,np.nan);fmean=np.ones(n);modified=np.zeros(n,bool);kkt=np.zeros(n)
  for f in range(5):
   te0=np.flatnonzero(fold==f);tr0=np.flatnonzero((fold!=f)&eligible)
   tr=tr0[cKDTree(keys[te0]).query(keys[tr0],p=np.inf)[0]>2];te=te0[eligible[te0]]
   assert len(tr)>1000 and not np.intersect1d(tr,te0).size
   Y=X[tr].mean(1,keepdims=True) if method=='broadband' else X[tr]
   if method=='broadband':Y=X[tr][:,broad].mean(1,keepdims=True)
   a,b,r2,C,good=reg(inc[tr],Y)
   factors=np.ones((len(te),len(C)))
   factors[:,good]=(d['cz'][te,None]+C[good])/(inc[te,None]+C[good])
   clipped=np.mean((factors<.5)|(factors>2))
   factors=np.clip(factors,.5,2)
   fmean[te]=factors.mean(1);modified[te]=np.any(np.abs(factors-1)>1e-10,axis=1)
   if good.any():
    yc=X[te]*factors; fit=Fit(L);A,K,P=fit.batch(yc);pred=P/factors
    assert np.min(A)>=-1e-10 and np.max(A.sum(1))<=1+1e-8 and K.max()<1e-4
    o['rmse'][te]=np.sqrt(np.mean((X[te]-pred)**2,axis=1));o['sam'][te]=sam(X[te],pred)
    cor_rmse[te]=np.sqrt(np.mean((yc-P)**2,axis=1));cor_sam[te]=sam(yc,P)
    o['brightness'][te]=A.sum(1);o['group'][te]=np.stack([A[:,lg==g].sum(1) for g in groups],axis=1);kkt[te]=K;fallbacks=fit.fallbacks
   else: cor_rmse[te]=raw['rmse'][te];cor_sam[te]=raw['sam'][te];fallbacks=0
   row={'model':name,'fold':f,'ntrain':len(tr),'ntest':len(te),'valid_bands':int(good.sum()),'total_regressions':len(C),'usable_C_median':float(np.median(C[good])) if good.any() else None,'r2_median':float(np.median(r2)),'r2_max':float(r2.max()),'positive_slope_pct':float(np.mean(a>0)*100),'factor_min':float(factors.min()),'factor_max':float(factors.max()),'clipped_pct':float(clipped*100),'fallbacks':fallbacks,'kkt_max':float(kkt[te].max())}
   fitrows.append(row);print('FIT',row,'elapsed',round(time.time()-start,1),flush=True)
  o.update(inc=inc,eligible=eligible,cor_rmse=cor_rmse,cor_sam=cor_sam,modified=modified,fmean=fmean,kkt=kkt)
  results[name]=o
summary['fit_rows']=fitrows
common=(raw['brightness']>=.2)&np.logical_and.reduce([d['eligible']&(d['brightness']>=.2) for d in results.values()])
summary['common_unique']=int(common.sum())
def metric(nm,o,elig,mod):
 v=o['group']/np.maximum(o['brightness'][:,None],1e-12)
 v0=raw['group']/np.maximum(raw['brightness'][:,None],1e-12)
 delta=.5*np.abs(v-v0).sum(1)
 q=common
 return dict(model=nm,n_eligible=int(elig.sum()),modified=int(mod.sum()),coverage_all=float(np.mean(o['brightness']>=.2)),coverage_eligible=float(np.mean(o['brightness'][elig]>=.2)),mean_rmse_common=float(np.mean(o['rmse'][q])),median_sam_common=float(np.median(o['sam'][q])),rmse_mean_eligible=float(np.mean(o['rmse'][elig])),raw_rmse_mean_eligible=float(np.mean(raw['rmse'][elig])),rawspace_rmse_win_common=float(np.mean(o['rmse'][q]<raw['rmse'][q]-1e-10)),median_normalized_group_TV_common=float(np.median(delta[q])),p95_normalized_group_TV_common=float(np.percentile(delta[q],95)),mean_shade_change_pp_common=float(100*np.mean(raw['brightness'][q]-o['brightness'][q])))
metrics=[metric('Raw_A33',raw,np.ones(n,bool),np.zeros(n,bool))]
for nm,o in results.items():
 m=metric(nm,o,o['eligible'],o['modified'])
 m['rho_inc_corrected_mean_reflectance']=rho(o['inc'],(X.mean(1)*o['fmean']) if 'broadband' in nm else np.full(n,np.nan),o['eligible'])
 m['median_modified_factor']=float(np.median(o['fmean'][o['modified']])) if o['modified'].any() else 1.
 metrics.append(m)
summary['metrics']=metrics;print('METRICS',pd.DataFrame(metrics).to_string(index=False),flush=True)
mat=pd.read_csv(w/'mineral_grouping_matrix.csv').set_index('Index')
targetdict={'Kaolinite':['Kaolinite'],'Muscovite_Illite':['Illite+Muscovite'],'Chlorite':['Chlorite'],'Calcite':['Calcite'],'Iron_Oxides':['Hematite','Goethite']}
aucs=[]
for g,cols in targetdict.items():
 gr=1 if g=='Iron_Oxides' else 2
 ids=p[f'group_{gr}_mineral_id'].astype(int);bd=p[f'group_{gr}_band_depth']
 flags=mat.reindex(ids)[cols].to_numpy(float); pos=(flags>0).any(1);amb=(flags<0).any(1)&~pos
 q=common&(ids>0)&np.isfinite(bd)&(bd>0)&~amb; ix=groups.index(g);yp=pos[q]
 row={'group':g,'positive':int(yp.sum()),'negative':int((~yp).sum())}
 for nm,o in [('Raw_A33',raw),*results.items()]:
  sc=o['group'][:,ix]/np.maximum(o['brightness'],1e-12)
  row[nm]=float(roc_auc_score(yp,sc[q])) if np.unique(yp).size==2 else None
 aucs.append(row)
summary['l2b_auc_common']=aucs; print('AUC',pd.DataFrame(aucs).to_string(index=False),flush=True)
(w/'r39_summary_internal.json').write_text(json.dumps(summary,indent=2))
np.savez_compressed(w/'r39_correction_internal.npz',source_keys=keys,common=common,**{nm+'__'+k:v for nm,o in results.items() for k,v in o.items()})
print('R39 COMPLETE',round(time.time()-start,1),flush=True)
