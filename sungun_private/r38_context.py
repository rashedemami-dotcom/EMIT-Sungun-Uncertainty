import json,zipfile,numpy as np,pandas as pd
from pathlib import Path
from rasterio.io import MemoryFile
from pyproj import Transformer,Geod
w=Path('sungun_private')
z=zipfile.ZipFile(w/'input/Sungun_Final_Revised_Results.zip')
p=np.load('upload/R35_L2B_Compact.npz',allow_pickle=False)
mask=p['valid_mask']; inv=p['source_inverse']; N=len(p['source_keys']); count=np.bincount(inv,minlength=N)
_,first=np.unique(inv,return_index=True)
def get(nm):
 with MemoryFile(z.read(nm)) as mf,mf.open() as ds:
  x=ds.read(masked=True).filled(np.nan).transpose(1,2,0)[mask]
  assert np.array_equal(x,x[first][inv],equal_nan=True)
  return x[first].astype(float),ds.transform,ds.crs
A,t,crs=get('07_Maps/MESMA_Normalized_Abundances.tif');A*=100
B,tt,cc=get('12_Major_Revision/R19_Real_Expanded_MESMA/Maps/Expanded_Abundance_Percent.tif');assert tt==t and cc==crs
common=np.isfinite(A).all(1)&np.isfinite(B).all(1)&p['aligned_mask']
rr,cl=np.where(mask);xx,yy=t*(cl+.5,rr+.5)
lon,lat=Transformer.from_crs(crs,4326,always_xy=True).transform(xx,yy)
lat0=38+42/60+25/3600;lat1=38+41/60+31/3600;lon0=46+41/60+51/3600;lon1=46+43/60+1/3600
geod=Geod(ellps='WGS84');width=geod.inv(lon0,(lat0+lat1)/2,lon1,(lat0+lat1)/2)[2];height=geod.inv(lon0,lat0,lon0,lat1)[2]
x=(lon-lon0)/(lon1-lon0)*width;y=(lat0-lat)/(lat0-lat1)*height
# nominal bounding rectangle as printed, historical and approximate, not geological polygons.
def region(dx=0,dy=0,margin=0,buffer_out=240):
 ins=(x>=dx+margin)&(x<=dx+width-margin)&(y>=dy+margin)&(y<=dy+height-margin)
 out=(x<dx-buffer_out)|(x>dx+width+buffer_out)|(y<dy-buffer_out)|(y>dy+height+buffer_out)
 def unique_all(q):return np.bincount(inv,weights=q,minlength=N)==count
 return unique_all(ins)&common,unique_all(out)&common
m=pd.read_csv(w/'mineral_grouping_matrix.csv').set_index('Index')
targetdict={'Kaolinite':['Kaolinite'],'Muscovite_Illite':['Illite+Muscovite'],'Chlorite':['Chlorite'],'Calcite':['Calcite'],'Iron_Oxides':['Hematite','Goethite']}
G=['Kaolinite','Muscovite_Illite','Chlorite','Calcite','Iron_Oxides','Soil_Rock','Vegetation']
def l2b(g,q):
 gr=1 if g=='Iron_Oxides' else 2
 ids=p[f'group_{gr}_mineral_id'].astype(int);bd=p[f'group_{gr}_band_depth']
 flags=m.reindex(ids)[targetdict[g]].to_numpy(float)
 pos=(flags>0).any(1);amb=(flags<0).any(1)&~pos
 yes=q&(ids>0)&np.isfinite(bd)&(bd>0)&~amb
 return int((yes&pos).sum()),int(yes.sum()),float((yes&pos).sum()/yes.sum()*100) if yes.sum()>0 else np.nan
def calc(name,qi,qo):
 rows=[]
 for j,g in enumerate(G):
  inpos,indet,inrate=l2b(g,qi) if g in targetdict else (None,None,None)
  outpos,outdet,outrate=l2b(g,qo) if g in targetdict else (None,None,None)
  rows.append(dict(scenario=name,group=g,n_in=int(qi.sum()),n_out=int(qo.sum()),limited_in=float(A[qi,j].mean()),limited_out=float(A[qo,j].mean()),expanded_in=float(B[qi,j].mean()),expanded_out=float(B[qo,j].mean()),diff_in_minus_out=float(B[qi,j].mean()-B[qo,j].mean()),change_in=float((B[qi,j]-A[qi,j]).mean()),change_out=float((B[qo,j]-A[qo,j]).mean()),l2b_pos_in=inpos,l2b_ident_in=indet,l2b_pct_in=inrate,l2b_pos_out=outpos,l2b_ident_out=outdet,l2b_pct_out=outrate))
 return rows
ni,no=region()
rows=calc('nominal',ni,no)
print('W,H km',width/1000,height/1000,'Area approx km2',width*height/1e6)
print('N nominal grid',(((x>=0)&(x<=width)&(y>=0)&(y<=height))).sum(),'unique common',ni.sum(),no.sum())
print(pd.DataFrame(rows).to_string(index=False))
ei,eo=region(margin=240)
erosion=calc('eroded_240m',ei,eo);print('CORE eroded',ei.sum(),eo.sum());print(pd.DataFrame(erosion).to_string(index=False))
sc=[]
for dx in [-240,0,240]:
 for dy in [-240,0,240]:
  if dx==dy==0:continue
  qi,qo=region(dx,dy)
  sc.extend(calc(f'shift_{dx}_{dy}',qi,qo))
F=pd.DataFrame(rows+sc)
S=F.groupby('group').agg(n_in_min=('n_in','min'),n_in_max=('n_in','max'),diff_min=('diff_in_minus_out','min'),diff_max=('diff_in_minus_out','max'),l2b_in_min=('l2b_pct_in','min'),l2b_in_max=('l2b_pct_in','max'),l2b_out_min=('l2b_pct_out','min'),l2b_out_max=('l2b_pct_out','max'))
print('SHIFT sensitivity (incl nominal)');print(S.to_string())
F2=pd.DataFrame(rows+erosion+sc);F2.to_csv(w/'r38_context_internal.csv',index=False)
(w/'r38_summary_internal.json').write_text(json.dumps({'map_reference':'Aghazadeh et al. 2015 figure 6','bbox_wgs84_assumed':[lon0,lat1,lon1,lat0],'datum_unreported':True,'width':width,'height':height,'rows':rows,'erosion':erosion,'shift_ranges':json.loads(S.to_json(orient='index'))},indent=2))
