import os
os.environ['MPLBACKEND']='Agg'
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np,pandas as pd,json,zipfile
from pathlib import Path
from rasterio.io import MemoryFile
from pyproj import Transformer
from matplotlib.patches import Polygon
w=Path('sungun_private');out=w/'r40_figures'
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'figure.facecolor':'white','savefig.facecolor':'white'})
labels=['Kaolinite','Muscovite–illite','Chlorite','Calcite','Iron oxides']
a=json.loads((w/'r35_compare_internal.json').read_text())['primary']
fig,ax=plt.subplots(1,2,figsize=(7.1,3.8),gridspec_kw={'width_ratios':[1.12,1]},layout='constrained')
yy=np.arange(5)
for j,d in enumerate(a):ax[0].plot([d['auc_limited'],d['auc_expanded']],[j,j],color='#999999',lw=1.5,zorder=1)
ax[0].scatter([d['auc_limited'] for d in a],yy,c='#767676',marker='o',label='Limited',s=35,zorder=3)
ax[0].scatter([d['auc_expanded'] for d in a],yy,c='#167c80',marker='D',label='Expanded',s=38,zorder=3)
ax[0].axvline(.5,ls='--',c='#aaaaaa');ax[0].set(yticks=yy,yticklabels=labels,xlim=(.35,.96),xlabel='ROC-AUC against L2B label',title='(a) Same-scene concordance');ax[0].invert_yaxis();ax[0].legend(loc='lower right',frameon=False)
for j,d in enumerate(a):
 lo,_,hi=d['delta_block_boot_quantiles'];x=d['delta_auc']
 ax[1].plot([lo,hi],[j,j],color='#505050',lw=1.6);ax[1].scatter(x,j,s=34,c='#167c80' if lo>0 else '#555555',zorder=3)
ax[1].axvline(0,ls='--',c='#999999');ax[1].set(yticks=yy,yticklabels=['']*5,xlim=(-.085,.25),xlabel='AUC difference (expanded − limited)',title='(b) Paired spatial-block bootstrap');ax[1].invert_yaxis()
fig.savefig(out/'Fig11_L2B.png',dpi=320);plt.close(fig)
# R37 controlled library/scene/hybrid: RMSE vs stability and concordance
r=json.loads((w/'r37_summary_internal.json').read_text());m=r['model_summary'][:3]
fig,ax=plt.subplots(1,2,figsize=(7.1,3.65),layout='constrained')
names=['Library 33','Scene 33','Hybrid 33'];cl=['#47658b','#be7838','#167c80']
for lab,d,c in zip(names,m,cl):
 ax[0].scatter(d['mean_rmse']*1e3,d['tv_coeff_median']*100,s=72,color=c,label=lab);ax[0].annotate(lab,(d['mean_rmse']*1e3,d['tv_coeff_median']*100),xytext=((-4,7) if lab=='Library 33' else (7,4)),ha='right' if lab=='Library 33' else 'left',textcoords='offset points',fontsize=8)
ax[0].set(xlabel='Mean reflectance RMSE (×10⁻³)',ylabel='Median coefficient TV under noise (%)',title='(a) Fit versus stability',xlim=(1.5,12.7),ylim=(-1,33));ax[0].grid(alpha=.16)
auc=r['auc'];x=np.arange(5)
ax[1].barh(x-.16,[d['A33_Library'] for d in auc],height=.29,color=cl[0],label='Library 33')
ax[1].barh(x+.16,[d['C33_Hybrid'] for d in auc],height=.29,color=cl[2],label='Hybrid 33 (library part)')
ax[1].set(yticks=x,yticklabels=['Kaol.','Musc.–ill.','Chlorite','Calcite','Fe oxides'],xlim=(0,1.02),xlabel='ROC-AUC against L2B label',title='(b) Mineral-label concordance');ax[1].invert_yaxis();ax[1].axvline(.5,ls='--',color='#777777');ax[1].legend(loc='upper center',bbox_to_anchor=(0.5,-.22),ncol=1,fontsize=8,frameon=False)
fig.savefig(out/'Fig12_scene.png',dpi=320);plt.close(fig)
# R38 own abundance maps (not reused arbitrary paper map).
z=zipfile.ZipFile(w/'input/Sungun_Final_Revised_Results.zip')
with MemoryFile(z.read('12_Major_Revision/R19_Real_Expanded_MESMA/Maps/Expanded_Abundance_Percent.tif')) as mf,mf.open() as ds:
 arr=ds.read(masked=True);t=ds.transform;crs=ds.crs;bounds=ds.bounds; desc=ds.descriptions
s=json.loads((w/'r38_summary_internal.json').read_text());x0,y0,x1,y1=s['bbox_wgs84_assumed'];lon=[x0,x1,x1,x0];lat=[y0,y0,y1,y1];xx,yy=Transformer.from_crs(4326,crs,always_xy=True).transform(lon,lat);verts=np.c_[np.array(xx)/1000,np.array(yy)/1000]
extent=[bounds.left/1000,bounds.right/1000,bounds.bottom/1000,bounds.top/1000]
fig,axs=plt.subplots(1,3,figsize=(7.4,3.4),layout='constrained')
cmap=mpl.colormaps['viridis'].copy();cmap.set_bad('#dedede')
for j,(key,label) in enumerate([('Kaolinite','(a) Kaolinite'),('Muscovite_Illite','(b) Muscovite–illite'),('Iron_Oxides','(c) Iron oxides')]):
 ax=axs[j];im=ax.imshow(arr[desc.index(key)],extent=extent,origin='upper',cmap=cmap,vmin=0,vmax=100,interpolation='nearest')
 ax.add_patch(Polygon(verts,closed=True,fill=False,edgecolor='white',linewidth=2));ax.add_patch(Polygon(verts,closed=True,fill=False,edgecolor='#d44832',linewidth=1.2,linestyle='--'));ax.set_title(label);ax.set_xlabel('Easting (km)');ax.set_aspect('equal')
 ax.set_xticks([644,648,652]);ax.set_yticks([4280,4284,4288]);ax.tick_params(labelsize=8);ax.ticklabel_format(useOffset=False,style='plain')
 if j==0:
  ax.set_ylabel('Northing (km)');ax.plot([643.3,645.3],[4280.35,4280.35],lw=3,c='white',solid_capstyle='butt');ax.text(644.3,4280.65,'2 km',color='white',ha='center',fontsize=7,weight='bold')
  ax.annotate('N (grid)',xy=(651.9,4289.35),xytext=(651.9,4287.9),ha='center',arrowprops=dict(arrowstyle='-|>',color='white'),color='white',fontsize=7)
 else:ax.set_yticklabels([])
cb=fig.colorbar(im,ax=axs,location='bottom',shrink=.72,pad=.035,aspect=30);cb.set_label('Normalized MESMA coefficient (%)');fig.savefig(out/'Fig13_context.png',dpi=320);plt.close(fig)
# terrain maps and before/after correlations
s=json.loads((w/'r39_summary_internal.json').read_text());p=np.load(w/'r39_terrain_internal.npz');p2=np.load('upload/R35_L2B_Compact.npz');mask=p2['valid_mask'];fig,axs=plt.subplots(1,3,figsize=(7.4,3.45),gridspec_kw={'width_ratios':[1,1,1.24]},layout='constrained')
cmap=mpl.colormaps['cividis'].copy();cmap.set_bad('#dedede')
for j,dem in enumerate(['Mapzen30','Copernicus90']):
 ax=axs[j];data=np.ma.masked_where(~mask,p[dem+'__grid_inc']);im=ax.imshow(data,extent=extent,origin='upper',cmap=cmap,vmin=-.1,vmax=1,interpolation='nearest');ax.contour(np.linspace(extent[0]+.03,extent[1]-.03,167),np.linspace(extent[3]-.03,extent[2]+.03,167),data,levels=[.2],colors=['#ed694b'],linewidths=.32)
 ax.set(title='(a) Mapzen 30 m' if j==0 else '(b) Copernicus 90 m',xlabel='Easting (km)',xticks=[644,648,652],yticks=[4280,4284,4288]);ax.tick_params(labelsize=8);ax.ticklabel_format(useOffset=False,style='plain')
 if j==0:ax.set_ylabel('Northing (km)')
 else:ax.set_yticklabels([])
fig.colorbar(im,ax=axs[:2],location='bottom',shrink=.8,aspect=25,pad=.03,label='Illumination (cos i)')
ax=axs[2];rr=[r for r in s['postcheck']['rows'] if 'broadband' in r['model']];xx=np.arange(2);ax.bar(xx-.19,[r['rho_reflectance_raw_same_support'] for r in rr],.34,color='#a56940',label='Before');ax.bar(xx+.19,[r['rho_reflectance_corrected_same_support'] for r in rr],.34,color='#167c80',label='After')
ax.set(xticks=xx,xticklabels=['Mapzen','Copernicus'],ylabel='Spearman ρ',ylim=(0,1),title='(c) Broadband correction');ax.legend(frameon=False,loc='upper right');ax.grid(axis='y',alpha=.15)
fig.savefig(out/'Fig14_terrain.png',dpi=320);plt.close(fig)
