# Smoke test: NYC Brooklyn ~2x2 km. Copy of /home/participant-f1/.h4d/X/c_smoke.py (hub).
import sys,subprocess,time,json,urllib.parse,urllib.request
import numpy as np
import shapely, pyproj, rasterio, pystac_client, planetary_computer
from shapely.geometry import shape
from shapely.ops import transform as stransform
from rasterio.features import rasterize
from rasterio.windows import Window
from rasterio.transform import from_origin
T0=time.time()
W,S,E,N=-73.9900,40.6700,-73.9665,40.6880
EVENT=1945
base='https://services6.arcgis.com/yG5s3afENB5iO9fj/arcgis/rest/services/BUILDING_view/FeatureServer/0/query'
feats=[];off=0
while True:
    p={'where':'1=1','geometry':f'{W},{S},{E},{N}','geometryType':'esriGeometryEnvelope','inSR':'4326','spatialRel':'esriSpatialRelIntersects','outFields':'CONSTRUCTION_YEAR,HEIGHT_ROOF,FEATURE_CODE','outSR':'4326','f':'geojson','resultOffset':off,'resultRecordCount':2000}
    r=json.load(urllib.request.urlopen(base+chr(63)+urllib.parse.urlencode(p),timeout=60))
    feats+=r['features']
    if len(r['features'])<2000: break
    off+=2000
yrs=np.array([float(f['properties']['CONSTRUCTION_YEAR']) if f['properties'].get('CONSTRUCTION_YEAR') else np.nan for f in feats])
print('footprints',len(feats),'with year',int(np.isfinite(yrs).sum()))
cat=pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1',modifier=planetary_computer.sign_inplace)
s=cat.search(collections=['landsat-c2-l2'],bbox=[W,S,E,N],datetime='2019-06-01/2019-08-31',query={'platform':{'eq':'landsat-8'}})
it=sorted(s.items(),key=lambda i:i.properties['eo:cloud_cover'])[0]
names=['blue','green','red','nir08','swir16','swir22','qa_pixel']
with rasterio.open(it.assets['blue'].href) as ds: crs=ds.crs; tr=ds.transform
tf=pyproj.Transformer.from_crs(4326,crs,always_xy=True)
x0,y0=tf.transform(W,S); x1,y1=tf.transform(E,N)
col0=int(np.floor((x0-tr.c)/30)); col1=int(np.ceil((x1-tr.c)/30)); row0=int(np.floor((tr.f-y1)/30)); row1=int(np.ceil((tr.f-y0)/30))
win=Window(col0,row0,col1-col0,row1-row0)
bands={}
for n in names:
    with rasterio.open(it.assets[n].href) as ds: bands[n]=ds.read(1,window=win)
qa=bands['qa_pixel']; bad=((qa>>0)&1)|((qa>>1)&1)|((qa>>2)&1)|((qa>>3)&1)|((qa>>4)&1)  # fill,dilated,cirrus,cloud,shadow
clear=(bad==0)&(bands['blue']>0)
arr=np.stack([bands[n] for n in names[:6]]).astype('float32'); arr[:,~clear]=np.nan   # raw C2L2 DN, no scaling
H,Wd=bands['blue'].shape; ss=10
gt=from_origin(tr.c+col0*30,tr.f-row0*30,30/ss,30/ss)
tfb=pyproj.Transformer.from_crs(4326,crs,always_xy=True).transform
geoms=[stransform(tfb,shape(f['geometry'])) for f in feats]
allm=rasterize([(g,1) for g in geoms],out_shape=(H*ss,Wd*ss),transform=gt,fill=0,dtype='uint8')
cov=allm.reshape(H,ss,Wd,ss).mean((1,3))
ym=rasterize([(g,float(y)) for g,y in zip(geoms,yrs) if np.isfinite(y)],out_shape=(H*ss,Wd*ss),transform=gt,fill=0,dtype='float32')
sumy=ym.reshape(H,ss,Wd,ss).sum((1,3)); cnt=(ym>0).reshape(H,ss,Wd,ss).sum((1,3))
wy=np.where(cnt>0,sumy/np.maximum(cnt,1),np.nan)
sel=(cov>=0.15)&np.isfinite(wy)
print('pixels',H*Wd,'cov>=0.15',int((cov>=0.15).sum()),'with year',int(sel.sum()),'and clear',int((sel&clear).sum()))
cls=np.digitize(wy[sel],[EVENT,1984,2004])+1
print('class dist',{int(k):int((cls==k).sum()) for k in range(1,5)})
print('urban Blue DN pct 5/50/95',np.nanpercentile(arr[0][sel&clear],[5,50,95]).round())
np.savez_compressed('smoke_nyc.npz',cov=cov,wy=wy,arr=arr)
