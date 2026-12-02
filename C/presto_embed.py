
# Track C: Presto embeddings for Landsat annual series
import sys, numpy as np, pandas as pd, torch, time
sys.path.insert(0,'/home/participant-f1/team/C/presto'); sys.path.insert(0,'/home/participant-f1/team')
import single_file_presto as sfp
from pyproj import Transformer
torch.set_num_threads(4)

def load_presto():
    m=sfp.Presto.construct(); m.load_state_dict(torch.load('/home/participant-f1/team/C/presto/data/default_model.pt',map_location='cpu')); m.eval()
    return m.encoder

# Presto normed band order (17): VV,VH,B2,B3,B4,B5,B6,B7,B8,B8A,B11,B12,temp,precip,elev,slope,NDVI
# Ours: Blue,Green,Red,NIR,SWIR1,SWIR2 -> B2,B3,B4,B8,B11,B12 ; all other channels masked (mask=1)
OUR_TO_PRESTO=[2,3,4,8,10,11]
def to_presto_x(cube):
    refl=np.clip(cube*2.75e-5-0.2,0,1)          # Landsat C2 L2 SR DN -> reflectance; Presto S2 norm is DN/1e4 = reflectance
    N,T,_=refl.shape
    x=np.zeros((N,T,17),np.float32); x[:,:,OUR_TO_PRESTO]=refl
    nir,red=refl[:,:,3],refl[:,:,2]
    x[:,:,16]=(nir-red)/(nir+red+1e-6)
    mask=np.ones((N,T,17),np.float32); mask[:,:,OUR_TO_PRESTO+[16]]=0
    return x,mask

def latlon(meta,epsg):
    t=Transformer.from_crs(epsg,4326,always_xy=True); lon,lat=t.transform(meta.pixel_x.values,meta.pixel_y.values)
    return np.stack([lat,lon],1).astype(np.float32)

@torch.no_grad()
def embed(enc,x,mask,ll,month=6,bs=4096):
    N,T,_=x.shape; out=[]
    for i in range(0,N,bs):
        xb=torch.from_numpy(x[i:i+bs]); mb=torch.from_numpy(mask[i:i+bs]); n=len(xb)
        dw=torch.full((n,T),9,dtype=torch.long)
        mo=torch.full((n,T),month,dtype=torch.long) if isinstance(month,int) else torch.from_numpy(np.tile(month,(n,1))).long()
        out.append(enc(xb,dynamic_world=dw,latlons=torch.from_numpy(ll[i:i+bs]),mask=mb,month=mo).numpy())
    return np.concatenate(out)

YRS=np.arange(1983,2025)
WINDOWS=[(1984,1993),(1994,2003),(2004,2013),(2014,2023)]
def city_embeddings(enc,meta,cube,epsg):
    x,mask=to_presto_x(cube); ll=latlon(meta,epsg); feats={}
    for w,(a,b) in enumerate(WINDOWS):   # (a) 4 x 10-yr windows, constant month=6 (July; annual summer-ish composite)
        idx=np.where((YRS>=a)&(YRS<=b))[0]
        E=embed(enc,x[:,idx],mask[:,idx],ll)
        for j in range(E.shape[1]): feats[f'w{w}_{j}']=E[:,j]
    idx=np.round(np.linspace(1,41,12)).astype(int)    # (b) 12 steps ~every 3.6 yrs 1984..2024, months 0..11 cycle (as Presto pretraining)
    E=embed(enc,x[:,idx],mask[:,idx],ll,month=np.arange(12))
    for j in range(E.shape[1]): feats[f's12_{j}']=E[:,j]
    df=pd.DataFrame(feats); df.insert(0,'py_key',meta.py_key.values); df.insert(0,'px_key',meta.px_key.values)
    return df
