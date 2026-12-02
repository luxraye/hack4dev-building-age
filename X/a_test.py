# Planetary Computer anonymous STAC + COG window read test (hub copy: /home/participant-f1/team/X/a_test.py)
import time, pystac_client, planetary_computer, rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
cat=pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1',modifier=planetary_computer.sign_inplace)
s=cat.search(collections=['landsat-c2-l2'],bbox=[-74.02,40.70,-73.99,40.73],datetime='2019-06-01/2019-08-31',query={'eo:cloud_cover':{'lt':30},'platform':{'eq':'landsat-8'}})
it=list(s.items())[0]; t=time.time()
with rasterio.open(it.assets['blue'].href) as ds:
    l,b,r,tp=transform_bounds('EPSG:4326',ds.crs,-74.01,40.70,-73.99,40.72)
    arr=ds.read(1,window=from_bounds(l,b,r,tp,ds.transform).round_offsets().round_lengths())
print(arr.shape,arr.dtype,round(time.time()-t,2),'s')
