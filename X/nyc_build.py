"""NYC third-city test, step 1: data build (hub: /home/participant-f1/.h4d/X/nyc_build.py).
Box over Brooklyn + western Queens + lower Manhattan, single WRS-2 path/row 013/032, EPSG:32618 30 m grid.
Landsat C2 L2 (Planetary Computer, anonymous signing): per year 1984-2024 the <=3 lowest-cloud Jun-Sep scenes (T1 first),
QA mask (fill, dilated cloud, cirrus, cloud, shadow), TM/ETM+ -> OLI harmonised (Roy et al. 2016 OLS, on reflectance),
raw DN scale kept. Per pixel/year: first valid slot (slots ordered by scene cloud cover), Blue > 15000 -> invalid,
linear gap filling (identical to common._build). Labels: NYC Building Footprints CONSTRUCTION_YEAR rasterised at 3 m.
Outputs in X/nyc_cache: NYC.npz (cube, obs), NYC_meta.parquet, nyc_build_info.json, nyc_footprints.parquet"""
import os, sys, json, time, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd
os.environ.setdefault('GDAL_DISABLE_READDIR_ON_OPEN', 'EMPTY_DIR')
os.environ.setdefault('GDAL_HTTP_MAX_RETRY', '5'); os.environ.setdefault('GDAL_HTTP_RETRY_DELAY', '2')
import rasterio, pyproj, shapely, pystac_client, planetary_computer
from rasterio.windows import Window
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_origin
from rasterio.features import rasterize

OUT = '/home/participant-f1/.h4d/X/nyc_cache'; os.makedirs(OUT, exist_ok=True)
W, S, E, N = -74.03, 40.60, -73.85, 40.735
PATH, ROW = '013', '032'
EPSG, RES, SS = 32618, 30, 10                       # 30 m Landsat grid, 3 m label raster (10 x 10 sub-cells)
YEARS = np.arange(1983, 2025); YR0, YR1 = 1984, 2024
BANDS = ['Blue', 'Green', 'Red', 'NIR', 'SWIR1', 'SWIR2']
ASSETS = ['blue', 'green', 'red', 'nir08', 'swir16', 'swir22', 'qa_pixel']
ROY_B = np.array([0.8474, 0.8483, 0.9047, 0.8462, 0.8937, 0.9071], np.float32)   # Roy et al. 2016 Table 2 (OLS), ETM+ -> OLI
ROY_A = np.array([0.0003, 0.0088, 0.0061, 0.0412, 0.0254, 0.0172], np.float32)
EVENT, MIN_COV, MIN_OBS, BLUE_MAX, BLOCK = 1945, 0.15, 30, 15000, 33
FP_URL = 'https://services6.arcgis.com/yG5s3afENB5iO9fj/arcgis/rest/services/BUILDING_view/FeatureServer/0/query'
T0 = time.time()


def log(*a):
    print(f'[{int(time.time() - T0)}s]', *a, flush=True)


# ------------------------------------------------------------------ scenes
cat = pystac_client.Client.open('https://planetarycomputer.microsoft.com/api/stac/v1', modifier=planetary_computer.sign_inplace)
items = list(cat.search(collections=['landsat-c2-l2'], bbox=[W, S, E, N], datetime=f'{YR0}-01-01/{YR1}-12-31',
                        query={'landsat:wrs_path': {'eq': PATH}, 'landsat:wrs_row': {'eq': ROW}}).items())
items = [i for i in items if 6 <= int(i.properties['datetime'][5:7]) <= 9
         and i.properties['platform'] in ('landsat-4', 'landsat-5', 'landsat-7', 'landsat-8', 'landsat-9')]
log('summer items 013/032:', len(items))
sel = {}
for y in range(YR0, YR1 + 1):
    c = [i for i in items if int(i.properties['datetime'][:4]) == y]
    t1 = sorted([i for i in c if i.properties.get('landsat:collection_category') == 'T1'], key=lambda i: i.properties['eo:cloud_cover'])
    t2 = sorted([i for i in c if i.properties.get('landsat:collection_category') != 'T1'], key=lambda i: i.properties['eo:cloud_cover'])
    sel[y] = sorted((t1 + t2)[:3], key=lambda i: i.properties['eo:cloud_cover'])   # slot order = scene cloud cover
scenes = [(y, k, it) for y in sel for k, it in enumerate(sel[y])]
log('selected scenes', len(scenes), 'years with >=1 scene', sum(len(v) > 0 for v in sel.values()))

# ------------------------------------------------------------------ target grid aligned to the Landsat lattice
with rasterio.open(scenes[0][2].assets['blue'].href) as ds:
    assert ds.crs.to_epsg() == EPSG, ds.crs
    offx, offy = ds.transform.c % RES, ds.transform.f % RES
tf = pyproj.Transformer.from_crs(4326, EPSG, always_xy=True)
bx, by = tf.transform([W, E, W, E], [S, S, N, N])
x0 = np.floor((min(bx) - offx) / RES) * RES + offx; x1 = np.ceil((max(bx) - offx) / RES) * RES + offx
y0 = np.floor((min(by) - offy) / RES) * RES + offy; y1 = np.ceil((max(by) - offy) / RES) * RES + offy
Wd, H = int(round((x1 - x0) / RES)), int(round((y1 - y0) / RES))
GT = from_origin(x0, y1, RES, RES)
log('grid', H, 'x', Wd, 'origin', x0, y1)
n_reproj = [0]


def read_asset(it, a):
    fill = 1 if a == 'qa_pixel' else 0
    for attempt in range(5):
        try:
            with rasterio.open(it.assets[a].href) as ds:
                t = ds.transform; c = (x0 - t.c) / RES; r = (t.f - y1) / RES
                if ds.crs.to_epsg() == EPSG and t.a == RES and abs(c - round(c)) < 1e-6 and abs(r - round(r)) < 1e-6 \
                        and round(c) >= 0 and round(r) >= 0 and round(c) + Wd <= ds.width and round(r) + H <= ds.height:
                    return ds.read(1, window=Window(int(round(c)), int(round(r)), Wd, H))
                n_reproj[0] += 1
                dst = np.full((H, Wd), fill, ds.dtypes[0])
                reproject(ds.read(1), dst, src_transform=t, src_crs=ds.crs, dst_transform=GT, dst_crs=f'EPSG:{EPSG}',
                          src_nodata=None, resampling=Resampling.nearest)
                return dst
        except Exception as e:
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))
            it.assets[a].href = planetary_computer.sign(it.assets[a].href.split('?')[0])


def read_scene(job):
    y, k, it = job
    with ThreadPoolExecutor(7) as ex:
        arr = list(ex.map(lambda a: read_asset(it, a), ASSETS))
    qa = arr[6].astype(np.uint16)
    dn = np.stack(arr[:6]).astype(np.float32)
    valid = ((qa & 0b11111) == 0) & (dn > 0).all(0)          # bits 0-4: fill, dilated cloud, cirrus, cloud, shadow
    if it.properties['platform'] in ('landsat-4', 'landsat-5', 'landsat-7'):
        refl = dn * 2.75e-5 - 0.2
        dn = ((ROY_A[:, None, None] + ROY_B[:, None, None] * refl) + 0.2) / 2.75e-5
    return y, k, dn, valid


log('reading', len(scenes), 'scenes x 7 assets')
slots = {}
with ThreadPoolExecutor(6) as ex:
    for i, (y, k, dn, valid) in enumerate(ex.map(read_scene, scenes)):
        slots[(y, k)] = (dn, valid)
        if i % 20 == 0:
            log('  scene', i, y, k, 'valid frac', round(float(valid.mean()), 3))
log('scenes read; reprojected (misaligned) assets:', n_reproj[0])

# ------------------------------------------------------------------ labels: NYC building footprints
def fp_query(extra):
    p = {'where': '1=1', 'geometry': f'{W},{S},{E},{N}', 'geometryType': 'esriGeometryEnvelope', 'inSR': '4326',
         'spatialRel': 'esriSpatialRelIntersects', **extra}
    for attempt in range(6):
        try:
            return json.load(urllib.request.urlopen(FP_URL + '?' + urllib.parse.urlencode(p), timeout=180))
        except Exception as e:
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))


cnt = fp_query({'returnCountOnly': 'true', 'f': 'json'})['count']
offs = list(range(0, cnt, 2000))
pages = []
with ThreadPoolExecutor(8) as ex:
    for feats in ex.map(lambda o: fp_query({'outFields': 'OBJECTID,CONSTRUCTION_YEAR,FEATURE_CODE', 'outSR': '4326', 'f': 'geojson',
                                            'orderByFields': 'OBJECTID', 'resultOffset': o, 'resultRecordCount': 2000,
                                            'geometryPrecision': 7})['features'], offs):
        pages += feats
fp = {}
for f in pages:
    if f.get('geometry'):
        fp[f['properties']['OBJECTID']] = f
log('footprints: count', cnt, 'fetched', len(pages), 'unique with geometry', len(fp))
oid = np.array(list(fp.keys()))
yr = np.array([float(f['properties']['CONSTRUCTION_YEAR'] or 0) for f in fp.values()])
geoms = shapely.from_geojson([json.dumps(f['geometry']) for f in fp.values()])
geoms = shapely.transform(geoms, lambda xy: np.column_stack(tf.transform(xy[:, 0], xy[:, 1])))
okyr = (yr > 1600) & (yr <= 2025)
pd.DataFrame({'OBJECTID': oid, 'year': yr, 'wkb': shapely.to_wkb(geoms)}).to_parquet(f'{OUT}/nyc_footprints.parquet')
gt3 = from_origin(x0, y1, RES / SS, RES / SS)
allm = rasterize(((g, 1) for g in geoms), out_shape=(H * SS, Wd * SS), transform=gt3, fill=0, dtype='uint8')
cov = allm.reshape(H, SS, Wd, SS).mean((1, 3)); del allm
ym = rasterize(((g, float(v)) for g, v, o in zip(geoms, yr, okyr) if o), out_shape=(H * SS, Wd * SS), transform=gt3,
               fill=0, dtype='float32')
sumy = ym.reshape(H, SS, Wd, SS).sum((1, 3), dtype=np.float64); ny = (ym > 0).reshape(H, SS, Wd, SS).sum((1, 3)); del ym
wy = np.where(ny > 0, sumy / np.maximum(ny, 1), np.nan)
log('label raster done; pixels cov>=0.15:', int((cov >= MIN_COV).sum()), 'and with year:', int(((cov >= MIN_COV) & np.isfinite(wy)).sum()))

# ------------------------------------------------------------------ per-pixel yearly series (same logic as common._build)
rr, cc = np.where((cov >= MIN_COV) & np.isfinite(wy))
cube = np.full((len(rr), len(YEARS), 6), np.nan, np.float32)
for y in range(YR0, YR1 + 1):
    col = np.full((len(rr), 6), np.nan, np.float32)
    for k in range(len(sel[y])):
        dn, valid = slots[(y, k)]
        v = valid[rr, cc] & np.isnan(col[:, 0])
        col[v] = dn[:, rr[v], cc[v]].T
    col[col[:, 0] > BLUE_MAX] = np.nan                 # cloud / saturation screen after choosing the first valid slot
    cube[:, y - YEARS[0]] = col
obs = ~np.isnan(cube[:, :, 0])
keep = obs.sum(1) >= MIN_OBS
log('pixels with >=', MIN_OBS, 'observed years:', int(keep.sum()), 'of', len(rr))
rr, cc, cube, obs = rr[keep], cc[keep], cube[keep], obs[keep]
for b in range(6):
    cube[:, :, b] = pd.DataFrame(cube[:, :, b]).interpolate(axis=1, limit_direction='both').to_numpy()
px = x0 + (cc + 0.5) * RES; py = y1 - (rr + 0.5) * RES
meta = pd.DataFrame({'px_key': (px // RES).astype(np.int64), 'py_key': (py // RES).astype(np.int64),
                     'weighted_mean_year': wy[rr, cc], 'coverage': cov[rr, cc], 'pixel_x': px, 'pixel_y': py})
meta['city'] = 'NYC'
meta['age_class'] = np.digitize(meta['weighted_mean_year'].to_numpy(), [EVENT, 1984, 2004], right=True) + 1
meta['block'] = (meta['px_key'] // BLOCK).astype(str) + '_' + (meta['py_key'] // BLOCK).astype(str)
meta['n_obs'] = obs.sum(1)
meta.to_parquet(f'{OUT}/NYC_meta.parquet')
np.savez_compressed(f'{OUT}/NYC.npz', cube=cube, obs=obs)

info = dict(bbox=[W, S, E, N], wrs=f'{PATH}/{ROW}', epsg=EPSG, grid=[H, Wd], origin=[float(x0), float(y1)],
            harmonisation='Roy et al. 2016 OLS ETM+->OLI applied to TM/ETM+ reflectance (DN*2.75e-5-0.2), back to DN',
            n_scenes=len(scenes), n_reprojected_assets=n_reproj[0],
            scenes={str(y): [dict(id=i.id, cloud=i.properties['eo:cloud_cover'], tier=i.properties.get('landsat:collection_category'))
                             for i in sel[y]] for y in sel},
            platforms=pd.Series([it.properties['platform'] for _, _, it in scenes]).value_counts().to_dict(),
            footprints=dict(count=int(cnt), unique=int(len(fp)), with_year=int(okyr.sum())),
            pixels=dict(cov_ge=int((cov >= MIN_COV).sum()), with_year=int(len(keep)), kept=int(keep.sum())),
            class_counts={int(c): int((meta.age_class == c).sum()) for c in (1, 2, 3, 4)},
            year_pct={p: float(np.percentile(meta.weighted_mean_year, p)) for p in (5, 25, 50, 75, 95)},
            obs_per_year=obs.mean(0).round(3).tolist(), class_bounds=[EVENT, 1984, 2004],
            blue_dn_pct_2020=np.nanpercentile(cube[:, 2020 - YEARS[0], 0], [5, 50, 95]).round().tolist(),
            minutes=round((time.time() - T0) / 60, 1))
json.dump(info, open(f'{OUT}/nyc_build_info.json', 'w'), indent=1, default=str)
log('DONE classes', info['class_counts'], 'years pct', info['year_pct'], 'platforms', info['platforms'])
