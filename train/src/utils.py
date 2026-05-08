import os
import numpy as np
import h3
from pyproj import Transformer
from config import NPY_DATA_DIR, IMG_SIZE

class RadarSpatialMapper:
    def __init__(self):
        gcp_pixels = np.array([[800,550], [400,750], [850,1190]], dtype=float)
        gcp_lonlat = [(126.9780, 37.5665), (126.7052, 37.4563), (127.0286, 37.2636)]
        self.tf_proj = Transformer.from_crs("EPSG:4326", "EPSG:5179", always_xy=True)
        xy = np.array([self.tf_proj.transform(lon, lat) for lon, lat in gcp_lonlat])
        Xmat = np.c_[xy, np.ones(len(xy))]
        self.coef_px, _, _, _ = np.linalg.lstsq(Xmat, gcp_pixels[:,0], rcond=None)
        self.coef_py, _, _, _ = np.linalg.lstsq(Xmat, gcp_pixels[:,1], rcond=None)

    def lonlat_to_pixel(self, lon, lat):
        x, y = self.tf_proj.transform(lon, lat)
        px = self.coef_px[0]*x + self.coef_px[1]*y + self.coef_px[2]
        py = self.coef_py[0]*x + self.coef_py[1]*y + self.coef_py[2]
        return int(round(px)), int(round(py))

mapper = RadarSpatialMapper()

def load_npy_rain_map(t):
    path = os.path.join(NPY_DATA_DIR, f"radar_{t.strftime('%Y%m%d%H%M')}.npy")
    if os.path.exists(path):
        data = np.load(path)
        data[data == 10.0] = 0.0 # 행정구역 선/글씨 제거
        return data
    return None

def latlon_to_h3_cell(lat, lon, res):
    try: return h3.latlng_to_cell(lat, lon, res)
    except AttributeError: return h3.geo_to_h3(lat, lon, res)

def get_metropolitan_h3_cells(res=7):
    cells = set()
    for lat in np.arange(36.8, 38.3, 0.02):
        for lon in np.arange(126.5, 127.8, 0.02):
            cells.add(latlon_to_h3_cell(lat, lon, res))
    return sorted(list(cells)) 

def get_latlon_from_h3(h3_id_raw):
    h3_str = h3.int_to_str(h3_id_raw) if isinstance(h3_id_raw, (int, np.integer)) else str(h3_id_raw)
    try: return h3.cell_to_latlng(h3_str)
    except AttributeError: return h3.h3_to_geo(h3_str)

def get_metropolitan_bbox(obs_meta):
    pxs, pys = []
    for meta in obs_meta.values():
        px, py = mapper.lonlat_to_pixel(meta['lon'], meta['lat'])
        pxs.append(px); pys.append(py)
    cx, cy = int(np.mean(pxs)), int(np.mean(pys))
    half = IMG_SIZE // 2
    return cx - half, cx + half, cy - half, cy + half