import os
import sys
<<<<<<< HEAD
import numpy as np
import h3
from pyproj import Transformer
from scipy.spatial import cKDTree
import torch

import glob
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

from . import config
=======
# sys.path.append('C:/Users/onycom/ankus_user_workspace/01_now_casting')
import numpy as np
import h3
from pyproj import Transformer
from scipy.spatial import cKDTree  # 추가: KD-Tree 탐색용
import torch                       # 추가: 텐서 병렬 연산용

import glob
from PIL import Image
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# import train.onycom.config as config
import onycom.config as config
>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc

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


def process_single_image(png_path):
    lut_colors = np.array(list(config.C4_LUT.keys()))
    lut_values = np.array(list(config.C4_LUT.values()))
    color_tree = cKDTree(lut_colors)
    """PNG 파일 1개를 NPY 파일 1개로 변환하여 저장"""
    try:
        # 파일명 추출 (예: radar_202505150015.png -> radar_202505150015)
        base_name = os.path.basename(png_path)
        file_name_without_ext = os.path.splitext(base_name)[0]
        
        # 저장할 NPY 파일 경로 설정
        npy_path = os.path.join(config.NPY_DATA_DIR, f"{file_name_without_ext}.npy")
        
        # [안전장치] 이미 변환된 파일이 있으면 건너뛰기 (중간에 끊겨도 이어서 작업 가능)
        if os.path.exists(npy_path):
            return True
            
        # 1. 이미지 로드 (.png의 투명도 채널 제거를 위해 RGB로 확실히 변환)
        img = Image.open(png_path).convert('RGB')
        arr = np.array(img)
        
        # 2. 초고속 색상 매칭 연산
        pixels = arr.reshape(-1, 3)
        _, idx = color_tree.query(pixels)
        rain_array = lut_values[idx].reshape(arr.shape[:2])
        
        # 3. 용량 최적화를 위해 float32 형식으로 저장 (핵심)
        np.save(npy_path, rain_array.astype(np.float32))
        
        return True
    
    except Exception as e:
        print(f"\n[오류 발생] {png_path} 처리 중 에러: {e}")
        return False



def load_npy_rain_map(t):
    path = os.path.join(config.NPY_DATA_DIR, f"radar_{t.strftime('%Y%m%d%H%M')}.npy")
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
    pxs, pys = [], []
    for meta in obs_meta.values():
        px, py = mapper.lonlat_to_pixel(meta['lon'], meta['lat'])
        pxs.append(px); pys.append(py)
    cx, cy = int(np.mean(pxs)), int(np.mean(pys))
    half = config.IMG_SIZE // 2
    return cx - half, cx + half, cy - half, cy + half


# ========================================================
<<<<<<< HEAD
# 3-1. 공간 보간법 알고리즘 (코어 엔진 - 수정 없음, 완벽함)
# ========================================================
def optimized_idw_interpolation(aws_coords, aws_values, target_coords, k=3, p=2.0):
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True 

    tree = cKDTree(aws_coords)
    actual_k = min(k, len(aws_coords))
    distances, indices = tree.query(target_coords, k=actual_k)
    
    if actual_k == 1:
        distances = distances.reshape(-1, 1)
        indices = indices.reshape(-1, 1)

    distances_tensor = torch.tensor(distances, dtype=torch.float32, device=DEVICE)
    distances_tensor = torch.clamp(distances_tensor, min=1e-6)
    
    knn_values = torch.tensor(aws_values[indices], dtype=torch.float32, device=DEVICE)
    
    weights = 1.0 / (distances_tensor ** p)
    
    numerator = torch.sum(weights * knn_values, dim=1)
    denominator = torch.sum(weights, dim=1)
    
    return (numerator / denominator).cpu().numpy()


# ========================================================
# 3-2. 데이터프레임 적용 로직 (0인 시간대 패스 로직 추가)
# ========================================================
def fill_missing_rainfall_with_idw(df, time_col='time', lat_col='lat', lon_col='lon', val_col='max_rn_60m', k=3, p=2.0):
    """
    시간대별로 그룹화하여 결측치를 IDW로 채우되, 
    비가 오지 않은 시간대(총합 0)는 연산을 스킵하고 0으로 채우는 함수
    """
    result_df = df.copy()
    
    for current_time in result_df[time_col].unique():
        time_mask = result_df[time_col] == current_time
        time_df = result_df[time_mask]
        
        valid_mask = time_df[val_col].notna()
        missing_mask = time_df[val_col].isna()
        
        # 1. 보간할 결측치가 아예 없으면 패스 (이전 단계에서 모두 0으로 채운 경우 등)
        if not missing_mask.any():
            continue
            
        # 2. 참조할 정상 데이터가 하나도 없으면 보간 불가하므로 패스
        if not valid_mask.any():
            continue
            
        # 3. [최적화 추가] 정상 관측치의 강수량 총합이 0.0인 경우 
        # (비가 오지 않은 시간대이므로 IDW 연산을 스킵하고 남은 결측치를 0으로 채움)
        if time_df.loc[valid_mask, val_col].sum() == 0.0:
            target_index = time_df[missing_mask].index
            result_df.loc[target_index, val_col] = 0.0
            # print(f"[{current_time}] 비가 오지 않은 시간대: IDW 패스 및 0으로 채움") # 디버깅용
            continue
            
        # ----------------------------------------------------
        # 4. 강수량이 존재하는 경우에만 IDW 코어 엔진 호출
        # ----------------------------------------------------
        valid_data = time_df[valid_mask]
        missing_data = time_df[missing_mask]
        
        aws_coords = valid_data[[lat_col, lon_col]].values
        aws_values = valid_data[val_col].values
        target_coords = missing_data[[lat_col, lon_col]].values
        
        actual_k = min(k, len(aws_coords)) 
        
        # optimized_idw_interpolation 함수 호출
        predicted_values = optimized_idw_interpolation(aws_coords, aws_values, target_coords, k=actual_k, p=p)
        
        target_index = time_df[missing_mask].index
        result_df.loc[target_index, val_col] = predicted_values
        
    return result_df
=======
# 3. 공간 보간법 알고리즘
# ========================================================
def optimized_idw_interpolation(aws_coords, aws_values, target_coords, k=3, p=2.0):
    """
    초고속 역거리 가중법 (IDW) 보간 함수
    - aws_coords: 관측소의 [X, Y] 좌표 (numpy 배열)
    - aws_values: 관측소의 실제 강우량 (numpy 배열)
    - target_coords: 값을 추정해야 할 빈칸(H3 셀)의 좌표들
    - k: 참조할 주변 관측소의 개수 (보통 3~5개)
    - p: 거리 가중치 지수 (보통 2.0)
    """
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True 

    # 1단계: KD-Tree를 이용한 초고속 이웃 탐색 (CPU)
    tree = cKDTree(aws_coords)
    distances, indices = tree.query(target_coords, k=k)
    
    # 2단계: PyTorch 텐서 변환 (config.DEVICE를 활용하여 GPU/CPU 자동 할당)
    # 거리가 0인 경우(관측소와 타겟이 완벽히 겹침) 무한대 에러 방지용으로 아주 작은 값을 더해줍니다.
    distances_tensor = torch.tensor(distances, dtype=torch.float32, device=DEVICE)
    distances_tensor = torch.clamp(distances_tensor, min=1e-6)
    
    # 찾은 인덱스를 바탕으로 해당 관측소의 실제 강우량 수치들을 가져와 GPU에 올립니다.
    knn_values = torch.tensor(aws_values[indices], dtype=torch.float32, device=DEVICE)
    
    # 3단계: GPU 병렬 벡터화 연산 (For문 없이 한 번에 계산)
    weights = 1.0 / (distances_tensor ** p)
    
    numerator = torch.sum(weights * knn_values, dim=1)   # 분자
    denominator = torch.sum(weights, dim=1)              # 분모
    
    interpolated_values = numerator / denominator
    
    # 계산이 끝난 결과를 다시 CPU의 numpy 배열로 내려서 반환합니다.
    return interpolated_values.cpu().numpy()

>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc

def apply_radar_mask(interpolated_rain_map, radar_image, threshold=0.01):
    """
    레이더 영상 기반 '구름 없는 지역 0 강제 변환' 함수
    - interpolated_rain_map: 보간법으로 꽉 채워진 2D 강우량 맵
    - radar_image: 동일 시간대의 2D 레이더 영상
    - threshold: 구름으로 인정할 최소 레이더 수치 (노이즈 방지용)
    """
    # 1. 레이더 수치가 임계값(0.01) 미만인 픽셀들의 위치(마스크)를 찾습니다.
    no_cloud_mask = radar_image < threshold
    
    # 2. 강우량 맵에서 해당 위치의 값들을 자비 없이 0.0으로 덮어씌웁니다.
    interpolated_rain_map[no_cloud_mask] = 0.0
    
    return interpolated_rain_map