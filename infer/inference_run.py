import os
import glob
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pyproj import Transformer
from datetime import timedelta
import h3
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from tqdm import tqdm

# ==============================================================================
# [방어 코드] 독립 배포 환경을 위한 PYTHONPATH 및 작업 디렉토리 강제 맞춤
# ==============================================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

# 현재 실행 위치를 infer/ 폴더 내부로 이동 (상대 경로 에러 방지)
os.chdir(CURRENT_DIR)

# 격리된 infer/onycom 내의 모듈만 참조
import onycom.config as config
from onycom.inference import run_batch_inference

# =========================================================
# 1. 환경 설정 및 임계값
# =========================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NPY_DATA_DIR = "C:/seoul/src/data/RDR_NPY_DATA/" 
RADAR_JPG_DIR = "C:/seoul/src/data/RDR/"
MODEL_SAVE_PATH = "C:/seoul/src/models/flash_rain_pytorch_final.pth" 

# 🚨 결과물 저장 경로 (새로 추가)
RESULT_CSV_PATH = "C:/seoul/src/results/october_predictions.csv"
RESULT_IMG_DIR = "C:/seoul/src/results/images/"
os.makedirs(RESULT_IMG_DIR, exist_ok=True) # 이미지 저장 폴더 생성
os.makedirs(os.path.dirname(RESULT_CSV_PATH), exist_ok=True)

FRAMES = 12
IMG_SIZE = 256 
PROB_THRESHOLD = 40.0 # 이미지에 육각형을 그릴 기준 확률 (%)

# =========================================================
# 2. 모델 아키텍처 및 유틸리티 (기존과 동일하므로 핵심만 유지)
# =========================================================
class RainfallForecastModel(nn.Module):
    def __init__(self):
        super(RainfallForecastModel, self).__init__()
        self.conv3d_1 = nn.Conv3d(2, 16, kernel_size=(1, 5, 5), stride=(1, 4, 4), padding=(0, 2, 2))
        self.conv3d_2 = nn.Conv3d(16, 32, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.time_mixer = nn.Conv2d(32 * 12, 128, kernel_size=3, padding=1)
        self.mhsa = nn.MultiheadAttention(embed_dim=128, num_heads=4, batch_first=True)
        self.ln = nn.LayerNorm(128)
        self.up = nn.Sequential(
            nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False), 
            nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, 1), nn.Sigmoid()
        )
    def forward(self, x):
        x = F.relu(self.conv3d_1(x)) 
        x = F.relu(self.conv3d_2(x)) 
        x = x.view(x.shape[0], 32 * 12, 32, 32)
        x = F.relu(self.time_mixer(x)) 
        B, C2, H2, W2 = x.shape
        x_flat = x.view(B, C2, H2*W2).permute(0, 2, 1) 
        attn_out, _ = self.mhsa(x_flat, x_flat, x_flat)
        x_res = self.ln(x_flat + attn_out).permute(0, 2, 1).view(B, C2, H2, W2)
        return self.up(x_res) 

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

def get_boundary_from_h3(h3_id_raw):
    h3_str = h3.int_to_str(h3_id_raw) if isinstance(h3_id_raw, (int, np.integer)) else str(h3_id_raw)
    try: return h3.cell_to_boundary(h3_str)
    except AttributeError: return h3.h3_to_geo_boundary(h3_str)

def load_npy_rain_map(t):
    path = os.path.join(NPY_DATA_DIR, f"radar_{t.strftime('%Y%m%d%H%M')}.npy")
    if os.path.exists(path):
        data = np.load(path)
        data[data == 10.0] = 0.0 
        return data
    return None

# =========================================================
# 3. [핵심] 단일 시점 판독 & 저장 엔진
# =========================================================
def run_inference_and_save(test_time, model, metro_h3_df):
    time_str = test_time.strftime('%Y%m%d%H%M')
    
    # [1] 데이터 로드 및 텐서 변환
    frames, is_valid = [], True
    for i in range(FRAMES):
        rain = load_npy_rain_map(test_time - timedelta(minutes=5*i))
        if rain is None: is_valid = False; break
        frames.append(rain)
    
    if not is_valid: 
        return None # 데이터 없으면 패스
        
    stack_raw_full = np.stack(frames[::-1], axis=0) 
    H, W = stack_raw_full.shape[1], stack_raw_full.shape[2]
    stack_diff_full = np.zeros_like(stack_raw_full)
    stack_diff_full[1:] = stack_raw_full[1:] - stack_raw_full[:-1]
    
    prob_map_full = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)
    step = IMG_SIZE // 2 
    
    # 패치 분할
    patch_x_list, patch_coords = [], []
    for y0 in range(0, max(1, H - IMG_SIZE + 1), step):
        for x0 in range(0, max(1, W - IMG_SIZE + 1), step):
            crop_raw = stack_raw_full[:, y0:y0+IMG_SIZE, x0:x0+IMG_SIZE]
            crop_diff = stack_diff_full[:, y0:y0+IMG_SIZE, x0:x0+IMG_SIZE]
            pad_y, pad_x = max(0, IMG_SIZE - crop_raw.shape[1]), max(0, IMG_SIZE - crop_raw.shape[2])
            if pad_y > 0 or pad_x > 0:
                crop_raw = np.pad(crop_raw, ((0,0), (0,pad_y), (0,pad_x)))
                crop_diff = np.pad(crop_diff, ((0,0), (0,pad_y), (0,pad_x)))
            patch_x_list.append(np.stack([crop_raw, crop_diff], axis=0) / 80.0)
            patch_coords.append((y0, x0, crop_raw.shape[1], crop_raw.shape[2]))
            
    # [2] 모델 추론
    X_batch = torch.tensor(np.array(patch_x_list), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_batch), batch_size=16)
    
    probs_batch_list = []
    with torch.no_grad():
        for batch in loader: 
            probs_batch_list.append(model(batch[0].to(DEVICE)).cpu().numpy())
    probs_batch = np.concatenate(probs_batch_list, axis=0)
    
    for i, (y0, x0, h_crop, w_crop) in enumerate(patch_coords):
        prob_map_full[y0:y0+h_crop, x0:x0+w_crop] += probs_batch[i, 0, :h_crop, :w_crop]
        count_map[y0:y0+h_crop, x0:x0+w_crop] += 1
    prob_map_full /= np.maximum(count_map, 1.0)
    
    # [3] 데이터프레임 매핑 (요청하신 형식)
    result_df = metro_h3_df.copy()
    result_df['time'] = test_time
    result_df['Probability(%)'] = 0.0
    
    for idx, row in result_df.iterrows():
        px, py = mapper.lonlat_to_pixel(row['lon'], row['lat']) # 컬럼명 일치주의
        if 0 <= px < W and 0 <= py < H: 
            prob = prob_map_full[py, px]
            if stack_raw_full[-1, py, px] < 1.0 and stack_diff_full[-1, py, px] <= 0: 
                prob *= 0.1 # 허수 에코 필터
            result_df.at[idx, 'Probability(%)'] = round(prob * 100, 2)
            
    # 컬럼 순서 및 이름 최종 정리
    result_df = result_df[['time', 'H3_ID', 'lat', 'lon', 'GU_NAME', 'GU_CODE', 'REGION', 'Probability(%)']]
    
    # [4] 시각화 이미지 저장
    fig, ax = plt.subplots(figsize=(14, 14))
    matched_files = glob.glob(os.path.join(RADAR_JPG_DIR, f"*{time_str}*.png"))
    
    if matched_files: 
        ax.imshow(plt.imread(matched_files[0]), extent=[0, W, H, 0])
    else: 
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
    
    ax.set_title(f"Metropolitan Flash Rain FORECAST ({test_time.strftime('%Y-%m-%d %H:%M')})", fontsize=20, fontweight='bold')
    
    # 40% 이상인 곳만 육각형 그리기
    for _, row in result_df[result_df['Probability(%)'] >= PROB_THRESHOLD].iterrows():
        p = row['Probability(%)']
        poly = [mapper.lonlat_to_pixel(lon, lat) for lat, lon in get_boundary_from_h3(row['H3_ID'])]
        f_color = 'red' if p >= 70.0 else 'darkorange' if p >= 55.0 else 'gold'
        ax.add_patch(Polygon(poly, closed=True, facecolor=f_color, edgecolor='white', alpha=0.5, linewidth=0.5))

    plt.axis('off')
    plt.tight_layout()
    # 이미지를 팝업으로 띄우지 않고 폴더에 바로 저장!
    save_path = os.path.join(RESULT_IMG_DIR, f"pred_map_{time_str}.png")
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig) # 메모리 해제 (매우 중요)
    
    return result_df


# =========================================================
# 4. 전체 기간 실행 루프
# =========================================================
if __name__ == "__main__":
    
    print("🤖 모델 및 H3 메타데이터 로드 중...")
    # 모델 로드
    model = RainfallForecastModel().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    model.eval()
    
    # 스샷에서 작성하신 H3 리스트 불러오기 (전처리 포함)
    metro_h3_list = pd.read_csv('C:/seoul/src/data/metro_h3_list.csv', encoding='cp949', low_memory=False)
    metro_h3_list = metro_h3_list.rename(columns={'h3_7':'H3_ID'})
    metro_h3_list['lat_lng'] = metro_h3_list['H3_ID'].apply(h3.cell_to_latlng)
    metro_h3_list['lat'] = metro_h3_list['lat_lng'].apply(lambda x: x[0])
    metro_h3_list['lon'] = metro_h3_list['lat_lng'].apply(lambda x: x[1]) # 스샷의 lng를 요청하신 lon으로 맞춤
    metro_h3_list = metro_h3_list.drop(columns=['lat_lng'])
    
    # 10월 1일 ~ 15일 5분 간격 타임라인 생성
    timestamps = pd.date_range(start="2025-09-01 00:00", end="2025-09-01 23:55", freq="5min")
    
    all_results = []
    
    print(f"🚀 총 {len(timestamps)}개 시점 판독 시작...")
    
    for t in tqdm(timestamps, desc="10월 판독 진행률"):
        df_time_result = run_inference_and_save(t, model, metro_h3_list)
        
        if df_time_result is not None:
            all_results.append(df_time_result)
            
            # 중간중간 램(RAM)이 터지지 않도록 1시간(12번)마다 CSV 누적 저장
            if len(all_results) % 12 == 0:
                temp_df = pd.concat(all_results, ignore_index=True)
                temp_df.to_csv(RESULT_CSV_PATH, index=False, encoding='utf-8-sig')
    
    # 루프 종료 후 최종 저장
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        final_df.to_csv(RESULT_CSV_PATH, index=False, encoding='utf-8-sig')
        print(f"\n🎉 모든 작업 완료! CSV 파일과 {len(final_df['time'].unique())}장의 이미지가 저장되었습니다.")