import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from pyproj import Transformer
from tqdm import tqdm
from datetime import timedelta
import h3
import argparse

# =========================================================
# 🎯 [핵심] 외부 파라미터 수신부
# =========================================================
parser = argparse.ArgumentParser()
parser.add_argument('--lead_time', type=int, default=30)
parser.add_argument('--threshold', type=float, default=5.0)
args = parser.parse_args()

LEAD_TIME = args.lead_time
THRESHOLD = args.threshold

print(f"🔥 [학습 시작] 세팅값: {LEAD_TIME}분 뒤 예측 / 기준: {THRESHOLD}mm")

# =========================================================
# 1. 환경 및 하이퍼파라미터
# =========================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True 

NPY_DATA_DIR = "C:/seoul/src/data/RDR_NPY_DATA/" 
AWS_CSV = "C:/seoul/src/data/AWS/TB_RAIN.csv"

# 🚨 [수정] 실험 조건마다 가중치가 따로 저장되도록 동적 파일명 생성!
MODEL_SAVE_PATH = f"C:/seoul/src/models/model_LT{LEAD_TIME}_TH{int(THRESHOLD)}.pth"

TRAIN_START_DATE = "2024-06-01"
TRAIN_END_DATE   = "2025-08-31"
VAL_START_DATE   = "2025-09-01"
VAL_END_DATE     = "2025-09-30"

FRAMES = 12          
IMG_SIZE = 256 
MAX_TIMESTAMPS = 500  

# =========================================================
# 2. Hybrid Loss (BCE + Tversky)

# =========================================================
class HybridLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, bce_weight=0.5, smooth=1e-6):
        super(HybridLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.bce_weight = bce_weight
        self.smooth = smooth

    # 의미: 정답지에 결측치(-1.0)가 들어오면 에러가 나기 때문에, 일단 clamp로 0~1 사이로 안전하게 깎아두고, 진짜 결측치가 있던 자리는 mask로 기억해 둡니다.
    def forward(self, pred, target):
        mask = (target != -1.0).float()
        target_safe = torch.clamp(target, 0.0, 1.0) 

        pred_flat = pred.view(-1)
        target_flat = target_safe.view(-1)
        mask_flat = mask.view(-1)

        # 의미: 예측값과 정답값에 마스크를 곱해버립니다. 결측치였던 픽셀은 0으로 날아가서 아예 채점 대상에서 제외됩니다.
        # 이후: Tversky Loss(모양 맞추기)와 BCE Loss(확률 부드럽게 깎기)를 각각 구한 뒤, 반반 섞어서 최종 벌점을 리턴합니다.
        pred_m = pred_flat * mask_flat
        target_m = target_flat * mask_flat

        tp = (pred_m * target_m).sum()
        fp = (pred_m * (1.0 - target_m)).sum()
        fn = ((1.0 - pred_m) * target_m).sum()
        
        tversky_score = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        tversky_loss = 1.0 - tversky_score

        pred_bce_safe = torch.clamp(pred_flat, self.smooth, 1.0 - self.smooth)
        bce_loss_map = F.binary_cross_entropy(pred_bce_safe, target_flat, reduction='none')
        bce_loss = (bce_loss_map * mask_flat).sum() / (mask_flat.sum() + self.smooth)

        hybrid_loss = (self.bce_weight * bce_loss) + ((1.0 - self.bce_weight) * tversky_loss)
        
        return hybrid_loss

# =========================================================
# 3. 공통 유틸리티
# =========================================================
class RadarSpatialMapper:
    def __init__(self):
        gcp_pixels = np.array([[800,550], [400,750], [850,1190]], dtype=float)
        gcp_lonlat = [(126.9780, 37.5665), (126.7052, 37.4563), (127.0286, 37.2636)]
        self.tf_proj = Transformer.from_crs("EPSG:4326", "EPSG:5179", always_xy=True)
        xy = np.array([self.tf_proj.transform(lon, lat) for lon, lat in gcp_lonlat])
        Xmat = np.c_[xy, np.ones(len(xy))]
        self.coef_px, _, _, _ = np.linalg.lstsq(Xmat, gcp_pixels[:,0], rcond=None)
        self.coef_py, _, _, _ = np.linalg.lstsq(Xmat, gcp_pixels[:,1], rcond=None)

    # 위경도 좌표 > 픽셀 좌표(x, y)로 변환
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
        data[data == 10.0] = 0.0 
        return data
    return None

def get_metropolitan_bbox(obs_meta):
    pxs, pys = [], []
    for meta in obs_meta.values():
        px, py = mapper.lonlat_to_pixel(meta['lon'], meta['lat'])
        pxs.append(px); pys.append(py)
    cx, cy = int(np.mean(pxs)), int(np.mean(pys))
    half = IMG_SIZE // 2
    return cx - half, cx + half, cy - half, cy + half

# =========================================================
# 4. 데이터 로더 (타겟 변수 동적 적용)
# =========================================================
def prepare_y_pivots(csv_path, start_date, end_date):
    df = pd.read_csv(csv_path, low_memory=False, 
                     usecols=['obs_id', 'time_5min', 'h3_7', 'RN_15M', 'RN_60M'], 
                     dtype={'h3_7': str, 'obs_id': str}).dropna(subset=['h3_7'])
    df["time_5min"] = pd.to_datetime(df["time_5min"])
    df = df[(df["time_5min"] >= start_date) & (df["time_5min"] <= end_date)].sort_values(["obs_id", "time_5min"])
    
    rn15, rn60, obs, time = df['RN_15M'].values, df['RN_60M'].values, df['obs_id'].values, df['time_5min'].values
    f_max15, f_max60 = np.zeros(len(df)), np.zeros(len(df))
    limit = np.timedelta64(60, 'm')
    
    for i in range(1, 13):
        m = (obs[:-i] == obs[i:]) & ((time[i:] - time[:-i]) <= limit)
        f_max15[:-i] = np.where(m, np.maximum(f_max15[:-i], rn15[i:]), f_max15[:-i])
        f_max60[:-i] = np.where(m, np.maximum(f_max60[:-i], rn60[i:]), f_max60[:-i])

    # 🚨 [수정] 외부에서 받은 THRESHOLD 변수로 기준 판별 (1시간 누적은 임계값의 2배로 자동 스케일링)
    df['label'] = ((f_max15 >= THRESHOLD) | (f_max60 >= THRESHOLD * 2.0)).astype(int)
    
    pivot_y = df.pivot_table(index='time_5min', columns='obs_id', values='label').fillna(-1)
    
    # 🚨 [핵심 수정: Time Shift] 
    # 정답지의 시간 인덱스를 LEAD_TIME만큼 과거로 당겨버립니다.
    # 이렇게 하면 모델이 '현재 시간(t)' 데이터를 볼 때, 정답지는 자연스럽게 't + LEAD_TIME'의 값을 보게 됩니다.
    pivot_y.index = pivot_y.index - pd.Timedelta(minutes=LEAD_TIME)
    
    obs_meta = df.drop_duplicates(subset=['obs_id']).set_index('obs_id').to_dict('index')
    '''
        >>>> obs_meta
        {'1001': {'time_5min': Timestamp('2024-09-01 00:00:00'),
        'RN_15M': 0.0,
        'RN_60M': 0.0,r
        'h3_7': '8730e1d8cffffff',
        'label': 0},
        '1002': {'time_5min': Timestamp('2024-09-01 00:00:00'),
        'RN_15M': 0.0,
        'RN_60M': 0.0,
        'h3_7': '8730e1da8ffffff',
        'label': 0},
    '''    
    for oid in obs_meta:
        h_val = obs_meta[oid]['h3_7']
        h_str = h3.int_to_str(h_val) if isinstance(h_val, (int, np.integer)) else str(h_val)
        try: lat, lon = h3.cell_to_latlng(h_str)
        except AttributeError: lat, lon = h3.h3_to_geo(h_str)
        obs_meta[oid]['lat'], obs_meta[oid]['lon'] = lat, lon


    return pivot_y, obs_meta

class RainfallDataset(Dataset):
    def __init__(self, pivot_y, obs_meta, bbox, timestamps):
        self.pivot_y, self.obs_meta, self.bbox = pivot_y, obs_meta, bbox
        self.obs_ids = list(obs_meta.keys())
        self.data_cache = [] 
        min_x, _, min_y, _ = self.bbox
        
        for t in tqdm(timestamps, desc="RAM Loading"):
            t = pd.to_datetime(t)
            frames, is_valid = [], True
            for i in range(FRAMES):
                rain = load_npy_rain_map(t - timedelta(minutes=5*i))
                if rain is None: is_valid = False; break
                crop = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.float32)
                v_y1, v_y2 = max(0, min_y), min(rain.shape[0], self.bbox[3])
                v_x1, v_x2 = max(0, min_x), min(rain.shape[1], self.bbox[1])
                c_y1, c_y2 = max(0, -min_y), IMG_SIZE - max(0, self.bbox[3] - rain.shape[0])
                c_x1, c_x2 = max(0, -min_x), IMG_SIZE - max(0, self.bbox[1] - rain.shape[1])
                if v_y1 < v_y2 and v_x1 < v_x2:
                    crop[c_y1:c_y2, c_x1:c_x2] = rain[v_y1:v_y2, v_x1:v_x2]
                frames.append(crop)
            if not is_valid: continue
            
            x_raw = np.stack(frames[::-1]) / 80.0
            x_diff = np.zeros_like(x_raw)
            x_diff[1:] = x_raw[1:] - x_raw[:-1]
            x = np.stack([x_raw, x_diff], axis=0)
            
            y_map = np.full((1, IMG_SIZE, IMG_SIZE), -1.0, dtype=np.float32)
            if t in self.pivot_y.index:
                y_row = self.pivot_y.loc[t]
                for oid in self.obs_ids:
                    px, py = mapper.lonlat_to_pixel(self.obs_meta[oid]['lon'], self.obs_meta[oid]['lat'])
                    cx, cy = px - min_x, py - min_y
                    if 0 <= cx < IMG_SIZE and 0 <= cy < IMG_SIZE:
                        y_val = y_row.get(oid, -1.0)
                        if y_val == 1.0:
                            # [수정] 100% 확신을 방지하는 라벨 스무딩 (1.0 -> 0.9)
                            y1, y2, x1, x2 = max(0, cy-1), min(IMG_SIZE, cy+2), max(0, cx-1), min(IMG_SIZE, cx+2)
                            y_map[0, y1:y2, x1:x2] = 0.90
                        elif y_val == 0.0:
                            y_map[0, cy, cx] = 0.0
            self.data_cache.append((torch.from_numpy(x), torch.from_numpy(y_map)))
            
    def __len__(self): return len(self.data_cache)
    def __getitem__(self, idx): return self.data_cache[idx]

# =========================================================
# 5. 모델 아키텍처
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

# =========================================================
# 6. 학습 루프
# =========================================================
def train():
    pivot_y_train, obs_meta = prepare_y_pivots(AWS_CSV, TRAIN_START_DATE, TRAIN_END_DATE)
    pivot_y_val, _          = prepare_y_pivots(AWS_CSV, VAL_START_DATE, VAL_END_DATE)
    bbox = get_metropolitan_bbox(obs_meta)
    
    def balance_sampling(pivot_df, target_total):
        is_rainy = (pivot_df == 1).any(axis=1)
        rainy_ts, clear_ts = pivot_df[is_rainy].index, pivot_df[~is_rainy].index
        t_half = target_total // 2
        s_rainy = np.random.choice(rainy_ts, size=t_half, replace=(len(rainy_ts) < t_half)) if len(rainy_ts) > 0 else []
        s_clear = np.random.choice(clear_ts, size=t_half, replace=(len(clear_ts) < t_half)) if len(clear_ts) > 0 else []
        res = list(s_rainy) + list(s_clear)
        np.random.shuffle(res)
        return res

    print(f"\n[1/2] 학습 데이터 적재 중 (50:50 샘플링) - {LEAD_TIME}분 뒤 타겟...")
    train_loader = DataLoader(RainfallDataset(pivot_y_train, obs_meta, bbox, balance_sampling(pivot_y_train, MAX_TIMESTAMPS)), batch_size=8, shuffle=True)
    print("\n[2/2] 검증 데이터 적재 중...")
    val_loader   = DataLoader(RainfallDataset(pivot_y_val, obs_meta, bbox, balance_sampling(pivot_y_val, MAX_TIMESTAMPS//2)), batch_size=8)
    
    model = RainfallForecastModel().to(DEVICE)
    criterion = HybridLoss(alpha=0.3, beta=0.7, bce_weight=0.5).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    best_loss = float('inf')
    
    for epoch in range(30):
        model.train()
        t_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/30")
        for x, y in pbar:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(x), y)

            loss.backward()
            optimizer.step()
            t_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"}) 
        
        model.eval()
        v_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                v_loss += criterion(model(x.to(DEVICE)), y.to(DEVICE)).item()
        
        avg_v_loss = v_loss / len(val_loader)
        print(f"✅ Epoch {epoch+1} 완료 | Val Loss: {avg_v_loss:.4f}")
        if avg_v_loss < best_loss:
            best_loss = avg_v_loss
            torch.save(model.state_dict(), MODEL_SAVE_PATH)
            print(f"⭐ Best Model Saved! ({MODEL_SAVE_PATH})")

if __name__ == "__main__":
    train()