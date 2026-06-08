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

<<<<<<< HEAD
import onycom.config as config
# import config
from onycom.model import HybridLoss, RainfallForecastModel, MultimodalRainfallModel
from onycom.utils import mapper, load_npy_rain_map, get_metropolitan_bbox
from onycom.interface.util.db.postgres import fetch_dataframe, insert_dataframe

=======
# import train.onycom.config as config
import onycom.config as config
from onycom.model import HybridLoss, RainfallForecastModel, MultimodalRainfallModel
from onycom.utils import mapper, load_npy_rain_map, get_metropolitan_bbox
>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc

# =========================================================
# 1. 환경 및 하이퍼파라미터
# =========================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True 

# =========================================================
# 2. 공통 유틸리티 (utils.py에서 임포트)
# =========================================================

# =========================================================
# 3. 데이터 로더 (타겟 변수 동적 적용)
# =========================================================
<<<<<<< HEAD
def prepare_y_pivots(df, start_date, end_date):
    # df = pd.read_csv(csv_path, low_memory=False, 
    #                  usecols=['obs_id', 'time_5min', 'h3_7', 'RN_15M', 'RN_60M'], 
    #                  dtype={'h3_7': str, 'obs_id': str}).dropna(subset=['h3_7'])
    df["time"] = pd.to_datetime(df["time"])
    df = df[(df["time"] >= start_date) & (df["time"] <= end_date)].sort_values(["obs_id", "time"])
    
    rn15, rn60, obs, time = df['rn_15m'].values, df['rn_60m'].values, df['obs_id'].values, df['time'].values
=======
def prepare_y_pivots(csv_path, start_date, end_date):
    df = pd.read_csv(csv_path, low_memory=False, 
                     usecols=['obs_id', 'time', 'h3', 'RN_15M', 'RN_60M'], 
                     dtype={'h3': str, 'obs_id': str}).dropna(subset=['h3'])
    df["time"] = pd.to_datetime(df["time"])
    df = df[(df["time"] >= start_date) & (df["time"] <= end_date)].sort_values(["obs_id", "time"])
    
    rn15, rn60, obs, time = df['RN_15M'].values, df['RN_60M'].values, df['obs_id'].values, df['time'].values
>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc
    f_max15, f_max60 = np.zeros(len(df)), np.zeros(len(df))
    limit = np.timedelta64(60, 'm')
    
    for i in range(1, 13):
        m = (obs[:-i] == obs[i:]) & ((time[i:] - time[:-i]) <= limit)
        f_max15[:-i] = np.where(m, np.maximum(f_max15[:-i], rn15[i:]), f_max15[:-i])
        f_max60[:-i] = np.where(m, np.maximum(f_max60[:-i], rn60[i:]), f_max60[:-i])

    # [수정] 외부에서 받은 THRESHOLD 변수로 기준 판별 (1시간 누적은 임계값의 2배로 자동 스케일링)
    df['label'] = ((f_max15 >= config.THRESHOLD) | (f_max60 >= config.THRESHOLD * 2.0)).astype(int)
    
    pivot_y = df.pivot_table(index='time', columns='obs_id', values='label').fillna(-1)
    
    # AWS Sequence 데이터 (Model V2용)
<<<<<<< HEAD
    pivot_aws = df.pivot_table(index='time', columns='obs_id', values='rn_15m').fillna(0)

    # pivot_y.index = pivot_y.index - pd.Timedelta(minutes=config.LEAD_TIME)
=======
    pivot_aws = df.pivot_table(index='time', columns='obs_id', values='RN_15M').fillna(0)

    # 🚨 [핵심 수정: Time Shift] 
    # 정답지의 시간 인덱스를 LEAD_TIME만큼 과거로 당겨버립니다.
    pivot_y.index = pivot_y.index - pd.Timedelta(minutes=config.LEAD_TIME)
>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc
    
    obs_meta = df.drop_duplicates(subset=['obs_id']).set_index('obs_id').to_dict('index')
    
    for oid in obs_meta:
        h_val = obs_meta[oid]['h3']
        h_str = h3.int_to_str(h_val) if isinstance(h_val, (int, np.integer)) else str(h_val)
        try: lat, lon = h3.cell_to_latlng(h_str)
        except AttributeError: lat, lon = h3.h3_to_geo(h_str)
        obs_meta[oid]['lat'], obs_meta[oid]['lon'] = lat, lon

    return pivot_y, pivot_aws, obs_meta

class RainfallDataset(Dataset):
    def __init__(self, pivot_y, pivot_aws, obs_meta, bbox, timestamps):
        self.pivot_y, self.pivot_aws, self.obs_meta, self.bbox = pivot_y, pivot_aws, obs_meta, bbox
        self.obs_ids = list(obs_meta.keys())
        self.data_cache = [] 
        min_x, _, min_y, _ = self.bbox
        
        for t in tqdm(timestamps, desc="RAM Loading"):
            t = pd.to_datetime(t)
            frames, aws_seqs, is_valid = [], [], True
            
            # Radar & AWS Sequence Loading
            for i in range(config.FRAMES):
                t_frame = t - timedelta(minutes=5*i)
                rain = load_npy_rain_map(t_frame)
                if rain is None: is_valid = False; break
                
                crop = np.zeros((config.IMG_SIZE, config.IMG_SIZE), dtype=np.float32)
                v_y1, v_y2 = max(0, min_y), min(rain.shape[0], self.bbox[3])
                v_x1, v_x2 = max(0, min_x), min(rain.shape[1], self.bbox[1])
                c_y1, c_y2 = max(0, -min_y), config.IMG_SIZE - max(0, self.bbox[3] - rain.shape[0])
                c_x1, c_x2 = max(0, -min_x), config.IMG_SIZE - max(0, self.bbox[1] - rain.shape[1])
                if v_y1 < v_y2 and v_x1 < v_x2:
                    crop[c_y1:c_y2, c_x1:c_x2] = rain[v_y1:v_y2, v_x1:v_x2]
                frames.append(crop)
                
                # AWS Sequence for this frame
                if t_frame in self.pivot_aws.index:
                    aws_val = self.pivot_aws.loc[t_frame].values # All stations for this time
                else:
                    aws_val = np.zeros(len(self.obs_ids))
                aws_seqs.append(aws_val)

            if not is_valid: continue
            
            x_raw = np.stack(frames[::-1])
            x_diff = np.zeros_like(x_raw)
            x_diff[1:] = x_raw[1:] - x_raw[:-1]
            x_radar = np.stack([x_raw, x_diff], axis=0) # [2, 12, 256, 256]
            
            x_aws = np.stack(aws_seqs[::-1]).astype(np.float32) # [12, Num_Obs]
            
            y_map = np.full((1, config.IMG_SIZE, config.IMG_SIZE), -1.0, dtype=np.float32)
            if t in self.pivot_y.index:
                y_row = self.pivot_y.loc[t]
                for oid in self.obs_ids:
                    px, py = mapper.lonlat_to_pixel(self.obs_meta[oid]['lon'], self.obs_meta[oid]['lat'])
                    cx, cy = px - min_x, py - min_y
                    if 0 <= cx < config.IMG_SIZE and 0 <= cy < config.IMG_SIZE:
                        y_val = y_row.get(oid, -1.0)
                        if y_val == 1.0:
                            y1, y2, x1, x2 = max(0, cy-1), min(config.IMG_SIZE, cy+2), max(0, cx-1), min(config.IMG_SIZE, cx+2)
                            y_map[0, y1:y2, x1:x2] = 0.90
                        elif y_val == 0.0:
                            y_map[0, cy, cx] = 0.0
            self.data_cache.append((torch.from_numpy(x_radar), torch.from_numpy(x_aws), torch.from_numpy(y_map)))
            
    def __len__(self): return len(self.data_cache)
    def __getitem__(self, idx): return self.data_cache[idx]

# =========================================================
# 4. 학습 루프
# =========================================================
<<<<<<< HEAD
def train(df, train_start, train_end, val_start, val_end, use_model_v2=False):
    pivot_y_train, pivot_aws_train, obs_meta = prepare_y_pivots(df, train_start, train_end)
    pivot_y_val, pivot_aws_val, _            = prepare_y_pivots(df, val_start, val_end)
=======
def train(use_model_v2=False):
    pivot_y_train, pivot_aws_train, obs_meta = prepare_y_pivots(config.AWS_CSV, config.TRAIN_START_DATE, config.TRAIN_END_DATE)
    pivot_y_val, pivot_aws_val, _           = prepare_y_pivots(config.AWS_CSV, config.VAL_START_DATE, config.VAL_END_DATE)
>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc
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

<<<<<<< HEAD
    print(f"\n[1/2] 학습 데이터 적재 중 (50:50 샘플링)")
    train_loader = DataLoader(RainfallDataset(pivot_y_train, pivot_aws_train, obs_meta, bbox, balance_sampling(pivot_y_train, config.MAX_TIMESTAMPS)), batch_size=8, shuffle=True)

    
    print("\n[2/2] 검증 데이터 적재 중...")
    val_loader   = DataLoader(RainfallDataset(pivot_y_val, pivot_aws_val, obs_meta, bbox, balance_sampling(pivot_y_val, config.MAX_TIMESTAMPS//2)), batch_size=8)
    
=======
    print(f"\n[1/2] 학습 데이터 적재 중 (50:50 샘플링) - {config.LEAD_TIME}분 뒤 타겟...")
    train_loader = DataLoader(RainfallDataset(pivot_y_train, pivot_aws_train, obs_meta, bbox, balance_sampling(pivot_y_train, config.MAX_TIMESTAMPS)), batch_size=8, shuffle=True)
    print("\n[2/2] 검증 데이터 적재 중...")
    val_loader   = DataLoader(RainfallDataset(pivot_y_val, pivot_aws_val, obs_meta, bbox, balance_sampling(pivot_y_val, config.MAX_TIMESTAMPS//2)), batch_size=8)
    
>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc
    if use_model_v2:
        # AWS 입력 사이즈는 관측소 개수에 맞춰 동적 설정
        num_obs = len(obs_meta)
        model = MultimodalRainfallModel(embed_dim=128).to(DEVICE)
        # 🚨 중요: model.py의 MultimodalRainfallModel input_size=25를 num_obs로 덮어씌우거나 수정 필요
        model.aws_extractor = nn.LSTM(input_size=num_obs, hidden_size=64, num_layers=2, batch_first=True).to(DEVICE)
    else:
        model = RainfallForecastModel().to(DEVICE)

    criterion = HybridLoss(alpha=0.3, beta=0.7, bce_weight=0.5).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    
    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)
    best_loss = float('inf')
    
    for epoch in range(30):
        model.train()
        t_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/30")
        for batch in pbar:
            if use_model_v2:
                x_radar, x_aws, y = batch
                x_radar, x_aws, y = x_radar.to(DEVICE), x_aws.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(x_radar, x_aws), y)
            else:
                x_radar, _, y = batch
                x_radar, y = x_radar.to(DEVICE), y.to(DEVICE)
                optimizer.zero_grad()
                loss = criterion(model(x_radar), y)

            loss.backward()
            optimizer.step()
            t_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"}) 
        
        model.eval()
        v_loss = 0
        with torch.no_grad():
            for batch in val_loader:
                if use_model_v2:
                    x_radar, x_aws, y = batch
                    v_loss += criterion(model(x_radar.to(DEVICE), x_aws.to(DEVICE)), y.to(DEVICE)).item()
                else:
                    x_radar, _, y = batch
                    v_loss += criterion(model(x_radar.to(DEVICE)), y.to(DEVICE)).item()
        
        avg_v_loss = v_loss / len(val_loader)
        print(f"Epoch {epoch+1} 완료 | Val Loss: {avg_v_loss:.4f}")
        if avg_v_loss < best_loss:
            best_loss = avg_v_loss
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f" Best Model Saved! ({config.MODEL_SAVE_PATH})")

if __name__ == "__main__":
    train()
