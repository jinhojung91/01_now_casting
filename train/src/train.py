import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from datetime import timedelta
import h3

# 공통 모듈 임포트
from config import *
from utils import mapper, load_npy_rain_map, get_metropolitan_bbox
from model import RainfallForecastModel, HybridLoss

# 학습 관련 파라미터 (로컬 정의)
TRAIN_START_DATE = "2024-06-01"
TRAIN_END_DATE   = "2025-08-31"
VAL_START_DATE   = "2025-09-01"
VAL_END_DATE     = "2025-09-30"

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

    df['label'] = ((f_max15 >= RAIN_15M_LIMIT) | (f_max60 >= RAIN_60M_LIMIT)).astype(int)
    
    pivot_y = df.pivot_table(index='time_5min', columns='obs_id', values='label').fillna(-1)
    obs_meta = df.drop_duplicates(subset=['obs_id']).set_index('obs_id').to_dict('index')
    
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
                            y1, y2, x1, x2 = max(0, cy-1), min(IMG_SIZE, cy+2), max(0, cx-1), min(IMG_SIZE, cx+2)
                            y_map[0, y1:y2, x1:x2] = 1.0
                        elif y_val == 0.0:
                            y_map[0, cy, cx] = 0.0
            self.data_cache.append((torch.from_numpy(x), torch.from_numpy(y_map)))
            
    def __len__(self): return len(self.data_cache)
    def __getitem__(self, idx): return self.data_cache[idx]

def train():
    pivot_y_train, obs_meta = prepare_y_pivots(AWS_CSV_TRAIN, TRAIN_START_DATE, TRAIN_END_DATE)
    pivot_y_val, _          = prepare_y_pivots(AWS_CSV_TRAIN, VAL_START_DATE, VAL_END_DATE)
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

    print("\n[1/2] 학습 데이터 적재 중 (50:50 샘플링)...")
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
            print("⭐ Best Model Saved!")

if __name__ == "__main__":
    train()