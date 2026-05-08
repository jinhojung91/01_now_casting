import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from datetime import timedelta

import onycom.config as config
from onycom.model import HybridLoss, MultimodalRainfallModel
from onycom.utils import mapper, load_npy_rain_map, get_metropolitan_bbox

# =========================================================
# 1. 환경 및 하이퍼파라미터
# =========================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True 

# =========================================================
# 2. 데이터 준비 함수
# =========================================================
def prepare_training_pivots(df_raw, df_obs, start_date, end_date):
    """
    df_raw: [time, h3, rn, max_rn_60m] 원시 데이터
    df_obs: [h3, lat, lon] 관측소 메타 정보 DataFrame
    """
    # 1. 관측소 ID 리스트 고정
    station_h3_ids = df_obs['h3'].tolist()
    
    print(f"[INFO] {start_date} ~ {end_date} 데이터 정제 시작")

    # 2. 시간 및 관측소 필터링
    df_raw['time'] = pd.to_datetime(df_raw['time'])
    mask = (df_raw['time'] >= start_date) & (df_raw['time'] <= end_date) & (df_raw['h3'].isin(station_h3_ids))
    df_filtered = df_raw.loc[mask].copy()

    # 3. [X: AWS 입력용] 현재 시점 강우량(rn) 피벗
    pivot_aws_df = df_filtered.pivot(index='time', columns='h3', values='max_rn_60m').reindex(columns=station_h3_ids)
    pivot_aws_df = pivot_aws_df.interpolate(method='linear', axis=0, limit_direction='both').fillna(0.0)

    # 4. [Y: 학습 정답용] 1시간 최대 강우량(max_rn_60m) 피벗 및 3mm 라벨링
    pivot_y_raw = df_filtered.pivot(index='time', columns='h3', values='max_rn_60m').reindex(columns=station_h3_ids)
    pivot_y_raw = pivot_y_raw.interpolate(method='linear', axis=0, limit_direction='both').fillna(0.0)
    
    # 3mm 기준 0/1 라벨링 (결과물은 여전히 DataFrame이므로 Dataset에서 처리)
    pivot_y_df = (pivot_y_raw >= 3.0).astype(np.float32)

    # 5. [위경도 행렬] NumPy 배열로 즉시 변환 (98, 2)
    coords_array = df_obs[['lat', 'lon']].to_numpy(dtype=np.float32)

    print(f"[INFO] 피벗 완료: AWS 입력(rn), 정답 라벨(max_rn_60m)")
    return pivot_y_df, pivot_aws_df, coords_array

# =========================================================
# 3. 데이터셋 클래스
# =========================================================
class RainfallDataset(Dataset):
    def __init__(self, pivot_y, pivot_aws, coords_array, bbox, timestamps):
        """
        pivot_y, pivot_aws: Pandas DataFrame 형태 (시간 인덱싱을 위함)
        coords_array: NumPy ndarray 형태
        """
        self.pivot_y = pivot_y
        self.pivot_aws = pivot_aws
        self.coords = coords_array
        self.bbox = bbox
        self.data_cache = [] 
        
        min_x, max_x, min_y, max_y = self.bbox
        
        for t in tqdm(timestamps, desc="RAM 로딩 중"):
            t = pd.to_datetime(t)
            frames, is_valid = [], True
            
            # --- [1. Radar 영상 로딩 및 NumPy 변환] ---
            for i in range(config.FRAMES):
                t_frame = t - timedelta(minutes=5 * i)
                rain = load_npy_rain_map(t_frame)
                
                if rain is None:
                    is_valid = False; break
                
                crop = np.zeros((config.IMG_SIZE, config.IMG_SIZE), dtype=np.float32)
                v_y1, v_y2 = max(0, min_y), min(rain.shape[0], max_y)
                v_x1, v_x2 = max(0, min_x), min(rain.shape[1], max_x)
                c_y1, c_y2 = max(0, -min_y), config.IMG_SIZE - max(0, max_y - rain.shape[0])
                c_x1, c_x2 = max(0, -min_x), config.IMG_SIZE - max(0, max_x - rain.shape[1])
                
                if v_y1 < v_y2 and v_x1 < v_x2:
                    crop[c_y1:c_y2, c_x1:c_x2] = rain[v_y1:v_y2, v_x1:v_x2]
                frames.append(crop)

            if not is_valid: continue

            # --- [2. X1: Radar 특징 (NumPy ndarray 생성)] ---
            x_raw = np.stack(frames[::-1]) 
            x_diff = np.zeros_like(x_raw)
            x_diff[1:] = x_raw[1:] - x_raw[:-1]
            x_radar_np = np.stack([x_raw, x_diff], axis=0).astype(np.float32)

            # --- [3. X2: AWS 시퀀스 (DataFrame -> NumPy ndarray)] ---
            try:
                aws_seq_df = self.pivot_aws.loc[:t].iloc[-config.FRAMES:]
                if len(aws_seq_df) < config.FRAMES: continue
                # .to_numpy()를 통해 확실하게 ndarray로 변환
                x_aws_np = aws_seq_df.to_numpy(dtype=np.float32)
            except: continue

            # --- [4. Y: 정답 라벨 (Series -> NumPy ndarray)] ---
            if t in self.pivot_y.index:
                # .to_numpy()를 사용하여 ndarray로 변환
                y_vector_np = self.pivot_y.loc[t].to_numpy(dtype=np.float32)
            else: continue

            # 모든 데이터가 numpy.ndarray임을 확인 후 Tensor 변환
            self.data_cache.append((
                torch.from_numpy(x_radar_np), 
                torch.from_numpy(x_aws_np), 
                torch.from_numpy(self.coords), # coords_array는 이미 ndarray
                torch.from_numpy(y_vector_np)
            ))
            
    def __len__(self):
        return len(self.data_cache)

    def __getitem__(self, idx):
        return self.data_cache[idx]

# =========================================================
# 4. 학습 루프
# =========================================================
def train():
    # 전역 변수로 로드된 데이터 사용 (df_train_raw, df_obs)
    pivot_y_train, pivot_aws_train, coords_train = prepare_training_pivots(
        df_train_raw, df_obs, config.TRAIN_START_DATE, config.TRAIN_END_DATE
    )
    pivot_y_val, pivot_aws_val, coords_val = prepare_training_pivots(
        df_train_raw, df_obs, config.VAL_START_DATE, config.VAL_END_DATE
    )
    
    bbox = get_metropolitan_bbox(df_obs)

    def balance_sampling(pivot_df, target_total):
        is_rainy = (pivot_df == 1.0).any(axis=1)
        rainy_ts = pivot_df[is_rainy].index
        clear_ts = pivot_df[~is_rainy].index
        
        t_half = target_total // 2
        s_rainy = np.random.choice(rainy_ts, size=t_half, replace=(len(rainy_ts) < t_half)) if len(rainy_ts) > 0 else []
        s_clear = np.random.choice(clear_ts, size=t_half, replace=(len(clear_ts) < t_half)) if len(clear_ts) > 0 else []
        
        res = list(s_rainy) + list(s_clear)
        np.random.shuffle(res)
        return res

    train_loader = DataLoader(
        RainfallDataset(pivot_y_train, pivot_aws_train, coords_train, bbox, balance_sampling(pivot_y_train, config.MAX_TIMESTAMPS)),
        batch_size=config.BATCH_SIZE, shuffle=True
    )

    val_loader = DataLoader(
        RainfallDataset(pivot_y_val, pivot_aws_val, coords_val, bbox, balance_sampling(pivot_y_val, config.MAX_TIMESTAMPS//2)),
        batch_size=config.BATCH_SIZE
    )

    model = MultimodalRainfallModel(num_stations=len(df_obs), embed_dim=128).to(DEVICE)
    criterion = HybridLoss(alpha=0.3, beta=0.7, bce_weight=0.5).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    
    best_loss = float('inf')
    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)

    for epoch in range(config.EPOCHS):
        model.train()
        t_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}")
        
        for x_radar, x_aws, coords, y in pbar:
            x_radar, x_aws, coords, y = x_radar.to(DEVICE), x_aws.to(DEVICE), coords.to(DEVICE), y.to(DEVICE)

            optimizer.zero_grad()
            preds = model(x_radar, x_aws, coords) 
            loss = criterion(preds, y)
            loss.backward()
            optimizer.step()
            
            t_loss += loss.item()
            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

        model.eval()
        v_loss = 0
        with torch.no_grad():
            for x_radar, x_aws, coords, y in val_loader:
                preds = model(x_radar.to(DEVICE), x_aws.to(DEVICE), coords.to(DEVICE))
                v_loss += criterion(preds, y.to(DEVICE)).item()
        
        avg_v_loss = v_loss / len(val_loader)
        print(f"[RESULT] Epoch {epoch+1} | Val Loss: {avg_v_loss:.4f}")
        
        if avg_v_loss < best_loss:
            best_loss = avg_v_loss
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
            print(f"[SAVE] Best Model Saved")

if __name__ == "__main__":
    train()