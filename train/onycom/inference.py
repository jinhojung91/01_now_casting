import os
import numpy as np
import pandas as pd
import torch
from datetime import timedelta
from tqdm import tqdm

# 공통 모듈 임포트
from .config import *
from .utils import mapper, load_npy_rain_map, get_latlon_from_h3, get_metropolitan_h3_cells
from .model import RainfallForecastModel

# 광역 셀 초기화
M_CELLS_LIST = get_metropolitan_h3_cells(res=7)

def evaluate_single_timestamp(test_time, model, df_aws_full):
    frames, is_valid = [], True
    for i in range(FRAMES):
        rain = load_npy_rain_map(test_time - timedelta(minutes=5*i))
        if rain is None: is_valid = False; break
        frames.append(rain)
        
    if not is_valid: 
        return None
        
    stack_raw_full = np.stack(frames[::-1], axis=0) 
    H, W = stack_raw_full.shape[1], stack_raw_full.shape[2]
    stack_diff_full = np.zeros_like(stack_raw_full); stack_diff_full[1:] = stack_raw_full[1:] - stack_raw_full[:-1]
    
    prob_map_full = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)
    
    step = IMG_SIZE // 2 
    y_starts = list(range(0, max(1, H - IMG_SIZE + 1), step))
    x_starts = list(range(0, max(1, W - IMG_SIZE + 1), step))
    
    patch_x_list, patch_coords = [], []
    for y0 in y_starts:
        for x0 in x_starts:
            crop_raw = stack_raw_full[:, y0:y0+IMG_SIZE, x0:x0+IMG_SIZE]
            crop_diff = stack_diff_full[:, y0:y0+IMG_SIZE, x0:x0+IMG_SIZE]
            pad_y, pad_x = max(0, IMG_SIZE - crop_raw.shape[1]), max(0, IMG_SIZE - crop_raw.shape[2])
            if pad_y > 0 or pad_x > 0:
                crop_raw = np.pad(crop_raw, ((0,0), (0,pad_y), (0,pad_x)))
                crop_diff = np.pad(crop_diff, ((0,0), (0,pad_y), (0,pad_x)))
            X_patch = np.stack([crop_raw, crop_diff], axis=0) / 80.0
            patch_x_list.append(X_patch)
            patch_coords.append((y0, x0, crop_raw.shape[1], crop_raw.shape[2]))
            
    X_batch = torch.tensor(np.array(patch_x_list), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_batch), batch_size=32) 
    
    probs_batch_list = []
    with torch.no_grad():
        for batch in loader: probs_batch_list.append(model(batch[0].to(DEVICE)).cpu().numpy())
    probs_batch = np.concatenate(probs_batch_list, axis=0)
    
    for i, (y0, x0, h_crop, w_crop) in enumerate(patch_coords):
        prob_map_full[y0:y0+h_crop, x0:x0+w_crop] += probs_batch[i, 0, :h_crop, :w_crop]
        count_map[y0:y0+h_crop, x0:x0+w_crop] += 1
    prob_map_full /= np.maximum(count_map, 1.0)
    
    results_list = []
    for h3_id in M_CELLS_LIST:
        lat, lon = get_latlon_from_h3(h3_id)
        px, py = mapper.lonlat_to_pixel(lon, lat)
        if 0 <= px < W and 0 <= py < H: 
            prob = prob_map_full[py, px] 
            if stack_raw_full[-1, py, px] < 1.0 and stack_diff_full[-1, py, px] <= 0: prob *= 0.1 
            results_list.append({'H3_ID': str(h3_id), 'Probability(%)': int(round(prob * 100)), 'PX': px, 'PY': py})
            
    df_pred = pd.DataFrame(results_list)

    target_start, target_end = test_time + timedelta(minutes=5), test_time + timedelta(minutes=60)
    mask = (df_aws_full['time_5min'] >= target_start) & (df_aws_full['time_5min'] <= target_end)
    
    df_actual = df_aws_full[mask].groupby('h3_7').agg({
        'RN_15M': 'max', 
        'RN_60M': 'max',
        'GU_NAME': 'first',
        'REGION': 'first'
    }).reset_index()
    
    df_actual.columns = ['H3_ID', 'H1_Max_15m', 'H1_Max_60m', 'GU_NAME', 'REGION']
    df_actual['H3_ID'] = df_actual['H3_ID'].astype(str)
    
    df_eval = pd.merge(df_actual, df_pred, on='H3_ID', how='inner').fillna(0)
    if df_eval.empty: return None

    heavy_rain = (df_eval['H1_Max_15m'] >= RAIN_15M_LIMIT) | (df_eval['H1_Max_60m'] >= RAIN_60M_LIMIT)
    alert = (df_eval['Probability(%)'] >= PROB_THRESHOLD)
    
    conditions = [
        (alert & heavy_rain),    # TP
        (~alert & heavy_rain),   # FN
        (alert & ~heavy_rain)    # FP
    ]
    df_eval['Result'] = np.select(conditions, ['TP', 'FN', 'FP'], default='TN')
    df_eval['Target_Time'] = test_time.strftime('%Y-%m-%d %H:%M')
    
    save_cols = [
        'Target_Time', 'H3_ID', 'PX', 'PY', 
        'GU_NAME', 'REGION', 'Probability(%)', 
        'H1_Max_15m', 'H1_Max_60m', 'Result'
    ]
    return df_eval[save_cols]

def run_batch_evaluation(start_time_str, end_time_str, freq='5min'):
    print(f"🔥 Batch 판독 시작: {start_time_str} ~ {end_time_str}")
    
    model = RainfallForecastModel().to(DEVICE)
    if not os.path.exists(MODEL_SAVE_PATH):
        print("❌ 모델 가중치 파일을 찾을 수 없습니다."); return
    model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
    model.eval()
    print("✅ 모델 메모리 로드 완료")

    print("⏳ AWS 관측 데이터 통째로 메모리 적재 중...")
    df_aws_full = pd.read_csv(AWS_CSV_INFER, encoding='cp949', 
                              usecols=['obs_id', 'time_5min', 'h3_7', 'RN_15M', 'RN_60M', 'GU_NAME', 'REGION'], 
                              low_memory=False, dtype={'h3_7': str})
    df_aws_full['time_5min'] = pd.to_datetime(df_aws_full['time_5min'])
    print("✅ AWS 데이터 로드 완료")

    time_range = pd.date_range(start=start_time_str, end=end_time_str, freq=freq)
    total_processed = 0
    
    with open(EVAL_HISTORY_CSV, 'a', encoding='utf-8-sig') as f:
        if os.stat(EVAL_HISTORY_CSV).st_size == 0:
            f.write("Target_Time,H3_ID,PX,PY,GU_NAME,REGION,Probability(%),H1_Max_15m,H1_Max_60m,Result\n")

    for t in tqdm(time_range, desc="진행률"):
        df_result = evaluate_single_timestamp(t, model, df_aws_full)
        if df_result is not None and not df_result.empty:
            df_result.to_csv(EVAL_HISTORY_CSV, mode='a', header=False, index=False, encoding='utf-8-sig')
            total_processed += 1

    print("\n==================================================")
    print(f"🎉 Batch 판독 완료! 총 {total_processed}개 프레임이 테이블 포맷으로 누적됨.")
    print(f"📁 결과 확인: {EVAL_HISTORY_CSV}")
    print("==================================================")

if __name__ == "__main__":
    # 판독할 기간 설정
    START_DATE = "2025-10-01 00:00"
    END_DATE = "2025-10-31 23:55" 
    run_batch_evaluation(START_DATE, END_DATE, freq='5min')