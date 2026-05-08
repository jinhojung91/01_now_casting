import os
import cv2
import numpy as np
import pandas as pd
import torch
from datetime import timedelta
from tqdm import tqdm
import glob
import re

# 공통 모듈 임포트
import onycom.config as config

from onycom.utils import (
    mapper,
    get_latlon_from_h3,
    get_metropolitan_h3_cells
)

from onycom.model import RainfallForecastModel

# 광역 셀 초기화
M_CELLS_LIST = get_metropolitan_h3_cells(res=7)

# =========================================================
# 추가 유틸리티: 개별 원본 PNG 로드 함수
# =========================================================

def image_get(
    file_path: str,
):
    url = "http://youngsunit.com:7070"
    full_url = url.rstrip("/") + "/" + file_path.lstrip("/")

    response = requests.get(full_url)
    print(response.status_code)  # 200이면 성공
    # 이미지 바이너리(bytes)
    #image_bytes = response.content
    #return image_bytes
    return Image.open(BytesIO(response.content))


def load_raw_png_image(file_path):
    """PNG 이미지를 원본 Grayscale 형태의 numpy array로 로드합니다."""
    if not os.path.exists(file_path):
        return None
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    return img.astype(np.float32) if img is not None else None


def predict_single_timestamp(test_time, model, df_paths):
    """

    PNG 원본 이미지를 직접 로드하여 13장 차분 연산을 거친 뒤, 
    Sliding Window 방식으로 패치를 뜯어 공간 격자별 강우 확률을 예측합니다.
    """
    # 1. 차분 계산을 위해 현재 시점 포함 과거 총 13장(1시간 5분 분량)의 시간 계산
    target_times = [test_time - timedelta(minutes=5 * i) for i in range(config.FRAMES + 1)]
    slot_tm_list = [t.strftime("%Y%m%d%H%M") for t in target_times]
    
    # df_paths(전체 이미지 경로 테이블)에서 13개 세트 일괄 추출
    matched_df = df_paths[df_paths['slot_tm'].isin(slot_tm_list)]
    
    # 13장이 모두 완벽히 존재하지 않으면 시퀀스 구성 불가하므로 스킵
    if len(matched_df) < (config.FRAMES + 1):
        print(f" [데이터 부족] {test_time.strftime('%Y-%m-%d %H:%M')} 예측을 위한 이미지 13장이 확보되지 않았습니다.")
        return None
        
    # 시간 정렬 보장 (가장 최근 -> 가장 과거 순서 배치 유지)
    matched_df = matched_df.set_index('slot_tm').loc[slot_tm_list].reset_index()

    # 2. 13장의 원본 풀사이즈 이미지 통째로 로드
    raw_full_images = []
    for _, row in matched_df.iterrows():
        img_full = load_raw_png_image(row['file_path'])
        if img_full is None:
            print(f" 파일 유실 혹은 파손: {row['file_path']}")
            return None
        raw_full_images.append(img_full)
        
    # 시간축 반전시켜 3차원 배열화 (가장 과거 [06:30] -> 가장 최근 [07:30])
    # 크기: [13, H_full, W_full]
    stack_full_13 = np.stack(raw_full_images[::-1], axis=0) 
    H, W = stack_full_13.shape[1], stack_full_13.shape[2]
    
    # 3. Sliding Window 맵 생성 준비
    prob_map_full = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)
    
    step = config.IMG_SIZE // 2 
    y_starts = list(range(0, max(1, H - config.IMG_SIZE + 1), step))
    x_starts = list(range(0, max(1, W - config.IMG_SIZE + 1), step))
    
    patch_x_list, patch_coords = [], []
    
    # 4. 루프를 돌며 패치(Crop) 단위 추출 및 내부에서 13장 기반 차분 가공
    for y0 in y_starts:
        for x0 in x_starts:
            # 13장 풀 레이더 볼륨에서 특정 공간 영역 [13, 256, 256] 컷팅
            crop_13 = stack_full_13[:, y0:y0+config.IMG_SIZE, x0:x0+config.IMG_SIZE]
            
            # 패딩 예외 처리
            pad_y = max(0, config.IMG_SIZE - crop_13.shape[1])
            pad_x = max(0, config.IMG_SIZE - crop_13.shape[2])
            if pad_y > 0 or pad_x > 0:
                crop_13 = np.pad(crop_13, ((0,0), (0,pad_y), (0,pad_x)))
                
            # 13프레임 볼륨 내부에서 프레임 간 차분 연산 진행
            crop_diff_13 = np.zeros_like(crop_13)
            crop_diff_13[1:] = crop_13[1:] - crop_13[:-1]
            
            # 버퍼로 썼던 0번째 프레임(가장 과거)을 떼어내어 완벽한 12프레임 규격으로 슬라이싱
            crop_raw = crop_13[1:]       # [12, 256, 256]
            crop_diff = crop_diff_13[1:]   # [12, 256, 256]
            
            # 최종 모델 인풋 데이터 구조 바인딩 및 정규화
            X_patch = np.stack([crop_raw, crop_diff], axis=0) / 80.0 # [2, 12, 256, 256]
            patch_x_list.append(X_patch)
            patch_coords.append((y0, x0, crop_raw.shape[1], crop_raw.shape[2]))
            
    # 5. 미니배치 예측 프로세스
    X_batch = torch.tensor(np.array(patch_x_list), dtype=torch.float32)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X_batch), batch_size=32) 
    
    probs_batch_list = []
    with torch.no_grad():
        for batch in loader: 
            probs_batch_list.append(model(batch[0].to(config.DEVICE)).cpu().numpy())
    probs_batch = np.concatenate(probs_batch_list, axis=0)
    
    for i, (y0, x0, h_crop, w_crop) in enumerate(patch_coords):
        prob_map_full[y0:y0+h_crop, x0:x0+w_crop] += probs_batch[i, 0, :h_crop, :w_crop]
        count_map[y0:y0+h_crop, x0:x0+w_crop] += 1
    prob_map_full /= np.maximum(count_map, 1.0)
    
    # 6. 최종 픽셀 위치별 H3 인덱스 매핑 및 후처리 알고리즘
    results_list = []
    latest_raw_full = stack_full_13[-1] 
    latest_diff_full = stack_full_13[-1] - stack_full_13[-2]
    
    for h3_id in M_CELLS_LIST:
        lat, lon = get_latlon_from_h3(h3_id)
        px, py = mapper.lonlat_to_pixel(lon, lat)
        if 0 <= px < W and 0 <= py < H: 
            prob = prob_map_full[py, px] 
            # 감쇠 로직: 현재 비가 안 오고 레이더 에코가 감소세라면 확률 완화
            if latest_raw_full[py, px] < 1.0 and latest_diff_full[py, px] <= 0: 
                prob *= 0.1 
            results_list.append({
                'Target_Time': test_time.strftime('%Y-%m-%d %H:%M'),
                'H3_ID': str(h3_id), 
                'PX': px, 
                'PY': py,
                'Probability(%)': int(round(prob * 100))
            })
            
    df_pred = pd.DataFrame(results_list)
    return df_pred


def run_batch_inference(start_time_str, end_time_str, freq='5min'):
    print(f" Batch 예측 구동 시작: {start_time_str} ~ {end_time_str}")
    
    model = RainfallForecastModel().to(config.DEVICE)
    if not os.path.exists(config.MODEL_SAVE_PATH):
        print(" 모델 가중치 파일을 찾을 수 없습니다."); return
    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE))
    model.eval()
    print("모델 메모리 로드 완료")

    print(" 원본 이미지 파일 경로 매핑 데이터프레임 빌드 중...")
    # 'slot_tm', 'file_path' 가 포함된 매핑 테이블 로드
    png_files = glob.glob(os.path.join(config.IMG_DATA_SAVE_PATH, "radar_*.png"))

    path_records = []

    for file_path in png_files:
        file_name = os.path.basename(file_path) # 파일명만 추출 (예: radar_202510010000.png)
        
        # 정규표현식을 사용해 'radar_' 뒤의 숫자 12자리(YYYYMMDDHHMM)를 slot_tm으로 추출
        match = re.search(r'radar_(\d{12})\.png', file_name)
        if match:
            slot_tm = match.group(1)
            path_records.append({
                'slot_tm': slot_tm,        # 예: "202510010000" (문자열 타입 보장)
                'file_path': file_path     # 예: "C:\\Users\\onycom\\...\\radar_202510010000.png"
            })

    # 3. 데이터프레임 변환
    df_paths = pd.DataFrame(path_records)
    print("메모리 데이터 준비 완료")

    time_range = pd.date_range(start=start_time_str, end=end_time_str, freq=freq)
    
    # 최종 결과들을 모아 한 번에 저장하기 위한 리스트
    final_dfs = []

    for t in tqdm(time_range, desc="예측 진행률"):
        df_result = predict_single_timestamp(t, model, df_paths)
        if df_result is not None and not df_result.empty:
            final_dfs.append(df_result)

    if final_dfs:
        df_total_pred = pd.concat(final_dfs, ignore_index=True)
        # 생성된 파일은 예측 이력 관리 파일(예: PRED_HISTORY_CSV)로 저장 가능합니다.
        df_total_pred.to_csv(config.OUTPUT_PATH, index=False, encoding='utf-8-sig')
        print("\n==================================================")
        print(f" Batch 예측 완료! 총 {len(final_dfs)}개 프레임의 결과가 누적됨.")
        print(f" 결과 파일 저장 완료: {config.OUTPUT_PATH}")
        print("==================================================")
    else:
        print(" 예측된 데이터가 존재하지 않습니다.")

if __name__ == "__main__":
    START_DATE = "2025-09-01 00:00"
    END_DATE = "2025-09-01 23:55" 
    run_batch_inference(START_DATE, END_DATE, freq='5min')