import os
import glob
import re
import numpy as np
import pandas as pd
import torch
import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from datetime import timedelta, datetime
from tqdm import tqdm
from PIL import Image

# 격리된 내부 모듈 참조
import onycom.config as config
from onycom.utils import (
    mapper,
    get_latlon_from_h3,
    get_metropolitan_h3_cells
)
from onycom.model import RainfallForecastModel

# 광역 셀 초기화
M_CELLS_LIST = get_metropolitan_h3_cells(res=7)
PROB_THRESHOLD = 40.0  # 육각형 시각화를 스케치할 하한선 임계값 (%)

# H3 경계 픽셀 추출 유틸리티 (참고 코드 반영)
def get_boundary_pixels(h3_id_raw):
    import h3
    h3_str = h3.int_to_str(h3_id_raw) if isinstance(h3_id_raw, (int, np.integer)) else str(h3_id_raw)
    try:
        boundary_coords = h3.cell_to_boundary(h3_str)
    except AttributeError:
        boundary_coords = h3.h3_to_geo_boundary(h3_str)
    
    # 위경도 좌표 세트를 레이더 픽셀 좌표 세트로 일제히 변환
    pixel_poly = [mapper.lonlat_to_pixel(lon, lat) for lat, lon in boundary_coords]
    return pixel_poly

def load_raw_png_image(file_path):
    """PNG 이미지를 원본 Grayscale 형태의 numpy array로 로드합니다."""
    if not os.path.exists(file_path):
        return None
    img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
    return img.astype(np.float32) if img is not None else None


def predict_single_timestamp(test_time, model, df_paths):
    """
    PNG 원본 이미지를 로드하여 13장 차분 연산 후 패치 단위 공간 격자별 예측을 수행하고,
    [Output 2] 시각화 지도 맵까지 디스크에 직접 구워냅니다.
    """
    time_str = test_time.strftime("%Y%m%d%H%M")
    
    # 1. 차분 계산용 시퀀스 매핑 타임라인 구성
    target_times = [test_time - timedelta(minutes=5 * i) for i in range(config.FRAMES + 1)]
    slot_tm_list = [t.strftime("%Y%m%d%H%M") for t in target_times]
    
    matched_df = df_paths[df_paths['slot_tm'].isin(slot_tm_list)]
    if len(matched_df) < (config.FRAMES + 1):
        print(f"\n[데이터 부족] {test_time.strftime('%Y-%m-%d %H:%M')} 이미지 세트 미확보로 스킵합니다.")
        return None
        
    matched_df = matched_df.set_index('slot_tm').loc[slot_tm_list].reset_index()

    # 2. 이미지 연속 적재
    raw_full_images = []
    for _, row in matched_df.iterrows():
        img_full = load_raw_png_image(row['file_path'])
        if img_full is None:
            return None
        raw_full_images.append(img_full)
        
    stack_full_13 = np.stack(raw_full_images[::-1], axis=0) 
    H, W = stack_full_13.shape[1], stack_full_13.shape[2]
    
    prob_map_full = np.zeros((H, W), dtype=np.float32)
    count_map = np.zeros((H, W), dtype=np.float32)
    
    step = config.IMG_SIZE // 2 
    y_starts = list(range(0, max(1, H - config.IMG_SIZE + 1), step))
    x_starts = list(range(0, max(1, W - config.IMG_SIZE + 1), step))
    
    # 3. 슬라이딩 윈도우 텐서 빌드
    patch_x_list, patch_coords = [], []
    for y0 in y_starts:
        for x0 in x_starts:
            crop_13 = stack_full_13[:, y0:y0+config.IMG_SIZE, x0:x0+config.IMG_SIZE]
            pad_y = max(0, config.IMG_SIZE - crop_13.shape[1])
            pad_x = max(0, config.IMG_SIZE - crop_13.shape[2])
            if pad_y > 0 or pad_x > 0:
                crop_13 = np.pad(crop_13, ((0,0), (0,pad_y), (0,pad_x)))
                
            crop_diff_13 = np.zeros_like(crop_13)
            crop_diff_13[1:] = crop_13[1:] - crop_13[:-1]
            
            crop_raw = crop_13[1:]       
            crop_diff = crop_diff_13[1:]   
            
            X_patch = np.stack([crop_raw, crop_diff], axis=0) / 80.0 
            patch_x_list.append(X_patch)
            patch_coords.append((y0, x0, crop_raw.shape[1], crop_raw.shape[2]))
            
    # 4. 배치 추론 구동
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
    
    # 5. 공간 격자 테이블 매핑 데이터 가공
    results_list = []
    latest_raw_full = stack_full_13[-1] 
    latest_diff_full = stack_full_13[-1] - stack_full_13[-2]
    
    for h3_id in M_CELLS_LIST:
        lat, lon = get_latlon_from_h3(h3_id)
        px, py = mapper.lonlat_to_pixel(lon, lat)
        if 0 <= px < W and 0 <= py < H: 
            prob = prob_map_full[py, px] 
            if latest_raw_full[py, px] < 1.0 and latest_diff_full[py, px] <= 0: 
                prob *= 0.1 
                
            prob_percent = round(prob * 100, 2)
            results_list.append({
                'Target_Time': test_time.strftime('%Y-%m-%d %H:%M'),
                'H3_ID': str(h3_id), 
                'PX': px, 
                'PY': py,
                'Probability(%)': prob_percent
            })
            
    df_pred = pd.DataFrame(results_list)
    
    # ==========================================================================
    # [핵심 추가] 아웃풋 2: 정육각형 레이어 지도 시각화 자동 보관 프로세스
    # ==========================================================================
    result_img_dir = "./results/images/"
    os.makedirs(result_img_dir, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(14, 14))
    
    # 현재 시점 파일 매핑 추적해서 가시화 도화지로 바인딩
    current_img_path = matched_df.iloc[-1]['file_path']
    if os.path.exists(current_img_path):
        ax.imshow(Image.open(current_img_path))
    else:
        ax.set_xlim(0, W); ax.set_ylim(H, 0)
        
    ax.set_title(f"Seoul Subang AI - Hexagon Forecast ({test_time.strftime('%Y-%m-%d %H:%M')})", fontsize=18, fontweight='bold', pad=15)
    
    # 기준치(40%) 이상의 위험 등급 격자만 필터링하여 실제 정육각형 오버레이 투척
    high_risk_df = df_pred[df_pred['Probability(%)'] >= PROB_THRESHOLD]
    for _, row in high_risk_df.iterrows():
        p = row['Probability(%)']
        poly_pixels = get_boundary_pixels(row['H3_ID'])
        
        # 확률 가중치 등급에 따른 직관적 컬러 에스컬레이션 (참고 코드 반영)
        face_color = 'red' if p >= 70.0 else 'darkorange' if p >= 55.0 else 'gold'
        
        ax.add_patch(Polygon(
            poly_pixels, 
            closed=True, 
            facecolor=face_color, 
            edgecolor='white', 
            alpha=0.45, 
            linewidth=0.6
        ))
        
    plt.axis('off')
    plt.tight_layout()
    
    # 개별 구워진 단건 PNG 파일 출력 및 물리 메모리 엄격 회수
    img_save_path = os.path.join(result_img_dir, f"pred_map_{time_str}.png")
    plt.savefig(img_save_path, bbox_inches='tight', pad_inches=0)
    plt.close(fig) 
    
    return df_pred


def run_batch_inference(start_time_str, end_time_str, freq='5min'):
    print(f" Batch 예측 및 멀티 아웃풋 구동 시작: {start_time_str} ~ {end_time_str}")
    
    model = RainfallForecastModel().to(config.DEVICE)
    if not os.path.exists(config.MODEL_SAVE_PATH):
        print(" 모델 가중치 파일을 찾을 수 없습니다.")
        return
    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE))
    model.eval()
    print("모델 메모리 로드 완료")

    # [수정 사항 적용] PNG 디렉토리를 다이렉트로 긁어 주소록 즉석 마운트
    print(" 원본 이미지 디렉토리 스캔 및 매핑 인덱스 빌드 중...")
    png_files = glob.glob(os.path.join(config.IMG_DATA_SAVE_PATH, "radar_*.png"))
    
    path_records = []
    for file_path in png_files:
        file_name = os.path.basename(file_path)
        match = re.search(r'radar_(\d{12})\.png', file_name)
        if match:
            path_records.append({'slot_tm': match.group(1), 'file_path': file_path})
            
    df_paths = pd.DataFrame(path_records)
    if df_paths.empty:
        raise FileNotFoundError(f"경로에 레이더 원본 PNG 파일이 존재하지 않습니다: {config.IMG_DATA_SAVE_PATH}")
        
    print(f"총 {len(df_paths)}개의 타임라인 인덱스 마운트 완료")

    time_range = pd.date_range(start=start_time_str, end=end_time_str, freq=freq)
    final_dfs = []

    for t in tqdm(time_range, desc="예측 및 시각화 진행률"):
        df_result = predict_single_timestamp(t, model, df_paths)
        if df_result is not None and not df_result.empty:
            final_dfs.append(df_result)

    # ==========================================================================
    # 아웃풋 1: 종합 추론 결과 테이블 정형 통합 CSV 저장 프로세스
    # ==========================================================================
    if final_dfs:
        df_total_pred = pd.concat(final_dfs, ignore_index=True)
        OUTPUT_PATH = "./inference_results.csv"
        df_total_pred.to_csv(OUTPUT_PATH, index=False, encoding='utf-8-sig')
        print("\n==================================================")
        print(f"Batch 멀티 아웃풋 생성 태스크 완료!")
        print("==================================================")
        
        # [핵심 수정] 메인 스크립트가 후속 처리(DB/API)를 할 수 있도록 데이터프레임과 이미지 파일 목록을 리턴해줍니다.
        # predict_single_timestamp에서 구운 이미지 파일 경로들을 역추적하여 수집
        generated_images = []
        for t in df_total_pred['Target_Time'].unique():
            time_dt = datetime.strptime(t, '%Y-%m-%d %H:%M')
            t_str = time_dt.strftime("%Y%m%d%H%M")
            img_path = f"./results/images/pred_map_{t_str}.png"
            if os.path.exists(img_path):
                generated_images.append((t_str, img_path)) # (slot_tm, file_path) 튜플 형태 보관
                
        return df_total_pred, generated_images
    else:
        print(" 예측 기간 내에 연산된 프레임이 존재하지 않습니다.")
        return None, []