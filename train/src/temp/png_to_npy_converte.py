import os
import glob
import numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# =========================================================
# 1. 설정 및 경로 1
# =========================================================
# 원본 PNG 레이더 사진이 있는 폴더
SOURCE_DIR = "./src/data/RDR" 

# 변환된 NPY 배열 파일(밀키트)을 저장할 새로운 폴더
TARGET_DIR = "./src/data/RDR_NPY_DATA_test/" 

# 폴더가 없으면 자동으로 생성
os.makedirs(TARGET_DIR, exist_ok=True)

# =========================================================
# 2. C4 LUT 및 cKDTree 세팅 (초고속 색상 매칭 도구)
# =========================================================
C4_LUT = {
    (255,255,255):0, (200,255,255):0.1, (160,240,255):0.5, (120,200,255):1,
    (80,160,255):2, (40,120,255):3, (0,80,255):5, (0,120,200):7,
    (0,160,160):10, (0,200,120):15, (0,240,80):20, (120,255,0):25,
    (180,220,0):30, (220,180,0):40, (255,140,0):50, (255,100,0):60,
    (255,60,0):70, (255,0,0):80,
}

lut_colors = np.array(list(C4_LUT.keys()))
lut_values = np.array(list(C4_LUT.values()))

# 색상을 3차원 공간(R,G,B)으로 매핑하여 가장 가까운 값을 순식간에 찾는 알고리즘
color_tree = cKDTree(lut_colors)

# =========================================================
# 3. 단일 파일 변환 함수
# =========================================================
def process_single_image(png_path):
    """PNG 파일 1개를 NPY 파일 1개로 변환하여 저장"""
    try:
        # 파일명 추출 (예: radar_202505150015.png -> radar_202505150015)
        base_name = os.path.basename(png_path)
        file_name_without_ext = os.path.splitext(base_name)[0]
        
        # 저장할 NPY 파일 경로 설정
        npy_path = os.path.join(TARGET_DIR, f"{file_name_without_ext}.npy")
        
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

# =========================================================
# 4. 멀티스레딩 변환 실행 (공장 가동)
# =========================================================
def main():
    # 원본 폴더에서 모든 png 파일 경로 수집
    png_files = glob.glob(os.path.join(SOURCE_DIR, "*.png"))
    total_files = len(png_files)
    
    if total_files == 0:
        print(f"⚠️ {SOURCE_DIR} 폴더에 변환할 PNG 파일이 없습니다. 경로를 확인해주세요.")
        return

    print(f"🚀 총 {total_files}개의 레이더 이미지 변환 작업을 시작합니다...")
    print(f"저장 위치: {TARGET_DIR}\n")
    
    # ThreadPoolExecutor를 사용하여 여러 파일을 동시에 변환 (max_workers 조절 가능)
    with ThreadPoolExecutor(max_workers=8) as executor:
        # tqdm으로 프로그레스 바(진행률) 표시
        list(tqdm(executor.map(process_single_image, png_files), total=total_files, desc="변환 진행률"))
        
    print("\n✅ 모든 레이더 데이터의 NPY 변환이 완료되었습니다!")

if __name__ == "__main__":
    main()