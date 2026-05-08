import os
from datetime import datetime
import pandas as pd
import numpy as np

import onycom.config as config
from onycom.interface.util.db.oracle import fetch_dataframe
from onycom.interface.util.api.image_load import load_image_from_url

def load_image_list(limit: int = 20) -> list:
    """
    DB에서 최근 레이더 이미지 경로를 조회하여 이미지 객체 리스트를 반환합니다.
    
    :param limit: 조회할 최근 이미지 개수 (기본값: 20, 운영 전환 시 13으로 변경 가능)
    :return: [{'name': '...', 'image': PIL.Image}, ...] 형태의 리스트
    """
    # 1. 레이더 경로 조회 SQL (limit 바인딩)
    sql = f"""
        SELECT FILE_PATH
        FROM (
            SELECT FILE_PATH, COLLECT_ID
            FROM RAIN.TB_RADAR_IMG_COLLECT
            ORDER BY COLLECT_ID DESC
        )
        WHERE ROWNUM <= {limit}
    """

    df = fetch_dataframe(sql=sql, ini_path=config.CONFIG_PATH, ini_section="oracle_dev")

    # 데이터가 없는 경우 빈 리st 반환
    if df is None or df.empty:
        print("조회된 레이다 이미지 경로가 없습니다.")
        return []

    # 2. 해당 경로로 이미지 다운로드
    image_list = []
    # 컬럼명 대소문자 매칭을 위해 안전하게 대문자나 df.columns 확인 후 매칭
    file_path_col = 'FILE_PATH' if 'FILE_PATH' in df.columns else 'file_path'

    for path in df[file_path_col]:
        if pd.isna(path):
            continue
            
        try:
            image = load_image_from_url(
                file_path=path,
                ini_path=config.CONFIG_PATH,
                ini_section="load_image"
            )
            
            # 파일명 추출 및 저장용 이름 생성
            file_name = os.path.basename(path)
            date_str, _ = os.path.splitext(file_name)
            image_name = f"radar_{date_str}"
            
            image_list.append({
                "name": image_name,
                "image": image
            })
        except Exception as e:
            print(f"이미지 로드 실패 ({path}): {e}")
            continue

    print(f"성공적으로 {len(image_list)}개의 레이더 이미지를 불러왔습니다.")
    return image_list


def save_image_list(image_list: list, output_dir: str, extension: str = "png") -> None:
    """
    image_list 안의 이미지들을 지정된 폴더에 저장합니다.
    
    :param image_list: [{'name': '...', 'image': ...}, ...] 형태의 리스트
    :param output_dir: 저장할 타겟 폴더 경로
    :param extension: 저장할 이미지 확장자 (png, jpg 등)
    """
    if not image_list:
        print("저장할 이미지 리스트가 비어 있습니다.")
        return

    # 1. 저장할 폴더가 없으면 새로 생성
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"새로운 폴더를 생성했습니다: {output_dir}")
        
    # 2. 리스트를 돌며 이미지 저장
    saved_count = 0
    for item in image_list:
        file_name = item['name']
        img = item['image']
        
        # 이미지 객체가 유효한지 확인
        if img is None:
            continue
            
        file_path = os.path.join(output_dir, f"{file_name}.{extension}")
        
        try:
            # PIL Image 객체 기준 저장
            img.save(file_path)
            saved_count += 1
        except Exception as e:
            print(f"이미지 저장 실패 ({file_name}): {e}")
        
    print(f"총 {saved_count}개의 이미지가 '{output_dir}' 폴더에 저장되었습니다.")


# 이 스크립트를 직접 실행할 때만 아래 블록이 작동합니다 (테스트용)
if __name__ == "__main__":
    # 예: 운영 시에는 limit=13 으로 호출 가능
    radar_images = load_image_list(limit=20)
    
    # 이미지 저장 실행
    # config.IMG_DATA_SAVE_PATH 변수가 정상적으로 정의되어 있어야 합니다.
    if hasattr(config, 'IMG_DATA_SAVE_PATH'):
        save_image_list(radar_images, config.IMG_DATA_SAVE_PATH)
    else:
        # 테스트용 임시 경로
        save_image_list(radar_images, "./test_radar_outputs")