#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
서울시 스마트 수방시스템 - 추론(Inference) 배치 실행 및 인터페이스 통합 스크립트
환경: 운영 서버 독립 구동 (train 모듈 의존성 제로)
"""

import os
import sys
import argparse
import logging
from datetime import datetime, timedelta
import pandas as pd

# ==============================================================================
# [방어 코드] 독립 배포 환경을 위한 PYTHONPATH 및 작업 디렉토리 강제 맞춤
# ==============================================================================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

# 현재 실행 위치를 infer/ 폴더 내부로 이동 (상대 경로 에러 방지)
os.chdir(CURRENT_DIR)

# 격리된 infer/onycom 내의 모듈 인터페이스 참조
import onycom.config as config
from onycom.inference import run_batch_inference

# [인터페이스 추가] 구조 정의서 명세에 따른 유틸리티 모듈 동적 임포트
from onycom.interface.util.api.image_upload import upload_image
from onycom.interface.util.db.oracle import insert_radar_ai_events_bulk


# ==============================================================================
# 로깅 및 환경 설정 함수
# ==============================================================================
def setup_logger():
    """로그 시스템 설정 (콘솔 출력 + 파일 기록)"""
    log_dir = os.path.join(CURRENT_DIR, "logs")
    os.makedirs(log_dir, exist_ok=True)
    
    logger = logging.getLogger("SubangInferExecutor")
    logger.setLevel(logging.INFO)
    
    formatter = logging.Formatter('[%(asctime)s] [%(levelname)s] %(message)s', '%Y-%m-%d %H:%M:%S')
    
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)
    
    today_str = datetime.now().strftime("%Y%m%d")
    file_handler = logging.FileHandler(os.path.join(log_dir, f"infer_execute_{today_str}.log"), encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    return logger


def parse_arguments():
    """명령행 인자(Arguments) 파싱"""
    parser = argparse.ArgumentParser(description="서울시 스마트 수방시스템 - 추론(Infer) 자동화 엔진")
    parser.add_argument('--live', action='store_true', help="현재 시간 기준 직전 5분 단위 라이브 추론 구동")
    parser.add_argument('--start', type=str, default=None, help="과거 데이터 배치 판독 시작 시간 (YYYY-MM-DD HH:MM)")
    parser.add_argument('--end', type=str, default=None, help="과거 데이터 배치 판독 종료 시간 (YYYY-MM-DD HH:MM)")
    return parser.parse_args()


# ==============================================================================
# 파이프라인 세부 기능 함수 (모듈화)
# ==============================================================================
def _process_uploads(image_list, logger) -> list:
    """[스텝 2] 생성된 결과 이미지를 웹서버에 업로드하고 결과를 리스트로 반환"""
    logger.info(f"생성된 시각화 맵 {len(image_list)}건에 대한 웹서버 업로드 세션 기동...")
    upload_records = []
    
    for slot_tm, local_file_path in image_list:
        try:
            logger.info(f" 업로드 전송 시작 -> [Time Slot: {slot_tm}] File: {local_file_path}")
            
            response_json = upload_image(
                file_path=local_file_path,
                ini_path=config.CONFIG_PATH,
                ini_section="api_image_upload",
                timeout=30
            )
            
            web_file_path = response_json.get("filePath")
            upload_records.append({
                'slot_tm': slot_tm,
                'file_path': web_file_path
            })
            logger.info(f"전송 성공: 웹서버 저장경로 -> {web_file_path}")
            
        except Exception as upload_err:
            logger.error(f"[Time Slot: {slot_tm}] 이미지 업로드 중 에러 발생: {str(upload_err)}")
            continue # 다음 파일 전송을 위해 토스
            
    return upload_records


def _merge_and_insert_to_db(df_pred_total, df_url_map, logger) -> int:
    """[스텝 3] 추론 데이터와 URL 매핑 정보를 병합하여 Oracle DB에 적재"""
    logger.info("추론 결과 데이터와 웹 업로드 URL 정보 병합 시작...")
    
    # 시간 데이터 파싱 및 조인 키 생성
    df_url_map['Target_Time'] = pd.to_datetime(df_url_map['slot_tm'], format='%Y%m%d%H%M').dt.strftime('%Y-%m-%d %H:%M')
    df_combined = pd.merge(df_pred_total, df_url_map, on='Target_Time', how='left')
    
    slot_datetime = pd.to_datetime(df_combined['slot_tm'], format='%Y%m%d%H%M')

    # 명세에 따른 신규 컬럼 생성 및 데이터 가공
    df_combined['RAIN_PROBABILITY'] = df_combined['Probability(%)']
    df_combined['AI_RESULT_IMG_PATH'] = df_combined['file_path']
    df_combined['SRC_IMG_START_TM'] = (slot_datetime - pd.Timedelta(minutes=5)).dt.strftime('%Y%m%d%H%M')
    df_combined['SRC_IMG_END_TM'] = df_combined['slot_tm']
    df_combined['AI_REQ_DT'] = slot_datetime.dt.to_pydatetime()
    df_combined['MODEL_VERSION'] = "test"
    
    # 미정의 컬럼 NULL 처리
    null_cols = ['REGION', 'GU_CODE', 'GU_NAME', 'LATITUDE', 'LONGITUDE', 'AI_RES_DT']
    for col in null_cols:
        df_combined[col] = None
    
    # DB 테이블 구조에 맞춘 컬럼 정렬
    final_columns = [
        'REGION', 'GU_CODE', 'GU_NAME', 'LATITUDE', 'LONGITUDE', 
        'RAIN_PROBABILITY', 'SRC_IMG_START_TM', 'SRC_IMG_END_TM', 
        'AI_RESULT_IMG_PATH', 'AI_REQ_DT', 'AI_RES_DT', 
        'H3_ID', 'MODEL_VERSION'
    ]
    df_final = df_combined[final_columns]
    events_to_insert = df_final.to_dict(orient='records')
    
    logger.info(f"병합 및 변환 완료. 총 {len(events_to_insert):,}건의 데이터를 DB에 적재합니다.")
    
    # Bulk insert 함수 호출
    event_ids = insert_radar_ai_events_bulk(
        events=events_to_insert,
        ini_path=config.CONFIG_PATH,
        ini_section="oracle_dev",
        schema="RAIN",
        chunksize=1000
    )
    return len(event_ids)


# ==============================================================================
# 메인 실행 제어 루프
# ==============================================================================
def main():
    logger = setup_logger()
    args = parse_arguments()
    
    logger.info("==================================================")
    logger.info("스마트 수방시스템 실시간 배치 및 연동 스크립트 기동")
    logger.info("==================================================")

    # 0. 실행 모드 세팅 (Live / Batch)
    if args.live:
        now = datetime.now()
        minute = (now.minute // 5) * 5
        target_time = now.replace(minute=minute, second=0, microsecond=0) - timedelta(minutes=10)
        
        start_time_str = target_time.strftime('%Y-%m-%d %H:%M')
        end_time_str = start_time_str
        logger.info(f"[LIVE 모드] 실시간 단건 추론 타겟 시점: {start_time_str}")
    else:
        if not args.start or not args.end:
            logger.error("오류: --live 모드가 아니면 --start와 --end 인수를 반드시 입력해야 합니다.")
            sys.exit(1)
            
        start_time_str = args.start
        end_time_str = args.end
        logger.info(f"[BATCH 모드] 기간 지정 역산 구동: {start_time_str} ~ {end_time_str}")

    # 1. 추론 코어 엔진 호출
    try:
        logger.info("멀티모달 강우량 예측 모델 추론 엔진 가동 시작...")
        df_pred_total, image_list = run_batch_inference(start_time_str, end_time_str, freq='5min')
    except Exception as e:
        logger.error(f"추론 코어 구동 중 치명적 예외 발생: {str(e)}", exc_info=True)
        sys.exit(2)

    # 이미지 부재 시 조기 종료
    if not image_list:
        logger.warning("업로드 대상 파일이 존재하지 않아 연동 작업을 종료합니다.")
        sys.exit(0)
        
    # 2. 이미지 업로드 처리
    upload_records = _process_uploads(image_list, logger)
    
    if not upload_records:
        logger.error("이미지 업로드 처리가 정상적으로 완수된 건이 존재하지 않습니다.")
        sys.exit(3)

    # 3. 업로드 결과 CSV 저장 및 DB 적재 파이프라인
    try:
        df_url_map = pd.DataFrame(upload_records)
        df_url_map.to_csv(config.URL_CSV_OUTPUT, index=False, encoding='utf-8-sig')
        logger.info(f"[웹업로드 매핑 DF 완료]: {os.path.abspath(config.URL_CSV_OUTPUT)}")
        
        # DB 연동 코어 프로세스 호출
        inserted_count = _merge_and_insert_to_db(df_pred_total, df_url_map, logger)
        
        logger.info("==================================================")
        logger.info(f"모든 연동 파이프라인 및 DB 적재 완수! ({inserted_count:,}건 완료)")
        logger.info("==================================================")
        sys.exit(0)
        
    except Exception as db_pipeline_err:
        logger.error(f"DB 병합 및 적재 파이프라인 구동 중 예외 발생: {str(db_pipeline_err)}", exc_info=True)
        sys.exit(4)


if __name__ == "__main__":
    main()