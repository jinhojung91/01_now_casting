import argparse
import sys
import onycom.config as config
from onycom.train import train
from onycom.inference import run_batch_evaluation
from onycom.interface.util.file_io.sftp_transfer import load_sftp_config, transfer_file_to_server, transfer_folder_file_to_server
from onycom.interface.util.db.postgres import fetch_dataframe

def main():
    # ArgumentParser 객체 생성
    parser = argparse.ArgumentParser(description="서울시 스마트 수방시스템 - 멀티모달 강우량 예측 모델")
    
    # 필수 인자: 실행 모드 (train / infer)
    parser.add_argument(
        '--mode', 
        type=str, 
        required=True, 
        choices=['train', 'infer'],
        help="실행 모드를 선택하세요: 'train' (모델 학습) 또는 'infer' (강우량 판독/추론)"
    )
    
    # 선택 인자: 추론(infer) 모드일 때 사용할 기간 설정
    parser.add_argument(
        '--start', 
        type=str, 
        default="2025-10-01 00:00", 
        help="[추론 모드 전용] 판독 시작 시간 (기본값: 2025-10-01 00:00)"
    )
    parser.add_argument(
        '--end', 
        type=str, 
        default="2025-10-31 23:55", 
        help="[추론 모드 전용] 판독 종료 시간 (기본값: 2025-10-31 23:55)"
    )

    # 입력받은 인자 파싱
    args = parser.parse_args()

    # 모드에 따른 분기 처리
    if args.mode == 'train':
        print("\n==================================================")
        print("[수방시스템] 멀티모달 강우량 예측 모델 학습 시작")
        print("==================================================\n")
        sql = """
            SELECT
                obs_id, time, h3, RN_15M as rn_15m, RN_60M as rn_60m
            FROM
                ANALYSIS.weather_observation_5min
            WHERE
                h3 != ''
        """
        print("DB에서 학습 데이터를 불러오는 중...")
        df = fetch_dataframe(
            sql = sql,
            ini_path = config.CONFIG_PATH, 
            ini_section = "postgresql_train"
        )
        
        # 2. train 모듈 실행
        train(
            df=df, 
            train_start=config.TRAIN_START_DATE, 
            train_end=config.TRAIN_END_DATE, 
            val_start=config.VAL_START_DATE, 
            val_end=config.VAL_END_DATE
        )
        
        # SFTP로 운영서버 이관
        print("\n학습 완료된 모델을 운영 추론 서버로 이관합니다...")
        transfer_folder_file_to_server(
        config.TRAIN_MODEL_SAVE_PATH,
        config.INFER_MODEL_SAVE_PATH,
        config.CONFIG_PATH,
        "sftp_infer_server",
        )

    elif args.mode == 'infer':
        print("\n==================================================")
        print("[수방시스템] 과거 데이터 기반 배치 판독(추론) 시작")
        print(f"대상 기간: {args.start} ~ {args.end}")
        print("==================================================\n")
        run_batch_evaluation(args.start, args.end, freq='5min')


if __name__ == "__main__":
    main()