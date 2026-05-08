import argparse
import sys

# 분리해둔 모듈에서 실행 함수 임포트
try:
    from train import train
    from inference import run_batch_evaluation
except ImportError as e:
    print(f"❌ 모듈 임포트 에러: {e}")
    print("💡 config.py, utils.py, model.py, train.py, inference.py 파일이 main.py와 같은 경로에 있는지 확인해 주세요.")
    sys.exit(1)

def main():
    # ArgumentParser 객체 생성
    parser = argparse.ArgumentParser(description="🌧️ 서울시 스마트 수방시스템 - 멀티모달 강우량 예측 모델")
    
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
        print("🚀 [수방시스템] 멀티모달 강우량 예측 모델 학습 시작")
        print("==================================================\n")
        train()
        
    elif args.mode == 'infer':
        print("\n==================================================")
        print("📡 [수방시스템] 과거 데이터 기반 배치 판독(추론) 시작")
        print(f"▶ 대상 기간: {args.start} ~ {args.end}")
        print("==================================================\n")
        run_batch_evaluation(args.start, args.end, freq='5min')

if __name__ == "__main__":
    main()