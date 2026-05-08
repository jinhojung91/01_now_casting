import torch

# 디바이스 설정
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True 

# 경로 설정
NPY_DATA_DIR = "C:/seoul/src/data/RDR_NPY_DATA/"
MODEL_SAVE_PATH = "C:/seoul/src/models/flash_rain_pytorch_final.pth"
AWS_CSV_TRAIN = "C:/seoul/src/data/AWS/TB_RAIN.csv"
AWS_CSV_INFER = "C:/seoul/src/data/AWS/TB_RAIN_25.csv"
EVAL_HISTORY_CSV = "C:/seoul/src/data/eval_history_final.csv"

# 데이터 차원 및 파라미터
FRAMES = 12          
IMG_SIZE = 256 
MAX_TIMESTAMPS = 500  

# 폭우 임계값 및 추론 설정
RAIN_15M_LIMIT = 5.0   # 15분 내 5mm (단기 폭발력)
RAIN_60M_LIMIT = 10.0  # 1시간 내 10mm (지속성 에너지)
PROB_THRESHOLD = 48.0  # 알람 커트라인