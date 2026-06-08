import torch

# 디바이스 설정
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cudnn.benchmark = True 

# 경로 설정
SOURCE_DIR = "./src/data/RDR" 
NPY_DATA_DIR = "C:/Users/onycom/ankus_user_workspace/01_now_casting/train/src/data/TRAIN_RD_IMG"
MODEL_SAVE_PATH = "C:/seoul/src/models/flash_rain_pytorch_final.pth"
AWS_CSV_TRAIN = "C:/Users/onycom/ankus_user_workspace/01_now_casting/train/src/data/AWS/TB_RAIN.csv"
AWS_CSV = AWS_CSV_TRAIN # train.py에서 사용하는 변수명 통일
AWS_CSV_INFER = "C:/seoul/src/data/AWS/TB_RAIN_25.csv"
EVAL_HISTORY_CSV = "C:/seoul/src/data/eval_history_final.csv"
<<<<<<< HEAD
CONFIG_PATH = "C:/Users/onycom/ankus_user_workspace/01_now_casting/train/onycom/interface/config.ini"
TRAIN_MODEL_SAVE_PATH = "C:/seoul/src/models"
INFER_MODEL_SAVE_PATH = "C:/Users/onycom/ankus_user_workspace/01_now_casting/infer/onycom/model"
=======
>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc

# 데이터 차원 및 파라미터
FRAMES = 12          
IMG_SIZE = 256 
MAX_TIMESTAMPS = 500  

# 폭우 임계값 및 추론 설정
RAIN_15M_LIMIT = 5.0   # 15분 내 5mm (단기 폭발력)
RAIN_60M_LIMIT = 10.0  # 1시간 내 10mm (지속성 에너지)
PROB_THRESHOLD = 48.0  # 알람 커트라인


# C4 LUT 및 cKDTree 세팅 (초고속 색상 매칭 도구)
# C4_LUT = {
#     (255,255,255):0, (200,255,255):0.1, (160,240,255):0.5, (120,200,255):1,
#     (80,160,255):2, (40,120,255):3, (0,80,255):5, (0,120,200):7,
#     (0,160,160):10, (0,200,120):15, (0,240,80):20, (120,255,0):25,
#     (180,220,0):30, (220,180,0):40, (255,140,0):50, (255,100,0):60,
#     (255,60,0):70, (255,0,0):80,
# }

# 강우강도
# C4_LUT = {
#     # 1열
#     (255, 255, 255): 0.0,   (0, 200, 255): 0.1,    (0, 155, 255): 0.5,    (0, 100, 255): 1.0,
#     (0, 255, 0): 2.0,       (0, 200, 0): 3.0,      (0, 155, 0): 4.0,      (0, 100, 0): 5.0,
#     # 2열
#     (255, 255, 0): 6.0,     (255, 200, 0): 7.0,    (255, 155, 0): 8.0,    (200, 155, 0): 9.0,
#     (155, 100, 0): 10.0,    (255, 100, 0): 15.0,   (255, 50, 0): 20.0,    (255, 0, 0): 25.0,
#     # 3열
#     (155, 0, 0): 30.0,      (200, 150, 255): 40.0, (155, 100, 200): 50.0, (155, 50, 255): 60.0,
#     (100, 0, 200): 70.0,    (155, 155, 200): 90.0, (100, 100, 155): 110.0,(0, 0, 155): 150.0
# }

#5분 누적 강우량 = 강우강도 * 5/60
C4_LUT = {
    # 1열
    (255, 255, 255): 0.0,   (0, 200, 255): 0.0,    (0, 155, 255): 0.0,    (0, 100, 255): 0.1,
    (0, 255, 0): 0.2,       (0, 200, 0): 0.3,      (0, 155, 0): 0.35,      (0, 100, 0): 0.4,
    # 2열
    (255, 255, 0): 0.5,     (255, 200, 0): 0.6,    (255, 155, 0): 0.7,    (200, 155, 0): 0.8,
    (155, 100, 0): 0.9,    (255, 100, 0): 1.3,   (255, 50, 0): 1.7,    (255, 0, 0): 2.1,
    # 3열
    (155, 0, 0): 2.5,      (200, 150, 255): 3.3, (155, 100, 200): 4.2, (155, 50, 255): 5.0,
    (100, 0, 200): 5.8,    (155, 155, 200): 7.5, (100, 100, 155): 9.2, (0, 0, 155): 12.5
}


# 학습 설정

LEAD_TIME = 30
THRESHOLD = 3

<<<<<<< HEAD
TRAIN_START_DATE = "2025-07-01" #"2024-06-01"
TRAIN_END_DATE   = "2025-07-31"#"2025-08-31"
VAL_START_DATE   = "2025-08-01"#"2025-09-01"
VAL_END_DATE     = "2025-08-31"#"2025-09-30"
=======
TRAIN_START_DATE = "2024-06-01"
TRAIN_END_DATE   = "2025-08-31"
VAL_START_DATE   = "2025-09-01"
VAL_END_DATE     = "2025-09-30"
>>>>>>> f739e004b054102fcfb4858dcc017a1346f7bcbc
