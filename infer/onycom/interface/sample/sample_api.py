from datetime import datetime
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path("/Users/admin/Desktop/bigdata_work/work/seoul_subang/")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from util.db.oracle import fetch_dataframe, insert_dataframe
from util.api.image_upload import load_api_config, upload_image

CONFIG_PATH = "/Users/admin/Desktop/bigdata_work/work/seoul_subang/config.ini"

# Config 파일 읽어오기
# apiConfig = load_api_config(CONFIG_PATH, "api_image_upload")
# print("CONFIG_PATH :", CONFIG_PATH)
# print("API_CONFIG :", apiConfig)


# 업로드 및 업로드된 파일 정보 dic(fileName, filePath, fileSize) 리턴
# *** 파라미터 값은 작업에 맞게 수정 확인 후 실행해 주세요 ***
result = upload_image(
    file_path="",
    ini_path=CONFIG_PATH,
    ini_section = "api_image_upload"
)
print(result["fileName"])
print(result["fileSize"])
print(result["filePath"])
fileName = result["fileName"]
fileSize = result["fileSize"]
filePath = result["filePath"]

# MAX 값 가져오기(1)
# sql = """
#     SELECT MAX(event_id)
#     FROM TB_RADAR_AI_EVENT
#     """
# queryResult = fetch_dataframe(sql=sql, ini_path=CONFIG_PATH, ini_section="oracle_dev")
# max_id = queryResult["MAX(EVENT_ID)"][0]
# new_id = max_id + 1
# print("max_id", max_id, "new_id", new_id)

# NEXTVAL 조회(2) - TB_RADAR_AI_EVENT 시퀸스 값 조회
# df_seq = fetch_dataframe(
#     sql="SELECT SEQ_TB_RADAR_AI_EVENT.NEXTVAL AS NEXT_ID FROM dual",
#     ini_path=CONFIG_PATH,
#     ini_section="oracle_dev",
# )
# next_id = int(df_seq.iloc[0, 0])
# print(f"next_id: {next_id}")
#
# # INSERT용 DataFrame 생성 및 오라클 DB insert
# df_insert = pd.DataFrame([{
#     "EVENT_ID": next_id,
#     "REGION": ,
#     "GU_CODE": ,
#     "GU_NAME": ,
#     "LATITUDE": ,
#     "LONGITUDE": ,
#     "RAIN_PROBABILITY": ,
#     "SRC_IMG_START_TM": ,
#     "SRC_IMG_END_TM": ,
#     "AI_RESULT_IMG_PATH": filePath,
#     "AI_REQ_DT": ,
#     "AI_RES_DT": ,
#     "H3_ID": ,
#     "MODEL_VERSION":
# }])
# insert_dataframe(
#     df_insert,
#     table="TB_RADAR_AI_EVENT",
#     ini_path=CONFIG_PATH,
#     ini_section="oracle_dev",
#     schema="RAIN",
# )


# URL에서 이미지 가져오기
# image = load_image_from_url(
#     file_path="/radar_images/2026/202605100730.png",
#     ini_path=CONFIG_PATH,
#     ini_section="load_image"
# )
# image.show()


# URL에서 이미지 다운로드 하기
# download_image_from_url(
#     file_path="/radar_images/2026/202605180730.png",
#     save_path="/Users/admin/Desktop/subangsa/RDR/202605180730.png",
#     ini_path=CONFIG_PATH,
#     ini_section="load_image"
# )



# insert_rader_ai_event 단건 테스트
# filePath = "path_1"
# event_id = insert_radar_ai_event(
#     region="경기서남",
#     gu_code=28110,
#     gu_name="인천광역시 중구",
#     latitude=37.492163,
#     longitude=126.5532122,
#     rain_probability=0.21,
#     src_img_start_tm="202509302300",
#     src_img_end_tm="202510010000",
#     ai_result_img_path=filePath,
#     ai_req_dt=datetime(2025, 10, 1, 0, 0, 0),
#     ai_res_dt=datetime(2025, 10, 1, 0, 0, 5),
#     h3_id="8730e0b91ffffff",
#     model_version="",
#     ini_path=CONFIG_PATH,
#     ini_section="oracle_dev",
#     schema="ONYCOM",
# )


# insert_rader_ai_event 멀티건 테스트
N = 3000
BASE_LAT = 37.492163
BASE_LON = 126.553212
filePath = "path_3000"

events = []
for i in range(N):
    events.append({
        "REGION": "경기서남",
        "GU_CODE": 10+i,
        "GU_NAME": "인천광역시 중구",
        "LATITUDE": round(BASE_LAT + random.uniform(-0.01, 0.01), 6),
        "LONGITUDE": round(BASE_LON + random.uniform(-0.01, 0.01), 6),
        "RAIN_PROBABILITY": 0.21,
        "SRC_IMG_START_TM": "202509302300",
        "SRC_IMG_END_TM": "202510010000",
        "AI_RESULT_IMG_PATH": filePath,
        "AI_REQ_DT": datetime(2025, 10, 1, 0, 0, 0),
        "AI_RES_DT": datetime(2025, 10, 1, 0, 0, 5),
        "H3_ID": "8730e0b91ffffff",
        "MODEL_VERSION": "v1.0",
    })

event_ids = insert_radar_ai_events_bulk(
    events,
    ini_path=CONFIG_PATH,
    ini_section="oracle_dev",
    schema="ONYCOM",
)
print(f"{len(event_ids):,}건 적재 완료")

