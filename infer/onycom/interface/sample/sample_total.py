from datetime import datetime
import sys

from config import PROJECT_ROOT, CONFIG_PATH

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from util.db.oracle import (
    fetch_dataframe as oracle_fetch_dataframe,
    insert_dataframe as oracle_insert_dataframe,
    load_oracle_config, insert_radar_ai_events_bulk,
)

from util.db.postgres import (
    fetch_dataframe as postgres_fetch_dataframe,
    insert_dataframe as postgres_insert_dataframe,
    load_postgres_config as postgres_load_postgres_config,
)

from util.file_io.sftp_transfer import transfer_folder_file_to_server
from util.api.image_load import load_image_from_url
from util.api.image_upload import upload_image



# Config 파일 읽어오기
def read_config():
    load_oracle_config(CONFIG_PATH, "oracle")
    print("CONFIG_PATH :", CONFIG_PATH)

def log_d(*args, sep=" "):
    now = datetime.now()
    time_str = now.strftime("%H:%M:%S") + f":{now.microsecond // 1000:03d}"
    msg = sep.join(str(a) for a in args)
    print(f"[{time_str}] {msg}")

# Oracle 조회 쿼리문으로 데이터프레임 리턴
def __oracle_fetch_dataframe():
    sql = """
        SELECT *
        FROM RAIN.TB_RADAR_AI_EVENT
        FETCH FIRST 1 ROWS ONLY
        """
    df = oracle_fetch_dataframe(sql=sql, ini_path=CONFIG_PATH, ini_section="oracle")
    print(df.head())
    print(len(df))
    return df

# Oracle 데이터 프레임으로 oracle 적재
def __oracle_insert_dataframe(df):
    oracle_insert_dataframe(
        df,
        table="TB_RADAR_AI_EVENT_TEST",
        ini_path=CONFIG_PATH,
        ini_section="oracle_dev",
        schema="ONYCOM",
    )

# Oracle rader_ai_event table에 적재
def __oracle_insert_dataframe_ai_event():
    events = [{
        "REGION": "경기서남",
        "GU_CODE": 10,
        "GU_NAME": "인천광역시 중구",
        "LATITUDE": 37.492163,
        "LONGITUDE": 126.553212,
        "RAIN_PROBABILITY": 0.21,
        "SRC_IMG_START_TM": "202509302300",
        "SRC_IMG_END_TM": "202510010000",
        "AI_RESULT_IMG_PATH": "test_path",
        "AI_REQ_DT": datetime(2025, 10, 1, 0, 0, 0),
        "AI_RES_DT": datetime(2025, 10, 1, 0, 0, 5),
        "H3_ID": "8730e0b91ffffff",
        "MODEL_VERSION": "v1.0",
    }]
    event_ids = insert_radar_ai_events_bulk(
        events,
        ini_path=CONFIG_PATH,
        ini_section="oracle",
        schema="RAIN",
    )

# PostSQL 조회 쿼리문으로 데이터프레임 리턴
def __postgres_fetch_dataframe():
    sql = """
        SELECT * FROM analysis.weather_observation_5min LIMIT 1
        """
    df = postgres_fetch_dataframe(sql=sql, ini_path=CONFIG_PATH, ini_section="postgresql_train")
    print(df.head())
    print(len(df))
    return df

# 데이터프레임은 PostSQL DB 에 적재
def __postgres_insert_dataframe(df):
    postgres_insert_dataframe(
        df,
        table="weather_observation_test",
        ini_path=CONFIG_PATH,
        ini_section="postgresql_train",
        schema="analysis",
        if_exists="append",
    )

def __sender_sftp_file():
    transfer_folder_file_to_server(
        "/Users/admin/Desktop/subangsa/RDR",
        r"C:\Temp\test1",
        CONFIG_PATH,
        "sftp_train_server",
    )

def __upload_image():
    result = upload_image(
        file_path="",
        ini_path=CONFIG_PATH,
        ini_section="api_image_upload"
    )

def __load_image():
    image = load_image_from_url(
        file_path="/radar_images/2026/202605100730.png",
        ini_path=CONFIG_PATH,
        ini_section="load_image"
    )
    image.show()

#내부 config
load_oracle_config(CONFIG_PATH, "oracle_dev")

log_d("오라클 수방 DB에서 조회쿼리")
#df_oracle = __oracle_fetch_dataframe()

log_d("오라클 수방 DB에 적재")
#__oracle_insert_dataframe(df_oracle)
#__oracle_insert_dataframe_ai_event()

log_d("postsql DB에 조회쿼리")
#df_postgres = __postgres_fetch_dataframe()

log_d("postsql DB에 적재")
#__postgres_insert_dataframe(df_postgres)

log_d("sftp file 전송")
#__sender_sftp_file()

log_d("image upload")
#__upload_image()

log_d("image load")
#__load_image()

