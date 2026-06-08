from pathlib import Path
import sys

PROJECT_ROOT = Path("/Users/admin/Desktop/bigdata_work/work/seoul_subang/")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from util.db.postgres import fetch_dataframe, insert_dataframe

CONFIG_PATH = "/Users/admin/Desktop/bigdata_work/work/seoul_subang/config.ini"

# Config 파일 읽어오기
# load_postgres_config(CONFIG_PATH, "postgresql_train")
# print("CONFIG_PATH :", CONFIG_PATH)

# postgres db 조회 -> 데이터프레임으로 반환
# sql = """
#     SELECT * FROM analysis.weather_observation_trst2_test
#     """
# df = fetch_dataframe(sql=sql, ini_path=CONFIG_PATH, ini_section="postgresql_train")
# print(df.head())
# print(len(df))

# postgres db 조회 파라미터 추가 -> 데이터프레임으로 반환
sql = """
SELECT *
FROM analysis.weather_observation_trst3_test
WHERE time >= :start_time
LIMIT 10
"""
params = {
    "start_time": "2025-05-01 00:00:00"
}

df = fetch_dataframe(
    sql=sql,
    ini_path=CONFIG_PATH,
    ini_section="postgresql_train",
    params=params
)
print(df.head())

# 데이터 프레임 -> postgres db 에 insert
# *** 파라미터 값은 작업에 맞게 수정 확인 후 실행해 주세요 ***
insert_dataframe(
      df,
      table="weather_observation_trst3_test",
      ini_path=CONFIG_PATH,
      ini_section="postgresql_train",
      schema="analysis",     # 스키마 있으면
      if_exists="append",    # 이어 붙이기
  )
