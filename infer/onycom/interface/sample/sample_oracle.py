from pathlib import Path
import sys

PROJECT_ROOT = Path("/Users/admin/Desktop/bigdata_work/work/seoul_subang/")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from util.db.oracle import fetch_dataframe, insert_dataframe

CONFIG_PATH = "/Users/admin/Desktop/bigdata_work/work/seoul_subang/config.ini"

# Config 파일 읽어오기
# load_oracle_config(CONFIG_PATH, "oracle_dev")
# print("CONFIG_PATH :", CONFIG_PATH)

# oracle db 접속 테스트
# with get_connection(CONFIG_PATH, "oracle_dev") as connection:
#     with connection.cursor() as cursor:
#         cursor.execute("SELECT 'oracle connected' AS status FROM dual")
#         row = cursor.fetchone()
#         print("Connection result: ", row)

# oracle db 조회 및 데이터프레임으로 반환
# *** 파라미터 값은 본인 작업에 맞게 수정 확인 후 실행해 주세요 ***
sql = """
    SELECT * FROM TB_RADAR_AI_EVENT OFFSET 40 ROWS FETCH FIRST 10 ROWS ONLY
    """

df = fetch_dataframe(sql=sql, ini_path=CONFIG_PATH, ini_section="oracle_dev")
print(df.head())
print(len(df))

# *** 파라미터 값은 본인 작업에 맞게 수정 확인 후 실행해 주세요 ***
insert_dataframe(
    df,
    table="TB_RADAR_AI_EVENT_TEST",
    ini_path = CONFIG_PATH,
    ini_section = "oracle_test",
    schema="ONYCOM",
)

