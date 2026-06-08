from pathlib import Path
import sys

PROJECT_ROOT = Path("/Users/admin/Desktop/bigdata_work/work/seoul_subang/")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from util.csv_io.to_postgres import CsvToPostgres

CONFIG_PATH = "/Users/admin/Desktop/bigdata_work/work/seoul_subang/config.ini"

# CSV -> postgres DB
# *** 파라미터 값은 작업에 맞게 수정 확인 후 실행해 주세요 ***
loader = CsvToPostgres(
    ini_path = CONFIG_PATH,
    ini_section = "postgresql_train",           # 적재할 db config 정보
    schema = "analysis",                        # db 스키마 정보
    table = "weather_observation_trst3_test",   # 적재될 table 정보
    csv_file_path = "/Users/admin/Desktop/subangsa/AWS/TB_RAIN_temp.csv",   # 가져올 테이블 정보
)
loader.run()


