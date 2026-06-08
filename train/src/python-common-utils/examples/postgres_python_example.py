from pathlib import Path
import sys

# examples 디렉터리는 패키지 루트 바깥에 있으므로, common_utils를 import할 수 있게
# 현재 파일 위치를 기준으로 계산한 프로젝트 루트를 먼저 추가합니다.
BOOTSTRAP_PROJECT_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(BOOTSTRAP_PROJECT_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_PROJECT_ROOT_PATH))

from common_utils.bootstrap import add_project_root_to_sys_path, find_project_root
from common_utils.db.postgres import DBToDF, fetch_dataframe
from common_utils.logging.logger import get_logger

PROJECT_ROOT = find_project_root()
add_project_root_to_sys_path(PROJECT_ROOT)
logger = get_logger("postgres_python_example")
CONFIG_PATH = PROJECT_ROOT / "config" / "postgres.ini"


def main() -> None:
    logger.info("Postgres connection test started.")

    # 1) 단발성 쿼리
    df = fetch_dataframe(
        sql="SELECT 1 AS ok",
        ini_path=CONFIG_PATH,
    )
    logger.info("Connection result:\n%s", df)

    # 2) 반복 쿼리 (엔진 재사용)
    with DBToDF(CONFIG_PATH) as db:
        df_limit = db.query(
            """
            SELECT *
            FROM analysis.weather_observation_test
            LIMIT 10
            """
        )
        print("--- LIMIT 10 ---")
        print(df_limit.head())

        df_between = db.query(
            """
            SELECT source, obs_id, time, ta, hm
              FROM analysis.weather_observation_test
             WHERE date BETWEEN :start_date AND :end_date
             ORDER BY time
             LIMIT 20
            """,
            params={
                "start_date": "2025-04-15",
                "end_date": "2025-05-16",
            },
        )
        print("--- date BETWEEN ---")
        print(df_between)

        logger.info("Postgres dataframe query completed. row_count=%s", len(df_between))


if __name__ == "__main__":
    main()
