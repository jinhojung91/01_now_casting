from pathlib import Path
import sys

# examples 디렉터리는 패키지 루트 바깥에 있으므로, common_utils를 import할 수 있게
# 현재 파일 위치를 기준으로 계산한 프로젝트 루트를 먼저 추가합니다.
BOOTSTRAP_PROJECT_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(BOOTSTRAP_PROJECT_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_PROJECT_ROOT_PATH))

from common_utils.bootstrap import add_project_root_to_sys_path, find_project_root
from common_utils.db.oracle import fetch_dataframe, get_connection
from common_utils.logging.logger import get_logger

PROJECT_ROOT = find_project_root()
add_project_root_to_sys_path(PROJECT_ROOT)
logger = get_logger("oracle_python_example")
CONFIG_PATH = PROJECT_ROOT / "config" / "oracle.ini"


def main() -> None:
    logger.info("Oracle connection test started.")

    with get_connection(CONFIG_PATH) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT 'oracle connected' AS status FROM dual")
            row = cursor.fetchone()
            logger.info("Connection result: %s", row)

    sql = """
    SELECT owner, table_name
    FROM all_tables
    WHERE ROWNUM <= 10
    """

    df = fetch_dataframe(sql=sql, ini_path=CONFIG_PATH)
    print(df.head())

    logger.info("Oracle dataframe query completed. row_count=%s", len(df))


if __name__ == "__main__":
    main()