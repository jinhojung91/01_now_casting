from pathlib import Path
import sys

# examples 디렉터리는 패키지 루트 바깥에 있으므로, common_utils를 import할 수 있게
# 현재 파일 위치를 기준으로 계산한 프로젝트 루트를 먼저 추가합니다.
BOOTSTRAP_PROJECT_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(BOOTSTRAP_PROJECT_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_PROJECT_ROOT_PATH))

from common_utils.bootstrap import add_project_root_to_sys_path, find_project_root
from common_utils.logging.logger import get_logger
from common_utils.csv_io.to_postgres import CsvToPostgres

PROJECT_ROOT = find_project_root()
add_project_root_to_sys_path(PROJECT_ROOT)
logger = get_logger("csv_to_postgres_python_example")
CONFIG_PATH = PROJECT_ROOT / "config" / "postgres.ini"

def main() -> None:
    logger.info("csv_io to Postgres connection test started.")

    loader = CsvToPostgres(config_path=CONFIG_PATH)
    loader.run()

if __name__ == "__main__":
    main()