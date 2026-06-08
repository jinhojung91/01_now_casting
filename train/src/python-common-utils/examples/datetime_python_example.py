from pathlib import Path
import sys

# examples 디렉터리는 패키지 루트 바깥에 있으므로, common_utils를 import할 수 있게
# 현재 파일 위치를 기준으로 계산한 프로젝트 루트를 먼저 추가합니다.
BOOTSTRAP_PROJECT_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(BOOTSTRAP_PROJECT_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_PROJECT_ROOT_PATH))

from common_utils.bootstrap import add_project_root_to_sys_path, find_project_root
from common_utils.dates import format_datetime, now_local, parse_ymd, to_ymd

PROJECT_ROOT = find_project_root()
add_project_root_to_sys_path(PROJECT_ROOT)


def main() -> None:
    current = now_local()
    print("Current datetime:", current)
    print("YMD:", to_ymd(current))
    print("Custom format:", format_datetime(current, "%Y/%m/%d %H:%M"))

    parsed = parse_ymd("2026-03-15")
    print("Parsed datetime:", parsed)
    print("Parsed YMD:", to_ymd(parsed))


if __name__ == "__main__":
    main()