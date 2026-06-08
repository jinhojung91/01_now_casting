from pathlib import Path
import sys

# examples 디렉터리는 패키지 루트 바깥에 있으므로, common_utils를 import할 수 있게
# 현재 파일 위치를 기준으로 계산한 프로젝트 루트를 먼저 추가합니다.
BOOTSTRAP_PROJECT_ROOT_PATH = Path(__file__).resolve().parents[1]
if str(BOOTSTRAP_PROJECT_ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(BOOTSTRAP_PROJECT_ROOT_PATH))

from common_utils.bootstrap import add_project_root_to_sys_path, find_project_root


def main() -> None:
    # bootstrap이라는 이름을 쓴 이유는, 이 단계가 애플리케이션 로직보다 먼저 실행되어
    # 프로젝트 루트와 import 경로 같은 실행 기반을 준비하는 초기화 단계이기 때문입니다.
    root = find_project_root()
    print("Detected project root:", root)

    # bootstrap 유틸을 사용해 프로젝트 루트를 sys.path에 등록합니다.
    project_root = add_project_root_to_sys_path(root)
    print("Added project root:", project_root)

    # 가장 앞에 추가된 경로를 확인해 import 우선순위를 확인합니다.
    print("sys.path[0]:", sys.path[0])


if __name__ == "__main__":
    main()