from __future__ import annotations

import sys
from pathlib import Path

# "bootstrap"이라는 이름을 쓴 이유:
# 이 유틸은 notebook 전용 기능이 아니라, 실행 초기에 프로젝트 루트를 찾고
# 공통 패키지 import 경로를 준비해 애플리케이션이 시작될 수 있게 돕는 초기화 단계이기 때문입니다.


def find_project_root(
    start_path: str | Path | None = None,
    markers: tuple[str, ...] = ("pyproject.toml", ".git", "README.md"),
) -> Path:
    current = Path(start_path).resolve() if start_path else Path.cwd().resolve()

    for candidate in [current, *current.parents]:
        if any((candidate / marker).exists() for marker in markers):
            return candidate

    raise FileNotFoundError(
        "Project root could not be found. "
        f"Checked markers: {', '.join(markers)}"
    )


def add_project_root_to_sys_path(project_root: str | Path | None = None) -> Path:
    root = find_project_root(project_root)

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    return root


def add_src_to_sys_path(project_root: str | Path | None = None) -> Path:
    # Backward-compatible alias for older examples.
    return add_project_root_to_sys_path(project_root)