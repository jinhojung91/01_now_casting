from __future__ import annotations

import os
from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    import requests
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "requests package is required. Install it with pip install requests."
    ) from exc


@dataclass(frozen=True)
class ApiConfig:
    scheme: str
    host: str
    port: int
    upload_path: str

    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}{self.upload_path}"


def load_api_config(ini_path: str | Path, ini_section: str) -> ApiConfig:
    config_path = Path(ini_path)
    if not config_path.exists():
        raise FileNotFoundError(f"API config file not found: {config_path}")

    parser = ConfigParser()
    parser.read(config_path, encoding="utf-8")

    if not parser.has_section(ini_section):
        raise KeyError(f"Section '{ini_section}' not found in {config_path}")

    cfg = parser[ini_section]
    missing_keys = [
        key
        for key in ("scheme", "host", "port", "upload_path")
        if not cfg.get(key)
    ]
    if missing_keys:
        raise ValueError(
            f"Missing required keys in section '{ini_section}': {', '.join(missing_keys)}"
        )

    return ApiConfig(
        scheme=cfg["scheme"].strip(),
        host=cfg["host"].strip(),
        port=int(cfg["port"]),
        upload_path=cfg["upload_path"].strip(),
    )

def upload_image(
    file_path: str | Path,
    ini_path: str | Path,
    ini_section: str,
    timeout: Optional[int] = 30,
) -> dict:
    """단일 PNG 이미지를 API 서버로 업로드.

    Parameters
    ----------
    file_path : 업로드할 PNG 파일 경로
    ini_path : config.ini 경로
    ini_section : API 설정이 들어 있는 섹션명
    timeout : 요청 timeout(초). 미지정 시 default 값

    Returns
    -------
    dict : 서버 응답 JSON
        예: {"success": True, "fileName": "...", "filePath": "...", "fileSize": 102400}

    Raises
    ------
    FileNotFoundError : 업로드할 파일이 없음
    ValueError : PNG 파일이 아님
    RuntimeError : 서버 응답 실패 (success=false 또는 5xx)
    """
    cfg = load_api_config(ini_path, ini_section)
    file_path = Path(file_path)

    # 1. 파일 사전 검증 (서버에 보내기 전 차단)
    if not file_path.exists():
        raise FileNotFoundError(f"업로드할 파일을 찾을 수 없습니다: {file_path}")

    if not file_path.is_file():
        raise ValueError(f"파일이 아닙니다: {file_path}")

    if file_path.suffix.lower() != ".png":
        raise ValueError(f"PNG 파일만 업로드 가능합니다: {file_path.name}")

    # 2. 업로드 실행 (multipart/form-data)
    print(f"업로드 시작: {file_path} -> {cfg.url}")
    with open(file_path, "rb") as f:
        files = {"file": (file_path.name, f, "image/png")}
        try:
            response = requests.post(
                cfg.url,
                files=files,
                timeout=timeout,
            )
        except requests.exceptions.Timeout:
            raise RuntimeError(f"업로드 timeout ({timeout}초): {cfg.url}")
        except requests.exceptions.ConnectionError as e:
            raise RuntimeError(f"서버 접속 실패: {cfg.url} - {e}")

    # 3. HTTP 상태 코드 확인
    if response.status_code >= 500:
        raise RuntimeError(
            f"서버 오류 ({response.status_code}): {response.text}"
        )

    # 4. JSON 파싱 및 success 필드 확인
    try:
        result = response.json()
        print(result)
    except ValueError:
        raise RuntimeError(f"서버 응답이 JSON 형식이 아닙니다: {response.text}")

    if not result.get("success"):
        error_msg = result.get("error", "알 수 없는 오류")
        raise RuntimeError(f"업로드 실패: {error_msg}")

    print(
        f"업로드 성공: {file_path.name} -> {result.get('fileName')} "
        f"({result.get('fileSize', 0):,} bytes)"
    )
    return result