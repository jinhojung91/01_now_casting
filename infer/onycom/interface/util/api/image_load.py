from configparser import ConfigParser
from dataclasses import dataclass
from io import BytesIO
from PIL import Image
from pathlib import Path

import requests

@dataclass(frozen=True)
class LoadConfig:
    scheme: str
    host: str
    port: int

    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.host}:{self.port}"


def load_config(ini_path: str | Path, ini_section: str) -> LoadConfig:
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
        for key in ("scheme", "host", "port")
        if not cfg.get(key)
    ]
    if missing_keys:
        raise ValueError(
            f"Missing required keys in section '{ini_section}': {', '.join(missing_keys)}"
        )

    return LoadConfig(
        scheme=cfg["scheme"].strip(),
        host=cfg["host"].strip(),
        port=int(cfg["port"])
    )

def load_image_from_url(
    file_path: str,
    ini_path: str | Path,
    ini_section: str,
):
    cfg = load_config(ini_path, ini_section)
    full_url = cfg.url.rstrip("/") + "/" + file_path.lstrip("/")
    print(cfg.url)
    print(full_url)
    try:
        response = requests.get(full_url, timeout=30)
    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(f"서버 접속 실패: {full_url} - {e}")
    except requests.exceptions.Timeout:
        raise RuntimeError(f"이미지 다운로드 timeout: {full_url}")
    print(response.status_code)  # 200이면 성공
    return Image.open(BytesIO(response.content))



def download_image_from_url(
    file_path: str,
    save_path: str | Path,
    ini_path: str | Path,
    ini_section: str,
):
    cfg = load_config(ini_path, ini_section)
    full_url = cfg.url.rstrip("/") + "/" + file_path.lstrip("/")

    save_path = Path(save_path)
    if not save_path.parent.exists():
        raise RuntimeError(
            f"저장 폴더가 존재하지 않습니다: {save_path.parent}"
        )

    try:
        response = requests.get(full_url, timeout=30)
        response.raise_for_status()

        with open(save_path, "wb") as f:
            f.write(response.content)

        print(f"저장 완료: {save_path}")

    except requests.exceptions.ConnectionError as e:
        raise RuntimeError(f"서버 접속 실패: {full_url} - {e}")

    except requests.exceptions.Timeout:
        raise RuntimeError(f"이미지 다운로드 timeout: {full_url}")