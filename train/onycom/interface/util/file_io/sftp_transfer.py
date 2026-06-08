import os
from pathlib import Path
from configparser import ConfigParser
from dataclasses import dataclass
import paramiko

@dataclass(frozen=True)
class SFTPConfig:
    host: str
    port: int
    username: str
    password: str


def load_sftp_config(ini_path: str | Path, ini_section: str) -> SFTPConfig:
    config_path = Path(ini_path)
    parser = ConfigParser()
    parser.read(config_path, encoding="utf-8")

    cfg = parser[ini_section]
    return SFTPConfig(
        host=cfg["host"].strip(),
        port=int(cfg["port"]),
        username=cfg["username"].strip(),
        password=cfg["password"],
    )

# 폴더내 파일 전체 전송
def transfer_folder_file_to_server(
        source_folder_path: str,
        target_folder_path: str,
        ini_path: str | Path,
        ini_section: str,
        delete_source: bool = False,
):
    # 1. 설정 로드
    cfg = load_sftp_config(ini_path, ini_section)
    transport = None
    try:
        transport = paramiko.Transport((cfg.host, cfg.port))
        transport.connect(username=cfg.username, password=cfg.password)
        sftp = paramiko.SFTPClient.from_transport(transport)

        # 1. 원격지 목적지 폴더 존재 여부 확인
        try:
            sftp.stat(target_folder_path)
        except IOError:
            raise FileNotFoundError(f"원격 서버에 목적지 폴더가 존재하지 않습니다: {target_folder_path}")

        local_path = Path(source_folder_path)
        total = 0
        print(f"전송 시작: {source_folder_path}")

        for root, dirs, files in os.walk(local_path):
            for file_name in files:
                local_file = Path(root) / file_name

                # 원격 서버 환경에 맞춰 직접 문자열 결합
                remote_file_path = f"{target_folder_path}/{file_name}"

                # print(f"전송 중: {local_file} -> {remote_file_path}")
                sftp.put(str(local_file), remote_file_path)

                if delete_source:
                    os.remove(local_file)
                    # print(f"원본 삭제: {local_file}")
                total += 1
                if total % 10 == 0:
                    print(f"전송 진행: {total:,} 건 완료")

        print(f"전송 완료: {target_folder_path}")

    except Exception as e:
        print(f"전송 실패: {e}")
        raise
    finally:
        if transport:
            transport.close()


# 파일 단일 전송
def transfer_file_to_server(
        source_file_path: str,
        target_file_path: str,
        ini_path: str | Path,
        ini_section: str,
        delete_source: bool = False,
):
    # 1. 설정 로드
    cfg = load_sftp_config(ini_path, ini_section)

    transport = None
    try:
        # 2. SSH 연결 및 SFTP 클라이언트 생성
        transport = paramiko.Transport((cfg.host, cfg.port))
        transport.connect(username=cfg.username, password=cfg.password)
        sftp = paramiko.SFTPClient.from_transport(transport)

        # 3. 파일 업로드
        # .ini에 정의된 원격 경로가 있다면 조합해서 사용
        print(f"전송 시작: {source_file_path} -> {target_file_path}")
        sftp.put(source_file_path, target_file_path)
        print(f"전송 완료: {target_file_path}")

        if delete_source:
            os.remove(source_file_path)
            print(f"원본 삭제: {source_file_path}")

    except Exception as e:
        print(f"전송 실패: {e}")
        raise
    finally:
        if transport:
            transport.close()