from pathlib import Path
import sys

PROJECT_ROOT = Path("/Users/admin/Desktop/bigdata_work/work/seoul_subang/")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from util.file_io.sftp_transfer import load_sftp_config, transfer_file_to_server, transfer_folder_file_to_server

CONFIG_PATH = "/Users/admin/Desktop/bigdata_work/work/seoul_subang/config.ini"

# Config 파일 읽어오기
# config = load_sftp_config(CONFIG_PATH, "sftp_infer_server")
# print(config)

# 파일 단건 전송
# *** 실행시 전송할 폴더 경로, 목적지 폴더 경로, ini_section 맞게 입력해주세요.***
# transfer_file_to_server(
#     "/Users/admin/Desktop/subangsa/RDR/pred_map_202505150001.png",
#     r"C:\Temp\test1\pred_map_202505150100_1.png",
#     CONFIG_PATH,
#     "sftp_infer_server",
# )

# 폴더 내 파일 모두 전송
# *** 실행시 전송할 폴더 경로, 목적지 폴더 경로, ini_section 맞게 입력해주세요.***
transfer_folder_file_to_server(
    "/Users/admin/Desktop/subangsa/RDR",
    r"C:\Temp\test1",
    CONFIG_PATH,
    "sftp_infer_server",
)