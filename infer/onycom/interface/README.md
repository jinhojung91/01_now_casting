# SEOUL-BDB25-10045-interface
수방사 고도화 프로젝트 python utils

설치파일   
pip install oracledb sqlalchemy pandas   
pip install psycopg2-binary  
pip install paramiko requests

config.ini
oracle_dev : 수방사 오라클 개발DB
postgresql_train : 학습 서버 postgres DB
postgresql_infer : 운영 서버 postgres DB (아직 정보 없음)
sftp_train_server : 학습서버 SFTP 정보
sftp_infer_server : 운영서버 SFTP 정보 (아직 정보 없음)


작업시 참고
sample 코드를 참고하시되 파라미터 값은 본인 작업에 맞게 수정 확인 후 실행해 주세요

- 수방 DB에서 조회쿼리로 검색하여 이미지 경로를 가져와서 데이터 프레임으로 제공  
sample_oracle.py - fetch_dataframe 참고    

- 학습데이터인 데이터 프레임을 postgres db에 적재  
sample_postgres.py -> insert_dataframe 참고

- postgres DB 로 부터 조회쿼리로 검색하여 데이터 프레임으로 제공하는 기능  
sample_postgres.py -> fetch_dataframe 참고 

- 저장된 모델파라미터 데이터를 AI 운영 서버로 전송하는 기능 (아직 운영서버 포트 번호 모름)  
sample_sftp.py -> transfer_file_to_server 또는 transfer_folder_file_to_server  참고 

- 데이터 프레임을 수방 오라클 DB로 적재 
  sample_oracle.py -> insert_dataframe 참고

- 파일서버로 이미지 전송 및 저장된 이미지 경로 및 추론결과(이벤트) 데이터 수방DB 적재
  sample_api.py 참고 
