# python-common-utils

여러 Python 프로젝트에서 공통으로 사용할 수 있는 유틸리티 함수, 헬퍼 모듈, 설정 처리, 로깅, 파일 처리 기능 등을 관리하기 위한 저장소입니다.

## 목적

- 프로젝트 간 반복 구현되는 공통 코드를 재사용 가능하게 관리
- 개발 표준을 통일하고 유지보수 비용 절감
- 로깅, 설정, 파일 처리, 날짜 처리, 데이터 처리 등 범용 기능 제공
- 프로젝트별 중복 유틸 분산을 줄이고 공통 라이브러리화
- JupyterLab과 일반 Python 스크립트에서 동일한 공통 모듈 사용

## 운영 원칙

- 공통 기능만 저장소에 포함
- 프로젝트 전용 로직은 각 프로젝트 레포에 유지
- 고객사 계정/비밀번호는 실제 운영 기준에 맞춰 별도 관리
- 유틸이 늘어나면 기능별 하위 폴더만 확장하고 레포는 하나 유지

## 지원 기준

- Python: 3.10 ~ 3.12
- 운영체제: Linux 우선, Windows 호환
- 배포 방식: 내부 공통 패키지 또는 소스 경로 참조 방식

## 포함 대상

- 여러 프로젝트에서 재사용 가능한 범용 유틸
- 프로젝트 독립적인 helper / wrapper / base module
- 공통 로깅 모듈
- 파일 및 디렉터리 처리 유틸
- 날짜/시간 처리 유틸
- DB 연결 및 실행 보조 유틸
- JupyterLab 초기화용 helper
- 테스트용 helper

## 제외 대상

- 특정 프로젝트 전용 비즈니스 로직
- 일회성 분석 스크립트
- 고객사/업무 하드코딩 로직
- notebook 산출물 자체
- 계정 정보, 비밀번호, secret key

## 디렉터리 구조

```text
python-common-utils/
├─ README.md
├─ pyproject.toml
├─ .gitignore
├─ config/
│  ├─ oracle.example.ini
│  ├─ oracle.ini
│  ├─ postgres.example.ini
│  └─ postgres.ini
├─ common_utils/
│  ├─ __init__.py
│  ├─ bootstrap/
│  │  ├─ __init__.py
│  │  └─ paths.py
│  ├─ db/
│  │  ├─ __init__.py
│  │  ├─ oracle.py
│  │  └─ postgres.py
│  ├─ csv_io/
│  │  ├─ __init__.py
│  │  └─ to_postgres.py
│  ├─ files/
│  │  ├─ __init__.py
│  │  └─ path_utils.py
│  ├─ dates/
│  │  ├─ __init__.py
│  │  └─ datetime_utils.py
│  └─ logging/
│     ├─ __init__.py
│     └─ logger.py
├─ examples/
│  ├─ bootstrap_python_example.py
│  ├─ datetime_python_example.py
│  ├─ files_python_example.py
│  ├─ logging_python_example.py
│  ├─ oracle_python_example.py
│  ├─ postgres_python_example.py
│  ├─ csv_to_postgres_example.py
│  └─ oracle_notebook_example.ipynb
└─ tests/
```

## 설치

### 1. editable 설치

```bash
pip install -e .
```

### 2. 필요 패키지 직접 설치

```bash
pip install pandas oracledb psycopg2-binary sqlalchemy jupyterlab
```

## Oracle 공통 유틸

Oracle 접속 공통 코드는 `common_utils/db/oracle.py`에 둡니다.

### 설정 파일 예시

`config/oracle.example.ini`

```ini
[oracle]
host = 127.0.0.1
port = 1521
service_name = XEPDB1
username = your_username
password = your_password
use_thick_mode = false
client_lib_dir =
encoding = UTF-8
```

- 기본 동작은 `python-oracledb` Thin mode입니다.
- Oracle Client가 꼭 필요한 환경에서만 `use_thick_mode = true`와 `client_lib_dir`를 설정합니다.

## PostgreSQL 공통 유틸

PostgreSQL 접속 공통 코드는 `common_utils/db/postgres.py`에 둡니다. 
### 설정 파일 예시
실제 환경에 맞게 수정한 뒤 실행해야 합니다.

`config/postgres.example.ini`

```ini
[database]
db_type = postgresql
host = localhost
port = 5432
user = your_username
password = your_password
database = postgres
```

### 사용 예시

```python
from pathlib import Path
from common_utils.db.postgres import DBToDF, fetch_dataframe

config_path = Path("config/postgres.ini")

# 단발성 쿼리
df = fetch_dataframe(sql="SELECT 1 AS ok", ini_path=config_path)
print(df)

# 반복 쿼리 (엔진 재사용)
with DBToDF(config_path) as db:
    df = db.query(
        "SELECT * FROM analysis.weather_observation_test "
        "WHERE date BETWEEN :start_date AND :end_date LIMIT 20",
        params={"start_date": "2025-04-15", "end_date": "2025-05-16"},
    )
    print(df.head())
```

## CSV → PostgreSQL 적재

CSV 파일을 PostgreSQL 테이블로 트랜잭션으로 적재합니다.   
접속 정보는 `postgres.ini`의 `[database]` 섹션, CSV 경로는 같은 ini의 `[csv]` 섹션에서 읽습니다.  
ini 파일은 실제 환경에 맞게 수정한 뒤 실행해야 합니다.

```ini
[database]
db_type = postgresql
host = localhost
port = 5432
user = your_username
password = your_password
database = postgres
schema = analysis
table_name = weather_observation_test

[csv]
file_path = /path/to/csv/dir
file_name = sample.csv
encoding = utf-8
```

```python
from common_utils.csv_io.to_postgres import CsvToPostgres

CsvToPostgres(config_path="config/postgres.ini").run()
```

- 테이블이 없으면 첫 청크에서 스키마 추론으로 생성, 이후는 append 모드로 적재합니다.
- `with engine.begin()` 트랜잭션으로 묶여 있어 예외 시 자동 롤백됩니다.

## Python 사용 예시

```python
from pathlib import Path
from common_utils.db.oracle import get_connection, fetch_dataframe

config_path = Path("config/oracle.ini")

with get_connection(config_path) as connection:
    with connection.cursor() as cursor:
        cursor.execute("SELECT 'oracle connected' AS status FROM dual")
        print(cursor.fetchone())

sql = "SELECT owner, table_name FROM all_tables WHERE ROWNUM <= 10"
df = fetch_dataframe(sql=sql, ini_path=config_path)
print(df.head())
```

## JupyterLab 사용 예시

### 1. 프로젝트 루트 경로 추가

```python
from pathlib import Path
import sys

PROJECT_ROOT = Path(r"D:/100_onycom/python-common-utils")

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
```

### 2. 공통 유틸 사용

```python
from common_utils.db.oracle import fetch_dataframe
from common_utils.dates.datetime_utils import now_local, format_datetime

config_path = Path("config/oracle.ini")

print("current_time =", format_datetime(now_local()))

df = fetch_dataframe(
    sql="SELECT sysdate AS current_time FROM dual",
    ini_path=config_path,
)
df.head()
```

## 모듈 설명

### bootstrap/
- 프로젝트 루트 탐색과 import 경로 초기화 helper

### db/
- Oracle, PostgreSQL DB 연결과 조회 보조 유틸

### csv_io/
- CSV 파일을 DB 테이블로 적재 (PostgreSQL 지원)

### files/
- 경로 처리, 디렉터리 생성, 텍스트 저장

### dates/
- 날짜 포맷, 문자열 파싱, 현재 시각 처리

### logging/
- 공통 logger 생성, 콘솔/파일 출력 포맷 통일

## 테스트 예시

```bash
pytest -q
```