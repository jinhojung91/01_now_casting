import csv
from datetime import datetime
from pathlib import Path

from psycopg2.extras import execute_values
from sqlalchemy import inspect, text

from util.db.postgres import get_sqlalchemy_engine



def log_d(*args, sep=" "):
    now = datetime.now()
    time_str = now.strftime("%H:%M:%S") + f":{now.microsecond // 1000:03d}"
    msg = sep.join(str(a) for a in args)
    print(f"[{time_str}] {msg}")

NULL_TOKENS = {"", "NA", "N/A", "NAN", "NULL", "NONE"}

def clean_row(row):
    new_row = {}
    for k, v in row.items():
        if v == "":
            new_row[k.lower()] = None
        elif isinstance(v, str) and v.strip().upper() in NULL_TOKENS:
            new_row[k.lower()] = None
        else:
            new_row[k.lower()] = v
    return new_row


def _preflight_check(engine, full_path, encoding, table_name, schema, full_name):
    # 적재 시작 전 사전 점검

    inspector = inspect(engine)

    # 1. 테이블 존재 체크
    if not inspector.has_table(table_name, schema=schema):
        raise Exception(
            f"[{full_name}] 테이블이 없습니다. 먼저 CREATE TABLE 해주세요."
        )

    log_d(f"[{full_name}] 테이블 존재 확인. append 모드로 진행합니다.")

    # 2. 현재 행 수 (모니터링용)
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) FROM {full_name}"))
        count = result.scalar()
    log_d(f"[{full_name}] 현재 행 수: {count:,}")

    # 3. CSV 헤더 vs 테이블 컬럼 매핑 검증
    with open(full_path, encoding=encoding) as f:
        header_line = f.readline().rstrip("\r\n")
    csv_cols = {c.strip().lower() for c in header_line.split(",")}

    # 헤더 인코딩 체크
    if "\ufffd" in header_line:
        raise ValueError(
            f"CSV 헤더에 깨진 문자(U+FFFD)가 보입니다. "
            f"encoding={encoding!r} 설정이 실제 파일 인코딩과 다를 수 있습니다."
        )

    db_cols = {c["name"].lower() for c in inspector.get_columns(table_name, schema=schema)}

    missing_in_db = csv_cols - db_cols
    missing_in_csv = db_cols - csv_cols

    if missing_in_db:
        raise ValueError(
            f"CSV 에 있지만 테이블에 없는 컬럼: {sorted(missing_in_db)}"
        )
    if missing_in_csv:
        raise ValueError(
            f"테이블에만 있고 CSV 에 없는 컬럼: {sorted(missing_in_csv)}"
        )



def _executemany_insert(conn, full_name, batch):
    columns = batch[0].keys()
    col_str = ", ".join(columns)
    val_str = ", ".join([f":{c}" for c in columns])

    query = text(f"""
        INSERT INTO {full_name}
        ({col_str})
        VALUES ({val_str})
    """)

    conn.execute(query, batch)

def _bulk_insert(conn, full_name, batch):
    """psycopg2 execute_values 로 batch 를 단일 multi-value INSERT 로 전송."""
    columns = list(batch[0].keys())
    col_str = ", ".join(columns)

    # %s 는 execute_values 가 (a,b,c),(d,e,f),... 로 치환하는 플레이스홀더
    sql = f"INSERT INTO {full_name} ({col_str}) VALUES %s"

    # dict 리스트 → 컬럼 순서대로 tuple 리스트
    values = [tuple(row[c] for c in columns) for row in batch]

    # SQLAlchemy connection 에서 raw psycopg2 cursor 꺼내기
    # (engine.begin() 트랜잭션 안에 그대로 묶임)
    raw_cursor = conn.connection.cursor()

    execute_values(raw_cursor, sql, values, page_size=len(batch))


class CsvToPostgres:
    def __init__(self,
                 ini_path: str | Path,
                 ini_section: str,
                 schema: str,
                 table: str,
                 csv_file_path: str,
                 csv_encoding: str = "utf-8",
            ):

        self.ini_path = ini_path
        self.ini_section = ini_section
        self.schema = schema
        self.table_name = table
        self.csv_file_path = csv_file_path
        self.csv_encoding = csv_encoding

        # 한번에 DB 보낼 행수
        self.write_chunk = 1000
        self.engine = None

    def connect_db(self):
        self.engine = get_sqlalchemy_engine(self.ini_path, ini_section=self.ini_section)
        print("DB 엔진 생성 완료: postgresql")

    def load_csv_to_db(self):
        # csv 파일
        full_path = self.csv_file_path
        encoding = self.csv_encoding

        # DB 설정
        table_name = self.table_name
        schema = self.schema.strip() or None

        full_name = f"{schema}.{table_name}" if schema else table_name
        log_d("table full_name:", full_name)

        # 컬럼 매핑 검증
        _preflight_check(self.engine, full_path, encoding, table_name, schema, full_name)

        log_d("CSV 읽기 시작:", full_path)


        with self.engine.begin() as conn:
            total = 0

            with open(full_path, encoding=encoding) as f:
                reader = csv.DictReader(f)

                batch = []

                for row in reader:
                    # 컬럼 소문자 처리
                    row = clean_row(row)
                    batch.append(row)

                    if len(batch) >= self.write_chunk:
                        # INSERT (둘 중 선택)
                        # _executemany_insert(conn, full_name, batch) #INSERT
                        _bulk_insert(conn, full_name, batch) #INSERT(bulk)

                        total += len(batch)
                        if total%50000 == 0:
                            print("진행:", total, "행 처리됨 (미커밋)")

                        batch = []

                # 마지막 남은 데이터 처리
                if batch:
                    #INSERT (둘 중 선택)
                    #_executemany_insert(conn, full_name, batch) #INSERT
                    _bulk_insert(conn, full_name, batch) #INSERT(bulk)

                    total += len(batch)
                    print("진행:", total, "행 처리됨 (미커밋)")

        log_d("COMMIT 완료")

    def run(self):
        self.connect_db()
        try:
            self.load_csv_to_db()
        except Exception as e:
            print("에러 발생으로 롤백됨:", e)
            raise
        finally:
            self.close()

    def close(self):
        if self.engine is not None:
            self.engine.dispose()
            print("DB 엔진 종료")
import csv
from datetime import datetime
from pathlib import Path

from psycopg2.extras import execute_values
from sqlalchemy import inspect, text

from util.db.postgres import get_sqlalchemy_engine



def log_d(*args, sep=" "):
    now = datetime.now()
    time_str = now.strftime("%H:%M:%S") + f":{now.microsecond // 1000:03d}"
    msg = sep.join(str(a) for a in args)
    print(f"[{time_str}] {msg}")

NULL_TOKENS = {"", "NA", "N/A", "NAN", "NULL", "NONE"}

def clean_row(row):
    new_row = {}
    for k, v in row.items():
        if v == "":
            new_row[k.lower()] = None
        elif isinstance(v, str) and v.strip().upper() in NULL_TOKENS:
            new_row[k.lower()] = None
        else:
            new_row[k.lower()] = v
    return new_row


def _preflight_check(engine, full_path, encoding, table_name, schema, full_name):
    # 적재 시작 전 사전 점검

    inspector = inspect(engine)

    # 1. 테이블 존재 체크
    if not inspector.has_table(table_name, schema=schema):
        raise Exception(
            f"[{full_name}] 테이블이 없습니다. 먼저 CREATE TABLE 해주세요."
        )

    log_d(f"[{full_name}] 테이블 존재 확인. append 모드로 진행합니다.")

    # 2. 현재 행 수 (모니터링용)
    with engine.connect() as conn:
        result = conn.execute(text(f"SELECT COUNT(*) FROM {full_name}"))
        count = result.scalar()
    log_d(f"[{full_name}] 현재 행 수: {count:,}")

    # 3. CSV 헤더 vs 테이블 컬럼 매핑 검증
    with open(full_path, encoding=encoding) as f:
        header_line = f.readline().rstrip("\r\n")
    csv_cols = {c.strip().lower() for c in header_line.split(",")}

    # 헤더 인코딩 체크
    if "\ufffd" in header_line:
        raise ValueError(
            f"CSV 헤더에 깨진 문자(U+FFFD)가 보입니다. "
            f"encoding={encoding!r} 설정이 실제 파일 인코딩과 다를 수 있습니다."
        )

    db_cols = {c["name"].lower() for c in inspector.get_columns(table_name, schema=schema)}

    missing_in_db = csv_cols - db_cols
    missing_in_csv = db_cols - csv_cols

    if missing_in_db:
        raise ValueError(
            f"CSV 에 있지만 테이블에 없는 컬럼: {sorted(missing_in_db)}"
        )
    if missing_in_csv:
        raise ValueError(
            f"테이블에만 있고 CSV 에 없는 컬럼: {sorted(missing_in_csv)}"
        )



def _executemany_insert(conn, full_name, batch):
    columns = batch[0].keys()
    col_str = ", ".join(columns)
    val_str = ", ".join([f":{c}" for c in columns])

    query = text(f"""
        INSERT INTO {full_name}
        ({col_str})
        VALUES ({val_str})
    """)

    conn.execute(query, batch)

def _bulk_insert(conn, full_name, batch):
    """psycopg2 execute_values 로 batch 를 단일 multi-value INSERT 로 전송."""
    columns = list(batch[0].keys())
    col_str = ", ".join(columns)

    # %s 는 execute_values 가 (a,b,c),(d,e,f),... 로 치환하는 플레이스홀더
    sql = f"INSERT INTO {full_name} ({col_str}) VALUES %s"

    # dict 리스트 → 컬럼 순서대로 tuple 리스트
    values = [tuple(row[c] for c in columns) for row in batch]

    # SQLAlchemy connection 에서 raw psycopg2 cursor 꺼내기
    # (engine.begin() 트랜잭션 안에 그대로 묶임)
    raw_cursor = conn.connection.cursor()

    execute_values(raw_cursor, sql, values, page_size=len(batch))


class CsvToPostgres:
    def __init__(self,
                 ini_path: str | Path,
                 ini_section: str,
                 schema: str,
                 table: str,
                 csv_file_path: str,
                 csv_encoding: str = "utf-8",
            ):

        self.ini_path = ini_path
        self.ini_section = ini_section
        self.schema = schema
        self.table_name = table
        self.csv_file_path = csv_file_path
        self.csv_encoding = csv_encoding

        # 한번에 DB 보낼 행수
        self.write_chunk = 1000
        self.engine = None

    def connect_db(self):
        self.engine = get_sqlalchemy_engine(self.ini_path, ini_section=self.ini_section)
        print("DB 엔진 생성 완료: postgresql")

    def load_csv_to_db(self):
        # csv 파일
        full_path = self.csv_file_path
        encoding = self.csv_encoding

        # DB 설정
        table_name = self.table_name
        schema = self.schema.strip() or None

        full_name = f"{schema}.{table_name}" if schema else table_name
        log_d("table full_name:", full_name)

        # 컬럼 매핑 검증
        _preflight_check(self.engine, full_path, encoding, table_name, schema, full_name)

        log_d("CSV 읽기 시작:", full_path)


        with self.engine.begin() as conn:
            total = 0

            with open(full_path, encoding=encoding) as f:
                reader = csv.DictReader(f)

                batch = []

                for row in reader:
                    # 컬럼 소문자 처리
                    row = clean_row(row)
                    batch.append(row)

                    if len(batch) >= self.write_chunk:
                        # INSERT (둘 중 선택)
                        # _executemany_insert(conn, full_name, batch) #INSERT
                        _bulk_insert(conn, full_name, batch) #INSERT(bulk)

                        total += len(batch)
                        if total%50000 == 0:
                            print("진행:", total, "행 처리됨 (미커밋)")

                        batch = []

                # 마지막 남은 데이터 처리
                if batch:
                    #INSERT (둘 중 선택)
                    #_executemany_insert(conn, full_name, batch) #INSERT
                    _bulk_insert(conn, full_name, batch) #INSERT(bulk)

                    total += len(batch)
                    print("진행:", total, "행 처리됨 (미커밋)")

        log_d("COMMIT 완료")

    def run(self):
        self.connect_db()
        try:
            self.load_csv_to_db()
        except Exception as e:
            print("에러 발생으로 롤백됨:", e)
            raise
        finally:
            self.close()

    def close(self):
        if self.engine is not None:
            self.engine.dispose()
            print("DB 엔진 종료")
