from __future__ import annotations

from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional
from sqlalchemy import text

try:
    import oracledb
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "oracledb package is required. Install it with pip install oracledb."
    ) from exc

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

try:
    from sqlalchemy import create_engine
except ImportError:  # pragma: no cover
    create_engine = None


@dataclass(frozen=True)
class OracleConfig:
    host: str
    port: int
    service_name: str
    username: str
    password: str
    client_lib_dir: Optional[str] = None
    encoding: str = "UTF-8"
    use_thick_mode: bool = False

    @property
    def dsn(self) -> str:
        return oracledb.makedsn(self.host, self.port, service_name=self.service_name)


def load_oracle_config(
    ini_path: str | Path,
    section: str,
) -> OracleConfig:
    config_path = Path(ini_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Oracle config file not found: {config_path}")

    parser = ConfigParser()
    parser.read(config_path, encoding="utf-8")

    if not parser.has_section(section):
        raise KeyError(f"Section '{section}' not found in {config_path}")

    cfg = parser[section]
    missing_keys = [
        key
        for key in ("host", "port", "service_name", "username", "password")
        if not cfg.get(key)
    ]
    if missing_keys:
        raise ValueError(
            f"Missing required keys in section '{section}': {', '.join(missing_keys)}"
        )

    print(cfg["host"].strip(), cfg["port"])

    return OracleConfig(
        host=cfg["host"].strip(),
        port=int(cfg["port"]),
        service_name=cfg["service_name"].strip(),
        username=cfg["username"].strip(),
        password=cfg["password"],
        client_lib_dir=cfg.get("client_lib_dir", fallback="").strip() or None,
        encoding=cfg.get("encoding", fallback="UTF-8").strip() or "UTF-8",
        use_thick_mode=cfg.getboolean("use_thick_mode", fallback=False),
    )


def init_oracle_client_if_needed(client_lib_dir: Optional[str], use_thick_mode: bool) -> None:
    if not use_thick_mode:
        return

    if not client_lib_dir:
        raise ValueError(
            "use_thick_mode is true but client_lib_dir is empty. Set client_lib_dir in oracle.ini."
        )

    try:
        oracledb.init_oracle_client(lib_dir=client_lib_dir)
    except Exception as exc:  # pragma: no cover
        message = str(exc)
        already_initialized = "Oracle Client library has already been initialized" in message
        if not already_initialized:
            raise


def get_connection(
    ini_path: str | Path,
    section: str,
    **connect_kwargs: Any,
) -> oracledb.Connection:
    oracle_config = load_oracle_config(ini_path=ini_path, section=section)
    init_oracle_client_if_needed(
        oracle_config.client_lib_dir,
        oracle_config.use_thick_mode,
    )

    return oracledb.connect(
        user=oracle_config.username,
        password=oracle_config.password,
        dsn=oracle_config.dsn,
        **connect_kwargs,
    )


def get_sqlalchemy_engine(
    ini_path: str | Path,
    section: str,
    **connect_kwargs: Any,
):
    if create_engine is None:
        raise ImportError(
            "sqlalchemy package is required for SQLAlchemy engine support. "
            "Install it with pip install sqlalchemy."
        )

    oracle_config = load_oracle_config(ini_path=ini_path, section=section)
    init_oracle_client_if_needed(
        oracle_config.client_lib_dir,
        oracle_config.use_thick_mode,
    )

    def creator() -> oracledb.Connection:
        return oracledb.connect(
            user=oracle_config.username,
            password=oracle_config.password,
            dsn=oracle_config.dsn,
            **connect_kwargs,
        )

    # pandas.read_sql prefers a SQLAlchemy-supported connection type.
    return create_engine("oracle+oracledb://", creator=creator)

def fetch_dataframe(
    sql: str,
    ini_path: str | Path,
    ini_section: str,
    params: Optional[dict[str, Any]] = None,
):
    if pd is None:
        raise ImportError(
            "pandas package is required for fetch_dataframe. Install it with pip install pandas."
        )

    engine = get_sqlalchemy_engine(ini_path=ini_path, section=ini_section)
    try:
        with engine.connect() as connection:
            pds = pd.read_sql(sql, con=connection, params=params)
            return pd.DataFrame(pds)
    finally:
        engine.dispose()

def insert_dataframe(
        df,
        table,
        ini_path,
        ini_section,
        *,
        schema=None,
        if_exists="append",
        chunksize=1000
):
    full_name = f"{schema}.{table}" if schema else table
    engine = get_sqlalchemy_engine(ini_path=ini_path, section=ini_section)
    try:
        with engine.begin() as conn:
            df.to_sql(
                name=table,
                con=conn,
                schema=schema,
                if_exists=if_exists,
                index=False,
                chunksize=chunksize,
            )
        print(f"[insert_dataframe] 성공: {full_name} 에 {len(df):,} 행 적재 완료")
    except Exception as e:
        print(f"[insert_dataframe] 실패: {full_name} - {type(e).__name__}: {e}")
        raise
    finally:
        engine.dispose()


## radar_ai_event 테이블에 단건 입력
def insert_radar_ai_event(
        *,
        region: str,
        gu_code: int | None,
        gu_name: str,
        latitude: float,
        longitude: float,
        rain_probability: float,
        src_img_start_tm: str,
        src_img_end_tm: str,
        ai_result_img_path: str,
        ai_req_dt,  # datetime
        ai_res_dt,  # datetime
        h3_id: str,
        model_version: str,
        ini_path,
        ini_section: str,
        schema: str,
):
    """
    TB_RADAR_AI_EVENT 테이블에 추론 결과 1건 적재.
    EVENT_ID는 함수 안에서 시퀀스(SEQ_TB_RADAR_AI_EVENT)로 자동 채움.
    CREATED_AT, UPDATED_AT은 DB DEFAULT(SYSDATE)로 자동.
    """
    if pd is None:
        raise ImportError("pandas package is required.")

    TABLE_NAME = "TB_RADAR_AI_EVENT_TEST"
    SEQ_NAME = "SEQ_TB_RADAR_AI_EVENT_TEST"

    engine = get_sqlalchemy_engine(ini_path=ini_path, section=ini_section)
    full_name = f"{schema}.{TABLE_NAME}"

    try:
        with engine.begin() as conn:
            # 1. NEXTVAL로 EVENT_ID 조회
            seq_df = pd.read_sql(
                text(f"SELECT {SEQ_NAME}.NEXTVAL AS NEXT_ID FROM dual"),
                conn,
            )
            event_id = int(seq_df.iloc[0, 0])

            # 2. INSERT DataFrame 구성
            df = pd.DataFrame([{
                "EVENT_ID": event_id,
                "REGION": region,
                "GU_CODE": gu_code,
                "GU_NAME": gu_name,
                "LATITUDE": latitude,
                "LONGITUDE": longitude,
                "RAIN_PROBABILITY": rain_probability,
                "SRC_IMG_START_TM": src_img_start_tm,
                "SRC_IMG_END_TM": src_img_end_tm,
                "AI_RESULT_IMG_PATH": ai_result_img_path,
                "AI_REQ_DT": ai_req_dt,
                "AI_RES_DT": ai_res_dt,
                "H3_ID": h3_id,
                "MODEL_VERSION": model_version,
            }])

            # 3. INSERT
            df.to_sql(
                name=TABLE_NAME,
                con=conn,
                schema=schema,
                if_exists="append",
                index=False,
                # dtype={
                #     "LATITUDE": Numeric(9, 6),
                #     "LONGITUDE": Numeric(9, 6),
                #     "RAIN_PROBABILITY": Numeric(5, 2),
                # },
            )

        print(f"[insert_radar_ai_event] 성공: {full_name} event_id={event_id}")

    except Exception as e:
        print(f"[insert_radar_ai_event] 실패: {full_name} - {type(e).__name__}: {e}")
        raise
    finally:
        engine.dispose()


def insert_radar_ai_events_bulk(
        events: list[dict],
        ini_path,
        ini_section: str,
        schema: str,
        chunksize: int = 1000,
) -> list[int]:
    """
    ----------
    events : 적재할 행들의 dict 리스트
        각 dict는 EVENT_ID 외의 컬럼들을 키로 가짐
        예: [{"REGION": "경기서남", "GU_NAME": "...", "LATITUDE": ..., ...}, ...]
    ini_path : config.ini 경로
    ini_section : DB 섹션명 (기본 "oracle_dev")
    schema : Oracle 스키마 (기본 "RAIN")
    chunksize : INSERT 청크 단위 (기본 1000)

    Returns
    -------
    list[int] : 적재된 행들의 EVENT_ID 리스트 (순서대로)
    """

    TABLE_NAME = "TB_RADAR_AI_EVENT"
    SEQ_NAME = "SEQ_TB_RADAR_AI_EVENT"

    if pd is None:
        raise ImportError("pandas package is required.")

    if not events:
        print("[insert_radar_ai_events_bulk] 빈 리스트, 건너뜀")
        return []

    n = len(events)
    full_name = f"{schema}.{TABLE_NAME}"
    engine = get_sqlalchemy_engine(ini_path=ini_path, section=ini_section)

    try:
        with engine.begin() as conn:
            # 1. NEXTVAL 한 번에 N개 조회
            seq_df = pd.read_sql(
                text(
                    f"SELECT {SEQ_NAME}.NEXTVAL AS NEXT_ID "
                    "FROM dual CONNECT BY ROWNUM <= :n"
                ),
                conn,
                params={"n": n},
            )
            #event_ids = seq_df["NEXT_ID"].astype(int).tolist()
            event_ids = seq_df.iloc[:, 0].astype(int).tolist()

            # 2. DataFrame 구성 (EVENT_ID 자동 채움)
            df = pd.DataFrame(events)
            df["EVENT_ID"] = event_ids

            # 3. 트랜잭션 안에서 청크 단위 INSERT
            df.to_sql(
                name=TABLE_NAME,
                con=conn,
                schema=schema,
                if_exists="append",
                index=False,
                chunksize=chunksize,
            )

        print(f"[insert_radar_ai_events_bulk] 성공: {full_name} {n:,}건 적재")
        return event_ids

    except Exception as e:
        print(f"[insert_radar_ai_events_bulk] 실패: {full_name} - {type(e).__name__}: {e}")
        raise
    finally:
        engine.dispose()
        

def execute(
    sql: str,
    ini_path: str | Path,
    ini_section: str,
    params: Optional[dict[str, Any] | list[dict[str, Any]]] = None,
) -> int:
    """
    임의의 SQL(DDL/DML/PL-SQL 블록 등)을 실행하고 영향받은 행 수를 반환.
    - params가 dict 이면 단건 실행
    - params가 list[dict] 이면 executemany 동작
    - 트랜잭션: with engine.begin() 블록이 정상 종료되면 자동 COMMIT, 예외 시 ROLLBACK
    """
    if text is None:
        raise ImportError(
            "sqlalchemy package is required for execute. "
            "Install it with pip install sqlalchemy."
        )

    engine = get_sqlalchemy_engine(ini_path=ini_path, section=ini_section)
    try:
        with engine.begin() as conn:
            if params is None:
                result = conn.execute(text(sql))
            else:
                result = conn.execute(text(sql), params)
            return result.rowcount
    except Exception as e:
        print(f"[execute] 실패: {type(e).__name__}: {e}")
        raise
    finally:
        engine.dispose()


# oracle.execute(
#       "UPDATE TB_RADAR_AI_EVENT SET GU_NAME = :name WHERE EVENT_ID = :id",
#       ini_path, "oracle_dev",
#       params={"name": "강남구", "id": 1001},
#   )