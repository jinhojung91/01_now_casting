from __future__ import annotations

from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

try:
    import pandas as pd
except ImportError:  # pragma: no cover
    pd = None

try:
    from sqlalchemy import create_engine, text
except ImportError:  # pragma: no cover
    create_engine = None
    text = None


@dataclass(frozen=True)
class PostgresConfig:
    host: str
    port: int
    username: str
    password: str
    database: str

    @property
    def url(self) -> str:
        return (
            f"postgresql+psycopg2://"
            f"{self.username}:{self.password}@{self.host}:{self.port}/{self.database}"
        )


def load_postgres_config(
    ini_path: str | Path,
    ini_section: str,
) -> PostgresConfig:
    config_path = Path(ini_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Postgres config file not found: {config_path}")

    parser = ConfigParser()
    parser.read(config_path, encoding="utf-8")

    if not parser.has_section(ini_section):
        raise KeyError(f"Section '{ini_section}' not found in {config_path}")

    cfg = parser[ini_section]
    missing_keys = [
        key
        for key in ("host", "port", "username", "password", "database")
        if not cfg.get(key)
    ]
    if missing_keys:
        raise ValueError(
            f"Missing required keys in section '{ini_section}': {', '.join(missing_keys)}"
        )

    db_type = cfg.get("db_type", "").strip().lower()
    if db_type and db_type != "postgresql":
        raise ValueError(
            f"db_type='{db_type}' is not supported by postgres module."
        )

    return PostgresConfig(
        host=cfg["host"].strip(),
        port=int(cfg["port"]),
        username=cfg["username"].strip(),
        password=cfg["password"],
        database=cfg["database"].strip(),
    )


def get_sqlalchemy_engine(
    ini_path: str | Path,
    ini_section: str,
    **engine_kwargs: Any,
):
    if create_engine is None:
        raise ImportError(
            "sqlalchemy package is required for SQLAlchemy engine support. "
            "Install it with pip install sqlalchemy."
        )

    cfg = load_postgres_config(ini_path=ini_path, ini_section=ini_section)
    return create_engine(cfg.url, hide_parameters=True, **engine_kwargs)


def fetch_dataframe(
    sql: str,
    ini_path: str | Path,
    ini_section: str = "database",
    params: Optional[dict[str, Any]] = None,
):
    if pd is None:
        raise ImportError(
            "pandas package is required for fetch_dataframe. Install it with pip install pandas."
        )

    engine = get_sqlalchemy_engine(ini_path=ini_path, ini_section=ini_section)
    try:
        statement = text(sql) if params is not None else sql
        with engine.connect() as connection:
            pds = pd.read_sql(
                statement,
                con=connection,
                params=params,
            )
            return pd.DataFrame(pds)
    finally:
        engine.dispose()


def insert_dataframe(
        df,
        table: str,
        ini_path: str | Path,
        ini_section: str = "database",
        schema: str | None = None,
        if_exists: str = "append",  # "append" / "replace" / "fail"
        chunksize: int | None = 1000,
):
    if pd is None:
        raise ImportError("pandas package is required.")

    full_name = f"{schema}.{table}" if schema else table
    engine = get_sqlalchemy_engine(ini_path=ini_path, ini_section=ini_section)
    try:
        # 트랜잭션으로 묶기
        # - with 블록이 정상 종료되면 자동 COMMIT
        # - 블록 안에서 예외 발생 시 자동 ROLLBACK 후 예외 재전파
        with engine.begin() as conn:
            df.to_sql(
                name=table,
                con=conn,                 # engine 대신 트랜잭션 connection 사용
                schema=schema,
                if_exists=if_exists,
                index=False,
                chunksize=chunksize,
            )
        # with 블록을 정상적으로 빠져나오면 이 시점에 COMMIT 끝난 상태
        print(f"[insert_dataframe] 성공: {full_name} 에 {len(df):,} 행 적재 완료")
    except Exception as e:
        # engine.begin() 이 이미 ROLLBACK 을 수행한 상태로 예외가 올라온 것
        print(f"[insert_dataframe] 실패: {full_name} - {type(e).__name__}: {e}")
        raise
    finally:
        engine.dispose()



def execute(
    sql: str,
    ini_path: str | Path,
    ini_section: str = "database",
    params: Optional[dict[str, Any] | list[dict[str, Any]]] = None,
) -> int:
    """
    임의의 SQL(DDL/DML/프로시저 호출 등)을 실행하고 영향받은 행 수를 반환.
    - params가 dict 이면 단건 실행
    - params가 list[dict] 이면 executemany 동작
    - 트랜잭션: with engine.begin() 블록이 정상 종료되면 자동 COMMIT, 예외 시 ROLLBACK
    """
    if text is None:
        raise ImportError(
            "sqlalchemy package is required for execute. "
            "Install it with pip install sqlalchemy."
        )

    engine = get_sqlalchemy_engine(ini_path=ini_path, ini_section=ini_section)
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


  # DDL
  # postgres.execute("TRUNCATE TABLE staging.tb_event", ini_path, "database")
  