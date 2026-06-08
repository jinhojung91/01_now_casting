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
    user: str
    password: str
    database: str

    @property
    def url(self) -> str:
        return (
            f"postgresql+psycopg2://"
            f"{self.user}:{self.password}@{self.host}:{self.port}/{self.database}"
        )


def load_postgres_config(
    ini_path: str | Path,
    section: str = "database",
) -> PostgresConfig:
    config_path = Path(ini_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Postgres config file not found: {config_path}")

    parser = ConfigParser()
    parser.read(config_path, encoding="utf-8")

    if not parser.has_section(section):
        raise KeyError(f"Section '{section}' not found in {config_path}")

    cfg = parser[section]
    missing_keys = [
        key
        for key in ("host", "port", "user", "password", "database")
        if not cfg.get(key)
    ]
    if missing_keys:
        raise ValueError(
            f"Missing required keys in section '{section}': {', '.join(missing_keys)}"
        )

    db_type = cfg.get("db_type", "").strip().lower()
    if db_type and db_type != "postgresql":
        raise ValueError(
            f"db_type='{db_type}' is not supported by postgres module."
        )

    return PostgresConfig(
        host=cfg["host"].strip(),
        port=int(cfg["port"]),
        user=cfg["user"].strip(),
        password=cfg["password"],
        database=cfg["database"].strip(),
    )


def get_sqlalchemy_engine(
    ini_path: str | Path,
    section: str = "database",
    **engine_kwargs: Any,
):
    if create_engine is None:
        raise ImportError(
            "sqlalchemy package is required for SQLAlchemy engine support. "
            "Install it with pip install sqlalchemy."
        )

    cfg = load_postgres_config(ini_path=ini_path, section=section)
    return create_engine(cfg.url, hide_parameters=True, **engine_kwargs)


def fetch_dataframe(
    sql: str,
    ini_path: str | Path,
    section: str = "database",
    params: Optional[dict[str, Any]] = None,
    chunksize: Optional[int] = None,
):
    if pd is None:
        raise ImportError(
            "pandas package is required for fetch_dataframe. Install it with pip install pandas."
        )

    engine = get_sqlalchemy_engine(ini_path=ini_path, section=section)
    try:
        statement = text(sql) if params is not None else sql
        with engine.connect() as connection:
            return pd.read_sql(
                statement,
                con=connection,
                params=params,
                chunksize=chunksize,
            )
    finally:
        engine.dispose()


class DBToDF:
    """반복 쿼리용 컨텍스트 매니저.

    JupyterLab 등에서 엔진을 한 번 만들고 여러 번 query 를 호출할 때 사용.
    단발성 조회는 fetch_dataframe 을 권장.
    """

    def __init__(
        self,
        ini_path: str | Path,
        section: str = "database",
    ) -> None:
        self.engine = get_sqlalchemy_engine(ini_path=ini_path, section=section)

    def query(
        self,
        sql: str,
        params: Optional[dict[str, Any]] = None,
        chunksize: Optional[int] = None,
    ):
        if pd is None:
            raise ImportError(
                "pandas package is required for DBToDF.query. Install it with pip install pandas."
            )
        statement = text(sql) if params is not None else sql
        return pd.read_sql(
            statement,
            self.engine,
            params=params,
            chunksize=chunksize,
        )

    def close(self) -> None:
        if self.engine is not None:
            self.engine.dispose()

    def __enter__(self) -> "DBToDF":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
