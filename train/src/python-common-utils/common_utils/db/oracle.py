from __future__ import annotations

from configparser import ConfigParser
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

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
    section: str = "oracle",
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
    section: str = "oracle",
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
    section: str = "oracle",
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
    section: str = "oracle",
    params: Optional[dict[str, Any]] = None,
):
    if pd is None:
        raise ImportError(
            "pandas package is required for fetch_dataframe. Install it with pip install pandas."
        )

    engine = get_sqlalchemy_engine(ini_path=ini_path, section=section)
    try:
        with engine.connect() as connection:
            return pd.read_sql(sql, con=connection, params=params)
    finally:
        engine.dispose()
