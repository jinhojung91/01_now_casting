try:
    from common_utils.db.oracle import (
        OracleConfig,
        fetch_dataframe,
        get_connection,
        get_sqlalchemy_engine,
        init_oracle_client_if_needed,
        load_oracle_config,
    )
except ImportError:
    pass
    
__all__ = [
    "OracleConfig",
    "fetch_dataframe",
    "get_connection",
    "get_sqlalchemy_engine",
    "init_oracle_client_if_needed",
    "load_oracle_config",
]

# ── Postgres 모듈 추가 ──
# 이름 충돌(fetch_dataframe, get_sqlalchemy_engine)을 피하기 위해
# postgres 기능은 서브모듈 경로로 접근하도록 권장합니다.
#   예) from common_utils.db.postgres import fetch_dataframe, DBToDF
from common_utils.db import postgres
from common_utils.db.postgres import (
    DBToDF,
    PostgresConfig,
    load_postgres_config,
)

__all__ += [
    "postgres",
    "DBToDF",
    "PostgresConfig",
    "load_postgres_config",
]
