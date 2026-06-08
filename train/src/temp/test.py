import os
import sys
import h3
import numpy as np
import pandas as pd
from tqdm import tqdm

# =========================================================
# 프로젝트 루트 추가
# =========================================================

sys.path.append(
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "..")
    )
)

# =========================================================
# import
# =========================================================

import onycom.config as config

from onycom.utils import (
    mapper,
    load_npy_rain_map
)

# =========================================================
# 1. AWS 데이터 불러오기
# =========================================================

csv_path = (
    "C:/Users/onycom/ankus_user_workspace/"
    "01_now_casting/train/src/data/AWS/TB_RAIN_25.csv"
)

df = pd.read_csv(csv_path, encoding='cp949')

df['time_5min'] = pd.to_datetime(df['time_5min'])

print(df.head())

# =========================================================
# 2. 특정 날짜만 선택
# =========================================================

target_date = "2025-05-15"

df_day = df[
    df['time_5min'].dt.strftime('%Y-%m-%d') == target_date
].copy()

print("선택된 데이터 개수 :", len(df_day))

# =========================================================
# 3. 레이더 ↔ AWS 매칭
# =========================================================

rows = []

times = sorted(df_day['time_5min'].unique())

for t in tqdm(times):

    t = pd.Timestamp(t)

    # -----------------------------------------------------
    # 해당 시각 레이더 로드
    # -----------------------------------------------------

    rain = load_npy_rain_map(t)

    if rain is None:
        print(f"[SKIP] 레이더 없음 : {t}")
        continue

    # -----------------------------------------------------
    # 해당 시각 AWS만 선택
    # -----------------------------------------------------

    df_t = df_day[
        df_day['time_5min'] == t
    ]

    # -----------------------------------------------------
    # 관측소 반복
    # -----------------------------------------------------

    for _, row in df_t.iterrows():

        h_val = row['h3_7']

        # h3 없는 경우 skip
        if pd.isna(h_val):
            continue

        # -------------------------------------------------
        # h3 -> 문자열
        # -------------------------------------------------

        h_str = (
            h3.int_to_str(h_val)
            if isinstance(h_val, (int, np.integer))
            else str(h_val)
        )

        # -------------------------------------------------
        # h3 -> lat/lon
        # -------------------------------------------------

        try:
            lat, lon = h3.cell_to_latlng(h_str)

        except AttributeError:
            lat, lon = h3.h3_to_geo(h_str)

        # -------------------------------------------------
        # lat/lon -> radar pixel
        # -------------------------------------------------

        px, py = mapper.lonlat_to_pixel(lon, lat)

        # -------------------------------------------------
        # radar 범위 체크
        # -------------------------------------------------

        if (
            0 <= py < rain.shape[0]
            and
            0 <= px < rain.shape[1]
        ):

            radar_val = rain[py, px]

        else:
            radar_val = np.nan

        # -------------------------------------------------
        # 저장
        # -------------------------------------------------

        rows.append({

            "time": t,

            "obs_id": row['obs_id'],

            "h3": h_str,

            "lat": lat,
            "lon": lon,

            "pixel_x": px,
            "pixel_y": py,

            "aws_rain": row['RN_15M'],

            "radar_rain": radar_val
        })

# =========================================================
# 4. DataFrame 생성
# =========================================================

df_match = pd.DataFrame(rows)

print(df_match.head())

print(df_match.shape)

# =========================================================
# 5. 저장
# =========================================================

save_path = (
    "./src/temp/radar_aws_match_20250515.csv"
)

df_match.to_csv(
    save_path,
    index=False
)

print(f"\n저장 완료 : {save_path}")