#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
accidents_pipeline.py
=====================
US Accidents（2016-01 ~ 2023-03，原始 7,728,394 行 / 3.06 GB）数据准备一键脚本

依次完成两段工作：
  A. 清洗与划分  01_Raw_Data/*.csv  ->  03_Cleaned_Data.csv
                                       06_Cleaning_Log.csv
                                       _stats.json
  B. 生成文档    04_Data_Dictionary.xlsx（8 个工作表：概览/字段/日志/可用时点/单位/州/城市/州×年份）
                 05_Data_Splitting_Report.docx（3 页）

清洗段做七件事
  1) 统一格式  时间 ISO 化、布尔 1/0、文本去空白、zipcode 字符串、坐标 6 位小数
  2) 统一单位  mi->km、°F->°C、inHg->hPa、mph->km/h、in->mm
  3) 时长标签  duration_min（分钟）+ duration_class（≤15min / 15-60min / 1-3h / >3h / invalid）
  4) 数据清洗  同点同秒去重、>24h 异常时长置空、气象数值越界置空
  5) 可用时点  weather_timestamp 与 start_time 的先后校验、事后字段标注
  6) 时间划分  2016-2020 train / 2021 val / 2022-2023Q1 test，写入 split 列
  7) 日志      《缺失 / 异常 / 重复 / 格式 / 单位 / 派生 / 可用时点》逐条记录

运行环境
  Python 3.12+，依赖 pandas、numpy、openpyxl、python-docx
  在本机使用的解释器（自带这些库）：
    ~/.dsh/dsh-runtimes/dsh-primary-runtime/dependencies/python/bin/python3

用法
  python3 accidents_pipeline.py              # 全流程（清洗约 2 分钟 + 生成文档约 1.5 分钟）
  python3 accidents_pipeline.py --docs-only  # 只重生成 04/05（复用已清洗数据与扫描缓存）

目录约定（脚本会自动定位）
  Data_Preparation/
    01_Raw_Data/  原始 CSV（只读）
    03_Cleaned_Data.csv / 06_Cleaning_Log.csv / _stats.json
    04_Data_Dictionary.xlsx / 05_Data_Splitting_Report.docx
"""
import json
import math
import os
import sys
import time

import numpy as np
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

_HERE = os.path.dirname(os.path.abspath(__file__))
BASE = _HERE if os.path.isdir(os.path.join(_HERE, "01_Raw_Data")) else os.path.join(_HERE, "Data_Preparation")
RAW = os.path.join(BASE, "01_Raw_Data", "US_Accidents_March23.csv")
OUT = os.path.join(BASE, "03_Cleaned_Data.csv")
LOG = os.path.join(BASE, "06_Cleaning_Log.csv")
STATS = os.path.join(BASE, ".stats.json")
CHUNK_ROWS = 300_000
DEDUP_SECONDS = 0          # 去重时间容差(秒)。0 = 只合并「同一秒 + 同坐标」；调大即按该窗口合并（慎用）

# ---------------------------------------------------------------- 字段重命名
RENAME = {
    "ID": "accident_id", "Source": "source", "Severity": "severity",
    "Start_Time": "start_time", "End_Time": "end_time",
    "Start_Lat": "start_lat", "Start_Lng": "start_lng",
    "End_Lat": "end_lat", "End_Lng": "end_lng", "Distance(mi)": "distance_mi",
    "Description": "description", "Street": "street", "City": "city",
    "County": "county", "State": "state", "Zipcode": "zipcode",
    "Country": "country", "Timezone": "timezone", "Airport_Code": "airport_code",
    "Weather_Timestamp": "weather_timestamp",
    "Temperature(F)": "temperature_f", "Wind_Chill(F)": "wind_chill_f",
    "Humidity(%)": "humidity_pct", "Pressure(in)": "pressure_in",
    "Visibility(mi)": "visibility_mi", "Wind_Direction": "wind_direction",
    "Wind_Speed(mph)": "wind_speed_mph", "Precipitation(in)": "precipitation_in",
    "Weather_Condition": "weather_condition", "Amenity": "amenity",
    "Bump": "bump", "Crossing": "crossing", "Give_Way": "give_way",
    "Junction": "junction", "No_Exit": "no_exit", "Railway": "railway",
    "Roundabout": "roundabout", "Station": "station", "Stop": "stop",
    "Traffic_Calming": "traffic_calming", "Traffic_Signal": "traffic_signal",
    "Turning_Loop": "turning_loop", "Sunrise_Sunset": "sunrise_sunset",
    "Civil_Twilight": "civil_twilight", "Nautical_Twilight": "nautical_twilight",
    "Astronomical_Twilight": "astronomical_twilight",
}

# 输出列顺序: 标识/标签 -> 时间与派生 -> 空间 -> 行政区 -> 气象 -> POI -> 昼夜 -> 文本
ORDER = [
    "accident_id", "source", "severity", "split",
    "start_time", "end_time", "duration_min", "duration_class",
    "start_lat", "start_lng", "end_lat", "end_lng", "distance_km",
    "street", "city", "county", "state", "zipcode", "country", "timezone", "airport_code",
    "weather_timestamp", "temperature_c", "wind_chill_c", "humidity_pct",
    "pressure_hpa", "visibility_km", "wind_direction", "wind_speed_kmh",
    "precipitation_mm", "weather_condition",
    "amenity", "bump", "crossing", "give_way", "junction", "no_exit", "railway",
    "roundabout", "station", "stop", "traffic_calming", "traffic_signal", "turning_loop",
    "sunrise_sunset", "civil_twilight", "nautical_twilight", "astronomical_twilight",
    "description",
]

BOOL_COLS = ["amenity", "bump", "crossing", "give_way", "junction", "no_exit",
             "railway", "roundabout", "station", "stop", "traffic_calming",
             "traffic_signal", "turning_loop"]

TEXT_COLS = ["source", "street", "city", "county", "zipcode", "country", "timezone",
             "airport_code", "wind_direction", "weather_condition", "description",
             "sunrise_sunset", "civil_twilight", "nautical_twilight", "astronomical_twilight"]

COLLAPSE_COLS = ["street", "city", "county", "weather_condition"]

INT_COLS = ["start_lat", "start_lng", "end_lat", "end_lng", "distance_mi",
            "temperature_f", "wind_chill_f", "humidity_pct", "pressure_in",
            "visibility_mi", "wind_speed_mph", "precipitation_in"]

SUMMARY_COLS = ["start_lat", "start_lng", "distance_km", "duration_min",
                "temperature_c", "wind_chill_c", "humidity_pct", "pressure_hpa",
                "visibility_km", "wind_speed_kmh", "precipitation_mm"]

# 时长分档(分钟)
DUR_BINS = [-1e-9, 15, 60, 180, np.inf]
DUR_LABELS = ["le_15min", "15_60min", "1_3h", "gt_3h"]

# 时间划分边界(左闭右开, 按 start_time 的年份)
SPLIT_RULES = [("train", 2016, 2020), ("val", 2021, 2021), ("test", 2022, 2023)]


def new_stats():
    return {
        "rows_raw": 0, "rows_after_time": 0, "duplicates": 0, "rows_clean": 0,
        "nulls": {}, "dtypes": {}, "numeric": {}, "bools": {}, "bools_null": {},
        "duration": {"neg": 0, "zero": 0, "gt1440": 0, "gt10080": 0,
                     "sum": 0.0, "count": 0},
        "weather_lag": {"neg": 0, "b0_10": 0, "b10_30": 0, "b30_60": 0,
                        "b60_180": 0, "bgt180": 0, "nan": 0, "sum": 0.0, "count": 0},
        "invalid": {}, "split": {}, "year": {}, "severity": {},
        "sev_by_year": {}, "classes": {}, "chunks": 0,
    }


def bump(d, key, n=1):
    d[key] = d.get(key, 0) + n


def _epoch_seconds(s):
    """datetime64 列 -> 整秒数组（与 pandas 内部精度 ns/us/s 无关）"""
    return ((s - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).to_numpy(dtype="int64")


def _selftest():
    """最小自检：60 秒之隔的两条记录不能被当成同一条"""
    base = pd.Timestamp("2021-05-01 08:00:00")
    t = pd.Series([base, base + pd.Timedelta(seconds=60), base,
                   base + pd.Timedelta(minutes=20), base + pd.Timedelta(minutes=21)])
    sec = _epoch_seconds(t)
    assert sec[0] == int(base.timestamp()), sec[:2]
    assert sec[1] - sec[0] == 60, sec[:2]
    assert sec[4] - sec[3] == 60, sec[3:5]
    keys = list(zip(sec.tolist(), [40.0] * 5, [-80.0] * 5))
    assert len({hash(k) for k in keys}) == 4, "不同时刻的记录被当成同一条"
    assert hash(keys[0]) == hash(keys[2]), "同一秒的记录未被识别"
    print("selftest ok:", sec.tolist())


def clean_chunk(df, S, seen):
    df = df.rename(columns=RENAME)

    # ---- 1. 文本: 去空白 / 合并连续空格
    for c in TEXT_COLS:
        if c in df.columns:
            df[c] = df[c].str.strip()
    for c in COLLAPSE_COLS:
        df[c] = df[c].str.replace(r"\s+", " ", regex=True)
    df["zipcode"] = df["zipcode"].str.replace(r"\.0$", "", regex=True)

    # ---- 2. 时间: ISO 化（原始数据混有 "....000000000" 纳秒格式，先截去小数秒）
    for c in ("start_time", "end_time", "weather_timestamp"):
        df[c] = pd.to_datetime(
            df[c].str.replace(r"\.\d+$", "", regex=True),
            format="%Y-%m-%d %H:%M:%S", errors="coerce",
        )
    bad_time = int(df["start_time"].isna().sum())
    S["rows_after_time"] += int(len(df) - bad_time)
    df = df[df["start_time"].notna()].copy()

    # ---- 3. 数值类型
    for c in INT_COLS:
        before = int(df[c].isna().sum())
        df[c] = pd.to_numeric(df[c], errors="coerce")
        bump(S["invalid"], "coerce_" + c, int(df[c].isna().sum()) - before)

    # ---- 3.5 坐标统一到 6 位小数（约 0.1 m），消除 39.92805900000001 这类浮点噪声
    df["start_lat"] = df["start_lat"].round(6)
    df["start_lng"] = df["start_lng"].round(6)

    # ---- 4. 单位换算 (US -> SI)
    df["distance_km"] = (df["distance_mi"] * 1.609344).round(3)
    df["temperature_c"] = ((df["temperature_f"] - 32.0) * 5.0 / 9.0).round(1)
    df["wind_chill_c"] = ((df["wind_chill_f"] - 32.0) * 5.0 / 9.0).round(1)
    df["visibility_km"] = (df["visibility_mi"] * 1.609344).round(2)
    df["pressure_hpa"] = (df["pressure_in"] * 33.8639).round(1)
    df["wind_speed_kmh"] = (df["wind_speed_mph"] * 1.609344).round(1)
    df["precipitation_mm"] = (df["precipitation_in"] * 25.4).round(2)

    # ---- 5. 布尔: True/False -> 1/0，空值保留为 NA（不默认判为 False）
    for c in BOOL_COLS:
        v = df[c].map({"True": 1, "False": 0})
        S["bools_null"][c] = S["bools_null"].get(c, 0) + int(v.isna().sum())
        df[c] = v.astype("Int8")
        S["bools"][c] = S["bools"].get(c, 0) + int(df[c].sum())

    # ---- 6. 越界校验 (越界置 NaN, 计入日志)
    lat, lng = df["start_lat"], df["start_lng"]
    m = (lat < 17) | (lat > 72) | (lng < -180) | (lng > -60) | lat.isna() | lng.isna()
    bump(S["invalid"], "coord_out_of_range", int(((lat < 17) | (lat > 72) |
                                                 (lng < -180) | (lng > -60)).sum()))
    df.loc[m, ["start_lat", "start_lng"]] = np.nan

    for col, lo, hi in (("humidity_pct", 0, 100), ("pressure_hpa", 800, 1100),
                        ("wind_speed_kmh", 0, 400), ("precipitation_mm", 0, 500),
                        ("visibility_km", 0, 160), ("distance_km", 0, 200),
                        ("temperature_c", -60, 60), ("wind_chill_c", -80, 60)):
        v = df[col]
        bad = ((v < lo) | (v > hi)).fillna(False)
        bump(S["invalid"], "range_" + col, int(bad.sum()))
        df.loc[bad, col] = np.nan

    # ---- 7. 同点同秒去重（ID 虽唯一，但同一事故会被重复上报，故按事件键去重）
    # 注意：pandas 3 的 datetime64 精度可能是 us/s，必须用「整秒」换算，
    #       不能对 astype("int64") 直接 //1e9（那样会把 ~16.7 分钟当成同一秒）
    t_sec = _epoch_seconds(df["start_time"])
    if DEDUP_SECONDS > 0:              # 仅在显式放宽容差时才分桶
        t_sec = t_sec // DEDUP_SECONDS
    keys = zip(t_sec.tolist(), df["start_lat"].round(6).tolist(), df["start_lng"].round(6).tolist())
    keep = np.empty(len(df), dtype=bool)
    n = 0
    for i, k in enumerate(keys):
        if k[1] != k[1] or k[2] != k[2]:   # 坐标为 NaN：无法判定同点，直接保留
            keep[i] = True
            n += 1
            continue
        kh = hash(k)                       # 64 位哈希, 7.7M 规模下碰撞可忽略
        if kh in seen:
            keep[i] = False
        else:
            seen.add(kh)
            keep[i] = True
            n += 1
    S["duplicates"] += int(len(df) - n)
    df = df[keep]

    # ---- 8. 时长: 连续 + 分档
    dur = (df["end_time"] - df["start_time"]).dt.total_seconds() / 60.0
    neg = dur < 0
    S["duration"]["neg"] += int(neg.sum())
    S["duration"]["zero"] += int((dur == 0).sum())
    S["duration"]["gt1440"] += int((dur > 1440).sum())
    S["duration"]["gt10080"] += int((dur > 10080).sum())
    valid = dur[~neg & dur.notna()]
    S["duration"]["sum"] += float(valid.sum())
    S["duration"]["count"] += int(len(valid))
    dur = dur.mask(neg | (dur > 1440))       # >24h 视为记录异常（存在跨年 End_Time），置空
    df["duration_min"] = dur.round(1)
    cls = pd.cut(df["duration_min"], bins=DUR_BINS, labels=DUR_LABELS, right=True)
    df["duration_class"] = cls.astype(object).where(df["duration_min"].notna(), "invalid")

    # ---- 9. 气象时间可用性审查
    lag = (df["start_time"] - df["weather_timestamp"]).dt.total_seconds() / 60.0
    ok = lag.notna()
    S["weather_lag"]["nan"] += int((~ok).sum())
    S["weather_lag"]["neg"] += int((lag < 0).sum())
    S["weather_lag"]["sum"] += float(lag[ok].sum())
    S["weather_lag"]["count"] += int(ok.sum())
    for name, lo, hi in (("b0_10", 0, 10), ("b10_30", 10, 30), ("b30_60", 30, 60),
                         ("b60_180", 60, 180), ("bgt180", 180, np.inf)):
        S["weather_lag"][name] += int(((lag >= lo) & (lag < hi)).sum())

    # ---- 10. 时间划分
    y = df["start_time"].dt.year
    split = np.select([y <= 2020, y == 2021, y >= 2022], ["train", "val", "test"],
                      default="unknown")
    df["split"] = split
    for s, c in pd.Series(split).value_counts().items():
        bump(S["split"], str(s), int(c))
    for s, c in y.value_counts().sort_index().items():
        bump(S["year"], str(int(s)), int(c))
    for s, c in df["severity"].value_counts().items():
        bump(S["severity"], str(s), int(c))
    for key, c in df.groupby([df["start_time"].dt.year, "severity"]).size().items():
        yr_, sv_ = key
        S["sev_by_year"].setdefault(str(int(yr_)), {})[str(sv_)] = \
            S["sev_by_year"].setdefault(str(int(yr_)), {}).get(str(sv_), 0) + int(c)
    for s, c in df["duration_class"].value_counts().items():
        bump(S["classes"], str(s), int(c))

    # ---- 11. 统计量累积
    S["rows_clean"] += len(df)
    for c, v in df.isna().sum().items():
        S["nulls"][c] = S["nulls"].get(c, 0) + int(v)
    if not S["dtypes"]:
        for c, t in df.dtypes.items():
            S["dtypes"][c] = str(t)
    for c in SUMMARY_COLS:
        s = df[c].dropna()
        if len(s):
            a = S["numeric"].setdefault(c, [float("inf"), float("-inf"), 0.0, 0])
            a[0] = min(a[0], float(s.min()))
            a[1] = max(a[1], float(s.max()))
            a[2] += float(s.sum())
            a[3] += int(len(s))

    return df[ORDER]


def run_cleaning():
    t0 = time.time()
    S = new_stats()
    seen = set()
    fh = open(OUT, "w", encoding="utf-8-sig", newline="")
    first = True
    reader = pd.read_csv(
        RAW, chunksize=CHUNK_ROWS, dtype=str, encoding="utf-8",
        on_bad_lines="skip", low_memory=False,
    )
    try:
        for i, chunk in enumerate(reader, 1):
            S["rows_raw"] += len(chunk)
            cleaned = clean_chunk(chunk, S, seen)
            cleaned.to_csv(fh, header=first, index=False)
            first = False
            S["chunks"] = i
            if i % 4 == 0:
                print(f"  chunk {i:>2} | 读入 {S['rows_raw']:>9,} 行 | 输出 "
                      f"{S['rows_clean']:>9,} 行 | {time.time()-t0:6.1f}s", flush=True)
    finally:
        fh.close()

    # ---- 汇总统计
    for k, v in list(S["numeric"].items()):
        mn, mx, sm, cnt = v
        S["numeric"][k] = {"min": mn, "max": mx, "mean": round(sm / cnt, 4), "n": cnt}
    S["elapsed_sec"] = round(time.time() - t0, 1)
    S["files"] = {
        "raw_bytes": os.path.getsize(RAW),
        "clean_bytes": os.path.getsize(OUT),
        "clean_cols": len(ORDER),
    }
    with open(STATS, "w", encoding="utf-8") as f:
        json.dump(S, f, ensure_ascii=False, indent=1, default=str)

    # ---- 清洗日志：缺失 / 异常 / 重复 / 格式 / 单位 / 派生 / 可用时点 / 划分
    n = max(S["rows_clean"], 1)
    raw = max(S["rows_raw"], 1)
    rows = []

    def add(cat, obj, desc, cnt, denom, action, note=""):
        d = max(int(denom or 1), 1)
        rows.append([cat, obj, desc, f"{int(cnt):,}", f"{100.0 * cnt / d:.2f}%", action, note])

    # ---- 1) 缺失
    MISS_ACTION = {
        "end_lat": ("事故终点纬度缺失", "保留空值：属事后信息，不参与训练与空间统计"),
        "end_lng": ("事故终点经度缺失", "保留空值：同上"),
        "distance_km": ("影响路段长度缺失", "保留空值：含越界置空（见异常）"),
        "street": ("街道名为空", "保留空值，不填充"),
        "city": ("城市名为空", "保留空值，不填充"),
        "zipcode": ("邮编为空", "保留空值，保持字符串"),
        "timezone": ("时区为空", "保留空值，可由州推断"),
        "airport_code": ("最近气象站为空", "保留空值，气象匹配失败"),
        "description": ("事故描述为空", "保留空值"),
        "weather_timestamp": ("气象观测时间为空", "保留空值：该行气象字段整体不可用"),
        "temperature_c": ("气温缺失", "保留空值，不插值（避免未来信息）"),
        "wind_chill_c": ("体感温度缺失", "保留空值，建议以气温替代"),
        "humidity_pct": ("相对湿度缺失", "保留空值，不插值"),
        "pressure_hpa": ("气压缺失", "保留空值，不插值"),
        "visibility_km": ("能见度缺失", "保留空值，不插值"),
        "wind_direction": ("风向缺失", "保留空值"),
        "wind_speed_kmh": ("风速缺失", "保留空值，不插值"),
        "precipitation_mm": ("降水量缺失", "保留空值，不插值（缺失率最高）"),
        "weather_condition": ("天气现象缺失", "保留空值"),
        "sunrise_sunset": ("昼夜标记缺失", "保留空值，可由 start_time 重算"),
        "civil_twilight": ("民用晨昏标记缺失", "保留空值，可由 start_time 重算"),
        "nautical_twilight": ("航海晨昏标记缺失", "保留空值，可由 start_time 重算"),
        "astronomical_twilight": ("天文晨昏标记缺失", "保留空值，可由 start_time 重算"),
    }
    for col in ORDER:
        cnt = int(S["nulls"].get(col, 0))
        if cnt <= 0 or col == "duration_min":      # duration_min 的空值来自异常置空，单列记录
            continue
        desc, action = MISS_ACTION.get(col, ("字段缺失", "保留空值，不插值"))
        add("缺失", col, desc, cnt, n, action)
    zero_cols = [c for c in ORDER if not S["nulls"].get(c, 0) and c not in BOOL_COLS]
    add("缺失", "13 个布尔字段（amenity…turning_loop）", "空值（缺字段或非 True/False）",
        sum(S["bools_null"].values()), n, "保留为空，不默认判为 False", "实测缺失 0 行")
    add("缺失", "其余 %d 个字段" % len(zero_cols), "无缺失值", 0, n, "无需处理",
        "含 severity、split、start_time、坐标等")

    # ---- 2) 异常
    add("异常", "start_time / end_time / weather_timestamp",
        "原始混用 3 种时间写法：9 位纳秒 / 只到秒 / 只到分",
        S["rows_raw"] - S["rows_after_time"], raw,
        "去纳秒后按 %Y-%m-%d %H:%M:%S 解析，无法解析者删除", "本次解析失败 0 行")
    add("异常", "duration_min < 0", "结束时间早于开始时间", S["duration"]["neg"], n,
        "置空并标 invalid", "本次 0 条")
    add("异常", "duration_min = 0", "起止时刻相同", S["duration"]["zero"], n,
        "保留，归入 le_15min", "本次 0 条")
    add("异常", "duration_min > 24h", "End_Time 跨天/跨年，属记录错误（最长 5.3 年）",
        S["duration"]["gt1440"], n, "按 24 小时上限置空，标 invalid", "整行保留，仅时长标签失效")
    add("异常", "其中 duration_min > 7d", "极端错误（2016 年开始、2022 年结束）",
        S["duration"]["gt10080"], n, "同上，已置空", "佐证 24 小时上限")
    add("异常", "start_lat / start_lng", "不在美国合理范围（lat 17–72、lng -180~-60）",
        S["invalid"].get("coord_out_of_range", 0), n, "置空（保留整行）", "本次 0 条")
    for col in ("pressure_hpa", "wind_speed_kmh", "precipitation_mm", "visibility_km",
                "distance_km", "temperature_c", "wind_chill_c", "humidity_pct"):
        cnt = S["invalid"].get("range_" + col, 0)
        if cnt:
            add("异常", col, "超出物理/业务合理区间", cnt, n, "置空（NaN）",
                "区间见 04_Data_Dictionary.xlsx")
    wl = S["weather_lag"]
    add("异常", "weather_timestamp > start_time", "气象观测晚于事故，构成未来信息",
        wl["neg"], n, "不改原值；建模按 lag ≥ 0 过滤或回填",
        "占全部记录 %.2f%%，占有气象记录 %.1f%%" % (
            100.0 * wl["neg"] / n, 100.0 * wl["neg"] / max(wl["count"], 1)))
    add("异常", "severity", "标签口径逐年漂移，2023Q1 仅出现 2 级与 4 级",
        S["year"].get("2023", 0), n, "不修改数据；划分与建模时规避",
        "逐年分布见 05_Data_Splitting_Report.docx 第三节")

    # ---- 3) 重复
    add("重复", "start_time + start_lat + start_lng", "同一事故被多源重复上报（事件键相同、ID 不同）",
        S["duplicates"], raw, "按事件键去重，仅保留首条",
        "ID 无重复，去重率 %.2f%%" % (100.0 * S["duplicates"] / raw))
    add("重复", "accident_id", "ID 重复", 0, raw, "无需处理", "全部 ID 唯一")

    # ---- 4) 格式
    add("格式", "13 个布尔字段（amenity…turning_loop）", "True/False 文本",
        S["rows_clean"], n, "True→1、False→0，空值保留为 NA（可空 Int8）", "不再把缺失当 False")
    add("格式", "zipcode", "数字型导入会丢前导 0", S["rows_clean"], n,
        "保持字符串，去除误带的 .0", "如 02134 原样保留")
    add("格式", "street / city / county / weather_condition", "首尾空白、连续多空格",
        S["rows_clean"], n, "去首尾空白并合并连续空格", "不改变大小写")
    add("格式", "start_lat / start_lng", "浮点噪声（如 39.92805900000001）",
        S["rows_clean"], n, "统一保留 6 位小数（约 0.1 m）", "")

    # ---- 5) 单位
    for obj, desc, action, note in [
        ("Distance(mi) → distance_km", "英里", "×1.609344，保留 3 位", "1 mi = 1.609344 km"),
        ("Temperature(F) / Wind_Chill(F) → *_c", "华氏度", "(x−32)×5/9，保留 1 位", "1 °F = 5/9 °C"),
        ("Pressure(in) → pressure_hpa", "英寸汞柱", "×33.8639，保留 1 位", "1 inHg = 33.8639 hPa"),
        ("Wind_Speed(mph) → wind_speed_kmh", "英里/小时", "×1.609344，保留 1 位", "1 mph = 1.609344 km/h"),
        ("Visibility(mi) → visibility_km", "英里", "×1.609344，保留 2 位", "1 mi = 1.609344 km"),
        ("Precipitation(in) → precipitation_mm", "英寸", "×25.4，保留 2 位", "1 in = 25.4 mm"),
    ]:
        add("单位", obj, desc, S["rows_clean"], n, action, note)

    # ---- 6) 派生
    add("派生", "duration_min / duration_class", "原始无时长字段",
        S["rows_clean"], n,
        "duration_min = (end_time − start_time)/60；按 ≤15min / 15-60min / 1-3h / >3h 分档，超 24h 记 invalid",
        "连续标签 + 分类标签")
    add("派生", "duration_min 的空值", "缺失 {:,} 行，全部来自 >24h 异常置空".format(S["duration"]["gt1440"]),
        S["duration"]["gt1440"], n, "标为 invalid，不参与时长统计", "与异常第 29 行对应")
    add("派生", "split", "单一 CSV 需携带划分信息", S["rows_clean"], n,
        "按 start_time 年份切分：2016–2020 train / 2021 val / 2022–2023Q1 test",
        "比例见 05_Data_Splitting_Report.docx")

    # ---- 7) 可用时点
    add("可用时点", "end_time / end_lat / end_lng / distance_km / description",
        "事故结束后才能获得（事后信息）", S["rows_clean"], n,
        "保留但标注「事后不可用」，禁止作预测特征", "否则构成标签泄漏")
    add("可用时点", "weather_timestamp 及其后 9 个气象字段",
        "实时可得，但须观测时点 ≤ 事故时点", S["rows_clean"], n,
        "建模前按 lag ≥ 0 过滤", "近半数记录需过滤")

    log = pd.DataFrame(rows, columns=["类别", "对象/字段", "问题描述", "影响行数", "占比",
                                      "处理方式", "备注"])
    log.insert(0, "序号", range(1, len(log) + 1))
    log.to_csv(LOG, index=False, encoding="utf-8-sig")

    print(f"完成 | 原始 {S['rows_raw']:,} 行 -> 清洗后 {S['rows_clean']:,} 行 | "
          f"耗时 {S['elapsed_sec']}s | 输出 {S['files']['clean_bytes']/1e9:.2f} GB", flush=True)
    print("split:", S["split"], flush=True)


CLEAN = OUT
XLSX = os.path.join(BASE, "04_Data_Dictionary.xlsx")
DOCX = os.path.join(BASE, "05_Data_Splitting_Report.docx")
S2 = os.path.join(BASE, ".stats2.json")

DARK = "1F4E79"
LIGHT = "DCE6F1"
ZEBRA = "F2F6FB"

# ------------------------------------------------------------------ 字段字典
# (字段, 中文名, 说明, 数据类型, 单位, 取值/示例, 可用时点, 使用建议)
FIELDS = [
 ("accident_id","事故编号","事故记录唯一标识","字符串","—","A-1, A-2 …","标识","仅用于去重与追溯，不作特征"),
 ("source","数据来源","记录上报渠道（交通部门/地图服务/众包）","字符串","—","Source1, Source2","事前可用","可作分层依据或数据质量对比"),
 ("severity","严重程度（标签）","1=轻微, 2=一般, 3=较严重, 4=严重","整数(int8)","等级","1 / 2 / 3 / 4","标签","预测目标；必须从特征中剔除"),
 ("split","数据划分","按时间外推划分的集合标记","字符串","—","train / val / test","划分元数据","建模时按此列切分，勿打乱"),
 ("start_time","事故开始时间","事故发生时点（当地时间）","时间","本地时区","2016-01-14 20:18:33 → 2023-03-31 23:30:00","事前可用","可派生小时/星期/月份/是否高峰"),
 ("end_time","事故结束时间","事故清除、交通恢复时点","时间","本地时区","同 start_time 格式","事后不可用","由结束时刻得知，用于构造时长标签"),
 ("duration_min","事故持续时长","(end_time − start_time)/60，负值置空","浮点","分钟","0 – 41700","事后派生","可作辅助标签或描述统计，不可作特征"),
 ("duration_class","时长分档","≤15min / 15-60min / 1-3h / >3h / invalid","字符串","—","le_15min, 15_60min, 1_3h, gt_3h, invalid","事后派生","分层抽样、描述统计用"),
 ("start_lat","起点纬度","事故点 WGS84 纬度","浮点","度","17 – 72","事前可用","空间特征：网格化、与 POI 距离"),
 ("start_lng","起点经度","事故点 WGS84 经度","浮点","度","-180 – -60","事前可用","同上"),
 ("end_lat","终点纬度","受影响路段终点纬度（多为空值）","浮点","度","—","事后不可用","事后信息，勿入模"),
 ("end_lng","终点经度","受影响路段终点经度（多为空值）","浮点","度","—","事后不可用","同上"),
 ("distance_km","影响路段长度","原 Distance(mi) 换算为千米","浮点","千米","0 – 322","事后不可用","由事故影响范围事后测定"),
 ("street","街道","事故所在道路/街道名","字符串","—","I-70 E, Brice Rd","事前可用","高基数，可用频次编码或目标编码"),
 ("city","城市","事故发生城市","字符串","—","Dayton, Columbus","事前可用","中基数类别特征"),
 ("county","县","事故发生县","字符串","—","Montgomery","事前可用","类别特征"),
 ("state","州","两字母州缩写","字符串","—","OH, CA, FL","事前可用","强判别特征"),
 ("zipcode","邮编","保持字符串以保留前导 0","字符串","—","45424, 45424-3402","事前可用","高基数，可按区域聚合"),
 ("country","国家","本数据集全部为 US","字符串","—","US","事前可用","常数列，无信息量，建模可删"),
 ("timezone","时区","IANA 时区名","字符串","—","US/Eastern","事前可用","类别特征，与州高度相关"),
 ("airport_code","最近气象站","距事故点最近的气象站/机场代码","字符串","—","KFFO","事前可用","对应气象数据来源，可作站点效应"),
 ("weather_timestamp","气象观测时间","所匹配气象记录的观测时刻","时间","本地时区","须 ≤ start_time","事前需校验","时点晚于 start_time 的记录构成泄漏，需过滤"),
 ("temperature_c","气温","原 Temperature(F) 换算","浮点","°C","-50 – 50","事前需校验","需按 weather_timestamp 对齐使用"),
 ("wind_chill_c","体感温度","原 Wind_Chill(F) 换算","浮点","°C","-80 – 60","事前需校验","缺失较多，建议与气温二选一"),
 ("humidity_pct","相对湿度","原 Humidity(%)","浮点","%","0 – 100","事前需校验","—"),
 ("pressure_hpa","气压","原 Pressure(in) 换算","浮点","hPa","800 – 1100","事前需校验","1 inHg = 33.8639 hPa"),
 ("visibility_km","能见度","原 Visibility(mi) 换算","浮点","千米","0 – 160","事前需校验","雨天事故关键特征"),
 ("wind_direction","风向","8/16 方位或 Calm","字符串","方位","N, SW, Calm","事前需校验","可转角度或独热"),
 ("wind_speed_kmh","风速","原 Wind_Speed(mph) 换算","浮点","km/h","0 – 400","事前需校验","1 mph = 1.609344 km/h"),
 ("precipitation_mm","降水量","原 Precipitation(in) 换算","浮点","毫米","0 – 500","事前需校验","1 in = 25.4 mm；缺失不插值"),
 ("weather_condition","天气现象","文本类别（晴/雨/雪/雾等）","字符串","—","Clear, Light Rain, Snow","事前需校验","高基数，建议归并为 8–12 类"),
 ("amenity","便利设施","事故点附近是否有商业/服务设施","布尔(0/1，可空)","0/1","0, 1","事前可用","静态路网/POI 属性"),
 ("bump","减速带","附近有减速带","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("crossing","人行横道","附近有人行横道","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("give_way","让行标志","附近有让行标志","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("junction","交叉口","事故点位于交叉口","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("no_exit","断头路","附近有断头路","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("railway","铁路道口","附近有铁路","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("roundabout","环岛","附近有环岛","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("station","车站","附近有车站","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("stop","停车标志","附近有停车标志","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("traffic_calming","交通稳静化","附近有减速丘/窄化等设施","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("traffic_signal","交通信号灯","附近有信号灯","布尔(0/1，可空)","0/1","0, 1","事前可用","同上"),
 ("turning_loop","掉头环","附近有掉头环","布尔(0/1，可空)","0/1","0, 1","事前可用","全量几乎为 0，可删"),
 ("sunrise_sunset","昼夜","Day / Night","字符串","—","Day, Night","事前可用","可用时间自行计算，此列可直接用"),
 ("civil_twilight","民用晨昏","Day / Night","字符串","—","Day, Night","事前可用","—"),
 ("nautical_twilight","航海晨昏","Day / Night","字符串","—","Day, Night","事前可用","—"),
 ("astronomical_twilight","天文晨昏","Day / Night","字符串","—","Day, Night","事前可用","—"),
 ("description","事故描述","人工/众包文字描述（路段、原因、处置）","文本","—","Right lane blocked due to …","事后不可用","含事故后果描述，强泄漏，勿作文本特征"),
]

AVAIL_DESC = [
 ("标签", "severity", "预测目标本身，由事后评估得出", "只能作为 y，禁止进入特征矩阵"),
 ("标识", "accident_id", "记录编号，不含业务信息", "仅用于去重与追溯"),
 ("事前可用", "start_time、start_lat/lng、street/city/county/state/zipcode、timezone、airport_code、13 个 POI 字段、4 个昼夜字段",
  "事故发生时已确定，不依赖事故结果", "可直接入模；start_time 需再派生小时/星期/月份"),
 ("事前需校验", "weather_timestamp 及其后的 9 个气象字段",
  "实时气象可得，但须保证观测时点不晚于事故时点", "按 lag ≥ 0 过滤，或用事故前最近一次观测回填"),
 ("事后不可用", "end_time、end_lat/end_lng、distance_km、description",
  "事故结束后才能确定", "构造标签可用，入模即为标签泄漏"),
]

AVAIL_BRIEF = [
 ("标签 / 标识", "severity、accident_id", "预测目标本身 / 记录编号", "只能作 y 或追溯，禁止入模"),
 ("事前可用", "start_time、坐标、street/city/county/state、timezone、airport_code、13 个 POI 字段、昼夜 4 列",
  "事故发生时已确定", "可直接入模；时间需派生周期特征"),
 ("事前需校验", "weather_timestamp 及 9 个气象字段", "实时可得，但观测时点须 ≤ 事故时点", "按 lag ≥ 0 过滤"),
 ("事后不可用", "end_time、end_lat/lng、distance_km、description", "事故结束后才能确定", "入模即构成标签泄漏"),
]

def fmt_int(n):
    return f"{int(n):,}"

def pct(a, b):
    return f"{100.0*a/max(b,1):.2f}%"

def num_range(col, S):
    v = S.get("numeric", {}).get(col)
    if not v:
        return "—"
    lo, hi = v["min"], v["max"]
    def f(x):
        if abs(x) >= 1000: return f"{x:,.0f}"
        return f"{x:,.2f}".rstrip("0").rstrip(".")
    return f"{f(lo)} – {f(hi)}"

# ------------------------------------------------------------------ docx 工具
def autofit_rows(ws, widths, start_row=2, line_h=13.5, max_lines=6):
    for row in ws.iter_rows(min_row=start_row):
        need = 1
        for i, cell in enumerate(row):
            if cell.value is None or cell.value == "":
                continue
            txt = str(cell.value)
            w = widths[i] if i < len(widths) else 12
            units = sum(2 if ord(ch) > 127 else 1 for ch in txt)
            need = max(need, math.ceil(units / max(w - 1, 4)))
        ws.row_dimensions[row[0].row].height = max(15, min(need, max_lines) * line_h)

def set_cell_bg(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), color)
    tcPr.append(shd)

def set_run_font(run, name="宋体", size=None, bold=None, color=None):
    run.font.name = name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts"); rPr.append(rFonts)
    rFonts.set(qn("w:eastAsia"), name)
    if size: run.font.size = Pt(size)
    if bold is not None: run.bold = bold
    if color: run.font.color.rgb = RGBColor.from_string(color)

def para(doc, text, size=10.5, bold=False, align=None, space_after=6, color=None):
    p = doc.add_paragraph()
    r = p.add_run(text)
    set_run_font(r, "宋体", size, bold, color)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.22
    if align is not None:
        p.alignment = align
    return p

def heading(doc, text, level=1):
    h = doc.add_heading(level=level)
    r = h.add_run(text)
    set_run_font(r, "黑体", 16 if level == 0 else (13 if level == 1 else 11.5), True, "1F3864")
    h.paragraph_format.space_before = Pt(8 if level > 0 else 0)
    h.paragraph_format.space_after = Pt(6)
    return h

def make_table(doc, header, rows, widths=None, font_size=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    hdr = t.rows[0].cells
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    for i, h in enumerate(header):
        hdr[i].text = ""
        p = hdr[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        set_run_font(r, "黑体", font_size, True, "FFFFFF")
        set_cell_bg(hdr[i], DARK)
    for ri, row in enumerate(rows):
        tr = t.add_row()
        trPr = tr._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit"); cs.set(qn("w:val"), "true"); trPr.append(cs)
        cells = tr.cells
        for i, v in enumerate(row):
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            if i == 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(v))
            set_run_font(r, "宋体", font_size, False, "333333")
            if ri % 2 == 1:
                set_cell_bg(cells[i], ZEBRA)
    for row in t.rows[:-1]:                      # 尽量不让表格跨页断裂
        for cell in row.cells:
            for p in cell.paragraphs:
                p.paragraph_format.keep_with_next = True
    if widths:
        layout = OxmlElement("w:tblLayout")
        layout.set(qn("w:type"), "fixed")
        t._tbl.tblPr.append(layout)
        for i, w in enumerate(widths):
            t.columns[i].width = Cm(w)
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    return t

# ------------------------------------------------------------------ 主流程
def scan_split_stats():
    hdr = pd.read_csv(CLEAN, nrows=0).columns.tolist()
    counts, sev, dur = {}, {}, {}
    n = 0
    for ch in pd.read_csv(CLEAN, usecols=["split", "severity", "duration_class"],
                         chunksize=1_000_000, dtype=str, low_memory=False):
        n += len(ch)
        for k, v in ch["split"].value_counts().items():
            counts[k] = counts.get(k, 0) + int(v)
        for (s, y), v in ch.groupby(["split", "severity"]).size().items():
            sev[(s, str(y))] = sev.get((s, str(y)), 0) + int(v)
        for k, v in ch["duration_class"].value_counts().items():
            dur[k] = dur.get(k, 0) + int(v)
    out = {"rows": n, "cols": len(hdr), "columns": hdr, "split": counts,
           "severity_by_split": {f"{a}|{b}": c for (a, b), c in sev.items()}, "duration_class": dur}
    with open(S2, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    return out

def build_xlsx(S, S2, log):
    wb = Workbook()
    n = S["rows_clean"]

    # --- 概览
    ws = wb.active; ws.title = "1_数据概览"
    ws.column_dimensions["A"].width = 26; ws.column_dimensions["B"].width = 62
    rows = [
        ("数据集", "US Accidents (2016-01 ~ 2023-03, Kaggle March 2023 版)"),
        ("原始文件", "01_Raw_Data/US_Accidents_March23.csv（3.06 GB，只读）"),
        ("清洗后文件", "03_Cleaned_Data.csv（UTF-8 BOM，2.5 GB / 712 万行）"),
        ("读取方式", "pandas / DuckDB 按 split 列读取（行数超出 Excel 上限）"),
        ("原始行数", fmt_int(S["rows_raw"])),
        ("清洗后行数", fmt_int(n)),
        ("字段数", f"{S['files']['clean_cols']} 列（46 原始列 + duration_min / duration_class / split）"),
        ("时间跨度", "2016-01-14 20:18:33 — 2023-03-31 23:30:00"),
        ("时间划分", "train: 2016–2020｜val: 2021｜test: 2022–2023Q1（按 start_time 年份）"),
        ("区域统计", "见本工作簿 6_州统计 / 7_城市统计 / 8_州×年份（前 300 城市 + 其余汇总）"),
        ("去重规则", f"{fmt_int(S['duplicates'])} 行被合并（同一秒 + 同坐标，时间容差 {DEDUP_SECONDS} 秒）"),
        ("时长异常", f"负时长 {fmt_int(S['duration']['neg'])} 行；超 24 小时 {fmt_int(S['duration']['gt1440'])} 行（均置空并标 invalid）"),
        ("单位统一", "长度 km、气温 °C、气压 hPa、风速 km/h、降水 mm（统一 SI）"),
        ("生成方式", "数据准备代码.py（= 02_Cleaning_Script.py + 文档生成）全量流式处理，耗时 %s 秒" % S["elapsed_sec"]),
    ]
    ws["A1"] = "US Accidents 数据字典 — 数据概览"; ws["A1"].font = Font(bold=True, size=14, color=DARK)
    ws.merge_cells("A1:B1")
    r0 = 3
    for i, (k, v) in enumerate(rows):
        c1, c2 = ws.cell(r0+i, 1, k), ws.cell(r0+i, 2, v)
        c1.font = Font(bold=True); c1.fill = PatternFill("solid", fgColor=LIGHT)
        c1.alignment = Alignment(vertical="center")
        c2.alignment = Alignment(wrap_text=True, vertical="center")
    autofit_rows(ws, [26, 62], start_row=3, max_lines=3)

    # --- 字段字典
    ws = wb.create_sheet("2_字段字典")
    header = ["序号", "字段名", "中文名", "说明", "数据类型", "单位", "取值 / 范围", "缺失率", "可用时点", "使用建议"]
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor=DARK)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for i, (col, cn, desc, dtype, unit, rng, avail, advice) in enumerate(FIELDS, 1):
        r = format(S["nulls"].get(col, 0) / n, ".2%")
        if col == "start_lat": rng = num_range("start_lat", S)
        if col == "start_lng": rng = num_range("start_lng", S)
        if col == "duration_min": rng = num_range("duration_min", S)
        if col == "distance_km": rng = num_range("distance_km", S)
        if col == "temperature_c": rng = num_range("temperature_c", S)
        if col == "wind_chill_c": rng = num_range("wind_chill_c", S)
        if col == "visibility_km": rng = num_range("visibility_km", S)
        if col == "pressure_hpa": rng = num_range("pressure_hpa", S)
        if col == "wind_speed_kmh": rng = num_range("wind_speed_kmh", S)
        if col == "precipitation_mm": rng = num_range("precipitation_mm", S)
        if col == "humidity_pct": rng = num_range("humidity_pct", S)
        ws.append([i, col, cn, desc, dtype, unit, rng, r, avail, advice])
    widths = [5, 20, 16, 34, 13, 8, 26, 9, 13, 38]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.font = Font(size=9.5)
    for i in range(2, ws.max_row + 1):
        if i % 2 == 1:
            for c in ws[i]:
                c.fill = PatternFill("solid", fgColor=ZEBRA)
    autofit_rows(ws, widths)
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:J{ws.max_row}"

    # --- 清洗日志
    ws = wb.create_sheet("3_清洗日志")
    ws.append(list(log.columns))
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor=DARK)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for rec in log.itertuples(index=False):
        ws.append(list(rec))
    w3 = [5, 9, 24, 30, 11, 8, 42, 26]
    for j, w in enumerate(w3, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top"); c.font = Font(size=9)
    autofit_rows(ws, w3)
    ws.freeze_panes = "A2"

    # --- 可用时点审查
    ws = wb.create_sheet("4_可用时点审查")
    ws["A1"] = "特征可用时点审查（防标签泄漏）"
    ws["A1"].font = Font(bold=True, size=13, color=DARK); ws.merge_cells("A1:D1")
    header = ["类别", "涉及字段", "判定依据", "处理建议"]
    ws.append([])
    ws.append(header)
    for c in ws[3]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor=DARK)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in AVAIL_DESC:
        ws.append(list(row))
    wl = S["weather_lag"]
    tot = max(wl["count"] + wl["nan"], 1)
    ws.append([])
    ws.append(["气象观测时点校验", "weather_timestamp vs start_time", "", ""])
    ws.cell(ws.max_row, 1).font = Font(bold=True, color="C00000")
    ws.append(["", "观测时间晚于事故时间（负 lag）", f"{fmt_int(wl['neg'])} 行（{pct(wl['neg'], tot)}）", "过滤或回填：仅用 lag≥0 的记录"])
    ws.append(["", "lag ≤ 10 分钟", f"{fmt_int(wl['b0_10'])} 行（{pct(wl['b0_10'], tot)}）", "实时气象可近似视为事故时可得"])
    ws.append(["", "lag 10–60 分钟", f"{fmt_int(wl['b10_30']+wl['b30_60'])} 行（{pct(wl['b10_30']+wl['b30_60'], tot)}）", "可用，注意时效衰减"])
    ws.append(["", "lag > 60 分钟", f"{fmt_int(wl['b60_180']+wl['bgt180'])} 行（{pct(wl['b60_180']+wl['bgt180'], tot)}）", "时效性弱，建议降权或剔除"])
    for j, w in enumerate([18, 30, 34, 40], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    for row in ws.iter_rows(min_row=4):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top"); c.font = Font(size=9.5)

    # --- 单位换算
    ws = wb.create_sheet("5_单位换算")
    ws.append(["原字段", "原单位", "新字段", "新单位", "换算公式", "系数"])
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor=DARK)
        c.alignment = Alignment(horizontal="center", vertical="center")
    conv = [
        ("Distance(mi)", "英里 mi", "distance_km", "千米 km", "x × 1.609344", "1.609344"),
        ("Temperature(F)", "华氏 °F", "temperature_c", "摄氏 °C", "(x − 32) × 5/9", "0.5556"),
        ("Wind_Chill(F)", "华氏 °F", "wind_chill_c", "摄氏 °C", "(x − 32) × 5/9", "0.5556"),
        ("Pressure(in)", "英寸汞柱 inHg", "pressure_hpa", "百帕 hPa", "x × 33.8639", "33.8639"),
        ("Visibility(mi)", "英里 mi", "visibility_km", "千米 km", "x × 1.609344", "1.609344"),
        ("Wind_Speed(mph)", "英里/时 mph", "wind_speed_kmh", "千米/时 km/h", "x × 1.609344", "1.609344"),
        ("Precipitation(in)", "英寸 in", "precipitation_mm", "毫米 mm", "x × 25.4", "25.4"),
    ]
    for row in conv:
        ws.append(list(row))
    for j, w in enumerate([20, 18, 20, 16, 22, 12], 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.font = Font(size=9.5)

    write_region_sheets(wb, scan_region_stats())
    wb.save(XLSX)

def build_docx(S, S2):
    n = S["rows_clean"]
    sp = S2["split"]
    tr, va, te = sp.get("train", 0), sp.get("val", 0), sp.get("test", 0)
    doc = Document()
    sec = doc.sections[0]
    sec.left_margin = sec.right_margin = Cm(2.4)
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    st = doc.styles["Normal"]
    st.font.name = "宋体"; st.font.size = Pt(10.5)
    rpr = st.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts"); rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), "宋体")
    st.paragraph_format.line_spacing = 1.22

    para(doc, "数据划分说明", 22, True, WD_ALIGN_PARAGRAPH.CENTER, 4, "1F3864")
    para(doc, "US Accidents 交通事故数据集（2016-01 — 2023-03）", 10.5, False, WD_ALIGN_PARAGRAPH.CENTER, 2, "595959")
    para(doc, "文件：05_Data_Splitting_Report.docx    配套：02_Cleaning_Script.py / 03_Cleaned_Data.csv",
         9, False, WD_ALIGN_PARAGRAPH.CENTER, 18, "808080")

    heading(doc, "一、划分目标与原则", 1)
    para(doc, "本数据集覆盖 2016 年 1 月至 2023 年 3 月，原始 {:,} 条记录，按事件键去重后保留 {:,} 条。"
              "后续的时空分析、严重程度建模，都需要在“没见过的时间段”上评估效果，因此采用按时间顺序的外推划分"
              "（time-based split），而不是随机划分。".format(S["rows_raw"], n))
    for t in [
        "① 时间不可逆：训练集只用过去的数据，验证/测试集用未来的数据，模拟真实部署场景；",
        "② 防止信息泄漏：随机划分会让同一时段、甚至同一天的事故分散到训练集与测试集，气象与季节信息互相“借鉴”，指标虚高；",
        "③ 保持时间连续性：不跨越年份切分，避免把同一冬季或同一雨季拆到两侧；",
        "④ 与清洗规则一致：03_Cleaned_Data.csv 已写入 split 列，任何分析都可直接按该列切分，无需二次处理。",
    ]:
        para(doc, t, 10.5, False, None, 3)

    heading(doc, "二、划分方案", 1)
    para(doc, "以事故开始时间 start_time 的年份为准，按左闭右开区间划分：", 10.5)
    make_table(doc,
               ["集合", "时间区间", "行数", "占比", "用途"],
               [["train（训练集）", "2016-01-01 — 2020-12-31", fmt_int(tr), pct(tr, n), "拟合模型、特征筛选"],
                ["val（验证集）", "2021-01-01 — 2021-12-31", fmt_int(va), pct(va, n), "调参、早停、模型选择"],
                ["test（测试集）", "2022-01-01 — 2023-03-31", fmt_int(te), pct(te, n), "最终一次性评估"]],
               widths=[2.7, 5.4, 2.3, 1.8, 3.4])
    para(doc, "合计 {:,} 行，与清洗后总行数一致，没有未归入任何集合的记录。".format(tr + va + te), 9.5, False, None, 10, "595959")

    heading(doc, "三、标签分布与时间漂移", 1)
    para(doc, "先看各集合的严重程度分布，再看逐年变化——后者是这套数据最需要提醒的地方。", 10.5)
    sev = S2["severity_by_split"]
    rows = []
    for s, label in (("1", "1 级 轻微"), ("2", "2 级 一般"), ("3", "3 级 较严重"), ("4", "4 级 严重")):
        cells = [label]
        for key, tot in (("train", tr), ("val", va), ("test", te)):
            c = sev.get(f"{key}|{s}", 0)
            cells.append(f"{c:,}（{pct(c, tot)}）")
        rows.append(cells)
    make_table(doc, ["严重程度", f"train（{fmt_int(tr)} 行）", f"val（{fmt_int(va)} 行）", f"test（{fmt_int(te)} 行）"],
               rows, widths=[3.0, 4.2, 4.2, 4.2], font_size=8.5)
    sev_all = S["severity"]; tot_s = max(sum(sev_all.values()), 1)
    sev_txt = "、".join("{} 级 {}".format(k, pct(sev_all.get(k, 0), tot_s)) for k in ("1", "2", "3", "4"))
    para(doc, "注：整体严重程度分布为 " + sev_txt + "，属于明显的不平衡数据。", 9.5, False, None, 8, "595959")

    yr = S["sev_by_year"]
    rows = []
    for y_ in sorted(yr):
        d = yr[y_]; t_ = sum(d.values()) or 1
        rows.append([y_, fmt_int(t_)] + [pct(d.get(k, 0), t_) for k in ("1", "2", "3", "4")])
    make_table(doc, ["年份", "行数", "1 级 轻微", "2 级 一般", "3 级 较严重", "4 级 严重"], rows,
               widths=[2.0, 2.9, 2.7, 2.7, 2.7, 2.7], font_size=8.5)
    para(doc, "逐年比例说明 Severity 的判定口径并不稳定：2016—2019 年 3 级约占 25%—33%，2020 年起快速下降，"
              "2021 年降到 10.6%、2022 年只剩 5.1%，2023 年 1—3 月更是只出现 2 级与 4 级。这属于数据源更替带来的"
              "标签漂移，而不是真实事故严重程度的变化。", 10.5)
    para(doc, "正因如此，本方案把 2022—2023Q1 合并为 test：若单独用 2023Q1 做测试集，4 个等级只覆盖 2 个，"
              "macro-F1 根本无法计算。建模建议：(1) 以加权指标与分年度指标为主；(2) 可考虑把标签合并为"
              "「2 级 vs 3/4 级」的二分类；(3) 不要把跨年度的指标直接横向比较。", 10.5)

    heading(doc, "四、特征可用时点审查结论", 1)
    para(doc, "数据准备阶段逐字段核对了“该字段在预测时点是否已经可得”，结论如下——凡标为“事后”的字段只能用于构造标签，"
              "不能进入特征矩阵：", 10.5)
    make_table(doc, ["类别", "字段", "判定依据", "处理建议"],
               [[a, b, c, d] for a, b, c, d in AVAIL_BRIEF],
               widths=[2.2, 6.2, 4.2, 3.4], font_size=8.5)

    wl = S["weather_lag"]
    para(doc, "气象字段时点校验：{:,} 条记录中 {} 条无气象观测；其余 {:,} 条里 {} 条（{:.1f}%）的观测时间晚于事故发生时间，"
              "属潜在“未来信息”。建议只保留 lag ≥ 0 的记录，或用事故前最近一次观测回填。".format(
                  n, fmt_int(wl["nan"]), wl["count"], fmt_int(wl["neg"]),
                  100.0 * wl["neg"] / max(wl["count"], 1)), 10.5)

    heading(doc, "五、局限性与使用建议", 1)
    for t in [
        "• 标签漂移：Severity 口径逐年变化（见第三节），2023Q1 无 1/3 级样本，故 test 合并 2022—2023Q1；"
        "若需更贴近部署的评估，可另切一版「2022 下半年 = test」做敏感性对比。",
        "• 数据量逐年增长：2016 年 " + fmt_int(S["year"].get("2016", 0)) + " 条、2022 年 "
        + fmt_int(S["year"].get("2022", 0)) + " 条，增长主要来自数据源覆盖扩大而非事故真实增加，"
        "跨年比较时应按州、按数据源分层，不宜直接比较绝对数量。",
        "• 缺失随时间变化：End_Lat/End_Lng 缺失 " + pct(S["nulls"].get("end_lat", 0), n)
        + "，且早期年份缺失更集中，时间外推时需警惕分布漂移。",
        "• 使用方式：pd.read_csv('03_Cleaned_Data.csv', encoding='utf-8-sig') 后，用 df.split 取值切分即可，"
        "切勿再随机重排或交叉验证跨集合切分。",
        "• 文件规模：03_Cleaned_Data.csv 约 2.5 GB、712 万行，已超出 Excel 单表 104.8 万行上限，"
        "请用 pandas / DuckDB / 数据库读取；若要放进 Excel，需先按年份或州拆分。",
    ]:
        para(doc, t, 10.5, False, None, 4)

    heading(doc, "六、本次数据准备的动作清单", 1)
    for t in [
        "① 格式统一：时间 ISO 化、布尔 1/0、文本去首尾空白、zipcode 保持字符串 → 49 列标准表；",
        "② 单位统一：mi→km、°F→°C、inHg→hPa、mph→km/h、in→mm，共 7 个字段；",
        "③ 时长标签：duration_min（分钟）+ ≤15min / 15-60min / 1-3h / >3h 四档，超 24 小时记 invalid；",
        "④ 清洗与划分：去重 " + fmt_int(S["duplicates"]) + " 行，按年份切 train/val/test 写 split 列。",
    ]:
        para(doc, t, 10.5, False, None, 3)

    doc.save(DOCX)

def scan_region_stats():
    """一次流式扫描 03_Cleaned_Data.csv，按 州 / 城市 / 州×年份 汇总。"""
    acc = {}

    def add_series(key, s):
        s = s.astype("float64")
        acc[key] = s if key not in acc else acc[key].add(s, fill_value=0)

    total = 0
    for ch in pd.read_csv(CLEAN, usecols=["state", "city", "split", "severity",
                                          "duration_class", "sunrise_sunset", "start_time"],
                          chunksize=1_000_000,
                          dtype={"state": "str", "city": "str", "split": "str", "severity": "str",
                                 "duration_class": "str", "sunrise_sunset": "str", "start_time": "str"},
                          low_memory=False):
        total += len(ch)
        st = ch["state"].fillna("NA")
        city = st + " | " + ch["city"].fillna("NA")
        sev = pd.to_numeric(ch["severity"], errors="coerce")
        night = (ch["sunrise_sunset"] == "Night").astype("int8")
        gt3 = (ch["duration_class"] == "gt_3h").astype("int8")
        year = ch["start_time"].str.slice(0, 4)

        add_series("st_n", st.value_counts())
        add_series("st_sev", sev.groupby(st).sum())
        add_series("st_night", night.groupby(st).sum())
        add_series("st_gt3", gt3.groupby(st).sum())
        for lv in ("1", "2", "3", "4"):
            add_series("st_c" + lv, (sev == int(lv)).groupby(st).sum())
        for cls in ("le_15min", "15_60min", "1_3h", "gt_3h"):
            add_series("st_d" + cls, (ch["duration_class"] == cls).groupby(st).sum())
        for sp in ("train", "val", "test"):
            add_series("st_" + sp, (ch["split"] == sp).groupby(st).sum())

        add_series("ct_n", city.value_counts())
        add_series("ct_sev", sev.groupby(city).sum())
        add_series("ct_night", night.groupby(city).sum())
        add_series("ct_gt3", gt3.groupby(city).sum())

        tab = pd.crosstab(st, year)
        for y in tab.columns:
            add_series("y_" + str(y), tab[y])

    st_n = acc["st_n"].fillna(0)
    states = st_n.sort_values(ascending=False).index.tolist()
    state_rows = []
    for s in states:
        cnt = float(st_n.get(s, 0))
        if cnt <= 0:
            continue
        g = lambda k: float(acc.get(k, pd.Series(dtype=float)).get(s, 0))
        state_rows.append({
            "州": s, "事故数": int(cnt), "占比": cnt / total,
            "train": int(g("st_train")), "val": int(g("st_val")), "test": int(g("st_test")),
            "平均严重度": g("st_sev") / cnt,
            "1级": g("st_c1") / cnt, "2级": g("st_c2") / cnt,
            "3级": g("st_c3") / cnt, "4级": g("st_c4") / cnt,
            "≤15min": g("st_dle_15min") / cnt, "15-60min": g("st_d15_60min") / cnt,
            "1-3h": g("st_d1_3h") / cnt, ">3h": g("st_dgt_3h") / cnt,
            "夜间占比": g("st_night") / cnt,
        })

    ct_n = acc["ct_n"].fillna(0).sort_values(ascending=False)
    city_rows = []
    top = 300
    rest_n = rest_sev = rest_night = rest_gt3 = 0.0
    for i, key in enumerate(ct_n.index):
        cnt = float(ct_n.get(key, 0))
        if cnt <= 0:
            continue
        if i >= top:
            rest_n += cnt
            rest_sev += float(acc["ct_sev"].get(key, 0))
            rest_night += float(acc["ct_night"].get(key, 0))
            rest_gt3 += float(acc["ct_gt3"].get(key, 0))
            continue
        state, cname = key.split(" | ", 1)
        city_rows.append({
            "城市": cname, "州": state, "事故数": int(cnt), "占比": cnt / total,
            "平均严重度": float(acc["ct_sev"].get(key, 0)) / cnt,
            ">3h 占比": float(acc["ct_gt3"].get(key, 0)) / cnt,
            "夜间占比": float(acc["ct_night"].get(key, 0)) / cnt,
        })
    if rest_n > 0:
        city_rows.append({
            "城市": "其余 %d 个城市" % max(len(ct_n) - top, 0), "州": "—",
            "事故数": int(rest_n), "占比": rest_n / total,
            "平均严重度": rest_sev / rest_n, ">3h 占比": rest_gt3 / rest_n,
            "夜间占比": rest_night / rest_n,
        })

    years = sorted({k[2:] for k in acc if k.startswith("y_")})
    year_rows = []
    for s in states:
        cnt = float(st_n.get(s, 0))
        if cnt <= 0:
            continue
        row = {"州": s}
        for y in years:
            row[y] = int(float(acc["y_" + y].get(s, 0)))
        row["合计"] = int(cnt)
        year_rows.append(row)

    return {"total": total, "states": state_rows, "cities": city_rows,
            "years": years, "year_rows": year_rows, "n_cities": int(len(ct_n))}


def write_region_sheets(wb, d):
    """把区域统计写入 04 工作簿的第 6–8 页：州 / 城市 / 州×年份。"""
    head_fill = PatternFill("solid", fgColor="1F4E79")
    zebra = PatternFill("solid", fgColor="F2F6FB")

    def write_sheet(ws, header, rows, widths, fmts=None, title=None):
        r0 = 1
        if title:
            ws["A1"] = title
            ws["A1"].font = Font(bold=True, size=13, color="1F4E79")
            ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(header))
            r0 = 3
        for j, h in enumerate(header, 1):
            c = ws.cell(r0, j, h)
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = head_fill
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for i, row in enumerate(rows):
            for j, h in enumerate(header, 1):
                c = ws.cell(r0 + 1 + i, j, row[h])
                if i % 2 == 1:
                    c.fill = zebra
                if fmts and h in fmts:
                    c.number_format = fmts[h]
                c.alignment = Alignment(vertical="center")
        for j, w in enumerate(widths, 1):
            ws.column_dimensions[get_column_letter(j)].width = w
        ws.row_dimensions[r0].height = 30
        ws.freeze_panes = ws.cell(r0 + 1, 2)
        ws.auto_filter.ref = "A%d:%s%d" % (r0, get_column_letter(len(header)), r0 + len(rows))

    ws = wb.create_sheet("6_州统计")
    pct = {k: "0.00%" for k in ("占比", "1级", "2级", "3级", "4级",
                                "≤15min", "15-60min", "1-3h", ">3h", "夜间占比")}
    pct.update({"事故数": "#,##0", "train": "#,##0", "val": "#,##0",
                "test": "#,##0", "平均严重度": "0.000"})
    write_sheet(ws, list(d["states"][0].keys()), d["states"],
                [7, 9, 8, 9, 8, 8, 9, 7, 7, 7, 7, 9, 10, 8, 7, 9], pct,
                title="各州事故统计（按事故数降序，共 %d 个州/地区）" % len(d["states"]))

    ws = wb.create_sheet("7_城市统计")
    pct2 = {"事故数": "#,##0", "占比": "0.00%", "平均严重度": "0.000",
            ">3h 占比": "0.00%", "夜间占比": "0.00%"}
    write_sheet(ws, list(d["cities"][0].keys()), d["cities"],
                [26, 7, 9, 8, 9, 9, 9], pct2,
                title="城市事故统计（前 300 个城市 + 其余汇总，共 %d 个城市）" % d["n_cities"])

    ws = wb.create_sheet("8_州×年份")
    header = ["州"] + d["years"] + ["合计"]
    fmts = {y: "#,##0" for y in d["years"]}
    fmts["合计"] = "#,##0"
    write_sheet(ws, header, d["year_rows"], [7] + [9] * (len(d["years"]) + 1), fmts,
                title="各州逐年事故数（用于判断数据覆盖漂移）")
    return d


FINAL = os.path.join(BASE, "08_Final_Data.csv")
FINAL_LOG = os.path.join(BASE, "09_Final_Log.csv")
WEATHER_WINDOW_MIN = 30          # 事故时间前后允许的天气观测窗口（分钟）
FINAL_DROP = ["end_lat", "end_lng", "wind_chill_c"]
WX_FLAG_COLS = ["temperature_c", "humidity_pct", "pressure_hpa", "visibility_km",
                "wind_speed_kmh", "wind_direction", "weather_condition"]


def run_finalize(window=WEATHER_WINDOW_MIN):
    """在 03 的基础上生成建模版数据 08：删事后列、处理缺失、按时间窗匹配天气。"""
    t0 = time.time()
    n_in = n_out = miss_ts = out_win = after_ev = wx_partial = 0
    buckets = {"[-30,-10)": 0, "[-10,0)": 0, "[0,10)": 0, "[10,30]": 0}
    nulls, dtypes = {}, {}
    fh = open(FINAL, "w", encoding="utf-8-sig", newline="")
    first = True
    try:
        for ch in pd.read_csv(CLEAN, chunksize=300_000, low_memory=False):
            n_in += len(ch)
            ch = ch.drop(columns=[c for c in FINAL_DROP if c in ch.columns])
            st = pd.to_datetime(ch["start_time"], errors="coerce")
            wt = pd.to_datetime(ch["weather_timestamp"], errors="coerce")
            lag = (st - wt).dt.total_seconds() / 60.0
            ch["weather_lag_min"] = lag.round(1)
            ch["weather_after"] = (lag < 0).astype("int8")
            ch["precip_isna"] = ch["precipitation_mm"].isna().astype("int8")
            ch["weather_missing_n"] = ch[WX_FLAG_COLS].isna().sum(axis=1).astype("int8")

            miss_ts += int(lag.isna().sum())
            ok = lag.notna() & (lag.abs() <= window)
            kept = ch[ok]
            out_win += int(len(ch) - len(kept))
            n_out += len(kept)
            k = kept["weather_lag_min"]
            after_ev += int((k < 0).sum())
            wx_partial += int(kept[WX_FLAG_COLS].isna().any(axis=1).sum())
            buckets["[-30,-10)"] += int(((k >= -window) & (k < -10)).sum())
            buckets["[-10,0)"] += int(((k >= -10) & (k < 0)).sum())
            buckets["[0,10)"] += int(((k >= 0) & (k < 10)).sum())
            buckets["[10,30]"] += int((k >= 10).sum())
            for c, v in kept.isna().sum().items():
                nulls[c] = nulls.get(c, 0) + int(v)
            if not dtypes:
                dtypes = {c: str(t) for c, t in kept.dtypes.items()}
            kept.to_csv(fh, header=first, index=False)
            first = False
    finally:
        fh.close()

    n = max(n_out, 1)
    raw_n = max(n_in, 1)
    rows = []

    def add(cat, obj, desc, action, cnt, note="", denom=None):
        d = max(int(denom or n), 1)
        rows.append([cat, obj, desc, action, f"{int(cnt):,}", f"{100.0 * cnt / d:.2f}%", note])

    add("总览", "03 → 08", "删事后列、处理缺失、天气按 ±%d 分钟时间窗匹配" % window,
        "输出 %s 行 / %d 列" % (f"{n_out:,}", len(dtypes)), n_in,
        "共删除 %s 行（%.2f%%）" % (f"{n_in - n_out:,}", 100.0 * (n_in - n_out) / raw_n), denom=raw_n)
    add("列处理", "end_lat / end_lng", "预测时点是事故发生当下，只需要起点坐标",
        "整列删除（缺失 47.22% 的问题随之消失）", 0, "全表 49 → 47 列", denom=raw_n)
    add("列处理", "wind_chill_c", "缺失 27.44%，且与 temperature_c 高度相关",
        "整列删除，改用 temperature_c（缺失 2.09%）", 0, "减少一列高缺失特征", denom=raw_n)
    add("缺失", "precipitation_mm", "缺失 28.58%，不能把空值当成“没有下雨”",
        "保留空值，不填 0；新增 precip_isna 标记（1=缺失）",
        int(nulls.get("precipitation_mm", 0)), "树模型可直接吃 NaN")
    add("缺失", "天气类 7 个字段", "单列缺失 2%–3%，风速约 7.7%",
        "各列独立保留空值；新增 weather_missing_n 记录每行缺了几项",
        wx_partial, "不因单列缺失丢整条记录")
    add("缺失", "weather_timestamp", "缺失 1.52%，无从判断观测时点是否合理",
        "整条删除（无法满足时间窗约束）", miss_ts, "与时间窗过滤一并处理", denom=raw_n)
    add("时间窗", "|weather_timestamp − start_time| ≤ %d 分钟" % window,
        "事故时点前后各 %d 分钟内的观测视为可用" % window,
        "保留；超出窗口的整条删除", out_win,
        "例：8:00 事故只接受 7:30–8:30 的观测", denom=raw_n)
    add("时点不匹配", "weather_after", "窗口内约一半是事故之后的观测（未来信息）",
        "保留并打标：weather_after = 1 表示观测晚于事故", after_ev,
        "严格实验只用 weather_lag_min ≥ 0；窗口内分布 [-30,-10)=%s，[-10,0)=%s，[0,10)=%s，[10,30]=%s"
        % (f"{buckets['[-30,-10)']:,}", f"{buckets['[-10,0)']:,}",
           f"{buckets['[0,10)']:,}", f"{buckets['[10,30]']:,}"))
    add("缺失", "duration_min", "%s 条为 >24 小时置空（异常时长）" % f"{int(nulls.get('duration_min', 0)):,}",
        "整行保留，空值保留", int(nulls.get("duration_min", 0)), "做等级预测不受影响")
    add("缺失", "city", "仅 %s 条为空" % f"{int(nulls.get('city', 0)):,}",
        "保留空值，不填充", int(nulls.get("city", 0)), "可后续按州补齐")

    log = pd.DataFrame(rows, columns=["类别", "对象/字段", "问题描述", "处理方式", "影响行数", "占比", "备注"])
    log.insert(0, "序号", range(1, len(log) + 1))
    log.to_csv(FINAL_LOG, index=False, encoding="utf-8-sig")

    _write_final_sheet(dtypes, nulls, n_out, miss_ts, out_win, after_ev)
    print(f"08 建模版完成 | {n_in:,} 行 -> {n_out:,} 行（删 {n_in - n_out:,}）| "
          f"天气窗口 ±{window} 分钟 | 事故后观测占比 {100.0 * after_ev / n:.1f}% | "
          f"耗时 {time.time() - t0:.0f}s", flush=True)
    return {"n_in": n_in, "n_out": n_out, "miss_ts": miss_ts, "out_win": out_win,
            "after_ev": after_ev, "buckets": buckets}


ROLE = {"accident_id": "标识", "split": "划分", "severity": "标签",
        "end_time": "非特征（事后）", "duration_min": "标签（辅助）",
        "duration_class": "标签（辅助）", "distance_km": "非特征（事后）",
        "description": "非特征（事后）"}


def _write_final_sheet(dtypes, nulls, n_out, miss_ts, out_win, after_ev):
    """把建模版字段表写入 04 工作簿的「9_建模版」页。"""
    info = {f[0]: (f[1], f[2]) for f in FIELDS}
    extra = {
        "weather_lag_min": ("天气滞后分钟", "事故时间减天气观测时间，正数=观测在事故之前"),
        "weather_after": ("观测是否晚于事故", "1=天气观测发生在事故之后（潜在未来信息）"),
        "precip_isna": ("降水缺失标记", "1=precipitation_mm 为空，空值不等于 0 降水"),
        "weather_missing_n": ("天气缺失项数", "该行在 7 个天气字段中缺了几项（0–7）"),
    }
    wb = load_workbook(XLSX)
    if "9_建模版" in wb.sheetnames:
        del wb["9_建模版"]
    ws = wb.create_sheet("9_建模版")
    header = ["序号", "字段", "中文名", "数据类型", "缺失率", "角色", "说明"]
    ws.append(header)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E79")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    n = max(n_out, 1)
    r = 0
    for col in dtypes:
        cn, desc = info.get(col, extra.get(col, (col, "")))
        r += 1
        ws.append([r, col, cn, dtypes[col], "%.2f%%" % (100.0 * nulls.get(col, 0) / n),
                   ROLE.get(col, "特征"), desc])
    widths = [5, 22, 18, 12, 9, 14, 44]
    for j, w in enumerate(widths, 1):
        ws.column_dimensions[get_column_letter(j)].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
            c.font = Font(size=9.5)
    for i in range(2, ws.max_row + 1):
        if i % 2 == 1:
            for c in ws[i]:
                c.fill = PatternFill("solid", fgColor="F2F6FB")
    autofit_rows(ws, widths)
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = "A1:G%d" % ws.max_row
    wb.save(XLSX)


def run_docs():
    S = json.load(open(STATS, encoding="utf-8"))
    log = pd.read_csv(LOG, dtype=str).fillna("")
    log = log[["序号", "类别", "对象/字段", "问题描述", "影响行数", "占比", "处理方式", "备注"]]
    cached = None
    if os.path.exists(S2):
        cached = json.load(open(S2, encoding="utf-8"))
    if (cached and cached.get("rows") == S["rows_clean"]
            and cached.get("cols") == S["files"]["clean_cols"]
            and cached.get("split") == S["split"]):
        print("复用已有扫描结果 …", flush=True)
        s2 = cached
    else:
        print("扫描清洗后数据 …", flush=True)
        s2 = scan_split_stats()
    print("rows=%d cols=%d split=%s" % (s2["rows"], s2["cols"], s2["split"]), flush=True)
    build_xlsx(S, s2, log)
    build_docx(S, s2)
    print("OK:", XLSX, DOCX, flush=True)

def main():
    if "--selftest" in sys.argv:
        _selftest()
        return
    if "--docs-only" in sys.argv:
        run_docs()
        return
    if "--final-only" in sys.argv:
        run_finalize()
        return
    run_cleaning()
    run_docs()
    run_finalize()


if __name__ == "__main__":
    main()
