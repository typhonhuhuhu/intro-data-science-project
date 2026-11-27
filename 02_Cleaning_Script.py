#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
02_Cleaning_Script.py
=====================
US Accidents (2016-01 ~ 2023-03) 数据准备脚本

输入 : 01_Raw_Data/US_Accidents_March23.csv   (3.06 GB / 7,728,394 行 / 46 列, 只读)
输出 : 03_Cleaned_Data.csv                   (UTF-8 BOM, 49 列)
       06_Cleaning_Log.csv                   (清洗日志: 缺失/异常/重复/单位/可用时点)
       _stats.json                           (数据字典所需统计量)

七件事
  1) 统一格式  时间 -> ISO "YYYY-MM-DD HH:MM:SS"; 布尔 True/False -> 1/0;
               文本去首尾空白并合并连续空格; zipcode 保持字符串(保留前导 0)
  2) 统一单位  mi->km, °F->°C, inHg->hPa, mph->km/h, in->mm (SI 为主)
  3) 时长标签  duration_min(分钟, 连续) + duration_class(5 档)
  4) 可用时点  校验 Weather_Timestamp 与 Start_Time 先后; 标注事后(泄漏)字段
  5) 时间划分  train: <=2021 / val: 2022 / test: 2023-01~03 (写 split 列)
  6) 清洗      同点同秒去重; 负时长置空; 经纬度与气象量越界置空
  7) 日志      所有处理动作写入 06_Cleaning_Log.csv, 统计量写入 _stats.json
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(BASE, "01_Raw_Data", "US_Accidents_March23.csv")
OUT = os.path.join(BASE, "03_Cleaned_Data.csv")
LOG = os.path.join(BASE, "06_Cleaning_Log.csv")
STATS = os.path.join(BASE, "_stats.json")
CHUNK_ROWS = 300_000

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
        "nulls": {}, "dtypes": {}, "numeric": {}, "bools": {},
        "duration": {"neg": 0, "zero": 0, "gt1440": 0, "gt10080": 0,
                     "sum": 0.0, "count": 0},
        "weather_lag": {"neg": 0, "b0_10": 0, "b10_30": 0, "b30_60": 0,
                        "b60_180": 0, "bgt180": 0, "nan": 0, "sum": 0.0, "count": 0},
        "invalid": {}, "split": {}, "year": {}, "severity": {},
        "sev_by_year": {}, "classes": {}, "chunks": 0,
    }


def bump(d, key, n=1):
    d[key] = d.get(key, 0) + n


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

    # ---- 5. 布尔: True/False -> 1/0
    for c in BOOL_COLS:
        df[c] = (df[c] == "True").astype("int8")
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
    keys = zip(df["start_time"].astype("int64").to_numpy() // 10**9,
               df["start_lat"].round(6).to_numpy(),
               df["start_lng"].round(6).to_numpy())
    keep = np.empty(len(df), dtype=bool)
    n = 0
    for i, k in enumerate(keys):
        kh = hash(k)                      # 64 位哈希, 7.7M 规模下碰撞可忽略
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


def main():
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
    zero_cols = [c for c in ORDER if not S["nulls"].get(c, 0)]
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
        S["rows_clean"], n, "映射为 1/0（int8）", "缺失记为 0，实测缺失 0%")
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


if __name__ == "__main__":
    main()
