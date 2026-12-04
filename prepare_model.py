#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""复用可视化脚本的 03_Cleaned_Data.csv，生成建模数据与处理日志。

先运行 clean_data.py，再运行本文件。
默认仅根据训练集选择天气时间窗，验证集和测试集只统计保留率。
输出 08_Severity_Data.csv、08_Duration_Data.csv、09_Final_Log.csv。
两份数据分别保留 severity、duration_min 作为唯一目标列，并按各自标签筛选有效记录。
split 用于选择训练/验证/测试集；训练时从各表中排除 split 和该表的目标列。
start_time、街道及天气等输入列仍需在训练流水线中派生、编码和处理缺失。
首版移除降水量及其缺失标记，七项其他天气字段同时缺失两项及以上的记录剔除。
单项天气缺失按 --imputation 指定方案填补，默认同站近期观测＋地区月份中位数。
--compare-imputation 仅打印遮蔽比较结果；编码接口见 weather_processing.ModelInputs。
--weather-window 可指定事故前窗口分钟数；--final-only 兼容原调用方式。
--docs-only 与 --selftest 委托给第一份脚本。
"""
import argparse
from contextlib import ExitStack
import importlib.util
import os
from pathlib import Path
import time
from tempfile import TemporaryDirectory

from weather_processing import WeatherImputer, compare_imputation, cross_boundary_to_train

import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
BASE_SCRIPT = HERE / "clean_data.py"
spec = importlib.util.spec_from_file_location("accidents_base", BASE_SCRIPT)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

CLEAN = Path(base.OUT)
TASK_OUTPUTS = {
    "severity": Path(base.BASE) / "08_Severity_Data.csv",
    "duration_min": Path(base.BASE) / "08_Duration_Data.csv",
}
FINAL_LOG = Path(base.BASE) / "09_Final_Log.csv"
XLSX = Path(base.XLSX)
CHUNK_ROWS = base.CHUNK_ROWS
WINDOW_CANDIDATES = (10, 15, 20, 30, 45, 60, 90, 120, 180)
COVERAGE_TARGET = 0.95
TARGET_COLUMNS = ("severity", "duration_min")
WEATHER_COLUMNS = ("temperature_c", "humidity_pct", "pressure_hpa", "visibility_km",
                   "wind_speed_kmh", "wind_direction", "weather_condition")
DROP_REASONS = {
    "precipitation_mm": "降水量留待后续版本使用，基础清洗表保留原值",
    "precip_isna": "降水量留待后续版本使用，首版同时移除其缺失标记",
    "accident_id": "记录标识，用于追溯；原值保留在基础清洗表",
    "source": "数据采集来源，不属于网站情景输入",
    "end_time": "事故结束后获得，duration_min 已保留为目标",
    "end_lat": "事后受影响路段终点",
    "end_lng": "事后受影响路段终点",
    "distance_km": "事后测定的交通影响范围",
    "description": "包含事故后果和处置信息",
    "duration_class": "由时长目标直接派生，两项预测均不使用它作为输入",
    "wind_chill_c": "与气温高度相关，保留 temperature_c",
    "civil_twilight": "统一采用 sunrise_sunset 表示昼夜，精简多套晨昏口径",
    "nautical_twilight": "统一采用 sunrise_sunset 表示昼夜，精简多套晨昏口径",
    "astronomical_twilight": "统一采用 sunrise_sunset 表示昼夜，精简多套晨昏口径",
    "weather_timestamp": "仅用于天气时间窗校验，校验后移除",
    "airport_code": "气象站标识，不属于网站情景输入",
}


def weather_lag(frame):
    """使用未舍入的分钟差筛选，正数表示事故前的观测。"""
    start = pd.to_datetime(frame["start_time"], format="mixed", errors="coerce")
    weather = pd.to_datetime(frame["weather_timestamp"], format="mixed", errors="coerce")
    return (start - weather).dt.total_seconds() / 60


def normalize_zipcode(values):
    """统一为五位 ZIP，保留缺失；修复数字读取造成的前导零丢失。"""
    text = values.astype("string").str.strip().str.replace(r"\.0+$", "", regex=True)
    short = text.str.fullmatch(r"[0-9]{1,5}", na=False)
    extended = text.str.fullmatch(r"[0-9]{5}-[0-9]{4}|[0-9]{9}", na=False)
    normalized = pd.Series(pd.NA, index=values.index, dtype="string")
    normalized.loc[short] = text.loc[short].str.zfill(5)
    normalized.loc[extended] = text.loc[extended].str.slice(0, 5)
    return normalized.mask(normalized.eq("00000"))


def inspect_windows(clean_path=CLEAN):
    """选择依据仅来自 train，按数据原有 split 保持时间划分。"""
    counts = {}
    unique = {name: set() for name in ("country", "turning_loop")}
    columns = ["split", "start_time", "weather_timestamp", *unique]
    for chunk in pd.read_csv(clean_path, usecols=columns, dtype="string", chunksize=CHUNK_ROWS):
        lag = weather_lag(chunk)
        for split, indexes in chunk.groupby("split").groups.items():
            values = lag.loc[indexes]
            row = counts.setdefault(split, {"total": 0, "missing": 0, "future": 0,
                                             "past": 0, **{w: 0 for w in WINDOW_CANDIDATES}})
            row["total"] += len(values)
            row["missing"] += int(values.isna().sum())
            row["future"] += int(values.lt(0).sum())
            row["past"] += int(values.ge(0).sum())
            for window in WINDOW_CANDIDATES:
                row[window] += int(values.between(0, window).sum())
        train = chunk[chunk["split"].eq("train")]
        for column, seen in unique.items():
            seen.update(train[column].dropna().unique())
    train = counts.get("train", {})
    if not train.get("past"):
        raise ValueError("训练集没有有效的事前天气观测，无法选择时间窗。")
    selected = next((w for w in WINDOW_CANDIDATES
                     if train[w] / train["past"] >= COVERAGE_TARGET), WINDOW_CANDIDATES[-1])
    constants = [column for column, values in unique.items() if len(values) <= 1]
    return counts, selected, constants


def build_task_frames(frame):
    """共用输入列；两个任务独立校验标签，另一项任务的标签完全移除。"""
    features = frame.drop(columns=list(TARGET_COLUMNS))
    severity = pd.to_numeric(frame["severity"], errors="coerce")
    duration = pd.to_numeric(frame["duration_min"], errors="coerce")
    severity_valid = severity.isin([1, 2, 3, 4])
    duration_valid = duration.between(0, 1440)
    classification = features.loc[severity_valid].copy()
    classification["severity"] = severity.loc[severity_valid].astype("int8")
    regression = features.loc[duration_valid].copy()
    regression["duration_min"] = duration.loc[duration_valid]
    return {"severity": classification, "duration_min": regression}


def filter_weather_missing(frame):
    """仅统计七项原始天气字段，避免重复计算标记列、标签或后版输入。"""
    missing_count = frame[list(WEATHER_COLUMNS)].isna().sum(axis=1)
    retained = frame.loc[missing_count.le(1)].copy()
    retained["weather_missing_n"] = missing_count.loc[retained.index].astype("int8")
    return retained, int(missing_count.ge(2).sum())


def write_final_sheet(tasks, window, dropped):
    if not XLSX.exists():
        return
    workbook = load_workbook(XLSX)
    if "9_建模版" in workbook.sheetnames:
        del workbook["9_建模版"]
    field_info = {f[0]: (f[1], f[2]) for f in base.FIELDS}
    field_info.update({
        "zipcode": ("五位邮编", "字符串，保留前导零；ZIP+4 取前五位；非法值置空"),
        "precip_isna": ("降水缺失标记", "1=降水缺失，空值继续保留"),
        "weather_missing_n": ("天气缺失项数", "七项天气字段中缺失项数，不含降水"),
    })
    for target, sheet_name in (("severity", "9_等级数据"), ("duration_min", "10_时长数据")):
        if sheet_name in workbook.sheetnames:
            del workbook[sheet_name]
        sheet = workbook.create_sheet(sheet_name)
        sheet.append(["字段", "中文名", "数据类型", "缺失率", "角色", "说明"])
        stats = tasks[target]
        for column, dtype in stats["dtypes"].items():
            title, description = field_info.get(column, (column, "填补前缺失标记或填补来源，可用于核查"))
            role = "特征"
            if column == target:
                role = "目标；禁止作为输入"
            if column == "split":
                role = "时间划分；禁止作为输入"
            sheet.append([column, title, dtype, stats["nulls"].get(column, 0) / stats["rows"], role, description])
            sheet.cell(sheet.max_row, 4).number_format = "0.00%"
        sheet.append(["数据文件", TASK_OUTPUTS[target].name])
        sheet.append(["有效行数", stats["rows"]])
        sheet.append(["天气窗口", "事故前 0～%s 分钟" % window])
        sheet.append(["删除字段", "、".join(dropped)])
        widths = [24, 20, 14, 12, 25, 64]
        for index, width in enumerate(widths, 1):
            sheet.column_dimensions[base.get_column_letter(index)].width = width
        for row in sheet.iter_rows():
            for cell in row:
                cell.alignment = base.Alignment(wrap_text=True, vertical="top")
        for cell in sheet[1]:
            cell.font = base.Font(bold=True, color="FFFFFF")
            cell.fill = base.PatternFill("solid", fgColor=base.DARK)
        base.autofit_rows(sheet, widths)
        sheet.freeze_panes = "B2"
    temporary = XLSX.with_name(XLSX.stem + ".tmp.xlsx")
    workbook.save(temporary)
    os.replace(temporary, XLSX)


def load_weather_reference(window, include_validation=False):
    """仅载入填补所需字段；不生成文件。"""
    training, validation = [], []
    columns = ["split", "state", "county", "airport_code", "timezone", "start_time",
               "weather_timestamp"] + list(WEATHER_COLUMNS)
    for chunk in pd.read_csv(CLEAN, chunksize=CHUNK_ROWS, low_memory=False):
        chunk, _ = cross_boundary_to_train(chunk)
        chunk = chunk.loc[weather_lag(chunk).between(0, window)]
        chunk, _ = filter_weather_missing(chunk)
        training.append(chunk.loc[chunk["split"].eq("train"), columns])
        if include_validation:
            validation.append(chunk.loc[chunk["split"].eq("val"), columns])
    train = pd.concat(training, ignore_index=True)
    val = pd.concat(validation, ignore_index=True) if include_validation else pd.DataFrame()
    return train, val


def run_finalize(window=None, imputation="temporal_region"):
    if not CLEAN.is_file():
        raise FileNotFoundError("请先运行 %s，生成 %s" % (BASE_SCRIPT.name, CLEAN))
    started = time.time()
    counts, selected, constants = inspect_windows(CLEAN)
    if window is None:
        window = selected
    if window <= 0:
        raise ValueError("天气时间窗必须大于 0 分钟。")
    print("天气窗口选为事故前 0～%g 分钟，选择依据来自训练集。" % window, flush=True)
    training_weather, _ = load_weather_reference(window)
    imputer = WeatherImputer(imputation).fit(training_weather)
    del training_weather
    dropped = {**DROP_REASONS, **{c: "训练集常量列" for c in constants}}
    totals = {"in": 0, "out": 0, "missing": 0, "future": 0, "stale": 0,
              "zipcode_changed": 0, "zipcode_invalid": 0, "weather_multiple_missing": 0, "cross_boundary_train": 0}
    tasks = {target: {"rows": 0, "invalid_target": 0, "splits": {}, "nulls": {}, "dtypes": {}}
             for target in TASK_OUTPUTS}
    with TemporaryDirectory(dir=base.BASE, prefix=".model-data-") as directory:
        temporary_paths = {target: Path(directory) / path.name for target, path in TASK_OUTPUTS.items()}
        with ExitStack() as stack:
            outputs = {target: stack.enter_context(path.open("w", encoding="utf-8-sig", newline=""))
                       for target, path in temporary_paths.items()}
            first = True
            for chunk in pd.read_csv(CLEAN, chunksize=CHUNK_ROWS, dtype={"zipcode": "string"}, low_memory=False):
                chunk, crossed = cross_boundary_to_train(chunk)
                totals["cross_boundary_train"] += crossed
                lag = weather_lag(chunk)
                totals["in"] += len(chunk)
                totals["missing"] += int(lag.isna().sum())
                totals["future"] += int(lag.lt(0).sum())
                totals["stale"] += int(lag.gt(window).sum())
                kept = chunk.loc[lag.between(0, window)].copy()
                kept, removed = filter_weather_missing(kept)
                totals["weather_multiple_missing"] += removed
                original_zip = kept["zipcode"]
                kept["zipcode"] = normalize_zipcode(original_zip)
                totals["zipcode_invalid"] += int((original_zip.notna() & kept["zipcode"].isna()).sum())
                totals["zipcode_changed"] += int((original_zip.notna() & kept["zipcode"].notna()
                                                   & original_zip.ne(kept["zipcode"])).sum())
                kept = imputer.transform(kept)
                kept = kept.drop(columns=list(dropped), errors="ignore")
                totals["out"] += len(kept)
                for target, data in build_task_frames(kept).items():
                    stats = tasks[target]
                    stats["rows"] += len(data)
                    stats["invalid_target"] += len(kept) - len(data)
                    for split, count in data["split"].value_counts().items():
                        stats["splits"][split] = stats["splits"].get(split, 0) + int(count)
                    for column, count in data.isna().sum().items():
                        stats["nulls"][column] = stats["nulls"].get(column, 0) + int(count)
                    stats["dtypes"] = {column: str(dtype) for column, dtype in data.dtypes.items()}
                    data.to_csv(outputs[target], header=first, index=False)
                first = False
        for target, stats in tasks.items():
            if not stats["rows"]:
                raise ValueError("%s 没有有效标签，无法生成训练数据。" % target)
        rows = []

        def log(category, item, action, count=0, note=""):
            rows.append([category, item, action, count, note])

        log("划分", "跨截止日期", "开始早于、结束达到或晚于 2021/2022 截止时刻的记录归入训练集", totals["cross_boundary_train"], "按用户约定；此方案不能解释为严格历史时点部署评估")
        log("填补", imputation, "统计量仅拟合最终训练集；同站观测最多向前 30 分钟，地区组至少 30 个有效观测")
        log("总览", "03 → 两项任务", "共用天气与字段处理；分别筛选目标标签", totals["out"])
        log("窗口选择", "事故前天气", "最短候选窗覆盖至少 95% 训练集事前观测；上限 180 分钟",
            window, "本次自动选择 %g 分钟；实际采用 %g 分钟" % (selected, window))
        for split, values in counts.items():
            for candidate in WINDOW_CANDIDATES:
                coverage = values[candidate] / max(values["past"], 1)
                retention = values[candidate] / max(values["total"], 1)
                log("候选窗口", "%s / %d 分钟" % (split, candidate), "仅事故前观测",
                    values[candidate], "事前观测覆盖 %.4f%%；原集合保留 %.4f%%" % (100 * coverage, 100 * retention))
            for target, stats in tasks.items():
                log("集合保留", "%s / %s" % (target, split), "沿用基础表的时间划分",
                    stats["splits"].get(split, 0), "过滤前 %d 行" % values["total"])
        for key, reason in (("missing", "天气时间缺失"), ("future", "事故后天气观测"),
                            ("stale", "事前观测超出窗口"), ("weather_multiple_missing", "七项天气字段同时缺失至少两项")):
            log("删除记录", reason, "按时间窗、天气完整度依次筛选；删除原因互斥", totals[key])
        for column, reason in dropped.items():
            log("删除字段", column, reason)
        log("邮编", "zipcode", "统一五位字符串，ZIP+4 取前五位；短整数补前导零", totals["zipcode_changed"])
        log("邮编", "非法邮编", "置空，保留整行", totals["zipcode_invalid"])
        for target, stats in tasks.items():
            log("任务输出", TASK_OUTPUTS[target].name, "唯一目标 %s；共 %d 列" % (target, len(stats["dtypes"])), stats["rows"])
            log("标签过滤", target, "等级限 1～4；时长限 0～1440 分钟；缺失或非法目标剔除",
                stats["invalid_target"], "仅按当前任务标签筛选，另一项标签已从该表移除")
        log("实验范围", "天气过滤", "输出适用于具备有效事前天气观测的事故",
            totals["in"] - totals["out"], "总体保留 %.4f%%；过滤可能改变地区、来源及等级构成" % (100 * totals["out"] / totals["in"]))
        frame = pd.DataFrame(rows, columns=["类别", "对象/字段", "处理方式", "影响行数/参数", "备注"])
        frame.insert(0, "序号", range(1, len(frame) + 1))
        log_temporary = Path(directory) / FINAL_LOG.name
        frame.to_csv(log_temporary, index=False, encoding="utf-8-sig")
        for target, path in TASK_OUTPUTS.items():
            os.replace(temporary_paths[target], path)
        os.replace(log_temporary, FINAL_LOG)
        write_final_sheet(tasks, window, dropped)
        print("建模数据完成 | 等级 %s 行 | 时长 %s 行 | %.1f 秒" %
              (format(tasks["severity"]["rows"], ","), format(tasks["duration_min"]["rows"], ","),
               time.time() - started), flush=True)
        return {"window": window, "counts": totals, "tasks": tasks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weather-window", type=float, choices=WINDOW_CANDIDATES)
    parser.add_argument("--imputation", choices=["global", "region_month", "temporal_region"], default="temporal_region")
    parser.add_argument("--compare-imputation", action="store_true")
    parser.add_argument("--final-only", action="store_true", help="兼容旧调用；默认即为后续处理")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--docs-only", action="store_true")
    modes.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        base._selftest()
        return
    if args.docs_only:
        base.run_docs()
        return
    if args.compare_imputation:
        window = args.weather_window
        if window is None:
            _, window, _ = inspect_windows(CLEAN)
        train, validation = load_weather_reference(window, include_validation=True)
        print(compare_imputation(train, validation).to_string(index=False))
        return
    run_finalize(args.weather_window, args.imputation)


if __name__ == "__main__":
    main()
