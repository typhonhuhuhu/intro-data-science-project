"""天气填补及模型输入转换。统计量仅拟合训练集，transform 不读取目标列。"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_WEATHER = ["temperature_c", "humidity_pct", "pressure_hpa",
                   "visibility_km", "wind_speed_kmh"]
CATEGORY_WEATHER = ["weather_condition", "wind_direction"]
GROUP_KEYS = ["state", "county", "month"]
METHODS = ("global", "region_month", "temporal_region")


def cross_boundary_to_train(frame):
    """按用户约定，将跨 2021 或 2022 截止时刻的事故划入训练集。"""
    result = frame.copy()
    start = pd.to_datetime(result["start_time"], format="mixed", errors="coerce")
    end = pd.to_datetime(result["end_time"], format="mixed", errors="coerce")
    cross = pd.Series(False, index=result.index)
    for cutoff in [pd.Timestamp("2021-01-01"), pd.Timestamp("2022-01-01")]:
        cross |= start.lt(cutoff) & end.ge(cutoff)
    result.loc[cross, "split"] = "train"
    return result, int(cross.sum())


def context(frame):
    data = frame.copy().reset_index(drop=True)
    start = pd.to_datetime(data["start_time"], format="mixed", errors="coerce")
    data["month"] = start.dt.month
    for column in ["state", "county"]:
        data[column] = data[column].astype("string").fillna("<unknown>").str.strip().str.casefold()
    # 同站同一时区，以当地时间比较，避免跨时区直接比较时钟数值。
    data["_station"] = (data["airport_code"].astype("string") + "|" +
                        data["timezone"].astype("string"))
    data["_time"] = pd.to_datetime(data["weather_timestamp"], format="mixed", errors="coerce")
    data["_query"] = start
    return data


class WeatherImputer:
    """先同站近期观测，再地区月份中位数，最后整体中位数。"""

    def __init__(self, method="temporal_region", min_group=30, minutes=30, bidirectional=False):
        if method not in METHODS:
            raise ValueError("未知填补方法")
        self.method = method
        self.min_group = min_group
        self.minutes = minutes
        self.bidirectional = bidirectional

    def fit(self, frame):
        if frame.empty or not frame["split"].eq("train").all():
            raise ValueError("填补器只能拟合非空训练集")
        data = context(frame)
        self.medians_ = data[NUMERIC_WEATHER].median()
        if self.medians_.isna().any():
            raise ValueError("训练集中存在整列缺失的数值天气字段，无法计算中位数")
        self.groups_ = {}
        for keys in [GROUP_KEYS, ["state", "month"]]:
            stats = data.groupby(keys)[NUMERIC_WEATHER].agg(["median", "count"])
            self.groups_[tuple(keys)] = stats
        self.observed_ = data[["_station", "_time"] + NUMERIC_WEATHER + CATEGORY_WEATHER].copy()
        return self

    def temporal_values(self, query, observed, column, direction="backward"):
        bank = observed[["_station", "_time", column]].dropna()
        # 重复引用的气象观测只计一次。不同记录数值矛盾时不用于补值。
        grouped = bank.groupby(["_station", "_time"])[column]
        unique = grouped.nunique()
        bank = grouped.first().loc[unique.eq(1)].reset_index()
        left = query[["_station", "_query"]].dropna().reset_index(names="_row")
        values = pd.Series(index=query.index, dtype="object")
        if left.empty or bank.empty:
            return values
        merged = pd.merge_asof(
            left.sort_values("_query"), bank.sort_values("_time"),
            left_on="_query", right_on="_time", by="_station", direction=direction,
            tolerance=pd.Timedelta(minutes=self.minutes), allow_exact_matches=True,
        )
        values.loc[merged["_row"]] = merged[column].to_numpy()
        return values

    def transform(self, frame):
        data = context(frame)
        result = frame.copy().reset_index(drop=True)
        for column in NUMERIC_WEATHER:
            result[column] = pd.to_numeric(result[column], errors="coerce").astype(float)
        for column in CATEGORY_WEATHER:
            result[column] = result[column].astype("string")
        # 当前批中的实际观测可提供邻近时间参照，补出的值不回灌。
        observed = pd.concat([self.observed_, data[self.observed_.columns]], ignore_index=True)
        for column in NUMERIC_WEATHER + CATEGORY_WEATHER:
            original_missing = result[column].isna()
            result[column + "_was_missing"] = original_missing.astype("int8")
            result[column + "_fill_source"] = "observed"
            if self.method == "temporal_region":
                nearby = self.temporal_values(data, observed, column)
                if column in NUMERIC_WEATHER:
                    nearby = pd.to_numeric(nearby)
                if self.bidirectional:
                    later = self.temporal_values(data, observed, column, direction="forward")
                    if column in NUMERIC_WEATHER:
                        nearby = pd.concat([pd.to_numeric(nearby), pd.to_numeric(later)], axis=1).mean(axis=1)
                    else:
                        nearby = nearby.where(later.isna() | nearby.eq(later))
                mask = result[column].isna() & nearby.notna()
                result.loc[mask, column] = nearby.loc[mask]
                source = "two_sided_offline" if self.bidirectional else "prior_station"
                result.loc[mask, column + "_fill_source"] = source
            if column in NUMERIC_WEATHER:
                if self.method != "global":
                    for keys, stats in self.groups_.items():
                        indexed = pd.MultiIndex.from_frame(data[list(keys)])
                        medians = stats[(column, "median")].reindex(indexed).to_numpy()
                        counts = stats[(column, "count")].reindex(indexed).to_numpy()
                        mask = result[column].isna() & (counts >= self.min_group) & pd.notna(medians)
                        result.loc[mask, column] = medians[mask]
                        result.loc[mask, column + "_fill_source"] = "_".join(keys)
                mask = result[column].isna()
                result.loc[mask, column] = self.medians_[column]
                result.loc[mask, column + "_fill_source"] = "global"
                result[column] = pd.to_numeric(result[column])
            else:
                mask = result[column].isna()
                result.loc[mask, column] = "Unknown"
                result.loc[mask, column + "_fill_source"] = "unknown"
        result.index = frame.index
        return result


def compare_imputation(training, validation, fraction=0.1, seed=42, min_group=30):
    """遮蔽验证集已知天气，同站同刻的重复引用一起遮蔽，输出各字段 MAE。"""
    rng = np.random.default_rng(seed)
    masked = validation.copy().reset_index(drop=True)
    original = masked.copy()
    selected = {}
    keys = context(masked)[["_station", "_time"]].astype("string").agg("|".join, axis=1)
    for column in NUMERIC_WEATHER:
        available = masked[column].notna()
        observations = keys.loc[available].unique()
        chosen = rng.choice(observations, size=int(len(observations) * fraction), replace=False)
        selected[column] = available & keys.isin(chosen)
        masked.loc[keys.isin(chosen), column] = np.nan
    # 比较仅使用训练期拟合的统计量，验证观测独立作为上下文。
    rows = []
    for name in [*METHODS, "temporal_bidirectional_offline"]:
        method = "temporal_region" if name == "temporal_bidirectional_offline" else name
        imputer = WeatherImputer(method, min_group=min_group,
                                 bidirectional=name == "temporal_bidirectional_offline").fit(training)
        bank_keys = imputer.observed_[["_station", "_time"]].astype("string").agg("|".join, axis=1)
        for column, mask in selected.items():
            imputer.observed_.loc[bank_keys.isin(keys.loc[mask]), column] = np.nan
        filled = imputer.transform(masked)
        for column, mask in selected.items():
            error = (filled.loc[mask, column] - original.loc[mask, column]).abs()
            rows.append({"method": name, "field": column, "masked_rows": int(mask.sum()),
                         "mae": float(error.mean()) if len(error) else None})
    return pd.DataFrame(rows)


class ModelInputs:
    """先派生时间及规范类别，编码和标准化只在训练集拟合。街道默认排除。"""

    def __init__(self, with_street=False):
        self.with_street = with_street

    def frame(self, data):
        start = pd.to_datetime(data["start_time"], format="mixed", errors="coerce")
        result = data[NUMERIC_WEATHER + ["start_lat", "start_lng", "weather_missing_n"]].copy()
        hour = start.dt.hour + start.dt.minute / 60
        for name, values, period in [("hour", hour, 24), ("weekday", start.dt.dayofweek, 7),
                                      ("month", start.dt.month - 1, 12)]:
            result[name + "_sin"] = np.sin(2 * np.pi * values / period)
            result[name + "_cos"] = np.cos(2 * np.pi * values / period)
        categories = ["state", "county", "city", "zipcode", "sunrise_sunset"] + CATEGORY_WEATHER
        facilities = ["amenity", "bump", "crossing", "give_way", "junction", "no_exit",
                      "railway", "roundabout", "station", "stop", "traffic_calming", "traffic_signal"]
        for column in facilities:
            result[column] = data[column]
        for column in categories:
            result[column] = data[column].astype("string").str.strip().str.casefold().fillna("unknown")
        for column in NUMERIC_WEATHER + CATEGORY_WEATHER:
            result[column + "_was_missing"] = data[column + "_was_missing"]
        if self.with_street:
            street = data["street"].astype("string").str.strip().str.casefold().str.replace(r"\s+", " ", regex=True)
            result["street_key"] = result["state"] + "|" + result["city"] + "|" + street.fillna("unknown")
        return result

    def fit(self, data):
        if not data["split"].eq("train").all():
            raise ValueError("输入编码器只能拟合训练集")
        frame = self.frame(data)
        categories = frame.select_dtypes(include=["string", "object"]).columns.tolist()
        numeric = [column for column in frame if column not in categories]
        self.pipeline_ = ColumnTransformer([
            ("numeric", Pipeline([("missing", SimpleImputer(strategy="median", keep_empty_features=True)),
                                  ("scale", StandardScaler())]), numeric),
            ("category", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20,
                                       sparse_output=True), categories),
        ])
        self.pipeline_.fit(frame)
        return self

    def transform(self, data):
        return self.pipeline_.transform(self.frame(data))
