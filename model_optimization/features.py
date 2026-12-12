from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .common import DATA, TABLES, write
from .data import FACILITIES, NAT, WEATHER_CATEGORICAL, WEATHER_NUMERIC, epoch


GROUPS = {
    "time": ["hour", "dow", "month", "night", "hour_sin", "hour_cos", "month_sin", "month_cos"],
    "geo": ["lat", "lng", "state"],
    "road": ["road"],
    "facilities": list(FACILITIES),
    "weather": [*WEATHER_NUMERIC, *WEATHER_CATEGORICAL, "weather_missing"],
    "history20": ["count20", "hist20", "hist_space_time", "hist20_short", "hist20_long"],
    "history5": ["count5", "hist5", "hist5_short", "hist5_long"],
    "source": ["src"]
}
PORTABLE = ("time", "geo", "road", "facilities", "weather")
CATEGORICAL = ("state", "road", *WEATHER_CATEGORICAL, "src")


def duration_class(minutes):
    return np.searchsorted([60.0, 120.0], minutes, side="left").astype(np.int8)


def grouped_key(rows, km):
    # A cylindrical equal-area grid with true scale at the standard parallel.
    # Cell widths on the ground vary with latitude.
    scale = np.cos(np.deg2rad(37.5))
    x = 6371 * scale * np.deg2rad(rows["lng"] + 180)
    y = 6371 * np.sin(np.deg2rad(rows["lat"])) / scale
    valid = np.isfinite(x) & np.isfinite(y)
    key = np.full(len(rows), -1, np.int64)
    key[valid] = (x[valid] // km).astype(np.int64) * 10_000 + (y[valid] // km).astype(np.int64)
    return key


def purge_near(table, earlier, later, cutoff, minutes, meters):
    """Remove earlier near matches across a single chronological boundary."""
    radius = minutes * 60
    left = earlier[table["s"][earlier] >= cutoff - radius]
    right = later[table["s"][later] < cutoff + radius]
    left = left[np.isfinite(table["lat"][left]) & np.isfinite(table["lng"][left])]
    right = right[np.isfinite(table["lat"][right]) & np.isfinite(table["lng"][right])]
    if not len(left) or not len(right):
        return earlier, 0
    def points(ids):
        lat = np.deg2rad(table["lat"][ids].astype(float))
        lng = np.deg2rad(table["lng"][ids].astype(float))
        return 6371000 * np.column_stack((np.cos(lat) * np.cos(lng), np.cos(lat) * np.sin(lng), np.sin(lat)))
    nearest = cKDTree(points(right)).query_ball_point(points(left), meters)
    removed = [i for i, candidates in zip(left, nearest, strict=True) if candidates and
               np.any(np.abs(table["s"][right[candidates]] - table["s"][i]) <= radius)]
    return earlier[~np.isin(earlier, removed)], len(removed)


class Cohort:
    def __init__(self, protocol):
        self.protocol = protocol
        self.table = np.load(DATA / "cohort.npy", mmap_mode="r")
        self.order = np.load(DATA / "utc_order.npy", mmap_mode="r")
        self.time = self.table["s"][self.order]

    def between(self, start, end):
        return self.order[np.searchsorted(self.time, start):np.searchsorted(self.time, end)]

    def roles(self, fold, task):
        t = self.table
        cut, select, evaluate, last = (epoch(fold[k]) for k in ("cut", "selection", "evaluation", "end"))
        first = epoch(str(pd.Timestamp(fold["cut"]) - pd.DateOffset(months=self.protocol["train_months"])))
        def valid(lo, hi, label_cutoff):
            ids = self.between(lo, hi)
            if label_cutoff is not None:
                end = t["e"][ids]
                ids = ids[(end != NAT) & (end < label_cutoff) & (end >= t["s"][ids])]
            if task == "severity":
                ids = ids[(t["src"][ids] == 1) & np.isin(t["y"][ids], [2, 4])]
            elif task == "four":
                ids = ids[np.isin(t["y"][ids], [1, 2, 3, 4])]
            else:
                ids = ids[np.isfinite(t["dur"][ids])]
            return ids
        train = valid(first, cut, cut)
        calibration = valid(cut, select, select)
        selection = valid(select, evaluate, evaluate)
        evaluation = valid(evaluate, last, None)
        settings = (self.protocol["boundary_duplicate_minutes"], self.protocol["boundary_duplicate_distance_m"])
        train, p_train = purge_near(t, train, np.r_[calibration, selection, evaluation], cut, *settings)
        calibration, p_cal = purge_near(t, calibration, np.r_[selection, evaluation], select, *settings)
        selection, p_sel = purge_near(t, selection, evaluation, evaluate, *settings)
        rng = np.random.default_rng(self.protocol["seed"])
        sample = rng.permutation(train)[:self.protocol["training_cap_per_fold"]]
        for indexes, bounds in ((sample, (first, cut)), (calibration, (cut, select)), (selection, (select, evaluate))):
            assert len(indexes) and (t["e"][indexes] < bounds[1]).all() and (t["s"][indexes] >= bounds[0]).all()
        assert len(evaluation) and (t["s"][evaluation] >= evaluate).all()
        assert len(np.unique(np.r_[sample, calibration, selection, evaluation])) == sum(
            map(len, (sample, calibration, selection, evaluation)))
        meta = {"train_eligible": len(train), "train": len(sample), "calibration_n": len(calibration),
                "selection_n": len(selection), "evaluation_n": len(evaluation), "boundary_purge": [p_train, p_cal, p_sel],
                "first": first, **fold}
        return (sample, calibration, selection, evaluation), meta


def aggregate(rows, key, support):
    good = key >= 0
    raw = np.asarray(key[good])
    keys, inv = np.unique(raw, return_inverse=True)
    inv = inv.ravel()
    count = np.bincount(inv)
    src = rows["src"][good]
    severity = rows["y"][good]
    duration = rows["dur"][good]
    bins = duration_class(duration)
    source_scope = (src == 1) & ((severity == 2) | (severity == 4))
    valid_duration = np.isfinite(duration)
    severity_n = np.bincount(inv, weights=source_scope, minlength=len(keys))
    severe_n = np.bincount(inv, weights=source_scope & (severity == 4), minlength=len(keys))
    duration_n = np.bincount(inv, weights=valid_duration, minlength=len(keys))
    dur_counts = [np.bincount(inv, weights=valid_duration & (bins == i), minlength=len(keys)) for i in range(3)]
    med = np.full(len(keys), np.nan)
    if support and valid_duration.any():
        grouped = pd.DataFrame({"key": inv[valid_duration], "duration": duration[valid_duration]})
        medians = grouped.groupby("key").duration.median()
        med[medians.index] = medians
        med[duration_n < support] = np.nan
    return keys, np.column_stack([count, severity_n, severe_n, duration_n, *dur_counts, med]).astype(np.float32)


class Historical:
    def __init__(self, cohort):
        self.cohort = cohort
        self.protocol = cohort.protocol
        self.directory = DATA / "history_v1"
        self.directory.mkdir(exist_ok=True)

    @lru_cache(maxsize=3)
    def snapshot(self, month):
        path = self.directory / f"{month[:7]}.npz"
        if path.exists():
            with np.load(path) as cached:
                return {key: cached[key] for key in cached.files}
        cutoff = epoch(month)
        start = epoch(str(pd.Timestamp(month) - pd.DateOffset(months=self.protocol["history_months"])))
        ids = self.cohort.between(start, cutoff)
        t = self.cohort.table
        buffer = self.protocol["boundary_duplicate_minutes"] * 60
        ends = t["e"][ids]
        ids = ids[(ends != NAT) & (ends >= t["s"][ids]) & (ends < cutoff - buffer)]
        rows = t[ids]
        assert (rows["s"] <= rows["e"]).all() and (rows["e"] < cutoff).all()
        sev = (rows["src"] == 1) & np.isin(rows["y"], [2, 4])
        grade4 = (np.count_nonzero(sev & (rows["y"] == 4)) + .5) / (sev.sum() + 1)
        dur = rows["dur"][np.isfinite(rows["dur"])]
        proportions = (np.bincount(duration_class(dur), minlength=3) + .5) / (len(dur) + 1.5)
        result = {"global": np.r_[grade4, proportions, np.quantile(dur, [0.1, 0.5, 0.9])],
                  "audit": np.array([start, cutoff, rows["s"].max(), rows["e"].max(), len(rows)])}
        key5, key20 = grouped_key(rows, 5), grouped_key(rows, 20)
        spacetime = np.where(key20 >= 0, key20 * 6 + rows["hour"] // 4, -1)
        for name, key in (("g5", key5), ("g20", key20), ("time", spacetime)):
            k, val = aggregate(rows, key, self.protocol["history_min_median_support"] if name == "g20" else 0)
            result[f"{name}_keys"], result[f"{name}_values"] = k, val
        temp = path.with_suffix(".partial.npz")
        np.savez_compressed(temp, **result)
        temp.replace(path)
        write(path.with_suffix(".json"), {"start": int(start), "cutoff": int(cutoff),
                                         "max_end": int(rows["e"].max()), "n": len(rows)})
        return result

    def fields(self, rows, month):
        snap = self.snapshot(month)
        prior, short, _, long, low, med, high = snap["global"]
        smoothing = self.protocol["history_smoothing"]
        key20 = grouped_key(rows, 20)
        keys = (grouped_key(rows, 5), key20, np.where(key20 >= 0, key20 * 6 + rows["hour"] // 4, -1))
        output = {}
        for name, size, key in zip(("g5", "g20", "time"), ("5", "20", "_space_time"), keys, strict=True):
            bank = snap[f"{name}_keys"]
            pos = np.searchsorted(bank, key)
            pos = np.minimum(pos, len(bank) - 1)
            values = snap[f"{name}_values"][pos]
            known = bank[pos] == key
            values[~known] = 0
            rate = (values[:, 2] + smoothing * prior) / (values[:, 1] + smoothing)
            output[f"hist{size}"] = rate
            if name == "time":
                output["hist_space_time"] = (values[:, 2] + smoothing * output["hist20"]) / (values[:, 1] + smoothing)
                output["historical_p_duration"] = ((values[:, 4:7] + smoothing *
                    output["historical_p_cell"]) / (values[:, 3, None] + smoothing))
            else:
                output[f"count{size}"] = np.log1p(values[:, 0])
                output[f"hist{size}_short"] = (values[:, 4] + smoothing * short) / (values[:, 3] + smoothing)
                output[f"hist{size}_long"] = (values[:, 6] + smoothing * long) / (values[:, 3] + smoothing)
            if name == "g20":
                output["historical_p_cell"] = (values[:, 4:7] + smoothing * snap["global"][1:4]) / (values[:, 3, None] + smoothing)
                output["historical_median"] = np.where(known & np.isfinite(values[:, 7]), values[:, 7], med)
        output["marginal"] = [float(low), float(med), float(high)]
        return output


def columns(groups):
    return [col for group in groups for col in GROUPS[group]]


def raw_features(rows, groups, hist=None):
    need = columns(groups)
    array = np.empty((len(rows), len(need)), dtype=np.float32)
    for j, name in enumerate(need):
        if name in rows.dtype.names:
            array[:, j] = rows[name]
            if name in CATEGORICAL or name in FACILITIES or name == "night":
                array[array[:, j] < 0, j] = np.nan
        elif name in ("hour_sin", "hour_cos", "month_sin", "month_cos"):
            unit, fn = name.split("_")
            array[:, j] = getattr(np, fn)(rows[unit] * (2 * np.pi / (24 if unit == "hour" else 12)))
        else:
            array[:, j] = hist[name]
    return array


def train_features(cohort, history, ids, groups):
    t = cohort.table
    rows = t[ids]
    if not any(g.startswith("history") for g in groups):
        return raw_features(rows, groups)
    months = rows["s"].astype("datetime64[s]").astype("datetime64[M]")
    result = np.empty((len(rows), len(columns(groups))), dtype=np.float32)
    for month in np.unique(months):
        indexes = np.flatnonzero(months == month)
        current = rows[indexes]
        cutoff = f"{month}-01"
        assert (current["s"] >= epoch(cutoff)).all()
        result[indexes] = raw_features(current, groups, history.fields(current, cutoff))
    return result
