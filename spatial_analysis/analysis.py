from collections import Counter
from hashlib import file_digest, sha256
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from .geography import (
    BOUNDARY_URL, GEO_STATUS, REGIONS, STATE_NAMES, STATE_REGION,
    CoordinateAudit, boundary_layers, grid_indices, grid_key,
)

COMMON_YEAR = 2021
SOURCES = ("Source1", "Source2", "Source3")
SOURCE_COLS = ("source1_n", "source2_n", "source3_n", "source_other_n")
COHORTS = {
    "all": (None, None),
    "source1": ("Source1", None),
    "source2": ("Source2", None),
    "source3": ("Source3", None),
    "common_all": (None, COMMON_YEAR),
    "common_source1": ("Source1", COMMON_YEAR),
    "common_source2": ("Source2", COMMON_YEAR),
    "common_source3": ("Source3", COMMON_YEAR),
}
STATE_MIN = 1_000
GRID_MIN = 100
GRID_MIN_LOCAL = 30
DURATION_BINS = 14_401  # 0–1440 minutes at the input's tenth-minute precision
PACK_DURATION = 1 << 14
STATE_CODES = sorted(STATE_NAMES)
COLUMNS = (
    "source", "severity", "start_time", "end_time", "duration_min", "start_lat",
    "start_lng", "city", "state", "country", "weather_timestamp", "weather_condition",
)


def write_csv(root, name, frame):
    frame.to_csv(root / f"{name}.csv", index=False, encoding="utf-8-sig", float_format="%.10g")


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")),
                    encoding="utf-8")


def jsonable(frame):
    return json.loads(frame.to_json(orient="records", force_ascii=False, double_precision=10))


def scan_masks(source, year):
    return {
        name: (np.ones(len(source), dtype=bool) if s is None else source == s)
        & (True if y is None else year == y)
        for name, (s, y) in COHORTS.items()
    }


def group_add(frame, keys):
    return frame.groupby(keys, observed=True, sort=False).sum(numeric_only=True)


def combined(groups, keys):
    return group_add(pd.concat(groups), keys).sort_index()


def proportions(frame):
    for value, numerator, denominator in [
        *((f"severity_{level}_share", f"severity_{level}_n", "severity_valid_n") for level in range(1, 5)),
        ("high_share", "high_n", "severity_valid_n"),
        ("long60_share", "long60_n", "duration_valid_n"),
        ("long120_share", "long120_n", "duration_valid_n"),
        ("weather_share", "weather_valid_n", "records_n"),
        *((c.removesuffix("_n") + "_share", c, "records_n") for c in SOURCE_COLS),
    ]:
        if numerator in frame:
            frame[value] = frame[numerator] / frame[denominator].where(frame[denominator] > 0)
    return frame


def wilson(frame, rate, denominator):
    p = frame[rate]
    n = frame[denominator].where(frame[denominator] > 0)
    z = 1.959963984540054
    center = (p + z**2 / (2*n)) / (1 + z**2 / n)
    width = z * np.sqrt(p*(1-p)/n + z**2/(4*n**2)) / (1 + z**2/n)
    frame[rate + "_lo95"] = (center - width).clip(0, 1)
    frame[rate + "_hi95"] = (center + width).clip(0, 1)


def hist_quantiles(hist):
    count = int(hist.sum())
    if count == 0:
        return (np.nan,) * 3
    ranks = (count - 1) * np.array([.25, .50, .75])
    cumulative = np.cumsum(hist)
    left = np.searchsorted(cumulative, np.floor(ranks), side="right")
    right = np.searchsorted(cumulative, np.ceil(ranks), side="right")
    return (left + (right - left)*(ranks - np.floor(ranks))) / 10


def grid_quantiles(packed_chunks, km):
    packed = np.concatenate(packed_chunks)
    if km == 20:
        ix, iy = grid_indices(packed // PACK_DURATION)
        packed = grid_key(ix // 4, iy // 4) * PACK_DURATION + packed % PACK_DURATION
    packed.sort()
    keys = packed // PACK_DURATION
    bounds = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1, len(keys)]
    if not len(keys):
        return pd.DataFrame(columns=["duration_p25_min", "duration_median_min", "duration_p75_min"])
    starts = bounds[:-1]
    result = pd.DataFrame(index=keys[starts])
    assert len(result) == result.index.nunique()
    for p, col in zip([.25, .5, .75], ["duration_p25_min", "duration_median_min", "duration_p75_min"]):
        rank = starts + (np.diff(bounds) - 1) * p
        lo = (packed[np.floor(rank).astype(int)] % PACK_DURATION) / 10
        hi = (packed[np.ceil(rank).astype(int)] % PACK_DURATION) / 10
        result[col] = lo + (hi - lo) * (rank % 1)
    return result


def decorate_grid(frame, km, quantiles=None):
    frame = proportions(frame.copy())
    if quantiles is not None:
        frame = frame.join(quantiles)
    frame.index.name = "grid_key"
    ix, iy = grid_indices(frame.index.to_numpy(dtype=np.int64))
    frame.insert(0, "grid_id", [f"{km}k_{x}_{y}" for x, y in zip(ix, iy)])
    frame.insert(1, "ix", ix)
    frame.insert(2, "iy", iy)
    frame.insert(3, "cell_km", km)
    frame["cell_area_km2"] = km**2
    frame["records_per_km2"] = frame.records_n / km**2
    frame["high_per_km2"] = frame.high_n / km**2
    frame["long120_per_km2"] = frame.long120_n / km**2
    frame["low_support_high"] = frame.severity_valid_n < (GRID_MIN if km == 20 else GRID_MIN_LOCAL)
    frame["low_support_long120"] = frame.duration_valid_n < (GRID_MIN if km == 20 else GRID_MIN_LOCAL)
    return frame


def frequency(frame, column):
    return {str(k): int(v) for k, v in frame[column].value_counts(dropna=False).items()}


def scan(input_path, out, boundary_path, chunksize):
    start_clock = perf_counter()
    tables = out / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    _, shapes, names = boundary_layers(boundary_path)
    matching = CoordinateAudit(shapes)
    audit = Counter()
    source_data, state_data, monthly, status_tables = Counter(), Counter(), [], []
    city_groups, grid_groups, packed_chunks = [], [], []
    ranges = []
    coords = [np.inf, -np.inf, np.inf, -np.inf]
    totals_by_cohort = Counter()
    hists = {name: np.zeros((len(STATE_CODES), DURATION_BINS), dtype=np.int64) for name in COHORTS}
    grid_cohorts = {name: [] for name in COHORTS if name not in {"all", "source3", "common_source3"}}

    header = list(pd.read_csv(input_path, nrows=0).columns)
    dtypes = {col: "float64" if col in {"start_lat", "start_lng", "duration_min", "severity"} else "str"
              for col in COLUMNS}
    for chunk in pd.read_csv(input_path, usecols=COLUMNS, dtype=dtypes, chunksize=chunksize):
        # Pandas retains file-wide indices between chunks. All measures use local row positions.
        chunk.index = pd.RangeIndex(len(chunk))
        state = chunk.state.fillna("(missing)").str.strip().str.upper()
        source = chunk.source.fillna("(missing)").to_numpy(dtype=str)
        valid_state = state.isin(STATE_CODES).to_numpy()
        state_view = state.to_numpy(dtype=str)
        state_id = pd.Categorical(state, categories=STATE_CODES).codes.astype("int64")
        t0 = pd.to_datetime(chunk.start_time, errors="coerce", format="mixed")
        t1 = pd.to_datetime(chunk.end_time, errors="coerce", format="mixed")
        tw = pd.to_datetime(chunk.weather_timestamp, errors="coerce", format="mixed")
        year = t0.dt.year.fillna(-1).to_numpy(dtype=int)
        month = chunk.start_time.str[:7].where(t0.notna(), "(missing)")
        duration = chunk.duration_min.to_numpy()
        duration_valid = np.isfinite(duration) & (duration > 0) & (duration <= 1440)
        raw_duration = (t1 - t0).dt.total_seconds().to_numpy() / 60
        discrep = duration_valid & ~np.isclose(duration, np.round(raw_duration, 1), atol=1e-7, rtol=0)
        severity = chunk.severity.to_numpy()
        severity_valid = np.isin(severity, (1, 2, 3, 4))
        condition = chunk.weather_condition.notna() & chunk.weather_condition.str.strip().ne("")
        weather = (condition & tw.notna()).to_numpy()
        lat, lon = chunk.start_lat.to_numpy(), chunk.start_lng.to_numpy()
        if np.isfinite(lat).any():
            coords[0] = min(coords[0], float(np.nanmin(lat[np.isfinite(lat)])))
            coords[1] = max(coords[1], float(np.nanmax(lat[np.isfinite(lat)])))
        if np.isfinite(lon).any():
            coords[2] = min(coords[2], float(np.nanmin(lon[np.isfinite(lon)])))
            coords[3] = max(coords[3], float(np.nanmax(lon[np.isfinite(lon)])))
        status, x, y = matching.classify(state_view, valid_state, lat, lon)
        geo_ok = np.isin(status, ("inside_reported", "near_reported", "unverified_conus"))
        source_data.update(frequency(chunk, "source"))
        state_data.update(frequency(pd.DataFrame({"state": state}), "state"))
        audit.update({
            "input_rows": len(chunk), "valid_state": int(valid_state.sum()),
            "invalid_state": int((~valid_state).sum()), "missing_state": int(chunk.state.isna().sum()),
            "country_not_us_or_missing": int((chunk.country.fillna("") != "US").sum()),
            "missing_lat": int(np.isnan(lat).sum()), "missing_lon": int(np.isnan(lon).sum()),
            "missing_coordinate_any": int((np.isnan(lat) | np.isnan(lon)).sum()),
            "invalid_global_coordinate": int(((np.abs(lat) > 90) | (np.abs(lon) > 180)).sum()),
            "outside_clean_us_envelope_nonmissing": int((
                (~np.isnan(lat) & ~np.isnan(lon))
                & ((lat < 17) | (lat > 72) | (lon < -180) | (lon > -60))
            ).sum()),
            "valid_grid_records": int(geo_ok.sum()), "invalid_severity": int((~severity_valid).sum()),
            "invalid_duration": int((~duration_valid).sum()), "duration_missing": int(np.isnan(duration).sum()),
            "duration_zero": int((duration == 0).sum()), "duration_negative": int((duration < 0).sum()),
            "duration_over_1440": int((duration > 1440).sum()), "raw_interval_over_1440": int((raw_duration > 1440).sum()),
            "bad_start_time": int(t0.isna().sum()), "bad_end_time": int(t1.isna().sum()),
            "duration_rounding_disagreement": int(discrep.sum()),
            "weather_valid": int(weather.sum()), "weather_condition_missing_or_blank": int((~condition).sum()),
            "weather_timestamp_invalid_or_missing": int(tw.isna().sum()),
        })
        measures = pd.DataFrame({
            "records_n": np.ones(len(chunk), dtype=np.int8),
            "severity_valid_n": severity_valid, "high_n": severity_valid & (severity >= 3),
            **{f"severity_{i}_n": severity == i for i in range(1, 5)},
            "duration_valid_n": duration_valid, "long60_n": duration_valid & (duration > 60),
            "long120_n": duration_valid & (duration > 120), "weather_valid_n": weather,
            **{c: source == s for c, s in zip(SOURCE_COLS, SOURCES)},
            "source_other_n": ~np.isin(source, SOURCES),
        })
        geographic = measures.assign(state=state, source=source, month=month, year=year,
                                     geo_grid_n=geo_ok, geo_strict_n=status == "inside_reported")
        month_cols = [c for c in measures.columns if c not in SOURCE_COLS] + ["geo_grid_n", "geo_strict_n"]
        monthly.append(group_add(geographic.loc[valid_state, ["state", "source", "month", "year", *month_cols]],
                                 ["state", "source", "month", "year"]))
        status_tables.append(geographic.assign(geo_status=status).groupby(
            ["state", "source", "geo_status"], observed=True).size().to_frame("records_n"))
        masks = scan_masks(source, year)
        for name, mask in masks.items():
            totals_by_cohort[name] += int(mask.sum())
            dated = mask & valid_state & (year > 0)
            bounds = pd.DataFrame({"state": state[dated], "date": t0[dated]}).groupby("state").date.agg(["min", "max"])
            bounds["cohort"] = name
            ranges.append(bounds.reset_index())
            keep = mask & valid_state & duration_valid
            dur_tick = np.rint(duration[keep] * 10).astype(int)
            bins = state_id[keep] * DURATION_BINS + dur_tick
            hists[name] += np.bincount(bins, minlength=len(STATE_CODES) * DURATION_BINS).reshape(hists[name].shape)
        grid_cols = [c for c in measures.columns if c != "weather_valid_n"]
        fine = grid_key(np.floor(x[geo_ok]/5000).astype(int), np.floor(y[geo_ok]/5000).astype(int))
        layer = measures.loc[geo_ok, grid_cols].copy()
        grid_groups.append(group_add(layer.assign(key=fine), "key"))
        fine_x, fine_y = grid_indices(fine)
        parent = grid_key(fine_x // 4, fine_y // 4)
        for name, groups in grid_cohorts.items():
            subset = masks[name][geo_ok]
            groups.append(group_add(layer.loc[subset].assign(key=parent[subset]), "key"))
        local_dur = duration[geo_ok]
        good_dur = duration_valid[geo_ok]
        packed_chunks.append(fine[good_dur] * PACK_DURATION + np.rint(local_dur[good_dur]*10).astype(int))
        with_city = geo_ok & chunk.city.notna().to_numpy() & chunk.city.fillna("").str.strip().ne("").to_numpy()
        city_groups.append(group_add(pd.DataFrame({
            "state": state[with_city], "city": chunk.city[with_city].str.strip(), "records_n": 1,
            "sum_x": x[with_city], "sum_y": y[with_city],
        }), ["state", "city"]))
        print(f"累计读取 {audit['input_rows']:,} 条，格网纳入 {audit['valid_grid_records']:,} 条", flush=True)

    status_frame = combined(status_tables, ["state", "source", "geo_status"]).reset_index()
    write_csv(tables, "coordinate_audit_by_state_source", status_frame)
    write_csv(tables, "coordinate_state_candidates", pd.DataFrame(
        [(status, state, other, n) for (status, state, other), n in sorted(matching.pairs.items())],
        columns=["pre_match_status", "reported_state", "coordinate_state", "records_n"],
    ))
    counts = status_frame.groupby("geo_status").records_n.sum().reindex(GEO_STATUS, fill_value=0)
    assert int(counts.sum()) == audit["input_rows"], "坐标状态汇总必须覆盖全部输入行"
    for name, n in counts.items():
        audit["geo_" + name] = int(n)
    write_csv(tables, "filter_audit", pd.DataFrame(audit.items(), columns=["check", "records_n"]))
    months = combined(monthly, ["state", "source", "month", "year"]).reset_index()
    assert int(months.records_n.sum()) == audit["valid_state"], "月度表必须覆盖全部有效州代码行"
    write_csv(tables, "state_source_month", proportions(months.copy()))
    annual = group_add(months.drop(columns="month"), ["state", "source", "year"]).reset_index()
    all_years = sorted(annual.year.unique())
    coverage_index = pd.MultiIndex.from_product(
        [STATE_CODES, sorted(set(SOURCES) | set(annual.source)), all_years],
        names=["state", "source", "year"],
    )
    annual = annual.set_index(list(coverage_index.names)).reindex(coverage_index, fill_value=0).reset_index()
    annual["observed_months_n"] = (
        months[months.year > 0].groupby(list(coverage_index.names)).month.nunique()
        .reindex(coverage_index, fill_value=0).to_numpy()
    )
    write_csv(tables, "state_source_year", proportions(annual))
    coverage = group_add(months.drop(columns=["state", "year"]), ["month", "source"]).reset_index()
    write_csv(tables, "national_source_month", proportions(coverage))
    range_table = pd.concat(ranges).groupby(["cohort", "state"]).agg(start_min=("min", "min"), start_max=("max", "max"))
    state_parts, region_parts = [], []
    for name, (src, yr) in COHORTS.items():
        subset = months.loc[(True if src is None else months.source == src)
                            & (True if yr is None else months.year == yr)
                            & np.ones(len(months), dtype=bool)].copy()
        for c, s in zip(SOURCE_COLS, SOURCES):
            subset[c] = np.where(subset.source == s, subset.records_n, 0)
        subset["source_other_n"] = np.where(~subset.source.isin(SOURCES), subset.records_n, 0)
        stats = group_add(subset.drop(columns=["year", "month", "source"]), "state").reindex(STATE_CODES, fill_value=0)
        stats["record_share_num"] = stats.records_n
        stats["record_share_den"] = totals_by_cohort[name]
        stats["record_share"] = stats.records_n / (totals_by_cohort[name] or np.nan)
        stats["years_n"] = (subset.loc[subset.year > 0].groupby("state").year.nunique()
                            .reindex(stats.index, fill_value=0))
        stats["observed_months_n"] = (subset.loc[subset.year > 0].groupby("state").month.nunique()
                                     .reindex(stats.index, fill_value=0))
        stats["region"] = stats.index.map(STATE_REGION)
        stats["state_name"] = stats.index.map(STATE_NAMES)
        stats["state_name_en"] = stats.index.map(names)
        stats.index.name = "state"
        time_range = range_table.reindex(pd.MultiIndex.from_product([[name], stats.index], names=["cohort", "state"]))
        stats["start_min"] = time_range.start_min.to_numpy()
        stats["start_max"] = time_range.start_max.to_numpy()
        for mask, destination in [("records_n", "records_status"), ("severity_valid_n", "high_status"),
                                  ("duration_valid_n", "duration_status")]:
            stats[destination] = np.select(
                [stats[mask] == 0, stats[mask] < STATE_MIN], ["no_data", "low_support"], default="ok")
        qcols = ["duration_p25_min", "duration_median_min", "duration_p75_min"]
        stats[qcols] = np.array([hist_quantiles(h) for h in hists[name]])
        assert np.array_equal(hists[name].sum(axis=1), stats.duration_valid_n.to_numpy())
        region = group_add(stats.drop(columns=["record_share_num", "record_share_den", "record_share", "years_n",
                                               "observed_months_n", *qcols]), "region")
        for reg in region.index:
            mask = np.array([STATE_REGION.get(code) == reg for code in STATE_CODES])
            region.loc[reg, qcols] = hist_quantiles(hists[name][mask].sum(axis=0))
        region["record_share_num"] = region.records_n
        region["record_share_den"] = totals_by_cohort[name]
        region["record_share"] = region.records_n / (totals_by_cohort[name] or np.nan)
        state_parts.append(proportions(stats).assign(cohort=name).reset_index())
        region_parts.append(proportions(region).assign(cohort=name).reset_index())
    state_all = pd.concat(state_parts, ignore_index=True)
    for measure, n in [("high_share", "severity_valid_n"), ("long120_share", "duration_valid_n")]:
        wilson(state_all, measure, n)
    write_csv(tables, "state_cohorts", state_all)
    write_csv(tables, "state_statistics", state_all.loc[state_all.cohort == "all"])
    write_csv(tables, "census_regions", pd.concat(region_parts, ignore_index=True))

    fine_counts = combined(grid_groups, "key")
    ix, iy = grid_indices(fine_counts.index.to_numpy())
    parent_counts = group_add(fine_counts.assign(key20=grid_key(ix // 4, iy // 4)), "key20")
    grids = {}
    for km, data in ((5, fine_counts), (20, parent_counts)):
        layer = decorate_grid(data, km, grid_quantiles(packed_chunks, km))
        assert int(layer.records_n.sum()) == audit["valid_grid_records"]
        assert (layer.duration_median_min.notna() == (layer.duration_valid_n > 0)).all()
        grids[km] = layer
        write_csv(tables, f"grid_{km}km", layer)
    for name, groups in grid_cohorts.items():
        layer = decorate_grid(combined(groups, "key"), 20)
        write_csv(tables, f"grid_20km_{name}", layer)
    city = combined(city_groups, ["state", "city"]).reset_index()
    city["region"] = city.state.map(STATE_REGION)
    city["center_x"] = city.sum_x / city.records_n
    city["center_y"] = city.sum_y / city.records_n
    city = city.sort_values(["records_n", "state", "city"], ascending=[False, True, True])
    chosen = city.groupby("region", sort=False).head(1).reset_index(drop=True)
    chosen["area_id"] = [f"area_{i}" for i in range(1, len(chosen) + 1)]
    chosen["center_lon"], chosen["center_lat"] = matching_lonlat(chosen)
    chosen["half_width_km"] = 75
    chosen["half_height_km"] = 55
    chosen["region_city_rank"] = 1
    write_csv(tables, "city_candidates", city.groupby("region").head(15).drop(columns=["sum_x", "sum_y"]))
    write_csv(tables, "local_areas", chosen.drop(columns=["sum_x", "sum_y"]))

    with input_path.open("rb") as handle:
        input_sha256 = file_digest(handle, "sha256").hexdigest()
    summary = {
        "input": str(input_path), "input_bytes": input_path.stat().st_size,
        "input_sha256": input_sha256,
        "input_columns": header, "chunk_size": chunksize, "audit": dict(audit),
        "coordinate_bounds": [float(x) if np.isfinite(x) else None for x in coords],
        "state_frequency": dict(state_data), "source_frequency": dict(source_data),
        "cohort_rows": dict(totals_by_cohort), "common_year": COMMON_YEAR,
        "boundary_source": BOUNDARY_URL if shapes else None,
        "boundary_sha256": sha256(boundary_path.read_bytes()).hexdigest() if shapes else None,
        "grid_counts": {str(km): len(table) for km, table in grids.items()},
        "rules": {"state_min": STATE_MIN, "grid_min_20km": GRID_MIN, "grid_min_5km": GRID_MIN_LOCAL},
        "libraries": {x: version(x) for x in ["numpy", "pandas", "matplotlib", "scipy", "shapely", "pyproj", "pyshp"]},
        "scan_seconds": round(perf_counter() - start_clock, 2),
    }
    assert sum(counts) == audit["input_rows"]
    assert state_all.loc[state_all.cohort == "all"].records_n.sum() == audit["valid_state"]
    write_json(tables / "run_metadata.json", summary)
    print(f"全量扫描和聚合完成，用时 {summary['scan_seconds']:.1f} 秒", flush=True)


def matching_lonlat(chosen):
    from .geography import TO_LONLAT

    return TO_LONLAT.transform(chosen.center_x.to_numpy(), chosen.center_y.to_numpy())
