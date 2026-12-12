from collections import Counter
import gzip
from hashlib import file_digest
import json
from xml.etree import ElementTree

import numpy as np
import pandas as pd
import shapely as shp
from PIL import Image

from .analysis import SOURCE_COLS, write_json
from .geography import STATE_NAMES


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def assert_ratio(frame, ratio, numerator, denominator):
    den = frame[denominator].replace(0, np.nan)
    np.testing.assert_allclose(frame[ratio], frame[numerator] / den, atol=1e-9, equal_nan=True,
                               err_msg=f"{ratio} 的分子分母校验失败")


def independent_scan(input_path, monthly, state):
    """Use raw category frequencies and direct percentiles independent of the primary reducers."""
    targets = ["CA", "FL", "TX", "OR", "WV", "RI", "ND", "SD", "VT"]
    groups = Counter()
    values = {code: [] for code in targets}
    for chunk in pd.read_csv(input_path, usecols=["state", "source", "start_time", "duration_min"], chunksize=400_000):
        chunk["state"] = chunk.state.str.strip().str.upper()
        valid = chunk.state.isin(STATE_NAMES)
        month = chunk.start_time.str[:7]
        counts = pd.DataFrame({"state": chunk.state[valid], "source": chunk.source[valid],
                               "month": month[valid]}).value_counts()
        groups.update(counts.to_dict())
        subset = chunk.loc[chunk.state.isin(targets) & chunk.duration_min.between(0, 1440, inclusive="right")]
        for code, group in subset.groupby("state"):
            values[code].append(group.duration_min.to_numpy())
    expected = monthly.set_index(["state", "source", "month"]).records_n
    assert groups == Counter(expected.to_dict())
    for code, arrays in values.items():
        if not arrays:
            continue
        durations = np.concatenate(arrays)
        row = state.loc[code]
        assert len(durations) == row.duration_valid_n
        assert np.count_nonzero(durations > 60) == row.long60_n
        assert np.count_nonzero(durations > 120) == row.long120_n
        quantiles = ["duration_p25_min", "duration_median_min", "duration_p75_min"]
        np.testing.assert_allclose(np.quantile(durations, [.25, .5, .75]), row[quantiles].to_numpy(dtype=float))
    with input_path.open("rb") as handle:
        digest = file_digest(handle, "sha256").hexdigest()
    return {"input_sha256": digest, "nonempty_state_source_month_groups": len(groups),
            "direct_quantile_checks": [code for code in targets if values[code]]}


def verify(out, input_path=None):
    tables = out / "tables"
    web = out / "web_data"
    m = load_json(tables / "run_metadata.json")
    a = m["audit"]
    state = pd.read_csv(tables / "state_statistics.csv").set_index("state")
    cohorts = pd.read_csv(tables / "state_cohorts.csv")
    state_month = pd.read_csv(tables / "state_source_month.csv")
    state_year = pd.read_csv(tables / "state_source_year.csv")
    geo_audit = pd.read_csv(tables / "coordinate_audit_by_state_source.csv")
    assert state.index.is_unique and set(state.index) == set(STATE_NAMES)
    assert state.records_n.sum() == state_month.records_n.sum() == state_year.records_n.sum() == a["valid_state"]
    assert geo_audit.records_n.sum() == a["input_rows"]
    assert state.geo_grid_n.sum() == a["valid_grid_records"]
    assert state.weather_valid_n.sum() == a["weather_valid"]
    actual = (state_month.groupby(["state", "source", "year"]).records_n.sum()
              .reindex(state_year.set_index(["state", "source", "year"]).index, fill_value=0))
    np.testing.assert_array_equal(actual, state_year.records_n)
    assert (cohorts[["severity_1_n", "severity_2_n", "severity_3_n", "severity_4_n"]].sum(axis=1)
            == cohorts.severity_valid_n).all()
    assert (cohorts.severity_3_n+cohorts.severity_4_n == cohorts.high_n).all()
    assert (cohorts[list(SOURCE_COLS)].sum(axis=1) == cohorts.records_n).all()
    for ratio, num, den in [
        ("record_share", "record_share_num", "record_share_den"),
        ("high_share", "high_n", "severity_valid_n"),
        ("long60_share", "long60_n", "duration_valid_n"),
        ("long120_share", "long120_n", "duration_valid_n"), ("weather_share", "weather_valid_n", "records_n"),
        *((f"severity_{i}_share", f"severity_{i}_n", "severity_valid_n") for i in (1, 2, 3, 4)),
        *((c.replace("_n", "_share"), c, "records_n") for c in SOURCE_COLS),
    ]:
        assert_ratio(cohorts, ratio, num, den)
    for r in ("high_share", "long120_share"):
        good = cohorts[r].notna()
        assert (cohorts.loc[good, r + "_lo95"] <= cohorts.loc[good, r]+1e-10).all()
        assert (cohorts.loc[good, r + "_hi95"] >= cohorts.loc[good, r]-1e-10).all()
    manifest = load_json(web / "manifest.json")
    state_front = pd.DataFrame(load_json(web / manifest["state_file"])).set_index("state")
    pd.testing.assert_frame_equal(state[["records_n", "high_n", "long120_n"]],
                                  state_front[["records_n", "high_n", "long120_n"]])
    if manifest["state_geojson_file"]:
        geo_path = web / manifest["state_geojson_file"]
        features = load_json(geo_path)["features"]
        assert len(features) == len(STATE_NAMES)
        for feature in features:
            code = feature["id"]
            assert feature["properties"]["records_n"] == state.loc[code, "records_n"]
            geometry = shp.geometry.shape(feature["geometry"])
            assert not geometry.is_empty and geometry.is_valid, (code, shp.is_valid_reason(geometry))
            minx, miny, maxx, maxy = geometry.bounds
            assert -180 <= minx <= maxx <= 180 and -90 <= miny <= maxy <= 90, code
        assert gzip.decompress(geo_path.with_suffix(".geojson.gz").read_bytes()) == geo_path.read_bytes()
    counts = ["records_n", "severity_valid_n", "high_n", "duration_valid_n", "long60_n", "long120_n", *SOURCE_COLS]
    grids = {}
    for km in (5, 20):
        grid = pd.read_csv(tables / f"grid_{km}km.csv")
        assert grid.grid_id.is_unique and len(grid) == m["grid_counts"][str(km)]
        assert grid.records_n.sum() == a["valid_grid_records"]
        assert (grid.long120_n <= grid.long60_n).all() and (grid.long60_n <= grid.duration_valid_n).all()
        assert (grid.high_n <= grid.severity_valid_n).all()
        assert (grid[list(SOURCE_COLS)].sum(axis=1) == grid.records_n).all()
        np.testing.assert_allclose(grid.records_per_km2, grid.records_n / km**2)
        assert_ratio(grid, "long120_share", "long120_n", "duration_valid_n")
        assert_ratio(grid, "high_share", "high_n", "severity_valid_n")
        assert (grid.duration_median_min.notna() == (grid.duration_valid_n > 0)).all()
        grids[km] = grid
    fine = grids[5]
    summed = fine.assign(ix=fine.ix // 4, iy=fine.iy // 4).groupby(["ix", "iy"])[counts].sum().sort_index()
    coarse = grids[20].set_index(["ix", "iy"])[counts].sort_index()
    pd.testing.assert_frame_equal(summed, coarse)
    for entry in [manifest["national_grid_file"], *(area["grid_file"] for area in manifest["areas"])]:
        path = web / entry
        payload = load_json(path)
        actual_grid = pd.DataFrame(payload["rows"], columns=payload["fields"]).set_index(["ix", "iy"])
        reference = grids[payload["cell_km"]].set_index(["ix", "iy"]).loc[actual_grid.index]
        fields = [c for c in payload["fields"] if c not in {"ix", "iy", "duration_median_min"}]
        pd.testing.assert_frame_equal(actual_grid[fields], reference[fields])
        np.testing.assert_allclose(actual_grid.duration_median_min, reference.duration_median_min, atol=.00501)
        assert gzip.decompress(path.with_suffix(".json.gz").read_bytes()) == path.read_bytes()
    pngs = sorted([*(out / "maps").glob("*.png"), *(out / "figures").glob("*.png")])
    assert len(pngs) == (12 if m["boundary_source"] else 6)
    for path in pngs:
        with Image.open(path) as im:
            assert im.width >= 2700 and im.height >= 1300
            assert min(im.convert("L").getextrema()) < 100
        with Image.open(path) as im:
            im.verify()
        root = ElementTree.parse(path.with_suffix(".svg")).getroot()
        assert root.tag.endswith("svg")
    proof = {"status": "passed", "input_rows": a["input_rows"], "verified_state_area_rows": len(state),
             "fine_parent_matches": len(coarse), "png_and_svg_pairs": len(pngs),
             "web_grid_shards": len(manifest["areas"])+1}
    if input_path is not None:
        proof["independent_scan"] = independent_scan(input_path, state_month, state)
        assert proof["independent_scan"]["input_sha256"] == m["input_sha256"]
    write_json(tables / "verification.json", proof)
    print(json.dumps(proof, ensure_ascii=False, indent=2))
