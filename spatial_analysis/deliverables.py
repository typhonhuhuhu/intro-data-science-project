import gzip
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd
import shapely as shp

from .analysis import COMMON_YEAR, GRID_MIN, GRID_MIN_LOCAL, STATE_MIN, jsonable, write_csv, write_json
from .figures import (
    CONTIGUOUS, configure, hotspot_figures, state_comparison_figure, state_maps, with_bounds,
)
from .geography import BOUNDARY_PAGE, boundary_layers
from .reliability import compare

WEB_FIELDS = [
    "ix", "iy", "records_n", "severity_valid_n", "high_n", "duration_valid_n", "long60_n", "long120_n",
    "duration_median_min", "source1_n", "source2_n", "source3_n", "source_other_n",
]
STATE_PREVIEW_FIELDS = [
    "state", "state_name", "records_n", "severity_valid_n", "high_n", "duration_valid_n", "long120_n",
    "duration_median_min", "source1_n", "source2_n", "source3_n",
]


def compressed_json(path, content):
    write_json(path, content)
    path.with_suffix(path.suffix + ".gz").write_bytes(gzip.compress(path.read_bytes(), compresslevel=9, mtime=0))


def grid_payload(data, km):
    frame = data[WEB_FIELDS].copy()
    frame["duration_median_min"] = frame.duration_median_min.round(2)
    rows = json.loads(frame.to_json(orient="values", double_precision=5))
    return {
        "schema_version": 1, "crs": "EPSG:5070", "cell_km": km,
        "origin_m": [0, 0], "fields": WEB_FIELDS, "rows": rows,
    }


def simplify_coords(shape, tolerance, precision):
    simplified = shape.simplify(tolerance, preserve_topology=True)
    precise = shp.set_precision(simplified, 10.0 ** -precision)
    precise = shp.orient_polygons(precise, exterior_cw=False)
    return shp.transform(precise, lambda c: np.round(c, precision))


def web_artifacts(out, states, geographic, projected, grid20, grid5, local):
    web = out / "web_data"
    tabs = out / "tables"
    state_stats = states["all"].reset_index()
    records = jsonable(state_stats)
    write_csv(web, "state_statistics", state_stats)
    write_json(web / "state_statistics.json", records)
    write_json(web / "state_cohorts.json", jsonable(pd.concat(
        [states[k].reset_index() for k in states])))
    if geographic:
        features = [
            {
                "type": "Feature", "id": row["state"], "properties": row,
                "geometry": shp.geometry.mapping(simplify_coords(geographic[row["state"]], .012, 4)),
            }
            for row in records
        ]
        compressed_json(web / "state_statistics.geojson", {"type": "FeatureCollection", "features": features})
    national = grid_payload(grid20, 20)
    compressed_json(web / "grid_20km.json", national)
    areas = []
    embedded = {}
    for entry in local.itertuples():
        bounds = [
            entry.center_x-entry.half_width_km*1000, entry.center_x+entry.half_width_km*1000,
            entry.center_y-entry.half_height_km*1000, entry.center_y+entry.half_height_km*1000,
        ]
        filename = f"grid_5km_{entry.area_id}.json"
        data = with_bounds(grid5, 5, bounds)
        payload = grid_payload(data, 5)
        compressed_json(web / filename, payload)
        embedded[entry.area_id] = payload
        areas.append({
            "id": entry.area_id, "city": entry.city, "state": entry.state, "region": entry.region,
            "bounds_5070_m": np.round(bounds, 2).tolist(), "center_wgs84": [entry.center_lon, entry.center_lat],
            "city_records_n": entry.records_n, "grid_file": filename, "grid_cells_n": len(data),
        })
    manifest = {
        "schema_version": 1, "state_file": "state_statistics.json", "state_cohorts_file": "state_cohorts.json",
        "state_geojson_file": "state_statistics.geojson" if geographic else None,
        "national_grid_file": "grid_20km.json", "national_grid_cells_n": len(grid20),
        "national_bounds_5070_m": list(CONTIGUOUS), "areas": areas,
        "state_min": STATE_MIN, "grid_min_20km": GRID_MIN, "grid_min_5km": GRID_MIN_LOCAL,
        "boundary_version": "U.S. Census Bureau 2023, 1:500,000" if geographic else None,
        "boundary_info": BOUNDARY_PAGE if geographic else None,
    }
    write_json(web / "manifest.json", manifest)
    preview = {
        "national": national, "local": embedded, "manifest": manifest,
        "states": {name: jsonable(states[name].reset_index()[STATE_PREVIEW_FIELDS])
                   for name in ("all", "common_source1", "common_source2")},
        "shapes": {code: shp.geometry.mapping(simplify_coords(poly, 1400, 0)) for code, poly in projected.items()},
    }
    template = Path(__file__).with_name("map_template.html").read_text(encoding="utf-8")
    payload = json.dumps(preview, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    (out / "maps" / "交互地图.html").write_text(template.replace("__SPATIAL_DATA__", payload), encoding="utf-8")
    rows = [[p.name, p.stat().st_size] for p in sorted(web.iterdir()) if p.is_file() and p.suffix != ".md"]
    rows.append(["maps/交互地图.html", (out / "maps" / "交互地图.html").stat().st_size])
    write_csv(tabs, "web_file_sizes", pd.DataFrame(rows, columns=["file", "bytes"]))


def render(out, boundary):
    tables = out / "tables"
    for folder in ("maps", "figures", "web_data"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    metadata = json.loads((tables / "run_metadata.json").read_text(encoding="utf-8"))
    if bool(metadata["boundary_source"]) != boundary.is_file():
        raise ValueError("制图提供的边界状态与全量扫描不一致，请按同一边界重跑")
    if boundary.is_file():
        if sha256(boundary.read_bytes()).hexdigest() != metadata["boundary_sha256"]:
            raise ValueError("制图提供的州界版本与全量扫描不一致")
    geographic, projected, _ = boundary_layers(boundary)
    configure()
    state_frame = pd.read_csv(tables / "state_cohorts.csv")
    states = {name: subset.set_index("state").sort_index() for name, subset in state_frame.groupby("cohort")}
    grid20 = pd.read_csv(tables / "grid_20km.csv").set_index("grid_id")
    grid5 = pd.read_csv(tables / "grid_5km.csv").set_index("grid_id")
    grid_cohorts = {"all": grid20}
    for name in ("source1", "source2", "common_all", "common_source1", "common_source2"):
        grid_cohorts[name] = pd.read_csv(tables / f"grid_20km_{name}.csv").set_index("grid_id")
    local = pd.read_csv(tables / "local_areas.csv")
    city = pd.read_csv(tables / "city_candidates.csv")
    grid20, grid5, *_ = compare(tables, states, grid_cohorts, grid5, city)
    state_maps(out, states, geographic, projected)
    hotspot_figures(out, grid20, grid5, local, projected)
    state_comparison_figure(out, states["all"])
    web_artifacts(out, states, geographic, projected, grid20, grid5, local)
    window_audit(tables)
    publish_documents(out, metadata)


def window_audit(tables):
    base = pd.read_csv(tables / "national_source_month.csv")
    national = base[base.month.str.fullmatch(r"\d{4}-\d{2}")].pivot(
        index="month", columns="source", values="records_n").fillna(0)
    rows = []
    for year, frame in national.groupby(national.index.str[:4]):
        a, b = (int(frame[source].min()) if source in frame else 0 for source in ("Source1", "Source2"))
        rows.append([int(year), len(frame), a, b, len(frame) == 12 and min(a, b) >= 1000, int(year) == COMMON_YEAR])
    write_csv(tables, "common_window_candidates", pd.DataFrame(rows, columns=[
        "year", "observed_calendar_months", "source1_min_monthly_n", "source2_min_monthly_n",
        "both_12_months_at_least_1000", "used_in_this_analysis",
    ]))


def publish_documents(out, metadata):
    authored = Path(__file__).with_name("docs")
    for name in ("数据及方法说明.md", "运行与依赖说明.md"):
        copyfile(authored / name, out / name)
    copyfile(authored / "字段与加载说明.md", out / "web_data" / "字段与加载说明.md")
    # The narrative records the verified December 2026 project snapshot.
    if (metadata["input_sha256"] == "83769311e309d2e1c1ddf6840136a65d23325a6d32b77fb2aaf934eb02dacb23"
            and metadata["boundary_sha256"] == "4a9b4f5cf993cd23738ac49b58fbb556f1f097fcf5e404a9dc10348dd41f7432"):
        for name in ("空间分析报告.md", "空间分析摘要.txt", "AI协作记录.md"):
            copyfile(authored / name, out / name)
