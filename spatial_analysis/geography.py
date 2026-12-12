from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import shapely as shp
import shapefile
from pyproj import Transformer

ASSETS = Path(__file__).parent / "assets"
BOUNDARY = ASSETS / "cb_2023_us_state_500k.zip"
BOUNDARY_URL = "https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip"
BOUNDARY_PAGE = "https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.2023.html"
TO_METERS = Transformer.from_crs(4326, 5070, always_xy=True)
TO_LONLAT = Transformer.from_crs(5070, 4326, always_xy=True)

REGIONS = {
    "西部": "WA OR CA NV ID MT WY UT CO AZ NM AK HI",
    "中西部": "ND SD NE KS MN IA MO WI IL IN MI OH",
    "东北部": "ME NH VT MA RI CT NY NJ PA",
    "南部": "DE MD DC VA WV NC SC GA FL KY TN MS AL OK TX AR LA",
}
STATE_REGION = {code: region for region, codes in REGIONS.items() for code in codes.split()}
STATE_NAMES = {
    "AK": "阿拉斯加", "AL": "阿拉巴马", "AR": "阿肯色", "AZ": "亚利桑那", "CA": "加利福尼亚",
    "CO": "科罗拉多", "CT": "康涅狄格", "DC": "哥伦比亚特区", "DE": "特拉华", "FL": "佛罗里达",
    "GA": "佐治亚", "HI": "夏威夷", "IA": "艾奥瓦", "ID": "爱达荷", "IL": "伊利诺伊",
    "IN": "印第安纳", "KS": "堪萨斯", "KY": "肯塔基", "LA": "路易斯安那", "MA": "马萨诸塞",
    "MD": "马里兰", "ME": "缅因", "MI": "密歇根", "MN": "明尼苏达", "MO": "密苏里",
    "MS": "密西西比", "MT": "蒙大拿", "NC": "北卡罗来纳", "ND": "北达科他", "NE": "内布拉斯加",
    "NH": "新罕布什尔", "NJ": "新泽西", "NM": "新墨西哥", "NV": "内华达", "NY": "纽约",
    "OH": "俄亥俄", "OK": "俄克拉何马", "OR": "俄勒冈", "PA": "宾夕法尼亚", "RI": "罗得岛",
    "SC": "南卡罗来纳", "SD": "南达科他", "TN": "田纳西", "TX": "得克萨斯", "UT": "犹他",
    "VA": "弗吉尼亚", "VT": "佛蒙特", "WA": "华盛顿", "WI": "威斯康星", "WV": "西弗吉尼亚",
    "AS": "美属萨摩亚", "GU": "关岛", "MP": "北马里亚纳群岛", "PR": "波多黎各",
    "VI": "美属维尔京群岛", "WY": "怀俄明",
}
CONUS = sorted(STATE_REGION.keys() - {"AK", "HI"})
TOLERANCE_M = 2_000
GEO_STATUS = (
    "invalid_state", "missing_coordinate", "invalid_coordinate", "outside_conus",
    "inside_reported", "near_reported", "conflict_other_state", "outside_reported",
    "unverified_conus",
)


def boundary_layers(path):
    """Read the official archived shapefile and retain the original display coverage."""
    geographic = {}
    projected = {}
    labels = {}
    if not path.is_file():
        return geographic, projected, labels
    with ZipFile(path) as archive:
        stem = next(n[:-4] for n in archive.namelist() if n.endswith(".shp"))
        with shapefile.Reader(**{ext: archive.open(stem + "." + ext)
                                 for ext in ("shp", "shx", "dbf")}) as reader:
            for item in reader.iterShapeRecords():
                code = item.record["STUSPS"]
                geometry = shp.make_valid(shp.geometry.shape(item.shape.__geo_interface__))
                geographic[code] = geometry
                labels[code] = item.record["NAME"]
                if code in CONUS:
                    projected[code] = shp.transform(
                        geometry, TO_METERS.transform, interleaved=False
                    )
    if set(projected) != set(CONUS) or not set(STATE_NAMES) <= geographic.keys():
        raise ValueError("州界未包含预期的 50 州、DC 和五个领地")
    return geographic, projected, labels


class CoordinateAudit:
    def __init__(self, projected):
        self.projected = projected
        self.buffered = {
            code: shp.buffer(shape, TOLERANCE_M, quad_segs=12)
            for code, shape in projected.items()
        }
        for shape in (*self.projected.values(), *self.buffered.values()):
            shp.prepare(shape)
        self.codes = list(projected)
        self.tree = shp.STRtree(list(projected.values())) if projected else None
        self.pairs = defaultdict(int)

    def classify(self, state, valid_state, lat, lon):
        status = np.full(len(state), "outside_conus", dtype="U24")
        missing = np.isnan(lat) | np.isnan(lon)
        valid_coords = (np.isfinite(lat) & np.isfinite(lon)
                        & (np.abs(lat) <= 90) & (np.abs(lon) <= 180))
        status[~valid_coords] = "invalid_coordinate"
        status[missing] = "missing_coordinate"
        status[~valid_state] = "invalid_state"
        keep = (np.isin(state, CONUS) & valid_coords
                & (lat >= 23) & (lat <= 51) & (lon >= -126) & (lon <= -65))
        x = np.full(len(state), np.nan)
        y = x.copy()
        x[keep], y[keep] = TO_METERS.transform(lon[keep], lat[keep])
        status[keep] = "unverified_conus" if not self.projected else "outside_reported"
        for code in np.unique(state[keep]) if self.projected else ():
            at = np.flatnonzero(keep & (state == code))
            inside = shp.intersects_xy(self.projected[code], x[at], y[at])
            status[at[inside]] = "inside_reported"
            outside = at[~inside]
            near = shp.intersects_xy(self.buffered[code], x[outside], y[outside])
            status[outside[near]] = "near_reported"
        if self.tree is not None:
            for category in ("near_reported", "outside_reported"):
                outside = np.flatnonzero(status == category)
                if not len(outside):
                    continue
                pairs = self.tree.query(shp.points(x[outside], y[outside]), predicate="intersects")
                row, polygon = pairs
                # State polygons can share a boundary. Count each candidate pair separately.
                if category == "outside_reported":
                    status[outside[row]] = "conflict_other_state"
                if len(row):
                    candidates = np.asarray(self.codes)[polygon]
                    reported = state[outside[row]]
                    for left, right in zip(reported, candidates):
                        if left != right:
                            self.pairs[(category, left, right)] += 1
        return status, x, y


GRID_BIAS = 2048
GRID_STRIDE = 2 * GRID_BIAS
GRID_MASK = GRID_STRIDE - 1


def grid_key(ix, iy):
    if (np.abs(ix) >= GRID_BIAS).any() or (np.abs(iy) >= GRID_BIAS).any():
        raise ValueError("格网编号超过编码范围")
    return (ix + GRID_BIAS) * GRID_STRIDE + iy + GRID_BIAS


def grid_indices(keys):
    return keys // GRID_STRIDE - GRID_BIAS, keys % GRID_STRIDE - GRID_BIAS
