"""Read project inputs without modifying them and define weather groups."""

from collections import Counter, defaultdict
from hashlib import sha256
import re

import numpy as np
import pandas as pd


WINDOW = 30
FIELD_SCALE = dict(temperature_c=10, humidity_pct=1, pressure_hpa=10,
                   visibility_km=100, wind_speed_kmh=10, precipitation_mm=100,
                   wind_chill_c=10)
WEATHER = ('temperature_c', 'humidity_pct', 'pressure_hpa', 'visibility_km',
           'wind_speed_kmh', 'weather_condition', 'wind_direction')
KINDS = ('晴朗', '多云或阴天', '降雨', '降雪', '雾霾等', '雷暴', '冰冻或混合降水', '其他天气', '缺失或未知')
DIRECTIONS = ('北向', '东北向', '东向', '东南向', '南向', '西南向', '西向', '西北向', '静风', '风向不定', '缺失或未知')
SOURCE_NAMES = ('Source1', 'Source2', 'Source3', '其他或缺失')
SECTORS = np.array(['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
                    'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW'])
BOUNDARIES = {
    'visibility_km': ([1, 3, 5, 10], ('[0, 1]', '(1, 3]', '(3, 5]', '(5, 10]', '>10')),
    'precipitation_mm': ([0, 1, 5, 10], ('0', '(0, 1]', '(1, 5]', '(5, 10]', '>10')),
    'wind_speed_kmh': ([0, 5, 15, 30, 50], ('0', '(0, 5]', '(5, 15]', '(15, 30]', '(30, 50]', '>50')),
    'temperature_c': ([0, 10, 20, 30], ('<0', '[0, 10)', '[10, 20)', '[20, 30)', '≥30')),
    'humidity_pct': ([30, 60, 80, 95], ('[0, 30)', '[30, 60)', '[60, 80)', '[80, 95)', '[95, 100]')),
    'pressure_hpa': ([980, 1000, 1020, 1040], ('<980', '[980, 1000)', '[1000, 1020)', '[1020, 1040)', '≥1040')),
}
LABELS = {f: group[1] for f, group in BOUNDARIES.items()}
LABELS.update(weather_condition=KINDS, wind_direction=DIRECTIONS)
UNITS = dict(visibility_km='km', precipitation_mm='mm', wind_speed_kmh='km/h',
             temperature_c='°C', humidity_pct='%', pressure_hpa='hPa')
MISSING = np.iinfo(np.int16).min
EMPTY = '<空白>'
KEY = ['start_time', 'start_lat', 'start_lng', 'state']


def weather_kind(raw):
    label = raw.casefold().strip()
    if label in {'', EMPTY, 'unknown', 'n/a', 'na', 'none', 'n/a precipitation'}:
        return 8, '缺失、未知或未指明降水类型'
    rules = (
        (5, r'thunder|t[ -]?storm|tstm', '雷电优先'),
        (6, r'freez\w*\s+(rain|drizzle)|sleet|ice pellets|wintry mix', '冻结降水、冰粒或混合降水'),
        (3, r'snow', '雪及飘雪'),
        (2, r'rain|drizzle|shower', '雨、毛毛雨或阵雨'),
        (4, r'fog|haze|mist|smoke|dust|sand|volcanic ash', '雾、霾、烟、尘或类似现象'),
        (1, r'cloudy|overcast|scattered clouds|broken clouds|few clouds', '云量标签'),
        (0, r'\b(clear|fair)\b', '晴朗标签'),
    )
    for kind, pattern, explanation in rules:
        if re.search(pattern, label):
            return kind, explanation
    return 7, '其他明示现象（含冰雹、飑、龙卷等）'


def direction_kind(raw):
    text = raw.strip().upper()
    if text == 'CALM':
        return 8
    if text in {'VAR', 'VARIABLE', 'VRB'}:
        return 9
    text = {'NORTH': 'N', 'SOUTH': 'S', 'EAST': 'E', 'WEST': 'W'}.get(text, text)
    found = np.flatnonzero(SECTORS == text)
    return ((int(found[0]) + 1) // 2) % 8 if len(found) else 10


def codes(series, lookup):
    values = series.fillna(EMPTY)
    unique = values.unique()
    for raw in unique:
        if raw not in lookup:
            lookup[raw] = len(lookup)
    return values.map(lookup).to_numpy(dtype=np.int16)


def numeric_codes(series, scale):
    values = series.to_numpy(dtype=float)
    result = np.full(len(values), MISSING, dtype=np.int32 if scale == 100 else np.int16)
    valid = np.isfinite(values)
    result[valid] = np.rint(values[valid] * scale)
    return result


def grouped(field, values, raw_categories=False):
    """Use −1 for invalid numeric values and keep explicit unknown category rows."""
    if field in ('weather_condition', 'wind_direction'):
        if raw_categories:
            rule = (lambda raw: weather_kind(raw)[0]) if field == 'weather_condition' else direction_kind
            return values.fillna(EMPTY).map({raw: rule(raw) for raw in values.fillna(EMPTY).unique()}).to_numpy(np.int8)
        return values
    limits, _ = BOUNDARIES[field]
    side = 'left' if field in ('visibility_km', 'precipitation_mm', 'wind_speed_kmh') else 'right'
    result = np.searchsorted(np.array(limits) * FIELD_SCALE[field], values, side=side).astype(np.int8)
    result[values == MISSING] = -1
    return result


def update_digest(digest, frame, target):
    # Export drops the accident ID. Compare the ordered available key, split and label.
    view = frame[KEY + ['split', target]].copy()
    view['start_time'] = pd.to_datetime(view['start_time'], format='mixed', errors='coerce')
    for key in ['start_lat', 'start_lng', target]:
        view[key] = pd.to_numeric(view[key], errors='coerce').astype('float64')
    digest.update(pd.util.hash_pandas_object(view, index=False, categorize=False).to_numpy('<u8').tobytes())


def load_clean(path, chunksize):
    columns = set(KEY + list(FIELD_SCALE) + list(WEATHER) + [
        'severity', 'duration_min', 'weather_timestamp', 'end_time', 'source', 'split'])
    pieces = defaultdict(list)
    raw = defaultdict(dict)
    audits = Counter()
    digests = {target: sha256() for target in ('severity', 'duration_min')}
    split_counts = Counter()
    total = 0
    for frame in pd.read_csv(path, usecols=lambda x: x in columns, chunksize=chunksize):
        start, end, weather = (pd.to_datetime(frame[k], format='mixed', errors='coerce')
                               for k in ('start_time', 'end_time', 'weather_timestamp'))
        lag = (start - weather).dt.total_seconds().to_numpy() / 60
        time = np.select([np.isnan(lag), lag < 0, lag > WINDOW], [0, 1, 2], default=3).astype(np.int8)
        missing = frame[list(WEATHER)].isna().sum(axis=1).to_numpy(np.int8)
        eligible = (time == 3) & (missing <= 1)
        duration = frame['duration_min'].where(frame['duration_min'].between(0, 1440))
        severity = frame['severity'].where(frame['severity'].isin([1, 2, 3, 4]), 0)
        exact = (end - start).dt.total_seconds().to_numpy() / 60
        expected = np.where((exact >= 0) & (exact <= 1440), np.round(exact, 1), np.nan)
        for scope, mask in [('A', np.ones(len(frame), bool)), ('B_window', time == 3), ('B', eligible)]:
            for key, flags in {
                'target_row_count': np.ones(len(frame), bool), 'severity_valid': severity.gt(0),
                'duration_valid': duration.notna(), 'duration_raw_negative': exact < 0,
                'duration_raw_missing': np.isnan(exact), 'duration_raw_above_1440': exact > 1440,
                'duration_raw_zero': exact == 0, 'duration_clean_zero': duration.eq(0),
                'duration_label_mismatch': ~np.isclose(expected, duration.to_numpy(), equal_nan=True, atol=1e-8, rtol=0),
                'weather_exact_same_time': lag == 0,
            }.items():
                audits[scope, key] += np.count_nonzero(mask & np.asarray(flags))

        cross = np.zeros(len(frame), bool)
        for year in (2021, 2022):
            cut = pd.Timestamp(year, 1, 1)
            cross |= (start.lt(cut) & end.ge(cut)).to_numpy()
        exported = frame.loc[eligible].copy()
        exported.loc[cross[eligible], 'split'] = 'train'
        for target, valid in [('severity', severity.gt(0)), ('duration_min', duration.notna())]:
            target_rows = exported.loc[valid.loc[exported.index]]
            update_digest(digests[target], target_rows, target)
            for partition, n in target_rows['split'].value_counts().items():
                split_counts[target, partition] += n

        lat = frame['start_lat'].to_numpy()
        lon = frame['start_lng'].to_numpy()
        good_coord = np.isfinite(lat) & np.isfinite(lon)
        grid = np.full(len(frame), -1, dtype=np.int64)
        grid[good_coord] = (np.rint((lat[good_coord] + 90) * 1000).astype(np.int64) * 360001
                            + np.rint((lon[good_coord] + 180) * 1000).astype(np.int64))
        for key, values in {
            'start': start.to_numpy(dtype='datetime64[s]').view(np.int64), 'grid': grid,
            'time': time, 'missing7': missing, 'severity': severity.to_numpy(np.int8),
            'raw_over_24h': exact > 1440,
            'duration': numeric_codes(duration, 10),
            'source': frame['source'].map({s: i for i, s in enumerate(SOURCE_NAMES[:3])}).fillna(3).to_numpy(np.int8),
            **{k: codes(frame[k], raw[k]) for k in ('state', 'weather_condition', 'wind_direction')},
            **{k: numeric_codes(frame[k], scale) for k, scale in FIELD_SCALE.items()},
        }.items():
            pieces[key].append(values)
        total += len(frame)
        if len(pieces['start']) % 8 == 0:
            print(f'03 scanned {total:,} records', flush=True)

    data = {key: np.concatenate(pieces.pop(key)) for key in list(pieces)}
    data['month'] = (data['start'].view('datetime64[s]').astype('datetime64[M]').astype(np.int32) - 552).astype(np.int16)
    assert np.all(data['month'] >= 0), 'Unexpected date before 2016 or missing start'
    data['hour'] = (data['start'] % 86400 // 21600).astype(np.int8)
    data['B_window'] = data['time'] == 3
    data['B'] = data['B_window'] & (data['missing7'] <= 1)
    data['A'] = np.ones(total, bool)
    return data, raw, audits, {k: v.hexdigest() for k, v in digests.items()}, split_counts


def near_repeat_mask(data):
    """Flag subsequent rows in a rounded-grid chain with gaps ≤60 min, across sources."""
    grid, start = data.pop('grid'), data.pop('start')
    order = np.lexsort((start, grid))
    cells = grid[order]
    times = start[order]
    follows = (cells[1:] >= 0) & (cells[1:] == cells[:-1]) & (np.diff(times) <= 3600)
    repeats = np.zeros(len(order), bool)
    repeats[order[1:][follows]] = True
    return repeats
