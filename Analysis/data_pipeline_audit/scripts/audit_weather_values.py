"""Replay public weather filling with the original algorithm and compare the CSV cells."""
from collections import Counter
import json
import warnings

import numpy as np
import pandas as pd

from audit_public import DATA, OUT, equal
from prepare_model import (CHUNK_ROWS, WEATHER_COLUMNS, filter_weather_missing,
                           load_weather_reference, weather_lag)
from weather_processing import NUMERIC_WEATHER, WeatherImputer, cross_boundary_to_train


def main():
    training, _ = load_weather_reference(30)
    fit_rows = len(training)
    imputer = WeatherImputer("temporal_region").fit(training)
    del training
    result = Counter()
    mismatch = Counter()
    variants = ("severity", "duration_min")
    targets = {"severity": "08_Severity_Data.csv", "duration_min": "08_Duration_Data.csv"}
    columns = [*WEATHER_COLUMNS, *(c + suffix for c in WEATHER_COLUMNS for suffix in ("_was_missing", "_fill_source"))]
    readers = {key: pd.read_csv(DATA / fn, dtype=str, iterator=True, usecols=columns) for key, fn in targets.items()}
    use = ["split", "start_time", "end_time", "weather_timestamp", "state", "county", "airport_code", "timezone",
           "severity", "duration_min", *WEATHER_COLUMNS]
    for i, f in enumerate(pd.read_csv(DATA / "03_Cleaned_Data.csv", usecols=use, chunksize=CHUNK_ROWS, low_memory=False), 1):
        f, _ = cross_boundary_to_train(f)
        weather, _ = filter_weather_missing(f.loc[weather_lag(f).between(0, 30)])
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=RuntimeWarning, message="invalid value encountered in cast")
            actual = imputer.transform(weather)
        masks = {"severity": actual.severity.isin([1, 2, 3, 4]), "duration_min": actual.duration_min.between(0, 1440)}
        for key in variants:
            ours = actual.loc[masks[key]]
            if ours.empty:
                continue
            reported = readers[key].get_chunk(len(ours))
            if len(ours) != len(reported):
                raise ValueError(f"{key}: public result ended early")
            for field in columns:
                check = equal(ours[field], reported[field], field in set(NUMERIC_WEATHER))
                mismatch[key + "/" + field] += int((~check).sum())
            result[key + "_filled_cells_compared"] += sum(int(ours[f"{c}_was_missing"].sum()) for c in WEATHER_COLUMNS)
            result[key + "_rows_compared"] += len(ours)
        print("weather transformation batch", i, flush=True)
    for key, reader in readers.items():
        f = next(reader, None)
        if f is not None and len(f):
            raise ValueError(f"{key}: public result has extra rows")
    (OUT / "weather_value_replay.json").write_text(
        json.dumps({"fit_rows": fit_rows, "counts": dict(result), "value_and_marker_mismatches": dict(mismatch)},
                   indent=2), encoding="utf-8")
    assert not any(mismatch.values()), dict(mismatch)
    print("weather cells replayed", flush=True)


if __name__ == "__main__":
    main()
