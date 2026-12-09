"""Check temporal weather isolation and unchanged baseline artifacts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from severity_rolling import refit_weather

ROOT = Path(__file__).resolve().parent


def main():
    n = 40
    train = pd.DataFrame({"state": ["AA"]*n, "county": ["C"]*n, "airport_code": ["S"]*n,
        "timezone": ["US/Eastern"]*n,
        "start_time": pd.date_range("2019-04-01", periods=n, freq="min"),
        "weather_timestamp": pd.date_range("2019-04-01", periods=n, freq="min"),
        "temperature_c": [10.]*n, "humidity_pct": [50.]*n, "pressure_hpa": [1000.]*n,
        "visibility_km": [10.]*n, "wind_speed_kmh": [20.]*n,
        "wind_direction": ["N"]*n, "weather_condition": ["Clear"]*n})
    val = train.iloc[:2].copy().reset_index(drop=True)
    val["start_time"] = pd.date_range("2020-04-01", periods=2, freq="min")
    val["weather_timestamp"] = val.start_time
    val["temperature_c"] = [np.nan, 999.]
    _, filled, _ = refit_weather(train, val)
    assert filled.temperature_c.tolist() == [10., 999.]
    assert filled.temperature_c_was_missing.tolist() == [1, 0]
    # A future training observation must not fill an earlier training incident.
    train2 = train.iloc[:3].copy().reset_index(drop=True)
    train2["start_time"] = pd.to_datetime(["2019-04-01 09:50", "2019-04-01 10:00", "2019-04-01 10:05"])
    train2["weather_timestamp"] = train2.start_time
    train2["temperature_c"] = [19., np.nan, 999.]
    fitted, _, _ = refit_weather(train2, val)
    assert fitted.temperature_c.iloc[1] == 19.
    registry = json.loads((ROOT / "Analysis/severity_class1/baseline_registry.json").read_text())
    for model in registry["models"]:
        assert hashlib.sha256((ROOT / model["artifact"]).read_bytes()).hexdigest() == model["sha256"]
    out = ROOT / "Analysis/severity_rolling"
    results = pd.read_csv(out / "rolling_results.csv")
    assert len(results) == 6
    for row in results.itertuples():
        with np.load(out / f"{row.quarter}_{row.window}_validation.npz") as data:
            assert np.isfinite(data["probabilities"]).all()
            assert np.allclose(data["probabilities"].sum(axis=1), 1)
            assert len(data["true"]) == row.n_val
            assert np.sum(data["true"] == 1) == row.val_class1
    checks = {"validation_observations_cannot_fill_other_validation_rows": True,
        "future_station_observation_not_used_for_earlier_incident": True,
        "retained_baseline_artifact_hashes_unchanged": True,
        "six_prediction_files_finite_normalized_and_support_matches": True}
    (out / "verification.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(checks)


if __name__ == "__main__":
    main()
