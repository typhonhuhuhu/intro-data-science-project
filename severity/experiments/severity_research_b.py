"""Source-unknown B model for offline evaluation and local research requests."""
from severity import ROOT, source_path
import json

import joblib
import numpy as np
import pandas as pd

from severity_runtime import ROOT, WEATHER, validate_record
from severity_stage234 import FACILITIES, sha256

RESULTS = ROOT / "Analysis/severity_final_holdout"
MODEL_VERSION = "severity_B_raw_2021_development"


class SeverityResearchB:
    model_version = MODEL_VERSION

    def __init__(self):
        lock = json.loads((RESULTS / "freeze.json").read_text(encoding="utf-8"))
        path = ROOT / lock["model"]
        if sha256(path) != lock["model_sha256"]:
            raise ValueError("Frozen B model hash mismatch")
        self.bundle = joblib.load(path)
        self.encoder = self.bundle["full_inputs"].baseline
        self.columns = self.bundle["columns"]
        if self.columns != self.encoder.columns or self.columns != lock["feature_order"]:
            raise ValueError("Frozen B feature order mismatch")
        if self.bundle["model"].classes_.tolist() != [1, 2, 3, 4]:
            raise ValueError("Unexpected class order")

    def prepare(self, raw):
        return self.bundle["weather"].transform(raw)

    def predict_prepared(self, prepared):
        # The shared feature builder expects facility columns, then discards
        # them in the B encoder before any values reach the trained model.
        encoded = self.encoder.encode(prepared.assign(**dict.fromkeys(FACILITIES, 0)))
        p = self.bundle["model"].predict_proba(pd.DataFrame(encoded, columns=self.columns))
        if not np.isfinite(p).all() or (p < 0).any() or not np.allclose(p.sum(axis=1), 1):
            raise ValueError("Invalid class probabilities")
        return p

    def predict(self, records):
        if not isinstance(records, list) or not 1 <= len(records) <= 100:
            raise ValueError("records must contain 1 to 100 items")
        prepared = self.prepare(pd.DataFrame([validate_record(record, facilities=()) for record in records]))
        probabilities = self.predict_prepared(prepared)
        responses = []
        for (_, row), p in zip(prepared.iterrows(), probabilities):
            responses.append(dict(
                probabilities={str(i): float(value) for i, value in enumerate(p, 1)},
                most_likely_grade=str(int(p.argmax()) + 1),
                filled_weather_fields=[c for c in WEATHER if row[c + "_was_missing"]],
                unseen_categories=[c for c, levels in self.encoder.levels.items()
                    if (str(row[c]).strip().casefold() if pd.notna(row[c]) else "unknown") not in levels],
            ))
        return dict(model_version=self.model_version, status="research_only", probability_calibrated=False,
                    scope="historical_mixed_report_sources;conditional_on_accident",
                    source_generalization_accepted=False, predictions=responses)
