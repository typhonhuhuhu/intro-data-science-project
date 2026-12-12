import numpy as np
import pandas as pd

def duration_class(minutes):
    return np.searchsorted([60.0, 120.0], minutes, side="left").astype(np.int8)


def ordinal_pair(first, second):
    violation = first < second
    avg = (first[violation] + second[violation]) / 2
    first, second = first.copy(), second.copy()
    first[violation] = second[violation] = avg
    return np.column_stack([1 - first, first - second, second]), float(violation.mean())


def logits(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def calibrate(p, model):
    if model is None:
        return p
    return model.predict_proba(logits(p[:, -1]))


def classify(p, rule):
    if "threshold" in rule:
        return (p[:, -1] >= rule["threshold"]).astype(np.int8)
    return (p * rule["weights"]).argmax(axis=1).astype(np.int8)


def scores(models, x, mode):
    if mode == "quantiles":
        raw = np.column_stack([m.continuous(x) for m in models])
        q = np.sort(np.clip(raw, 0, 1440), axis=1)
        return np.eye(3)[duration_class(q[:, 1])], q, float((np.diff(raw, axis=1) < 0).any(axis=1).mean())
    if mode == "ordinal":
        a, b = [m.probabilities(x)[:, 1] for m in models]
        probability, violation = ordinal_pair(a, b)
        return probability, None, violation
    return models[0].probabilities(x), None, 0.


class Predictor:
    def prepare(self, x):
        if self.engine == "logistic":
            return x
        frame = pd.DataFrame(x, columns=self.feature_names)
        for i, known in self.levels.items():
            col = self.feature_names[i]
            kept = frame[col].where(frame[col].isin(known))
            if self.engine == "cat":
                frame[col] = kept.fillna(-1).astype(np.int32)
            else:
                frame[col] = pd.Categorical(kept, categories=known)
        return frame

    def probabilities(self, x):
        return self.model.predict_proba(self.prepare(x))

    def continuous(self, x):
        return self.model.predict(self.prepare(x))
