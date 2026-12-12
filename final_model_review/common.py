from model_optimization.common import DATA, CONFIG, ROOT, digest as sha, read as load, write, write_csv

PREV = ROOT / "Analysis/model_optimization"
OUT = ROOT / "Analysis/final_model_review"
TABLES = OUT / "tables"
EXP = PREV / "experiments"
PACK = ROOT / "Final_Delivery"
WORK = OUT / "checkpoints"


def table(name, rows):
    return write_csv(TABLES / name, rows)


class Evidence:
    def __init__(self):
        import numpy as np
        from model_optimization.features import Cohort, Historical
        from model_optimization.data import epoch, NAT
        self.protocol = load(CONFIG / "protocol.json")
        self.cohort = Cohort(self.protocol)
        self.t = self.cohort.table
        self.history = Historical(self.cohort)
        self.cut = self.protocol["confirmation"]["cut"]
        self.levels = load(DATA / "levels.json")
        self.selected = load(PREV / "best_models.json")
        self.states = {v: k for k, v in self.levels["state"].items()}
        since = epoch("2021-08-01")
        cutoff = epoch(self.cut) - self.protocol["boundary_duplicate_minutes"] * 60
        ids = self.cohort.between(since, cutoff)
        end = self.t["e"][ids]
        ids = ids[(end != NAT) & (end >= self.t["s"][ids]) & (end < cutoff)]
        self.history_ids = ids

    def prediction(self, task, name):
        import numpy as np
        exp = self.selected[task]["selected"][name]
        path = EXP / exp
        with np.load(path / "predictions.npz") as src:
            return load(path / "result.json"), {k: src[k] for k in src.files}

    def archive(self):
        import numpy as np
        import pandas as pd
        metadata = pd.read_csv(ROOT / "Analysis/severity_source1/evaluation_rows.csv.gz")
        with np.load(ROOT / "Analysis/severity_simplification/predictions.npz") as src:
            np.testing.assert_array_equal(metadata.base_row, src["base_row"])
            return metadata, src["simplified"], (src["true"] == 4).astype(np.int8)


def quarter(seconds):
    import numpy as np
    import pandas as pd
    out = np.full(len(seconds), "invalid", dtype="U12")
    ok = seconds != np.iinfo(np.int64).min
    out[ok] = pd.to_datetime(seconds[ok], unit="s", errors="raise").to_period("Q").astype(str)
    return out


def grouped_rate(history_key, history_y, target_key, fallback, smoothing=30):
    import numpy as np
    keys, inv = np.unique(history_key, return_inverse=True)
    inv = inv.ravel()
    n = np.bincount(inv)
    hit = np.bincount(inv, weights=history_y)
    pos = np.minimum(np.searchsorted(keys, target_key), len(keys) - 1)
    known = keys[pos] == target_key
    support = np.where(known, n[pos], 0)
    return (np.where(known, hit[pos], 0) + smoothing * fallback) / (support + smoothing), support
