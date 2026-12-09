"""Add state-level scores to the completed development evaluation."""
from severity import ROOT, source_path
import json

import numpy as np
import pandas as pd

from severity_feature_comparison import details
from severity_separated_evaluation import BASELINES, OUT, ROOT
from severity_stage234 import sha256


def main():
    cache = ROOT / "Analysis/severity_rolling"
    index = json.loads((cache / "cache_index.json").read_text())
    records = []
    original = pd.read_csv(OUT / "overall_scores.csv")
    for outcome in json.loads((OUT / "outcomes.json").read_text()):
        fold = outcome["fold"]
        method = outcome["research_reference"]
        assert sha256(OUT / f"{fold}_selection_lock.json") == outcome["locked_selection_sha256"]
        history = pd.concat(
            pd.read_pickle(cache / "raw_cache" / name)[["base_row", "state", "severity", "start_time"]]
            for name in index[fold[:4]]
        ).set_index("base_row", verify_integrity=True)
        with np.load(OUT / f"{fold}_evaluation.npz") as saved:
            y = saved["true"]
            rows = history.loc[saved["base_row"]]
            np.testing.assert_array_equal(rows.severity, y)
            state = rows.state.astype("string").str.strip().str.upper().fillna("UNKNOWN").to_numpy()
            for candidate in [method, *BASELINES]:
                scores = saved[candidate]
                expected = original.query("fold == @fold and role == 'evaluation' and method == @candidate").iloc[0]
                assert len(y) == expected.n
                np.testing.assert_allclose(details(y, scores)["log_loss"], expected.log_loss)
                for key in sorted(set(state)):
                    match = state == key
                    records.append(dict(fold=fold, state=key, method=candidate, **details(y[match], scores[match])))
    result = pd.DataFrame(records)
    result["class1_support_below_30"] = result.class1_n < 30
    result["class4_support_below_30"] = result.class4_n < 30
    result.to_csv(OUT / "state_scores.csv", index=False)
    print(result.query("method == 'B_raw'").groupby("fold").agg(states=("state","size"), rows=("n","sum"),
          grade1_sparse_states=("class1_support_below_30","sum"), grade4_sparse_states=("class4_support_below_30","sum")))


if __name__ == "__main__":
    main()
