"""Independently reconstruct the early severity training and separated development roles."""
import numpy as np
import pandas as pd

from audit_public import ANALYSIS, DATA, OUT


def equal_members(expected, actual):
    np.testing.assert_array_equal(np.sort(expected), np.sort(actual))


def main():
    ids = np.load(OUT / "public_task_base_rows.npz")["severity"]
    columns = ["start_time", "end_time", "start_lat", "start_lng", "severity"]
    parts = []
    for f in pd.read_csv(DATA / "03_Cleaned_Data.csv", usecols=columns, chunksize=300_000,
                         parse_dates=["start_time", "end_time"]):
        mask = np.isin(f.index, ids) & f.start_time.lt("2022-01-01")
        parts.append(f.loc[mask])
    g = pd.concat(parts)
    g = g.assign(lat=g.start_lat.round(3), lng=g.start_lng.round(3), base_row=g.index).sort_values(["lat", "lng", "start_time", "base_row"])
    g["group"] = (g.lat.ne(g.lat.shift()) | g.lng.ne(g.lng.shift()) | g.start_time.diff().gt(pd.Timedelta(hours=24))).cumsum()
    feat = ANALYSIS / "severity_feature_comparison"
    dev = ANALYSIS / "severity_separated_evaluation"
    out = []
    for fold, train_before, selection_start, evaluation_start, stop in [
        ("2020Q4", "2020-10-01", "2020-11-01", "2020-12-01", "2021-01-01"),
        ("2021", "2021-01-01", "2021-07-01", "2021-10-01", "2022-01-01"),
    ]:
        nominal_train = g.start_time.lt(train_before)
        eval_window = g.start_time.ge(train_before) & g.start_time.lt(stop)
        training_ready = g.end_time.lt(train_before)
        train_overlap = g.group.isin(g.loc[eval_window, "group"])
        training = nominal_train & training_ready & ~train_overlap
        equal_members(g.index[training], np.load(feat / f"{fold}_train_base_rows.npy"))
        with np.load(feat / f"{fold}_B_predictions.npz") as z:
            equal_members(g.index[eval_window], z["base_row"])
        archive = pd.read_csv(dev / f"{fold}_roles.csv.gz", usecols=["base_row", "role"])
        equal_members(g.index[eval_window], archive.base_row)
        for role, window, end_gate, link, keep in [
            ("train", nominal_train, training_ready, train_overlap, training),
            ("calibration", g.start_time.ge(train_before) & g.start_time.lt(selection_start),
             g.end_time.lt(selection_start), g.group.isin(g.loc[eval_window & g.start_time.ge(selection_start), "group"]), None),
            ("selection", g.start_time.ge(selection_start) & g.start_time.lt(evaluation_start),
             g.end_time.lt(evaluation_start), g.group.isin(g.loc[eval_window & g.start_time.ge(evaluation_start), "group"]), None),
            ("evaluation", eval_window & g.start_time.ge(evaluation_start), pd.Series(True, index=g.index),
             pd.Series(False, index=g.index), None),
        ]:
            keep = window & end_gate & ~link if keep is None else keep
            if role != "train":
                equal_members(g.index[keep], archive.loc[archive.role.eq(role), "base_row"])
            if role == "evaluation":
                with np.load(dev / f"{fold}_evaluation.npz") as z:
                    equal_members(g.index[keep], z["base_row"])
            out.append({"fold": fold, "role": role, "nominal": int(window.sum()),
                        "end_not_ready": int((window & ~end_gate).sum()),
                        "candidate_group_links": int((window & link).sum()),
                        "failure_overlap": int((window & link & ~end_gate).sum()),
                        "group_net_removed": int((window & end_gate & link).sum()),
                        "actual": int(keep.sum()), "archive_id_match": True})
    pd.DataFrame(out).to_csv(OUT / "early_severity_role_flow.csv", index=False, encoding="utf-8-sig")
    print("early severity train, calibration, selection and evaluation memberships match archives", flush=True)


if __name__ == "__main__":
    main()
