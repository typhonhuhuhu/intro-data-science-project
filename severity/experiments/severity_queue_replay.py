"""Development-only, arrival-aware simulation of county incident verification queues."""
from severity import ROOT, source_path
import heapq
import json
from pathlib import Path

import numpy as np
import pandas as pd

from severity_stage234 import ROOT, sha256

OUT = ROOT / "Analysis/severity_queue_replay"
DEV = ROOT / "Analysis/severity_separated_evaluation"
CACHE = ROOT / "Analysis/severity_rolling"
POLICIES = ["fifo", "historical_time_place", "model_p4"]
SERVICE_MINUTES = [5, 15, 30]


def write(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                            encoding="utf-8")


def simulate(arrival, scores, row_ids, service_minutes, stop):
    """Return completion minutes. Each heap contains released rows only."""
    order = np.lexsort((row_ids, arrival))
    completion = np.full(len(arrival), np.nan)
    pending = []
    cursor = 0
    now = float(arrival[order[0]])
    max_pending = 0
    contested = 0
    while cursor < len(order) or pending:
        if not pending:
            now = max(now, float(arrival[order[cursor]]))
        while cursor < len(order) and arrival[order[cursor]] <= now:
            i = order[cursor]
            heapq.heappush(pending, (-float(scores[i]), float(arrival[i]), int(row_ids[i]), int(i)))
            cursor += 1
        max_pending = max(max_pending, len(pending))
        if now + service_minutes > stop:
            break
        contested += int(len(pending) > 1)
        _, released, _, i = heapq.heappop(pending)
        assert released <= now
        now += service_minutes
        completion[i] = now
    return completion, max_pending, contested


def timestamps(raw):
    """Compare instants in UTC, rejecting ambiguous/nonexistent local clock times."""
    utc = pd.Series(pd.NaT, index=raw.index, dtype="datetime64[ns, UTC]")
    for zone, rows in raw.groupby("timezone", observed=True):
        try:
            times = pd.to_datetime(rows.start_time).dt.tz_localize(
                str(zone), ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        except (ValueError, KeyError):
            continue
        utc.loc[rows.index] = times
    return utc


def historical_scores(past, current):
    """Freeze smoothed county/six-hour-slot rates from prior eligible labels."""
    prior = (past.severity.eq(4).sum() + .5) / (len(past) + 1)
    past = past.assign(positive=past.severity.eq(4).astype(int),
                       slot=past.start_time.dt.hour // 6)
    group = past.groupby(["state", "county", "slot"], observed=True).positive.agg(["sum", "count"])
    keys = pd.MultiIndex.from_arrays([current.state, current.county, current.start_time.dt.hour // 6])
    rates = (group["sum"] + 100 * prior) / (group["count"] + 100)
    return rates.reindex(keys).fillna(prior).to_numpy(float), float(prior)


def metric(frame):
    done = frame.completion.notna()
    eligible30 = frame.arrival <= frame.stop - 30
    grade4 = frame.grade.eq(4)
    on_time = done & ((frame.completion - frame.arrival) <= 30)
    support = int((grade4 & eligible30).sum())
    eligible120 = grade4 & (frame.arrival <= frame.stop - 120)
    waits = (frame.completion - frame.arrival).fillna(120).clip(upper=120)
    return dict(n=len(frame), grade4_n=int(grade4.sum()), completed=int(done.sum()),
                verified_grade4=int((done & grade4).sum()), unverified=int((~done).sum()),
                grade4_per10=10 * float((done & grade4).sum()) / done.sum() if done.any() else None,
                grade4_deadline_support=support, grade4_within30=int((grade4 & eligible30 & on_time).sum()),
                grade4_recall30=float((grade4 & eligible30 & on_time).sum()) / support if support else None,
                grade4_wait120_n=int(eligible120.sum()),
                grade4_restricted_mean_minutes=float(waits[eligible120].mean()) if eligible120.any() else None,
                mean_capped_wait_all=float(waits[frame.arrival <= frame.stop-120].mean())
                    if (frame.arrival <= frame.stop-120).any() else None)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "protocol.json").exists():
        raise FileExistsError("Preserve this completed or interrupted experiment")
    index = json.loads((CACHE / "cache_index.json").read_text())
    protected = [DEV / "protocol.json", DEV / "outcomes.json"]
    for fold in ["2020Q4", "2021"]:
        protected.extend(DEV / f"{fold}_{suffix}" for suffix in
                         ["evaluation.npz", "roles.csv.gz", "selection_lock.json"])
    protected.extend(CACHE / "raw_cache" / name for year in ["2020", "2021"] for name in index[year])
    hashes = {str(path.relative_to(ROOT)): sha256(path) for path in protected}
    write("protocol.json", dict(
        code_sha256=sha256(Path(__file__)), input_sha256=hashes,
        windows=["2020-12-01 to 2021-01-01", "2021-10-01 to 2022-01-01"],
        model="Previously selected B_raw P4 cached development predictions",
        policies=POLICIES, service_minutes=SERVICE_MINUTES,
        assumptions="One virtual reviewer per state/county/timezone, nonpreemptive constant service; empty initial queue; start_time proxies report arrival; exact grade revealed at completion; no expiration or travel; source omitted from priority",
        jurisdiction="state/county/timezone approximates service area; timezone normalization to UTC; invalid or DST-ambiguous clock rows excluded",
        historical="previous calibration+selection rows only, end before evaluation; last90 calendar days; county x local6hour rate shrunk by100 pseudo-observations toward global prior; fixed before evaluation",
        capacity="5/15/30 minutes per review are hypothetical sensitivity scenarios, not staffing estimates; same county arrivals and capacity for all policies",
        metrics="verified grade4 per10 completed reviews; grade4 verified within30min and denominator; capped120min wait with120min follow-up including unfinished rows; county paired deltas; contention and backlog",
        limits="weather-eligible subset and historical grade4 proxy; incomplete incident arrivals and first snapshots; no actual dispatch actions, staffing or response outcomes; previously inspected development periods; no final-test data used",
    ))
    all_scores, cohort, queue_stats, changes = [], [], [], []
    for fold, start, end in [("2020Q4", "2020-12-01", "2021-01-01"),
                             ("2021", "2021-10-01", "2022-01-01")]:
        history = pd.concat(pd.read_pickle(CACHE / "raw_cache" / name)[
            ["base_row", "start_time", "end_time", "state", "county", "timezone", "severity"]]
            for name in index[fold[:4]]).set_index("base_row")
        assert history.index.is_unique
        roles = pd.read_csv(DEV / f"{fold}_roles.csv.gz")
        training_ids = roles.loc[roles.role.isin(["calibration", "selection"]), "base_row"]
        past = history.loc[training_ids].copy()
        past = past.loc[past.start_time.ge(pd.Timestamp(start)-pd.Timedelta(days=90))]
        assert past.end_time.lt(pd.Timestamp(start)).all()
        with np.load(DEV / f"{fold}_evaluation.npz") as saved:
            frame = history.loc[saved["base_row"]].reset_index()
            np.testing.assert_array_equal(frame.severity, saved["true"])
            frame["model_score"] = saved["B_raw"][:, 3]
        for column in ["state", "county", "timezone"]:
            past[column] = past[column].astype("string").str.strip().fillna("")
            frame[column] = frame[column].astype("string").str.strip().fillna("")
        frame["historical_score"], prior = historical_scores(past, frame)
        frame["utc"] = timestamps(frame)
        valid = frame.utc.notna() & frame.state.ne("") & frame.county.ne("") & frame.timezone.ne("")
        cohort.append(dict(fold=fold, cached_n=len(frame), scored_n=int(valid.sum()),
                           excluded=int((~valid).sum()), historical_fit_n=len(past), historical_grade4_rate=prior))
        frame = frame.loc[valid].reset_index(drop=True)
        results = []
        for (state, county, zone), group in frame.groupby(["state", "county", "timezone"], observed=True):
            origin = pd.Timestamp(start).tz_localize(zone).tz_convert("UTC")
            stop = (pd.Timestamp(end).tz_localize(zone).tz_convert("UTC")-origin).total_seconds()/60
            arrival = (group.utc-origin).dt.total_seconds().to_numpy()/60
            assert (arrival >= 0).all() and (arrival < stop).all()
            base = pd.DataFrame(dict(base_row=group.base_row.to_numpy(), grade=group.severity.to_numpy(),
                                     arrival=arrival, stop=stop))
            counts = {}
            for minutes in SERVICE_MINUTES:
                for policy in POLICIES:
                    score = np.zeros(len(group)) if policy=="fifo" else group[
                        "model_score" if policy=="model_p4" else "historical_score"].to_numpy()
                    completion, pending, contested = simulate(arrival, score, base.base_row.to_numpy(), minutes, stop)
                    result = base.assign(completion=completion, service_minutes=minutes, policy=policy,
                                         state=state, county=county, timezone=zone)
                    results.append(result)
                    counts[minutes,policy] = int(np.isfinite(completion).sum())
                    queue_stats.append(dict(fold=fold, state=state, county=county, timezone=zone,
                        service_minutes=minutes, policy=policy, peak_pending=pending, contested_decisions=contested,
                        **metric(result)))
                assert len({counts[minutes,p] for p in POLICIES})==1
        replay = pd.concat(results, ignore_index=True)
        replay.to_csv(OUT / f"{fold}_completion_records.csv.gz", index=False)
        for (minutes, policy), sub in replay.groupby(["service_minutes", "policy"]):
            all_scores.append(dict(fold=fold, service_minutes=int(minutes), policy=policy, **metric(sub)))
        for minutes in SERVICE_MINUTES:
            pivot = replay.loc[replay.service_minutes.eq(minutes)].pivot(index="base_row", columns="policy", values="completion")
            metadata = frame.set_index("base_row").loc[pivot.index]
            for policy in POLICIES[1:]:
                eligible = metadata.severity.eq(4).to_numpy()
                early = (pivot[policy] < pivot.fifo).fillna(False).to_numpy()
                late = (pivot[policy] > pivot.fifo).fillna(False).to_numpy()
                changes.append(dict(fold=fold, service_minutes=minutes, policy=policy,
                                    earlier_grade4=int((eligible&early).sum()), later_grade4=int((eligible&late).sum()),
                                    rescued_before_end=int((eligible&pivot.fifo.isna().to_numpy()&pivot[policy].notna().to_numpy()).sum()),
                                    displaced_past_end=int((eligible&pivot.fifo.notna().to_numpy()&pivot[policy].isna().to_numpy()).sum())))
        print(fold, all_scores[-9:], flush=True)
    pd.DataFrame(all_scores).to_csv(OUT / "scores.csv", index=False)
    pd.DataFrame(queue_stats).to_csv(OUT / "county_scores.csv", index=False)
    pd.DataFrame(changes).to_csv(OUT / "paired_completion_changes.csv", index=False)
    write("cohort.json", cohort)
    assert all(sha256(ROOT / path)==digest for path,digest in hashes.items())
    assert json.loads((OUT / "protocol.json").read_text())["code_sha256"]==sha256(Path(__file__))
    write("verification.json", dict(inputs_unchanged=True, code_hash_matches=True,
          arrival_aware=True, identical_completed_capacity_per_county=True, final_test_loaded=False))


if __name__ == "__main__":
    main()
