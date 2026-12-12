import numpy as np
import pandas as pd

from .analysis import GRID_MIN, GRID_MIN_LOCAL, STATE_MIN, write_csv
from .geography import TO_LONLAT

STATE_METRICS = {
    "records_n": "records_n", "high_share": "severity_valid_n",
    "long120_share": "duration_valid_n", "duration_median_min": "duration_valid_n",
}
GRID_RANKS = {
    "records_n": "records_n", "high_n": "severity_valid_n", "long120_n": "duration_valid_n",
    "high_share": "severity_valid_n", "long120_share": "duration_valid_n",
}
COMPARISONS = [
    ("all", "source1"), ("all", "source2"), ("all", "common_all"), ("all", "common_source1"),
    ("all", "common_source2"), ("common_all", "common_source1"), ("common_source1", "common_source2"),
    ("source1", "common_source1"), ("source2", "common_source2"),
]


def ranked(data, metric, k, threshold=1, denominator=None):
    supported = data[data[denominator or metric] >= threshold]
    return supported[metric].dropna().sort_index().sort_values(ascending=False, kind="stable").head(k)


def overlap(left, right):
    a, b = set(left), set(right)
    return len(a & b), len(a | b), len(a & b) / len(a | b) if a | b else np.nan


def concordance(data, metrics, comparisons, thresholds, k):
    rows = []
    for a, b in comparisons:
        left, right = data[a], data[b]
        for metric, denominator in metrics.items():
            for threshold in thresholds:
                x = left.loc[left[denominator] >= threshold, metric].dropna()
                y = right.loc[right[denominator] >= threshold, metric].dropna()
                common = pd.concat([x.rename("left"), y.rename("right")], axis=1).dropna()
                # Rankings use only pairs with enough samples in both cohorts.
                li = common.left.sort_index().sort_values(ascending=False, kind="stable").head(k).index
                ri = common.right.sort_index().sort_values(ascending=False, kind="stable").head(k).index
                shared, union, j = overlap(li, ri)
                rho = (common.left.corr(common.right, method="spearman")
                       if common.left.nunique() > 1 and common.right.nunique() > 1 else np.nan)
                rows.append([a, b, metric, threshold, len(x), len(y), len(common), min(k, len(common)),
                             shared, union, j, rho, ",".join(li.astype(str)), ",".join(ri.astype(str))])
    return pd.DataFrame(rows, columns=[
        "cohort_a", "cohort_b", "metric", "min_denominator", "eligible_a_n", "eligible_b_n", "paired_n",
        "paired_top_k", "paired_top_intersection_n", "paired_top_union_n", "paired_top_jaccard", "spearman_rho",
        "paired_top_a", "paired_top_b",
    ])


def mix_decomposition(states):
    table = states["all"][["records_n", "high_share", "long120_share"]].copy()
    src1, src2 = states["common_source1"], states["common_source2"]
    for rate, n, denominator in (
        ("high", "high_n", "severity_valid_n"), ("long120", "long120_n", "duration_valid_n"),
    ):
        a = src1[denominator]
        b = src2[denominator]
        national_a = src1[n].sum() / a.sum()
        national_b = src2[n].sum() / b.sum()
        table[f"{rate}_source1_num"] = src1[n]
        table[f"{rate}_source1_den"] = a
        table[f"{rate}_source2_num"] = src2[n]
        table[f"{rate}_source2_den"] = b
        table[f"{rate}_pooled_num"] = src1[n] + src2[n]
        table[f"{rate}_pooled_den"] = a + b
        table[f"{rate}_pooled_share"] = (src1[n] + src2[n]) / (a+b).where(a+b > 0)
        table[f"{rate}_source1_weight"] = a / (a+b).where(a+b > 0)
        table[f"{rate}_source1_us_share"] = national_a
        table[f"{rate}_source2_us_share"] = national_b
        table[f"{rate}_predicted_mix_share"] = (a*national_a+b*national_b) / (a+b).where(a+b > 0)
        table[f"{rate}_pooled_minus_mix_pp"] = 100*(table[f"{rate}_pooled_share"] - table[f"{rate}_predicted_mix_share"])
        table[f"{rate}_equal_source_share"] = ((src1[rate+"_share"]+src2[rate+"_share"])/2).where(
            (a >= STATE_MIN) & (b >= STATE_MIN))
    return table.reset_index()


def add_hot_ranks(table, min_ratio):
    result = table.copy()
    for metric, n_col in GRID_RANKS.items():
        threshold = min_ratio if metric.endswith("_share") else 1
        values = result.loc[(result[n_col] >= threshold) & (result[metric] > 0), metric]
        rank = values.sort_index().sort_values(ascending=False, kind="stable")
        # Equal-area cells mean a count rank is also a density rank within a scale.
        k = int(np.ceil(len(values)*.05)) if metric.endswith("_share") else 100
        result[f"hot_{metric}"] = result.index.isin(rank.head(k).index)
        result[f"{metric}_rank"] = pd.Series(np.arange(1, len(rank)+1), index=rank.index, dtype="Int64")
    return result


def association(data, target, threshold, item_type, k):
    pairs = [("records_n", "high_n"), ("records_n", "long120_n"), ("high_n", "long120_n"),
             ("records_n", "high_share"), ("records_n", "long120_share"), ("high_share", "long120_share")]
    rows = []
    for x, y in pairs:
        a, b = target.get(x, "records_n"), target.get(y, "records_n")
        eligible = data[(data[a] >= threshold) & (data[b] >= threshold)][[x, y]].dropna()
        k_actual = min(k, len(eligible))
        left = ranked(eligible, x, k_actual, threshold=0).index
        right = ranked(eligible, y, k_actual, threshold=0).index
        shared, union, j = overlap(left, right)
        rho = eligible[x].corr(eligible[y], method="spearman") if len(eligible) > 1 else np.nan
        rows.append([item_type, x, y, threshold, len(eligible), k_actual, shared, union, j, rho])
    return rows


def compare(tables, states, grid_cohorts, fine, city):
    state_comparison = concordance(states, STATE_METRICS, COMPARISONS, [100, 1000, 10000], 10)
    write_csv(tables, "state_cohort_comparisons", state_comparison)
    full_months = {key: states[key].loc[states[key].observed_months_n == 12]
                   for key in ("common_source1", "common_source2")}
    write_csv(tables, "state_full_month_common_comparisons", concordance(
        full_months, STATE_METRICS, [("common_source1", "common_source2")], [100, 1000, 10000], 10))
    grid_comparison = concordance(grid_cohorts, GRID_RANKS, COMPARISONS, [30, 100, 300], 100)
    write_csv(tables, "grid_cohort_comparisons", grid_comparison)
    mix = mix_decomposition(states)
    write_csv(tables, "state_2021_source_composition", mix)

    main = grid_cohorts["all"]
    fine = add_hot_ranks(fine, GRID_MIN_LOCAL)
    main = add_hot_ranks(main, GRID_MIN)
    # Audit results retain both continuous metrics and the explicit descriptive flags.
    write_csv(tables, "hotspot_5km", fine.reset_index())
    write_csv(tables, "hotspot_20km", main.reset_index())
    all_rows = []
    for kind, data, metrics, thresholds, k in (
        ("state", states["all"], STATE_METRICS, [100, 1000, 10000], 10),
        ("grid20", main, GRID_RANKS, [30, 100, 300], 100),
        ("grid5", fine, GRID_RANKS, [10, 30, 100], 100),
    ):
        for threshold in thresholds:
            all_rows.extend(association(data, metrics, threshold, kind, k))
    associations = pd.DataFrame(all_rows, columns=[
        "area_type", "metric_a", "metric_b", "min_denominator", "paired_n", "top_k",
        "top_intersection_n", "top_union_n", "top_jaccard", "spearman_rho",
    ])
    write_csv(tables, "volume_and_share_comparisons", associations)

    rows = []
    for metric in GRID_RANKS:
        fine_top = fine.loc[fine[f"hot_{metric}"]].copy()
        coarse = main.loc[main[f"hot_{metric}"]]
        parents = "20k_" + (fine_top.ix // 4).astype(str) + "_" + (fine_top.iy // 4).astype(str)
        shared, union, j = overlap(parents, coarse.index)
        selected = parents.isin(coarse.index)
        rows.append([metric, len(fine_top), parents.nunique(), len(coarse), shared, union, j,
                     int(selected.sum()), selected.mean()])
    scales = pd.DataFrame(rows, columns=[
        "metric", "fine_hot_cells_n", "fine_unique_parents_n", "coarse_hot_cells_n", "parent_intersection_n",
        "parent_union_n", "parent_jaccard", "fine_inside_coarse_hot_n", "fine_inside_coarse_hot_share",
    ])
    write_csv(tables, "grid_scale_comparisons", scales)

    stable = main[["ix", "iy", "records_n", "high_n", "long120_n", "high_share", "long120_share"]].copy()
    stable["center_lon"], stable["center_lat"] = TO_LONLAT.transform(
        (stable.ix.to_numpy()+.5)*20_000, (stable.iy.to_numpy()+.5)*20_000)
    for metric in ("records_n", "high_n", "long120_n"):
        for cohort, frame in grid_cohorts.items():
            col = f"top100_{metric}_{cohort}"
            stable[f"{metric}_{cohort}"] = frame[metric].reindex(stable.index, fill_value=0).astype(int)
            stable[col] = stable.index.isin(ranked(frame, metric, 100).index)
        common_flags = [f"top100_{metric}_{name}" for name in ("all", "common_all", "common_source1", "common_source2")]
        stable[f"stable_{metric}"] = stable[common_flags].all(axis=1)
    stable = stable[stable.filter(regex="^top100_").any(axis=1)].copy()
    dists = np.hypot(
        (stable.ix.to_numpy()[:, None]+.5)*20_000-city.center_x.to_numpy(),
        (stable.iy.to_numpy()[:, None]+.5)*20_000-city.center_y.to_numpy(),
    ) / 1_000
    nearest = dists.argmin(axis=1)
    distance = dists.min(axis=1)
    stable["near_major_city"] = np.where(
        distance <= 50, (city.city+" ("+city.state+")").to_numpy()[nearest], "")
    stable["nearest_candidate_center_km"] = distance
    write_csv(tables, "grid_20km_stability", stable.sort_values("records_n", ascending=False).reset_index())
    return main, fine, state_comparison, associations, scales, stable, mix, grid_comparison
