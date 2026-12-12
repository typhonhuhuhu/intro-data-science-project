"""Grouped summaries, effect sizes and common-support estimates."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .cohorts import LABELS, MISSING, SOURCE_NAMES


DURATION_GRID = np.arange(14401) / 10
Z = stats.norm.ppf(.975)


def wilson(k, n):
    if not n:
        return np.nan, np.nan
    p = k / n
    scale = 1 + Z**2 / n
    mid = (p + Z**2 / (2*n)) / scale
    width = Z * np.sqrt((p * (1 - p) + Z**2 / (4*n)) / n) / scale
    return max(0, mid - width), min(1, mid + width)


def proportions(row, name, count, n):
    row[f'{name}_n'] = count
    row[f'{name}_p'] = count / n if n else np.nan
    row[f'{name}_lo'], row[f'{name}_hi'] = wilson(count, n)


def weighted_quantile(values, counts, probabilities):
    """Linear sample quantiles equivalent to numpy.quantile on the expanded records."""
    cdf = np.cumsum(counts)
    if not cdf[-1]:
        return np.full(len(probabilities), np.nan)
    index = (cdf[-1] - 1) * np.asarray(probabilities)
    lower = values[np.searchsorted(cdf, np.floor(index), side='right')]
    upper = values[np.searchsorted(cdf, np.ceil(index), side='right')]
    return lower + (index % 1) * (upper - lower)


def severity_counts(values):
    return np.bincount(values, minlength=5)[1:5]


def duration_counts(values):
    return np.bincount(values[values != MISSING], minlength=len(DURATION_GRID))


def severity_summary(counts):
    n = counts.sum()
    row = dict(n=n)
    for i, k in enumerate(counts, 1):
        proportions(row, f'level{i}', k, n)
    proportions(row, 'high', counts[2:].sum(), n)
    return row


def duration_summary(counts):
    n = counts.sum()
    q1, med, q3, p90, p95 = weighted_quantile(DURATION_GRID, counts, [.25, .5, .75, .9, .95])
    nonzero = np.flatnonzero(counts)
    row = dict(n=n, zero_n=counts[0], q1=q1, median=med, q3=q3, p90=p90, p95=p95,
               mean=np.dot(DURATION_GRID, counts) / n if n else np.nan,
               min=DURATION_GRID[nonzero[0]] if n else np.nan, max=DURATION_GRID[nonzero[-1]] if n else np.nan)
    if n:
        inside = nonzero[(DURATION_GRID[nonzero] >= q1-1.5*(q3-q1)) & (DURATION_GRID[nonzero] <= q3+1.5*(q3-q1))]
        row['whislo'], row['whishi'] = DURATION_GRID[inside[[0, -1]]]
        row['outside_whiskers'] = n - counts[inside].sum()
    for name, subset in [('short', counts[:601]), ('middle', counts[601:1201]), ('long', counts[1201:])]:
        proportions(row, name, subset.sum(), n)
    return row


def summaries(data, groups):
    result = defaultdict(list)
    hist = {}
    severity, duration, source = (data[c] for c in ('severity', 'duration', 'source'))
    for scope in ('A', 'B'):
        eligible = data[scope]
        for field, values in groups.items():
            labels = LABELS[field]
            strata = [('全部', eligible)]
            if field == 'weather_condition':
                strata += [(s, eligible & (source == i)) for i, s in enumerate(SOURCE_NAMES[:3])]
                strata += [('Source1 仅二/四级', eligible & (source == 0) & np.isin(severity, [2, 4]))]
            for stratum, rows in strata:
                for idx, label in enumerate(['总体基准', *labels], -1):
                    mask = rows & ((values >= 0) if idx == -1 else (values == idx))
                    sc = severity_counts(severity[mask])
                    dc = duration_counts(duration[mask])
                    pre = dict(scope=scope, field=field, stratum=stratum, group=label, group_order=idx)
                    result['severity'].append({**pre, **severity_summary(sc)})
                    if stratum != 'Source1 仅二/四级':
                        result['duration'].append({**pre, **duration_summary(dc)})
                    if stratum == '全部':
                        hist[scope, field, idx] = (sc, dc)
    return {key: pd.DataFrame(rows) for key, rows in result.items()}, hist


def omnibus(hist, groups):
    """Nominal IID tests used descriptively. Rank effects account for tied 0.1-min values."""
    rows = []
    for scope in ('A', 'B'):
        for field in groups:
            indices = [i for i, label in enumerate(LABELS[field]) if label != '缺失或未知']
            for index, target in enumerate(('severity', 'duration')):
                table = np.array([hist[scope, field, i][index] for i in indices])
                table = table[table.sum(axis=1) > 0]
                table = table[:, table.sum(axis=0) > 0]
                if min(table.shape) < 2:
                    continue
                n = table.sum().item()
                if target == 'severity':
                    statistic, p, dof, expected = stats.chi2_contingency(table, correction=False)
                    effect = np.sqrt(statistic / (n * min(np.array(table.shape)-1)))
                    row = dict(test='Pearson chi-square', effect='Cramér V', minimum_expected=expected.min())
                else:
                    ng, tied = table.sum(axis=1), table.sum(axis=0).astype(float)
                    avg_ranks = np.cumsum(tied) - (tied - 1) / 2
                    correction = 1 - np.sum(tied**3 - tied) / (float(n)**3 - n)
                    statistic = (12 / (n*(n+1)) * np.sum((table @ avg_ranks)**2 / ng) - 3*(n+1)) / correction
                    dof = len(ng) - 1
                    p = stats.chi2.sf(statistic, dof)
                    effect = max(0, (statistic - dof) / (n - len(ng)))
                    row = dict(test='Kruskal–Wallis (ties corrected)', effect='rank epsilon squared')
                rows.append(dict(scope=scope, field=field, outcome=target, n=n, statistic=statistic,
                                 df=dof, p_iid=p, effect_value=effect,
                                 interpretation='描述性诊断；观测相关，参见分块比例差', **row))
    return pd.DataFrame(rows)


@dataclass(frozen=True)
class Contrast:
    label: str
    field: str
    exposed: tuple
    reference: tuple


CONTRASTS = (
    Contrast('多云或阴天 vs 晴朗', 'weather_condition', (1,), (0,)),
    Contrast('降雨 vs 晴朗', 'weather_condition', (2,), (0,)),
    Contrast('降雪 vs 晴朗', 'weather_condition', (3,), (0,)),
    Contrast('雾霾等 vs 晴朗', 'weather_condition', (4,), (0,)),
    Contrast('雷暴 vs 晴朗', 'weather_condition', (5,), (0,)),
    Contrast('冰冻或混合降水 vs 晴朗', 'weather_condition', (6,), (0,)),
    Contrast('能见度≤3 vs >10 km', 'visibility_km', (0, 1), (4,)),
    Contrast('降水量>0 vs 0 mm', 'precipitation_mm', (1, 2, 3, 4), (0,)),
    Contrast('风速>30 vs ≤15 km/h', 'wind_speed_kmh', (4, 5), (0, 1, 2)),
    Contrast('气温<0 vs [10, 20) °C', 'temperature_c', (0,), (2,)),
)


def matrix_for(data, group, contrast, coordinates, dimensions, mask):
    """Counts by source/state/month/hour, outcome and arm, using whole records."""
    source, state, month, hour = coordinates
    arms = [np.isin(group, contrast.reference), np.isin(group, contrast.exposed)]
    severity, duration = data['severity'], data['duration']
    cell = np.ravel_multi_index((source, state, month, hour), dimensions)
    arrays = []
    for arm in arms:
        selected = cell[mask & arm]
        sev = severity[mask & arm]
        dur = duration[mask & arm]
        sev_count = np.bincount(selected*5 + sev, minlength=np.prod(dimensions)*5).reshape(-1, 5)
        dur_class = np.searchsorted([600, 1200], dur, side='left') + 1
        dur_class[dur == MISSING] = 0
        dur_count = np.bincount(selected*4 + dur_class, minlength=np.prod(dimensions)*4).reshape(-1, 4)
        arrays.append(np.column_stack([sev_count[:, 1:], dur_count[:, 1:]]))
    full = np.stack(arrays, axis=1)
    selection = full.sum(axis=(1, 2)) > 0
    indices = np.array(np.unravel_index(np.flatnonzero(selection), dimensions)).T
    names = ['source', 'state', 'month', 'hour']
    result = pd.DataFrame(indices, columns=names)
    for arm in range(2):
        for i, name in enumerate(['level1', 'level2', 'level3', 'level4', 'short', 'middle', 'long']):
            result[f'{name}_{arm}'] = full[selection, arm, i]
    result['quarter'] = result['month'] // 3
    result['year'] = result['month'] // 12 + 2016
    return result


def counts_for(matrix, outcome):
    defs = {
        'high': (['level3', 'level4'], ['level1', 'level2', 'level3', 'level4']),
        'level4_given_2_or_4': (['level4'], ['level2', 'level4']),
        'long': (['long'], ['short', 'middle', 'long']),
    }
    events, totals = defs[outcome]
    table = matrix[['source', 'state', 'month', 'quarter', 'year', 'hour']].copy()
    for arm in (0, 1):
        for label, columns in [('k', events), ('n', totals)]:
            table[f'{label}{arm}'] = matrix[[f'{c}_{arm}' for c in columns]].sum(axis=1)
    return table


def cluster_variance(table, influence, keys):
    sums = table.assign(influence=influence).groupby(keys, observed=True)['influence'].sum()
    g = len(sums)
    return (np.dot(sums, sums) * g / (g - 1) if g > 1 else np.nan), g


def estimate(table, strata=(), overlap=10):
    table = table.loc[table.n0 + table.n1 > 0].copy()
    full_n = table.n0.sum() + table.n1.sum()
    if not full_n:
        return {}
    if strata:
        totals = table.groupby(list(strata), observed=True)[['n0', 'n1', 'k0', 'k1']].transform('sum')
        valid = (totals.n0 >= overlap) & (totals.n1 >= overlap)
        table, totals = table.loc[valid], totals.loc[valid]
        n_cells = table[list(strata)].drop_duplicates().shape[0]
    else:
        totals = table[['n0', 'n1', 'k0', 'k1']].sum()
        n_cells = 1
    n0, n1 = table[['n0', 'n1']].sum()
    if min(n0, n1) == 0:
        return {}
    n = n0 + n1
    p0, p1 = totals.k0/totals.n0, totals.k1/totals.n1
    weights = table.n0 + table.n1
    r0, r1 = (weights*p0).sum()/n, (weights*p1).sum()/n
    diff = r1 - r0
    # Linearize the sample-weighted stratum contrasts, including variation in the weights.
    influence = (weights*(p1 - p0 - diff) + (totals.n0 + totals.n1) * (
        (table.k1 - p1*table.n1)/totals.n1 - (table.k0 - p0*table.n0)/totals.n0)) / n
    vs, gs = cluster_variance(table, influence, ['state'])
    vt, gt = cluster_variance(table, influence, ['quarter'])
    vj, gj = cluster_variance(table, influence, ['state', 'quarter'])
    # Use the widest of the two-way and available one-way state/quarter intervals.
    variances = [v for v in (vs, vt, vs + vt - vj) if np.isfinite(v)]
    df = min(gs, gt) - 1
    if df >= 7 and variances:
        se = np.sqrt(max(variances))
        margin = stats.t.ppf(.975, df) * se
        lo, hi = diff - margin, diff + margin
        p = 2 * stats.t.sf(abs(diff) / se, df) if se else np.nan
    else:
        lo = hi = p = np.nan
    return dict(n0=n0, n1=n1, full_n=full_n, overlap_fraction=n/full_n, strata_n=n_cells,
                k0=table.k0.sum(), k1=table.k1.sum(), p0=r0, p1=r1, difference=diff,
                ratio=r1/r0 if r0 else np.nan, block_lo=lo, block_hi=hi, p_block=p,
                states=gs, quarters=gt, state_quarters=gj)


def duration_effect(duration, exposed, reference):
    a, b = (duration_counts(duration[mask]) for mask in (exposed, reference))
    an, bn = a.sum(), b.sum()
    if min(an, bn) == 0:
        return {}
    # P(T1>T0) − P(T1<T0). Ties contribute zero.
    less = np.cumsum(b) - b
    delta = np.dot(a, less - (bn - less - b)) / (an * bn)
    a_med = weighted_quantile(DURATION_GRID, a, [.5])[0]
    b_med = weighted_quantile(DURATION_GRID, b, [.5])[0]
    return dict(cliffs_delta=delta, median0=b_med, median1=a_med, median_diff=a_med-b_med)


def holm(values):
    arr = np.asarray(values, dtype=float)
    out = np.full(len(arr), np.nan)
    observed = np.flatnonzero(np.isfinite(arr))
    order = observed[np.argsort(arr[observed])]
    out[order] = np.minimum(1, np.maximum.accumulate(arr[order] * np.arange(len(order), 0, -1)))
    return out
