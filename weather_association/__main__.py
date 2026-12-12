"""Run from the project root with python -m weather_association."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import scipy

from .cohorts import (EMPTY, FIELD_SCALE, KEY, LABELS, MISSING, SOURCE_NAMES, WEATHER,
                      direction_kind, grouped, load_clean, near_repeat_mask, numeric_codes,
                      update_digest, weather_kind)
from .statistics import (CONTRASTS, DURATION_GRID, counts_for, duration_counts, duration_effect,
                         duration_summary, estimate, holm, matrix_for, omnibus, severity_counts,
                         severity_summary, summaries, weighted_quantile)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / '可视化输出' / '气象关联分析输出'


def write(data, path):
    pd.DataFrame(data).to_csv(path, index=False, encoding='utf-8-sig')


def inspect_inputs(data, raw, audits, out):
    timing = {0: '缺少可比观测时间', 1: '事故后观测', 2: '事前超过30分钟', 3: '事前或同时0–30分钟'}
    flow = []
    for scope in ('A', 'B_window', 'B'):
        for (scope_key, item), count in audits.items():
            if scope_key == scope:
                flow.append(dict(scope=scope, step=item, n=count))
        for k, label in timing.items():
            flow.append(dict(scope=scope, step=label, n=np.count_nonzero(data[scope] & (data['time'] == k))))
        flow.append(dict(scope=scope, step='窗内项目七项缺失≥2（互斥排除）',
                         n=np.count_nonzero(data[scope] & data['B_window'] & ~data['B'])))
    flow.append(dict(scope='A', step='近似重复后续行', n=data['repeat'].sum()))
    flow.append(dict(scope='B', step='近似重复后续行', n=np.count_nonzero(data['repeat'] & data['B'])))
    write(flow, out/'tables'/'cohort_flow.csv')
    entries = []
    for field, rule, labels, filename in [
        ('weather_condition', weather_kind, LABELS['weather_condition'], 'weather_mapping.csv'),
        ('wind_direction', lambda val: (direction_kind(val), '大小写归一及16方位折入8向'), LABELS['wind_direction'], 'tables/wind_mapping.csv'),
    ]:
        counts = [np.bincount(data[field][data[scope]], minlength=len(raw[field])) for scope in ('A', 'B_window', 'B')]
        rows = []
        for val, code in raw[field].items():
            kind, match = rule(val)
            rows.append(dict(raw_category=val, category=labels[kind], rule=match,
                             A_n=counts[0][code], B_window_n=counts[1][code], B_n=counts[2][code]))
        write(pd.DataFrame(rows).sort_values(['A_n', 'raw_category'], ascending=[False, True]), out/filename)
        entries.append(np.array([rule(val)[0] for val in raw[field]], np.int8)[data[field]])

    groups = {field: grouped(field, data[field]) for field in FIELD_SCALE if field != 'wind_chill_c'}
    groups.update(zip(('weather_condition', 'wind_direction'), entries))
    frequencies, distribution, field_flow = [], [], []
    for scope in ('A', 'B_window', 'B'):
        cohort = data[scope]
        for field, scale in FIELD_SCALE.items():
            valid = data[field] != MISSING
            discrete, counts = np.unique(data[field][cohort & valid], return_counts=True)
            values = discrete / scale
            frequencies.extend(dict(scope=scope, field=field, value=v, n=n) for v, n in zip(values, counts))
            quantiles = weighted_quantile(values, counts, [0, .01, .05, .25, .5, .75, .95, .99, 1])
            most = np.argmax(counts)
            distribution.append(dict(scope=scope, field=field, observed_n=counts.sum(), missing_n=(cohort & ~valid).sum(),
                                     zero_n=counts[values == 0].sum(), mode=values[most], mode_n=counts[most],
                                     **dict(zip(('min', 'p01', 'p05', 'p25', 'p50', 'p75', 'p95', 'p99', 'max'), quantiles))))
        for field in [*groups, 'wind_chill_c']:
            valid = groups[field] >= 0 if field in groups else data[field] != MISSING
            if field in ('weather_condition', 'wind_direction'):
                valid = groups[field] < len(LABELS[field])-1
            for outcome, target_valid in [('severity', data['severity'] > 0), ('duration', data['duration'] != MISSING)]:
                field_flow.append(dict(scope=scope, field=field, outcome=outcome, initial_n=cohort.sum(),
                                       invalid_target_n=(cohort & ~target_valid).sum(),
                                       missing_or_unknown_field_n=(cohort & target_valid & ~valid).sum(),
                                       valid_n=(cohort & target_valid & valid).sum(),
                                       plotted_unknown_group=field in ('weather_condition', 'wind_direction')))
    write(frequencies, out/'tables'/'numeric_value_counts.csv')
    write(distribution, out/'tables'/'numeric_distribution.csv')
    write(field_flow, out/'tables'/'field_sample_flow.csv')
    return groups


def analyse_exports(paths, chunksize, expected_digests, expected_splits, out):
    checks, methods, results = [], Counter(), []
    for target, path in paths.items():
        print(f'Reading {path.name}', flush=True)
        digest = sha256()
        counts, partitions = defaultdict(Counter), Counter()
        columns = set(KEY + list(WEATHER) + [target, 'split', 'weather_missing_n'] +
                      [f'{f}_{suffix}' for f in WEATHER for suffix in ('was_missing', 'fill_source')])
        for frame in pd.read_csv(path, usecols=lambda x: x in columns, chunksize=chunksize):
            update_digest(digest, frame, target)
            partitions.update(frame['split'].value_counts().to_dict())
            if target == 'severity':
                outcome = frame[target].to_numpy(np.int8)
            else:
                outcome = numeric_codes(frame[target], 10)
            for field in WEATHER:
                method = frame[field + '_fill_source'].fillna(EMPTY)
                for name, n in method.value_counts().items():
                    methods[target, field, name] += n
                current = grouped(field, frame[field], raw_categories=True) if field not in FIELD_SCALE else grouped(
                    field, numeric_codes(frame[field], FIELD_SCALE[field]))
                missing = frame[field + '_was_missing'].eq(1).to_numpy()
                for rule, rule_mask in [('实测字段', ~missing), ('全部含填补', np.ones(len(frame), bool)), ('仅填补字段', missing)]:
                    for i, label in enumerate(LABELS[field]):
                        values = outcome[rule_mask & (current == i)]
                        unique, freq = np.unique(values, return_counts=True)
                        counts[field, rule, label].update(dict(zip(unique, freq)))
        for (field, rule, label), count in counts.items():
            if target == 'severity':
                row = severity_summary(np.array([count[x] for x in range(1, 5)]))
            else:
                hist = np.zeros(len(DURATION_GRID), int)
                for i, n in count.items():
                    if i != MISSING:
                        hist[i] = n
                row = duration_summary(hist)
            results.append(dict(target=target, field=field, variant=rule, group=label, **row))
        for partition, n in partitions.items():
            checks.append(dict(target=target, split=partition, export_n=n, rebuilt_n=expected_splits[target, partition],
                               row_order_key_match=digest.hexdigest() == expected_digests[target],
                               export_key_sha256=digest.hexdigest(), rebuilt_key_sha256=expected_digests[target]))
    write(checks, out/'tables'/'model_export_check.csv')
    write(results, out/'tables'/'imputation_sensitivity.csv')
    write([dict(target=t, field=f, fill_source=s, n=n) for (t, f, s), n in methods.items()], out/'tables'/'fill_methods.csv')


def confounding(data, raw, groups, out):
    sources, states, months, hours = coordinates = tuple(data[key] for key in ('source', 'state', 'month', 'hour'))
    dimensions = (len(SOURCE_NAMES), len(raw['state']), int(months.max())+1, 4)
    state_names = np.array(list(raw['state']))
    sm = states.astype('int32') * dimensions[2] + months
    rows, effects, coverage = [], [], []
    for scope in ('A', 'B'):
        cohort = data[scope]
        tab = np.stack([np.bincount(sm[cohort & (sources == s)], minlength=dimensions[1]*dimensions[2])
                        for s in range(len(SOURCE_NAMES))], axis=1)
        # Months/states are selected by coverage, independent of labels and weather categories.
        common_all = (tab[:, :3] >= 30).all(axis=1)
        common_pair = (tab[:, :2] >= 30).all(axis=1)
        shared_month = (tab.reshape(dimensions[1], dimensions[2], -1)[:, :, :3].sum(axis=0) >= 30).all(axis=1)
        for i in np.flatnonzero(tab.sum(axis=1)):
            state, month = divmod(i, dimensions[2])
            coverage.append(dict(scope=scope, state=state_names[state], year=2016 + month//12, month=month%12+1,
                                 common_all=common_all[i], common_source1_2=common_pair[i], common_month=shared_month[month],
                                 **dict(zip(SOURCE_NAMES, tab[i]))))
        subgroups = [('合并', cohort), ('移除近似重复', cohort & ~data['repeat'])]
        if scope == 'B':
            subgroups.append(('仅时间窗', data['B_window']))
        else:
            subgroups += [('事故后观测', data['time'] == 1), ('事前超过30分钟', data['time'] == 2)]
        for contrast in CONTRASTS:
            field = contrast.field
            group = groups[field]
            print(f'{scope}: {contrast.label}', flush=True)
            reference = np.isin(group, contrast.reference)
            exposed = np.isin(group, contrast.exposed)
            for subgroup, selected in subgroups:
                matrix = matrix_for(data, group, contrast, coordinates, dimensions, selected)
                for outcome in ('high', 'long', 'level4_given_2_or_4'):
                    eligible = matrix if outcome != 'level4_given_2_or_4' else matrix.loc[matrix.source == 0]
                    table = counts_for(eligible, outcome)
                    if subgroup == '合并':
                        per_state_month = eligible.state * dimensions[2] + eligible.month
                        sample_masks = {
                            '共同覆盖月份': shared_month[eligible.month],
                            '共同州月（三源）': common_all[per_state_month],
                            '共同州月（仅Source1/2）': common_pair[per_state_month] & (eligible.source < 2),
                        }
                        samples = [('合并', table)]
                        samples += [(label, table.loc[mask]) for label, mask in sample_masks.items()]
                        for label, mask in sample_masks.items():
                            samples += [(f'{label} / {s}', table.loc[mask & (eligible.source == i)])
                                        for i, s in enumerate(SOURCE_NAMES[:3])]
                        samples += [(s, table.loc[table.source == i]) for i, s in enumerate(SOURCE_NAMES[:3])]
                        samples += [(str(y), part) for y, part in table.groupby('year')]
                        samples += [(f'{SOURCE_NAMES[s]} / {y}', part) for (s, y), part in table.groupby(['source', 'year'])]
                        samples += [(f'州 / {state_names[i]}', part) for i, part in table.groupby('state')]
                    else:
                        samples = [(subgroup, table)]
                    for label, part in samples:
                        row = estimate(part)
                        if row:
                            rows.append(dict(scope=scope, contrast=contrast.label, outcome=outcome, subset=label,
                                             adjustment='粗比例', **row))
                    if subgroup in ('合并', '移除近似重复', '仅时间窗'):
                        fine = ('source', 'state', 'month', 'hour')
                        specifications = [('来源', ('source',)), ('来源×州×年', ('source', 'state', 'year')),
                                          ('来源×州×年月×6小时时段', fine)] if subgroup == '合并' else [('来源×州×年月×6小时时段', fine)]
                        for label, keys in specifications:
                            row = estimate(table, keys)
                            if row:
                                support = table.groupby(list(keys), observed=True)[['n0', 'n1']].transform('sum').min(axis=1) >= 10
                                same = estimate(table[support])
                                rows.append(dict(scope=scope, contrast=contrast.label, outcome=outcome, subset=subgroup,
                                                 adjustment=label, crude_on_same_support=same['difference'],
                                                 crude_support_lo=same['block_lo'], crude_support_hi=same['block_hi'], **row))
                for label, selected2 in ([('合并', selected)] + [
                    (s, selected & (sources == i)) for i, s in enumerate(SOURCE_NAMES[:3])
                ] if subgroup == '合并' else [(subgroup, selected)]):
                    row = duration_effect(data['duration'], selected2 & exposed, selected2 & reference)
                    if row:
                        effects.append(dict(scope=scope, contrast=contrast.label, subset=label, **row))
            for variant, duration in [
                ('排除清洗后零值', np.where(data['duration'] == 0, MISSING, data['duration'])),
                ('原始超24小时计入长时', np.where(data['raw_over_24h'], 14400, data['duration'])),
            ]:
                matrix = matrix_for({**data, 'duration':duration}, group, contrast, coordinates, dimensions, cohort)
                table = counts_for(matrix, 'long')
                for label, keys in [('粗比例', ()), ('来源×州×年月×6小时时段', ('source','state','month','hour'))]:
                    row = estimate(table, keys)
                    if row:
                        rows.append(dict(scope=scope, contrast=contrast.label, outcome='long', subset=variant,
                                         adjustment=label, **row))
    frame = pd.DataFrame(rows)
    main = frame.subset.eq('合并') & frame.adjustment.eq('来源×州×年月×6小时时段')
    frame.loc[main, 'p_holm_primary'] = holm(frame.loc[main, 'p_block'])
    write(frame, out/'tables'/'stratified_contrasts.csv')
    write(effects, out/'tables'/'duration_effects.csv')
    write(coverage, out/'tables'/'source_state_month_coverage.csv')


def plot_tables(data, groups, hist, out):
    curves, joint, exact = [], [], []
    for scope in ('A', 'B'):
        for i, label in enumerate(LABELS['weather_condition']):
            dc = hist[scope, 'weather_condition', i][1]
            for idx in np.unique(np.r_[0, np.flatnonzero(dc), len(dc)-1]):
                curves.append(dict(scope=scope, group=label, minutes=DURATION_GRID[idx], count=dc[idx],
                                   n=dc.sum()))
        for i, label in [(-1, '全部'), *enumerate(SOURCE_NAMES[:3])]:
            mask = data[scope] if i == -1 else data[scope] & (data['source'] == i)
            dc = duration_counts(data['duration'][mask])
            idx = np.argsort(-dc, kind='stable')[:20]
            for k in idx:
                exact.append(dict(scope=scope, source=label, minutes=DURATION_GRID[k], n=dc[k], total=dc.sum()))
        mask = np.logical_and.reduce([data[scope], groups['visibility_km'] >= 0, data['duration'] != MISSING])
        bins = np.array([-1, 10, 20, 30, 45, 60, 90, 120, 180, 240, 360, 720, 1440]) * 10
        vis = groups['visibility_km'][mask]
        durbin = np.searchsorted(bins, data['duration'][mask], side='left')-1
        counts = np.bincount(vis * (len(bins)-1) + durbin, minlength=5*(len(bins)-1)).reshape(5,-1)
        for i, label in enumerate(LABELS['visibility_km']):
            for j, (lo, hi) in enumerate(zip(bins[:-1], bins[1:])):
                joint.append(dict(scope=scope, visibility=label, visibility_order=i, duration_order=j,
                                  duration_bin=f'[0, {hi//10}]' if j == 0 else f'({lo//10}, {hi//10}]',
                                  count=counts[i, j], visibility_n=counts[i].sum(),
                                  proportion=counts[i, j]/counts[i].sum()))
    curve = pd.DataFrame(curves)
    curve['ecdf'] = curve.groupby(['scope','group'])['count'].cumsum()/curve.n
    write(curve, out/'tables'/'duration_ecdf.csv')
    write(joint, out/'tables'/'visibility_duration_joint.csv')
    write(exact, out/'tables'/'duration_heaping.csv')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT/'Data_Preparation')
    parser.add_argument('--output', type=Path, default=DEFAULT_OUT)
    parser.add_argument('--chunksize', type=int, default=250000)
    parser.add_argument('--tables-only', action='store_true')
    parser.add_argument('--figures-only', action='store_true')
    args = parser.parse_args()
    if args.tables_only and args.figures_only:
        parser.error('Specify at most one of --tables-only and --figures-only.')
    out = args.output
    if not args.figures_only:
        (out/'tables').mkdir(parents=True, exist_ok=True)
        base = args.data_dir/'03_Cleaned_Data.csv'
        paths = dict(severity=args.data_dir/'08_Severity_Data.csv', duration_min=args.data_dir/'08_Duration_Data.csv')
        data, raw, audits, digest, counts = load_clean(base, args.chunksize)
        data['repeat'] = near_repeat_mask(data)
        groups = inspect_inputs(data, raw, audits, out)
        tables, hist = summaries(data, groups)
        for name, table in tables.items():
            write(table, out/'tables'/f'{name}_by_weather.csv')
        stats = omnibus(hist, groups)
        plot_tables(data, groups, hist, out)
        confounding(data, raw, groups, out)
        del data, groups, tables, hist
        contrasts = pd.read_csv(out/'tables'/'stratified_contrasts.csv')
        main_estimates = contrasts[contrasts['subset'].eq('合并') & contrasts.adjustment.eq('来源×州×年月×6小时时段')]
        write(pd.concat([stats, main_estimates.assign(test='standardized proportion difference with block intervals',
                   effect='risk difference', effect_value=main_estimates['difference'], n=main_estimates.n0+main_estimates.n1)],
                        ignore_index=True), out/'统计检验与效应量汇总.csv')
        analyse_exports(paths, args.chunksize, digest, counts, out)
        files = [base, *paths.values()]
        (out/'tables'/'run_metadata.json').write_text(json.dumps({
            'python': platform.python_version(), 'pandas': pd.__version__, 'numpy': np.__version__,
            'scipy': scipy.__version__, 'chunksize': args.chunksize,
            'inputs': {p.name: p.stat().st_size for p in files}, 'ordered_key_sha256': digest,
        }, ensure_ascii=False, indent=2), encoding='utf-8')
    if not args.tables_only:
        from .plots import plot_all
        plot_all(out)


if __name__ == '__main__':
    main()
