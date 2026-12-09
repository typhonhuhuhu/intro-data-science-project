"""Two fixed recent-year B-model fits, future-year comparisons and one report."""
from severity import ROOT, source_path
import gc
import json
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from prepare_model import weather_lag
from severity_class1 import CompactInputs
from severity_diagnostic12 import event_groups, prior, block_interval
from severity_feature_comparison import details
from severity_final_holdout import COLUMNS
from severity_runtime import FrozenWeather, WEATHER
from severity_stage234 import ROOT, FACILITIES, frame_base, sha256

OUT = ROOT / 'Analysis/severity_retrain'
CACHE = ROOT / 'Analysis/severity_rolling'
HOLDOUT = ROOT / 'Analysis/severity_final_holdout'
DATA = ROOT / 'Data_Preparation/03_Cleaned_Data.csv'


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item() if isinstance(x, np.generic) else str(x),
        allow_nan=False), encoding='utf-8')


def load_recent():
    index = json.loads((CACHE / 'cache_index.json').read_text())
    training = pd.concat(pd.read_pickle(CACHE / 'raw_cache' / name) for name in index['2021'])
    parts = []
    columns = list(dict.fromkeys([*COLUMNS, 'source', 'severity', 'end_time']))
    for chunk in pd.read_csv(DATA, usecols=columns, dtype={'zipcode': 'string'}, chunksize=200000):
        raw = chunk[chunk.start_time.str[:4].isin(['2022', '2023'])].copy()
        if raw.empty:
            continue
        keep = raw.severity.isin([1, 2, 3, 4]) & weather_lag(raw).between(0, 30) & raw[WEATHER].isna().sum(axis=1).le(1)
        parts.append(raw.loc[keep].rename_axis('base_row').reset_index())
    recent = pd.concat(parts, ignore_index=True)
    frame = pd.concat([training, recent], ignore_index=True)
    for column in ['start_time', 'end_time']:
        frame[column] = pd.to_datetime(frame[column], format='mixed')
    assert frame.base_row.is_unique
    frame['event_group'] = event_groups(frame)
    for column in ['source', 'state']:
        frame[column] = frame[column].astype('string').str.strip().str.upper().fillna('UNKNOWN')
    return frame


def fit_inputs(train):
    weather = FrozenWeather().fit(train)
    encoder = CompactInputs()
    counts = {}
    for offset in range(0, len(train), 40000):
        prepared = weather.transform(train.iloc[offset:offset+40000])
        features = frame_base(prepared.assign(**dict.fromkeys(FACILITIES, 0)))
        if offset == 0:
            encoder.columns = features.columns.tolist()
            counts = {c: pd.Series(dtype='int64') for c in features.select_dtypes(include=['string', 'object']).columns}
        for column in counts:
            counts[column] = counts[column].add(features[column].value_counts(), fill_value=0)
    encoder.levels = {column: sorted(values[values >= 20].index.tolist())+['__other__'] for column, values in counts.items()}
    encoder.categorical = [encoder.columns.index(column) for column in counts]
    assert len(encoder.columns) == 28
    assert not set(encoder.columns) & {'source', 'severity', 'end_time', 'duration_min'}
    return weather, encoder


def encode(raw, weather, encoder):
    values = np.empty((len(raw), len(encoder.columns)), dtype='float64')
    for offset in range(0, len(raw), 40000):
        prepared = weather.transform(raw.iloc[offset:offset+40000])
        values[offset:offset+40000] = encoder.encode(prepared.assign(**dict.fromkeys(FACILITIES, 0)))
    assert np.isfinite(values).all()
    return pd.DataFrame(values, columns=encoder.columns, copy=False)


def ranking(truth, probabilities, rows):
    positive = truth == 4
    chosen = []
    for _, group in rows.assign(score=probabilities[:, 3], position=np.arange(len(rows))).groupby(rows.start_time.dt.date):
        n = int(np.ceil(len(group)*.1))
        chosen.extend(group.sort_values(['score', 'base_row'], ascending=[False, True]).position.iloc[:n])
    hits = int(positive[chosen].sum())
    recall = hits/positive.sum() if positive.any() else None
    return dict(grade4_ap=float(average_precision_score(positive, probabilities[:, 3])) if positive.any() else None,
        grade4_prevalence=float(positive.mean()), top10_selected=len(chosen), top10_grade4_hits=hits,
        top10_grade4_recall=float(recall) if recall is not None else None,
        top10_grade4_precision=hits/len(chosen),
        top10_grade4_lift=(hits/len(chosen))/positive.mean() if positive.any() else None)


def report(scores, cohorts):
    overall = scores[scores.scope.eq('all')]
    columns = ['year', 'method', 'n', 'accuracy', 'macro_f1', 'log_loss', 'brier',
               'class1_recall', 'class4_precision', 'class4_recall', 'grade4_ap', 'top10_grade4_recall', 'top10_grade4_lift']
    lines = ['近期年度数据重训与跨年探索性评价', '',
        '预先固定两次训练：2021年→2022年；2022年→2023年1—3月。沿用原B模型274轮及其余参数、28特征、无类别权重。',
        '训练期重新拟合天气填补及频数至少20的类别词表。开始和结束均在训练截止前，移除与评价共享候选事件组的训练记录。',
        '约0.001度坐标、连续24小时组关联仅为近似去重。训练标签可用性以end_time有限代理，缺真实发布时间。',
        '评价使用原保留测试完全相同的记录；2022—2023旧结果已经查看，本轮是探索性对照。',
        '两次方案同时固定，没有依据2022结果调整第二次参数。2022标签在第二次实验中作为训练标签使用。',
        '训练窗口和样本量同时变化，新旧差异不能单独解释为数据新近性的因果作用。', '',
        overall[columns].round(6).to_string(index=False), '', '训练队列',
        pd.DataFrame(cohorts).to_string(index=False), '',
        'old_B为2021年前冻结模型；recent_2021/recent_2022为本轮模型；training_prior/recent90_prior使用各自清除后的训练标签。',
        'recent_2021在2023也作一年未更新对照。每年各方法使用同一批评价记录。',
        'top10为每个当地日按P4取前ceil(10%样本)的离线排序诊断，未限制报告到达顺序和辖区，不代表实时调度。',
        '比例基线评分相同，按记录ID打破并列；其top10成绩受并列规则影响。随机抽取10%的期望覆盖约10%的四级。',
        'AP需结合四级占比解释。概率可靠性另见calibration.csv固定分箱的P4均值与真实四级占比。', '',
        '完成标准与下一阶段要求',
        '课程交付应具备可复现训练/时间划分、强基线、逐级误报漏报、来源地区分解、解释与诚实局限。实验未超过基线也应如实交付。',
        '研究推进门槛建议为两个后续时间窗口LL与Brier均优于近期比例基线，四级AP和固定核实预算下覆盖超过简单排序，报告配对区间与代价。',
        '若需一个可讨论的排序里程碑，可先设前10%核实量覆盖至少20%四级，即约2倍随机覆盖；此数值是项目建议，需交通使用方确认。',
        '实际核实辅助应使用首报时可得输入、完整到达队列、真实辖区和人员能力，预先约定允许漏核实、额外核实量和最长等待。',
        '警力人数和装备建议还需直接的占道/处置需求标签、出警与资源记录及真实流程验证；现有历史等级无法确定人数。',
        '通用准确率不能替代用途指标。真实使用的验收幅度需由漏核实损失与可承受工作量决定。',
        'NIST AI RMF的MEASURE框架要求结合用途和接近部署环境的条件评价，并记录基线与不确定性。',
        '参考 https://airc.nist.gov/airmf-resources/airmf/5-sec-core/', '',
        '复现 python severity_retrain.py；完成文件可复用，中断可从保存的模型和预测继续，协议或输入变化会拒绝混用。']
    (OUT / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')


def main():
    OUT.mkdir(exist_ok=True)
    protocol_path = OUT / 'protocol.json'
    params = json.loads((ROOT / 'Analysis/severity_diagnostic12/protocol.json').read_text())['params']
    protected = [DATA, HOLDOUT / 'predictions.npz', HOLDOUT / 'rows.csv.gz', HOLDOUT / 'freeze.json',
                 ROOT / 'Analysis/severity_feature_comparison/2021_B_model.joblib']
    index = json.loads((CACHE / 'cache_index.json').read_text())
    protected += [CACHE / 'raw_cache' / name for name in index['2021']]
    protocol = dict(code_sha256=sha256(Path(__file__)), input_sha256={str(p.relative_to(ROOT)): sha256(p) for p in protected},
        params=params, schedules=[dict(train_year=2021, evaluation_years=[2022, 2023]), dict(train_year=2022, evaluation_years=[2023])],
        preprocessing='Fit only on each purged training year, category min_count20, frozen row-independent weather, B28 features',
        exclusion='Train start/end before next Jan1; candidate groups with any evaluation record removed from training; identical original holdout rows',
        status='Exploratory reuse of previously evaluated future data, no calibration/weights/threshold search',
        ranking='Fixed top10% per local day offline; grade4 AP, recall/precision at argmax; source/state/month groups',
        selection='No automatic promotion or reselection based on these evaluation results')
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text()) == protocol, 'Resume protocol mismatch'
    else:
        write('protocol.json', protocol)
    if (OUT / 'verification.json').exists():
        raise FileExistsError('Completed retraining run preserved')
    print('Protocol saved. Loading recent eligible records.', flush=True)
    frame = load_recent()
    holdout_rows = pd.read_csv(HOLDOUT / 'rows.csv.gz')
    frame = frame.set_index('base_row', drop=False)
    evaluation = frame.loc[holdout_rows.base_row].reset_index(drop=True)
    with np.load(HOLDOUT / 'predictions.npz') as saved:
        np.testing.assert_array_equal(evaluation.base_row, saved['base_row'])
        np.testing.assert_array_equal(evaluation.severity, saved['true'])
        old_probabilities = saved['probabilities'].copy()
    records, cohorts, intervals, calibration = [], [], [], []
    predictions_2021 = {}
    for train_year in [2021, 2022]:
        cutoff = pd.Timestamp(f'{train_year+1}-01-01')
        target_years = [2022, 2023] if train_year == 2021 else [2023]
        targets = evaluation[evaluation.start_time.dt.year.isin(target_years)]
        candidate = frame[frame.start_time.dt.year.eq(train_year) & frame.end_time.lt(cutoff)]
        train = candidate[~candidate.event_group.isin(targets.event_group)].reset_index(drop=True)
        assert len(train) and train.start_time.max() < cutoff and train.end_time.max() < cutoff
        assert not set(train.event_group) & set(targets.event_group)
        recent = train[train.start_time.ge(cutoff-pd.Timedelta(days=90))]
        model_path = OUT / f'recent_{train_year}_model.joblib'
        if model_path.exists():
            bundle = joblib.load(model_path)
            assert bundle['protocol_sha256'] == sha256(protocol_path)
        else:
            print(f'Fitting preprocessing on {train_year}: {len(train)} rows.', flush=True)
            weather, encoder = fit_inputs(train)
            values = encode(train, weather, encoder)
            model = lgb.LGBMClassifier(**params)
            start = time.perf_counter()
            model.fit(values, train.severity, categorical_feature=encoder.categorical)
            elapsed = time.perf_counter()-start
            bundle = dict(model=model, encoder=encoder, weather=weather, columns=encoder.columns,
                train_year=train_year, train_n=len(train), status='exploratory_research',
                fit_seconds=elapsed, protocol_sha256=sha256(protocol_path))
            joblib.dump(bundle, model_path, compress=3)
            del values, model, weather, encoder
            gc.collect()
        for grade in range(1, 5):
            cohorts.append(dict(train_year=train_year, grade=grade, train_n=len(train), grade_n=int(train.severity.eq(grade).sum()),
                recent90_n=len(recent), end_boundary_excluded=int(frame.start_time.dt.year.eq(train_year).sum()-len(candidate)),
                event_overlap_removed=len(candidate)-len(train), fit_seconds=bundle['fit_seconds']))
        for year in target_years:
            mask = evaluation.start_time.dt.year.eq(year).to_numpy()
            rows = evaluation.loc[mask].reset_index(drop=True)
            truth = rows.severity.to_numpy(int)
            cache_path = OUT / f'recent_{train_year}_on_{year}.npz'
            if cache_path.exists():
                with np.load(cache_path) as saved:
                    np.testing.assert_array_equal(rows.base_row, saved['base_row'])
                    np.testing.assert_array_equal(truth, saved['true'])
                    p = saved['probabilities'].copy()
            else:
                values = encode(rows, bundle['weather'], bundle['encoder'])
                p = bundle['model'].predict_proba(values)
                np.savez_compressed(cache_path, base_row=rows.base_row.to_numpy(), true=truth, probabilities=p)
                del values
            assert np.isfinite(p).all() and np.allclose(p.sum(axis=1), 1) and (p >= 0).all()
            reloaded = joblib.load(model_path)
            probe = encode(rows.iloc[:25], reloaded['weather'], reloaded['encoder'])
            np.testing.assert_allclose(reloaded['model'].predict_proba(probe), p[:25], atol=1e-12)
            del reloaded, probe
            method = f'recent_{train_year}'
            if train_year == 2021:
                predictions_2021[year] = p.copy()
            methods = {method: p, 'old_B': old_probabilities[mask],
                'training_prior': np.broadcast_to(prior(train.severity), p.shape),
                'recent90_prior': np.broadcast_to(prior(recent.severity), p.shape)}
            if train_year == 2022:
                methods['recent_2021'] = predictions_2021[year]
            for name, probabilities in methods.items():
                scopes = [('all', 'all', np.ones(len(rows), dtype=bool))]
                for column in ['source', 'state']:
                    scopes += [(column, str(key), rows[column].eq(key).to_numpy()) for key in sorted(rows[column].unique())]
                scopes += [('month', month, rows.start_time.dt.strftime('%Y-%m').eq(month).to_numpy())
                           for month in sorted(rows.start_time.dt.strftime('%Y-%m').unique())]
                for scope, value, subset in scopes:
                    record = dict(experiment=train_year, year=year, method=name, scope=scope, value=value,
                                  **details(truth[subset], probabilities[subset]))
                    if scope == 'all':
                        record.update(ranking(truth, probabilities, rows))
                    records.append(record)
                if name != method:
                    intervals.append(dict(experiment=train_year, year=year, comparator=name,
                        **block_interval(truth, p, probabilities, rows.start_time)))
                bins = pd.cut(probabilities[:, 3], [-1e-12, .01, .02, .05, .1, .2, .5, 1.000001])
                diagnostic = pd.DataFrame(dict(bin=bins, p4=probabilities[:, 3], grade4=truth == 4))
                for key, group in diagnostic.groupby('bin', observed=True):
                    calibration.append(dict(experiment=train_year, year=year, method=name, bin=str(key),
                        n=len(group), mean_p4=group.p4.mean(), observed_grade4=group.grade4.mean()))
            print(f'{method} evaluated on {year}', flush=True)
        pd.DataFrame(records).to_csv(OUT / 'scores.csv', index=False)
        write('cohorts.json', cohorts)
        write('paired_week_intervals.json', intervals)
        del train, candidate, recent, bundle
        gc.collect()
    scores = pd.DataFrame(records)
    scores[scores.scope.eq('all')].to_csv(OUT / 'overall_scores.csv', index=False)
    pd.DataFrame(calibration).to_csv(OUT / 'calibration.csv', index=False)
    report(scores, cohorts)
    assert all(sha256(ROOT / path) == digest for path, digest in protocol['input_sha256'].items())
    assert sha256(Path(__file__)) == protocol['code_sha256']
    write('verification.json', dict(input_hashes_match=True, code_hash_matches=True, same_evaluation_ids=True,
        training_only_preprocessing=True, candidate_event_overlap=0, reload_prediction_parity=True,
        exploratory_reused_test=True, model_sha256={str(year): sha256(OUT / f'recent_{year}_model.joblib') for year in [2021, 2022]}))
    print(scores[scores.scope.eq('all')][['experiment', 'year', 'method', 'log_loss', 'brier', 'macro_f1', 'class4_recall', 'class4_precision']].to_string(index=False))


if __name__ == '__main__':
    main()
