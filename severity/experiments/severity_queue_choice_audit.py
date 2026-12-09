"""Compare choices on identical FIFO-anchored development pending sets."""
from severity import ROOT, source_path
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from severity_queue_replay import CACHE, DEV, historical_scores
from severity_stage234 import ROOT, FACILITIES, sha256

OUT = ROOT / 'Analysis/severity_queue_choice_audit'
REPLAY = ROOT / 'Analysis/severity_queue_replay'


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')


def choices(group):
    """Anchor on FIFO starts. Labels are read only after each choice is fixed."""
    group = group.sort_values(['arrival', 'base_row']).reset_index(drop=True)
    arrival = group.arrival.to_numpy()
    labels = group.grade.to_numpy()
    model = group.model_score.to_numpy()
    history = group.historical_score.to_numpy()
    ids = group.base_row.to_numpy()
    rows = []
    for i in np.flatnonzero(group.completion.notna().to_numpy()):
        start = float(group.completion.iloc[i] - group.service_minutes.iloc[i])
        assert arrival[i] <= start + 1e-8
        start = max(start, float(arrival[i]))
        end = int(np.searchsorted(arrival, start + 1e-8, side='right'))
        assert end > i
        if end - i < 2:
            continue
        model_i = i + int(np.argmax(model[i:end]))
        history_i = i + int(np.argmax(history[i:end]))
        positive = labels[i:end] == 4
        rows.append(dict(start=start, candidate_n=end-i, candidate_grade4_n=int(positive.sum()),
            random_hit=float(positive.mean()), fifo_hit=int(labels[i] == 4),
            model_hit=int(labels[model_i] == 4), historical_hit=int(labels[history_i] == 4),
            fifo_id=int(ids[i]), model_id=int(ids[model_i]), historical_id=int(ids[history_i]),
            pending_ids=ids[i:end].tolist()))
    return rows


def summary(frame):
    rows = []
    for keys, g in frame.groupby(['fold', 'service_minutes']):
        for subset, sample in [('all_contested', g), ('grade4_available', g[g.candidate_grade4_n > 0])]:
            for policy in ['fifo', 'historical', 'model', 'random']:
                rows.append(dict(fold=keys[0], service_minutes=keys[1], subset=subset,
                    policy=policy, decisions=len(sample), hits=sample[policy+'_hit'].sum(),
                    hit_rate=sample[policy+'_hit'].mean()))
    return pd.DataFrame(rows)


def explain_cases(selected, raw, bundles):
    records, contributions = [], []
    for kind, decision in selected:
        ids = decision.pending_ids
        frame = raw.loc[ids].copy()
        bundle = bundles['2021']
        encoder = bundle['full_inputs'].baseline
        prepared = bundle['weather'].transform(frame)
        x = pd.DataFrame(encoder.encode(prepared.assign(**dict.fromkeys(FACILITIES, 0))),
                         columns=bundle['columns'])
        probability = bundle['model'].predict_proba(x)
        terms = np.asarray(bundle['model'].booster_.predict(x, pred_contrib=True)).reshape(len(x), 4, len(x.columns)+1)
        contrast = terms[:, 3, :] - terms[:, 1, :]
        np.testing.assert_allclose(contrast.sum(axis=1), np.log(probability[:, 3]/probability[:, 1]), atol=1e-8)
        for j, (base_row, row) in enumerate(frame.iterrows()):
            np.testing.assert_allclose(probability[j, 3], row.model_score, atol=1e-12, rtol=1e-10)
            records.append(dict(case=kind, base_row=int(base_row), state=row.state, county=row.county,
                local_start=str(row.start_time), grade=int(row.severity),
                waiting_minutes=float(decision.start-row.arrival), p2=probability[j, 1], p4=probability[j, 3],
                fifo_chosen=base_row == decision.fifo_id, model_chosen=base_row == decision.model_id,
                temperature_c=row.temperature_c, visibility_km=row.visibility_km,
                weather_condition=str(row.weather_condition)))
            for feature, value in zip([*x.columns, 'base_log_odds'], contrast[j]):
                contributions.append(dict(case=kind, base_row=int(base_row), feature=feature,
                                          class4_vs2_log_odds_contribution=float(value)))
    pd.DataFrame(records).to_csv(OUT / 'case_candidates.csv', index=False)
    pd.DataFrame(contributions).to_csv(OUT / 'case_contributions.csv', index=False)
    return pd.DataFrame(records), pd.DataFrame(contributions)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / 'protocol.json').exists():
        raise FileExistsError('Preserve completed or interrupted audit')
    index = json.loads((CACHE / 'cache_index.json').read_text())
    inputs = [REPLAY / 'protocol.json']
    for fold in ['2020Q4', '2021']:
        inputs += [REPLAY / f'{fold}_completion_records.csv.gz', DEV / f'{fold}_evaluation.npz',
                   DEV / f'{fold}_roles.csv.gz', ROOT / f'Analysis/severity_feature_comparison/{fold}_B_model.joblib']
        inputs += [CACHE / 'raw_cache' / name for name in index[fold[:4]]]
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in inputs}
    write('protocol.json', dict(code_sha256=sha256(Path(__file__)), input_sha256=hashes,
        anchor='Actual completed FIFO service starts and its pending records; same set for all choices',
        capacities=[5, 15, 30], target='historical grade4', random='Exact uniform expectation, no random simulation',
        ties='earliest arrival then base_row; CSV round-trip tolerance 1e-8 minutes for reconstructed starts', repeated='Records can recur across decision sets; dependent descriptive observations',
        cases='2021 15-minute scenario: smallest pending set, then state/county/timezone/start among model-hit FIFO-miss and inverse',
        limits='Previously inspected development data, partial workload, hypothetical capacity, start_time proxies arrival; no causal or staffing inference'))
    decisions, selected, case_raw, bundles = [], [], None, {}
    for fold in ['2020Q4', '2021']:
        raw = pd.concat(pd.read_pickle(CACHE / 'raw_cache' / name) for name in index[fold[:4]]).set_index('base_row')
        roles = pd.read_csv(DEV / f'{fold}_roles.csv.gz')
        start = pd.Timestamp('2020-12-01' if fold == '2020Q4' else '2021-10-01')
        past = raw.loc[roles.loc[roles.role.isin(['calibration', 'selection']), 'base_row']].copy()
        past = past[past.start_time.ge(start-pd.Timedelta(days=90))]
        assert past.end_time.lt(start).all()
        for col in ['state', 'county', 'timezone']:
            past[col] = past[col].astype('string').str.strip().fillna('')
            raw[col] = raw[col].astype('string').str.strip().fillna('')
        with np.load(DEV / f'{fold}_evaluation.npz') as saved:
            current = raw.loc[saved['base_row']].copy()
            np.testing.assert_array_equal(current.severity, saved['true'])
            current['model_score'] = saved['B_raw'][:, 3]
        current['historical_score'], _ = historical_scores(past, current)
        parts = []
        for part in pd.read_csv(REPLAY / f'{fold}_completion_records.csv.gz', chunksize=150000):
            parts.append(part[part.policy.eq('fifo')])
        replay = pd.concat(parts).merge(current[['model_score', 'historical_score']], left_on='base_row', right_index=True, validate='many_to_one')
        fold_rows = []
        for keys, g in replay.groupby(['service_minutes', 'state', 'county', 'timezone']):
            for decision in choices(g):
                decision.update(fold=fold, service_minutes=keys[0], state=keys[1], county=keys[2], timezone=keys[3])
                fold_rows.append(decision)
        decisions.extend(fold_rows)
        if fold == '2021':
            candidate = pd.DataFrame(fold_rows)
            for kind, mask in [('success', candidate.model_hit.eq(1)&candidate.fifo_hit.eq(0)),
                               ('failure', candidate.model_hit.eq(0)&candidate.fifo_hit.eq(1))]:
                eligible = candidate[mask & candidate.service_minutes.eq(15)]
                chosen = eligible.sort_values(['candidate_n', 'state', 'county', 'timezone', 'start']).iloc[0]
                selected.append((kind, chosen))
            ids = sorted({i for _, d in selected for i in d.pending_ids})
            case_raw = current.loc[ids].join(replay[replay.service_minutes.eq(15)].set_index('base_row')[['arrival']])
            bundles[fold] = joblib.load(ROOT / f'Analysis/severity_feature_comparison/{fold}_B_model.joblib')
        print(fold, len(fold_rows), 'contested starts', flush=True)
    frame = pd.DataFrame(decisions)
    frame.drop(columns='pending_ids').to_csv(OUT / 'decisions.csv.gz', index=False)
    scores = summary(frame)
    scores.to_csv(OUT / 'scores.csv', index=False)
    cases, terms = explain_cases(selected, case_raw, bundles)
    lines = ['同一待核实队列选择审查', '',
        '以先到先核实轨迹中每次完成服务前的开始时刻为锚点，只比较当时已到达且尚未开始服务的相同候选集。',
        '仅计至少两条候选的时刻。三种策略各选一条，随机基线为候选中四级占比的精确期望。',
        '每个时刻等权，同一报告可以多次出现。此结果衡量固定候选集上的选择能力，各策略长期队列会不同。',
        'grade4_available只保留候选中有四级的时刻，用于诊断存在可选目标时的表现。', '', scores.to_string(index=False), '',
        '案例按协议确定，展示模型选中四级而FIFO未选中、以及相反情形。均来自2021年15分钟情景。',
        cases.to_string(index=False), '',
        'case_contributions.csv逐字段分解模型四级相对二级的原始对数比。基准项加所有贡献精确还原log(P4/P2)。',
        '正贡献提高该比值，负贡献降低该比值。它解释模型内部评分，不能推断特征的因果作用。',
        '案例经过结果筛选，只用于解释成功和失败过程，整体效果以全部决策统计为准。',
        '先到先核实、随机排序与模型对30分钟期限的差异可能来自积压时处理新到记录的机会，需结合本次同候选集结果。',
        '本次使用已查看开发数据、天气合格子集和虚拟服务时长。实际首报快照、完整工作量、核实记录和可用人员仍缺失。',
        '复现命令 python severity_queue_choice_audit.py。完成目录保留，代码与输入指纹见protocol.json。']
    (OUT / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
    assert all(sha256(ROOT / p) == digest for p, digest in hashes.items())
    assert sha256(Path(__file__)) == json.loads((OUT / 'protocol.json').read_text())['code_sha256']
    write('verification.json', dict(inputs_unchanged=True, fixed_candidate_sets=True,
        contribution_additivity=True, cached_probabilities_match=True, final_test_loaded=False))


if __name__ == '__main__':
    main()
