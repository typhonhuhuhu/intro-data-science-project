"""Describe frozen-model temporal error and source/state composition shifts."""
from severity import ROOT, source_path
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from severity_feature_comparison import details
from severity_stage234 import ROOT, sha256

OUT = ROOT / 'Analysis/severity_drift_audit'
FEATURE = ROOT / 'Analysis/severity_feature_comparison'
DEV = ROOT / 'Analysis/severity_separated_evaluation'
HOLDOUT = ROOT / 'Analysis/severity_final_holdout'
CACHE = ROOT / 'Analysis/severity_rolling'


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.item() if isinstance(x, np.generic) else str(x)), encoding='utf-8')


def attach_losses(frame, y, probabilities):
    frame = frame.copy().reset_index(drop=True)
    frame['grade'] = y
    frame['p4'] = probabilities[:, 3]
    frame['prediction'] = probabilities.argmax(axis=1)+1
    frame['log_loss'] = -np.log(np.clip(probabilities[np.arange(len(y)), y-1], 1e-15, 1))
    frame['brier'] = ((probabilities-(y[:, None] == np.arange(1, 5)))**2).sum(axis=1)
    frame['start_time'] = pd.to_datetime(frame.start_time)
    for col in ['state', 'source']:
        frame[col] = frame[col].astype('string').str.strip().str.upper().fillna('UNKNOWN')
    return frame


def decompose(reference, target, keys, metric):
    """Exact composition/within-group/new-or-disappearing-group decomposition."""
    old = reference.groupby(keys, observed=True)[metric].agg(['size', 'mean'])
    new = target.groupby(keys, observed=True)[metric].agg(['size', 'mean'])
    old['weight'] = old['size']/len(reference)
    new['weight'] = new['size']/len(target)
    common = old.index.intersection(new.index)
    only_old = old.index.difference(new.index)
    only_new = new.index.difference(old.index)
    composition = ((new.loc[common, 'weight']-old.loc[common, 'weight'])*old.loc[common, 'mean']).sum()
    within = (new.loc[common, 'weight']*(new.loc[common, 'mean']-old.loc[common, 'mean'])).sum()
    unmatched = (new.loc[only_new, 'weight']*new.loc[only_new, 'mean']).sum() - (old.loc[only_old, 'weight']*old.loc[only_old, 'mean']).sum()
    difference = target[metric].mean()-reference[metric].mean()
    np.testing.assert_allclose(composition+within+unmatched, difference, atol=1e-12)
    return dict(grouping='+'.join(keys), metric=metric, reference_error=reference[metric].mean(),
        target_error=target[metric].mean(), difference=difference, composition=composition,
        within_group=within, unmatched_groups=unmatched,
        reference_common_fraction=old.loc[common, 'weight'].sum(),
        target_common_fraction=new.loc[common, 'weight'].sum())


def metrics(frame):
    positive = frame.grade.eq(4)
    predicted = frame.prediction.eq(4)
    hits = int((positive & predicted).sum())
    return dict(n=len(frame), log_loss=frame.log_loss.mean(), brier=frame.brier.mean(),
        grade4_n=int(positive.sum()), grade4_share=positive.mean(), grade4_tp=hits,
        grade4_recall=hits/positive.sum() if positive.any() else None,
        grade4_precision=hits/predicted.sum() if predicted.any() else None,
        grade4_average_precision=average_precision_score(positive, frame.p4) if positive.any() else None,
        mean_p4=frame.p4.mean())


def main():
    OUT.mkdir(exist_ok=True)
    if (OUT / 'protocol.json').exists():
        raise FileExistsError('Preserve the recorded diagnostic run')
    index = json.loads((CACHE / 'cache_index.json').read_text())
    paths = [FEATURE / '2021_B_predictions.npz', FEATURE / '2021_train_base_rows.npy',
        DEV / '2021_evaluation.npz', HOLDOUT / 'predictions.npz', HOLDOUT / 'rows.csv.gz',
        HOLDOUT / 'freeze.json', HOLDOUT / 'overall_scores.csv']
    paths += [CACHE / 'raw_cache' / name for names in index.values() for name in names]
    hashes = {str(p.relative_to(ROOT)): sha256(p) for p in paths}
    write('protocol.json', dict(code_sha256=sha256(Path(__file__)), inputs=hashes,
        purpose='Post-evaluation diagnostic of the same frozen B model, no new model selection',
        reference='2021Q4 separated evaluation; targets 2022 and 2023Jan-Mar',
        decomposition='Shared-group old-error composition plus target-weighted within-group error plus new/disappeared group remainder',
        groups=['source', 'state', 'source+state'],
        limits='All evaluation periods previously inspected. Frozen-model age and calendar-time changes are confounded; retraining effects cannot be identified. Incomplete first-report inputs and weather-selected workload. Source is diagnostic only.'))
    columns = ['base_row', 'start_time', 'state', 'source', 'severity']
    history = pd.concat(pd.read_pickle(CACHE / 'raw_cache' / name)[columns]
        for names in index.values() for name in names).set_index('base_row', verify_integrity=True)
    train = history.loc[np.load(FEATURE / '2021_train_base_rows.npy')].copy()
    assert pd.to_datetime(train.start_time).max() < pd.Timestamp('2021-01-01')
    with np.load(FEATURE / '2021_B_predictions.npz') as saved:
        frame = history.loc[saved['base_row']]
        np.testing.assert_array_equal(frame.severity, saved['true'])
        development = attach_losses(frame, saved['true'], saved['probabilities'])
    with np.load(DEV / '2021_evaluation.npz') as saved:
        frame = history.loc[saved['base_row']]
        np.testing.assert_array_equal(frame.severity, saved['true'])
        reference = attach_losses(frame, saved['true'], saved['B_raw'])
    holdout_rows = pd.read_csv(HOLDOUT / 'rows.csv.gz')
    with np.load(HOLDOUT / 'predictions.npz') as saved:
        np.testing.assert_array_equal(holdout_rows.base_row, saved['base_row'])
        holdout = attach_losses(holdout_rows, saved['true'], saved['probabilities'])
        expected = pd.read_csv(HOLDOUT / 'overall_scores.csv')
        for year in [2022, 2023]:
            mask = holdout.start_time.dt.year.eq(year)
            row = expected[expected.period.astype(str).eq(str(year)) & expected.method.eq('B_raw')].iloc[0]
            actual = details(saved['true'][mask], saved['probabilities'][mask])
            np.testing.assert_allclose([actual['log_loss'], actual['brier']], [row.log_loss, row.brier], atol=1e-12)
    monthly = pd.concat([development, holdout], ignore_index=True)
    monthly['month'] = monthly.start_time.dt.strftime('%Y-%m')
    pd.DataFrame([dict(month=month, **metrics(g)) for month, g in monthly.groupby('month')]).to_csv(OUT / 'monthly_scores.csv', index=False)
    periods = {'2021Q4': reference, '2022': holdout[holdout.start_time.dt.year.eq(2022)],
               '2023JanMar': holdout[holdout.start_time.dt.year.eq(2023)]}
    scores, shifts, distributions = [], [], []
    for period, frame in periods.items():
        scores.append(dict(period=period, scope='all', value='all', **metrics(frame)))
        for col in ['source', 'state']:
            for key, g in frame.groupby(col):
                scores.append(dict(period=period, scope=col, value=key, **metrics(g)))
        if period != '2021Q4':
            for keys in [['source'], ['state'], ['source', 'state']]:
                for metric in ['log_loss', 'brier']:
                    shifts.append(dict(period=period, **decompose(reference, frame, keys, metric)))
    for period, frame in {'training': train.rename(columns={'severity': 'grade'}), **periods}.items():
        for col in ['source', 'state', 'grade']:
            values = frame[col].astype('string').str.strip().str.upper().fillna('UNKNOWN')
            for key, count in values.value_counts().items():
                distributions.append(dict(period=period, field=col, value=key, n=count, share=count/len(frame)))
    scores = pd.DataFrame(scores)
    shifts = pd.DataFrame(shifts)
    scores.to_csv(OUT / 'scores.csv', index=False)
    shifts.to_csv(OUT / 'loss_decomposition.csv', index=False)
    pd.DataFrame(distributions).to_csv(OUT / 'distributions.csv', index=False)
    lines = ['冻结模型的时间与样本构成诊断', '',
        '同一B模型使用2021年前训练数据。参考为2021Q4分段评价，目标为已查看的2022与2023年1—3月保留测试。',
        '月度趋势含2021完整开发候选集，2021Q4分解参考沿用分段评价的精确队列，两个样本范围需按文件区分。',
        '', scores[scores.scope.eq('all')].to_string(index=False), '', '分来源结果',
        scores[scores.scope.eq('source')].to_string(index=False), '', '误差变化分解', shifts.to_string(index=False), '',
        'composition为共同分组的占比变化乘参考期该组误差；within_group为目标期占比乘该组误差变化。',
        'unmatched_groups单列新增或消失分组的误差贡献。三项精确相加等于目标误差减参考误差。',
        '正值表示误差增加，负值表示减少。分组由粗到细的结果相互替代，不能跨行相加。',
        '分解依赖参考期，不是因果归因；同一来源或州内仍可能存在等级构成、字段质量和记录规则变化。',
        'grade4_average_precision衡量按P4排列时的识别，需结合grade4_share解释，不等同于核实队列的实时效用。',
        '模型距训练截止时间越来越久与样本构成同时变化。本次未训练近期模型，无法估计更新模型带来的改善。',
        'distributions.csv保留训练/参考/目标期的等级、来源、州比例；monthly_scores.csv保留逐月概率误差与四级识别。',
        '下一轮若比较近期训练，应先在2021以前构造较早训练与近期训练的同配置、同样本量对照，固定词表和天气统计的拟合边界。',
        '使用后续开发窗口比较，记录各来源和地区结果。2022—2023已查看，重用结果须明确为探索性评价。',
        '代码整理后的报告入口为python -m severity_reports NAME。本诊断复现python severity_drift_audit.py。']
    (OUT / 'report.txt').write_text('\n'.join(lines), encoding='utf-8')
    assert all(sha256(ROOT / path) == digest for path, digest in hashes.items())
    assert sha256(Path(__file__)) == json.loads((OUT / 'protocol.json').read_text())['code_sha256']
    write('verification.json', dict(inputs_unchanged=True, code_hash_matches=True,
        holdout_losses_match=True, decomposition_identity=True, retraining_performed=False))
    print(scores[scores.scope.eq('all')].to_string(index=False))


if __name__ == '__main__':
    main()
