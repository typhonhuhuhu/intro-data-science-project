"""Render standalone, publication-ready figures from exported statistics."""

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import font_manager, pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, PercentFormatter, StrMethodFormatter
import numpy as np
import pandas as pd

from .cohorts import KINDS, LABELS, SOURCE_NAMES, UNITS


BLUE = '#146488'
GREEN = '#007F73'
ORANGE = '#BC5624'
PURPLE = '#784F91'
INK = '#193041'
MUTED = '#526977'
GRID = '#DCE5EA'
SOURCES = [BLUE, ORANGE, GREEN]
PALETTE = [BLUE, GREEN, ORANGE, PURPLE, '#8A6208', '#9D455C', '#4254A0', '#5D6C77', '#85888F']
NAMES = {'weather_condition':'天气类别', 'visibility_km':'能见度', 'precipitation_mm':'降水量',
         'wind_speed_kmh':'风速', 'temperature_c':'气温'}
SCOPE_LABEL = {'A': 'A  历史匹配天气', 'B': 'B  事前 30 分钟实测天气'}
FIELD_AX = {field: f'{NAMES[field]}（{unit}）' for field, unit in UNITS.items() if field in NAMES}


def set_style():
    windows = Path('C:/Windows/Fonts/msyh.ttc')
    available = {font.name for font in font_manager.fontManager.ttflist}
    if windows.exists():
        font_manager.fontManager.addfont(windows)
        family = font_manager.FontProperties(fname=windows).get_name()
    else:
        family = next((f for f in ['Noto Sans CJK SC', 'Source Han Sans SC', 'PingFang SC', 'SimHei'] if f in available), None)
        if family is None:
            raise RuntimeError('绘图需要中文字体，例如 Microsoft YaHei 或 Noto Sans CJK SC。')
    matplotlib.rcParams.update({
        'font.family': family, 'font.size': 10, 'axes.unicode_minus': False,
        'axes.labelcolor': INK, 'axes.titlecolor': INK, 'axes.edgecolor': GRID,
        'text.color': INK, 'xtick.color': MUTED, 'ytick.color': MUTED,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True,
        'savefig.facecolor': 'white', 'svg.fonttype': 'path',
    })


def panels(title, note, xlabel, sharex=True, height=6.4):
    fig, axes = plt.subplots(1, 2, figsize=(13.2, height), sharex=sharex)
    fig.subplots_adjust(left=.18, right=.96, top=.80, bottom=.19, wspace=.66)
    fig.text(.06, .93, title, size=20, weight='bold')
    fig.text(.06, .055, note, size=9.5, color=MUTED)
    for ax, scope in zip(axes, ('A', 'B')):
        ax.set_title(SCOPE_LABEL[scope], loc='left', weight='bold', pad=13, fontsize=12)
        ax.set_xlabel(xlabel, labelpad=9)
        ax.grid(axis='x', color=GRID, linewidth=.8)
    return fig, axes


def ylabels(ax, subset, show_n=True):
    n_suffix = [f'   n={n:,}' for n in subset.n] if show_n else [''] * len(subset)
    ax.set_yticks(np.arange(len(subset)), labels=[f'{g}{n}' for g, n in zip(subset.group, n_suffix)])
    ax.tick_params(axis='y', length=0, labelsize=9)
    ax.set_ylim(len(subset)-.5, -.5)


def ratio_limits(df, name):
    lo = df[name+'_lo'].min()
    hi = df[name+'_hi'].max()
    margin = max(.005, (hi-lo)*.10)
    return max(0, lo-margin), min(1, hi+margin)


def rate_chart(df, title, metric, xlabel, note):
    fig, axes = panels(title, note, xlabel)
    limits = ratio_limits(df, metric)
    for ax, scope in zip(axes, ('A', 'B')):
        cohort = df[df.scope == scope]
        sub = cohort[cohort.group_order >= 0].sort_values('group_order')
        base = cohort.loc[cohort.group_order.eq(-1), metric+'_p'].iat[0]
        ylabels(ax, sub)
        ax.axvline(base, color=MUTED, linestyle='--', lw=1.25)
        x, lo, hi = [sub[metric+s] for s in ('_p','_lo','_hi')]
        valid = sub.n.to_numpy() > 0
        ax.hlines(np.flatnonzero(valid), lo[valid], hi[valid], color=BLUE, lw=1.8)
        ax.scatter(x[valid], np.flatnonzero(valid), s=36, color=BLUE, zorder=3)
        ax.set_xlim(*limits)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    return fig


def stacked_chart(df, title, definitions, note):
    fig, axes = panels(title, note, '组内占比')
    for ax, scope in zip(axes, ('A', 'B')):
        d = df[(df.scope == scope) & (df.group_order >= 0)].sort_values('group_order')
        ylabels(ax, d)
        left = np.zeros(len(d))
        for (col, label, color) in definitions:
            part = d[col].fillna(0).to_numpy()
            ax.barh(np.arange(len(d)), part, left=left, color=color, label=label, height=.64)
            left += part
        ax.set_xlim(0, 1)
        ax.set_xticks(np.arange(0, 1.01, .25))
        ax.xaxis.set_major_formatter(PercentFormatter(1))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(.96, .969), frameon=False, ncol=len(labels))
    return fig


def source_chart(df):
    fig, axes = panels('分来源比较天气类别与高影响等级',
                       '虚线为对应来源在该口径下的总体比例。各天气组有效分母与 95% Wilson 区间见配套表。',
                       '三级与四级占比', height=7.1)
    fig.subplots_adjust(left=.155, right=.96, wspace=.47)
    levels = np.arange(len(KINDS))
    for ax, scope in zip(axes, ('A','B')):
        for j, (source, color, marker) in enumerate(zip(SOURCE_NAMES[:3], SOURCES, ['o','s','^'])):
            cohort = df[(df.scope == scope) & (df.stratum == source)]
            sub = cohort[cohort.group_order >= 0].sort_values('group_order')
            offset = levels + (j-1)*.20
            ax.axvline(cohort.loc[cohort.group_order == -1, 'high_p'].iat[0], color=color, ls='--', lw=1, alpha=.65)
            ax.hlines(offset, sub.high_lo, sub.high_hi, color=color, lw=1.4)
            ax.scatter(sub.high_p, offset, color=color, marker=marker, label=source, s=25, zorder=3)
        ax.set_yticks(levels, labels=KINDS)
        ax.set_ylim(len(levels)-.5, -.5)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xlim(*ratio_limits(df, 'high'))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(.96,.969), frameon=False, ncol=3)
    return fig


def duration_axis(ax):
    ax.set_xscale('symlog', linthresh=10)
    ax.set_xlim(0, 1580)
    ax.xaxis.set_major_locator(FixedLocator([0, 10, 30, 60, 120, 360, 1440]))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))


def duration_box(df):
    fig, axes = panels('不同天气类别的记录起止间隔',
                       '横轴为对称对数尺度（0–10 分钟为线性）。菱形标出组内最大值，所有有效数据参与统计。',
                       '记录起止间隔（分钟）', height=7.05)
    for ax, scope in zip(axes, ('A','B')):
        values = df[df.scope == scope]
        sub = values[(values.group_order >= 0) & (values.n > 0)].sort_values('group_order')
        box = [dict(med=r.median, q1=r.q1, q3=r.q3, whislo=r.whislo, whishi=r.whishi)
               for r in sub.itertuples(index=False)]
        positions = np.arange(len(sub))
        ax.bxp(box, positions=positions, orientation='horizontal', showfliers=False, widths=.54, patch_artist=True,
               boxprops={'facecolor':'#B8D9E1','edgecolor':BLUE}, whiskerprops={'color':BLUE},
               capprops={'color':BLUE}, medianprops={'color':INK, 'linewidth':1.8})
        ax.scatter(sub['max'], positions, marker='D', s=16, color=ORANGE, zorder=3)
        ax.axvline(values.loc[values.group_order == -1, 'median'].iat[0], color=MUTED, ls='--', lw=1)
        ylabels(ax, sub)
        duration_axis(ax)
    return fig


def duration_iqr(df):
    fig, axes = panels('能见度分组与记录间隔中位数',
                       '点为组内中位数，线段为第 25 至第 75 百分位数，虚线为各口径的有效样本总体中位数。',
                       '记录起止间隔（分钟）')
    limits = (0, 1.08 * df.q3.max())
    for ax, scope in zip(axes, ('A','B')):
        values = df[df.scope == scope]
        sub = values[values.group_order >= 0].sort_values('group_order')
        pos = np.arange(len(sub))
        ylabels(ax, sub)
        ax.hlines(pos, sub.q1, sub.q3, color=BLUE, lw=3)
        ax.scatter(sub['median'], pos, color=INK, s=36, zorder=3)
        ax.axvline(values.loc[values.group_order == -1, 'median'].iat[0], color=MUTED, ls='--', lw=1)
        ax.set_xlim(*limits)
    return fig


def ecdf(df):
    fig, axes = panels('不同天气类别的记录间隔累积分布',
                       '横轴为对称对数尺度（0–10 分钟为线性）。曲线越靠上，给定时点内已结束的记录比例越高。',
                       '记录起止间隔（分钟）', height=6.6)
    fig.subplots_adjust(left=.10, right=.95, bottom=.25, wspace=.22)
    for ax, scope in zip(axes, ('A','B')):
        for i, label in enumerate(KINDS):
            part = df[(df.scope == scope) & (df.group == label)].sort_values('minutes')
            ax.step(np.r_[0, part.minutes], np.r_[0, part.ecdf], where='post', label=label,
                    color=PALETTE[i], lw=1.4, ls=('-', '--', '-.', ':')[i % 4])
        duration_axis(ax)
        ax.set_ylim(0, 1.01)
        ax.set_ylabel('累计比例')
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis='y', color=GRID, linewidth=.65)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(.53,.095), frameon=False, ncol=5)
    return fig


def joint_heatmap(df):
    fig, axes = panels('能见度与记录起止间隔的联合分布',
                       '每行以该能见度组有效记录数为分母。列宽相同，区间宽度由标签给出。',
                       '记录起止间隔（分钟）', height=7.1)
    fig.subplots_adjust(left=.09, right=.90, top=.79, bottom=.29, wspace=.25)
    cmap = LinearSegmentedColormap.from_list('traffic', ['#F0F6F8', '#9FCBD7', BLUE, '#0B405B'])
    vmax = np.ceil(df.proportion.max() * 100) / 100
    for ax, scope in zip(axes, ('A','B')):
        q = df[df.scope == scope].sort_values(['visibility_order','duration_order'])
        array = q.pivot(index='visibility_order', columns='duration_order', values='proportion').to_numpy()
        img = ax.imshow(array, vmin=0, vmax=vmax, cmap=cmap, aspect='auto')
        cols = q[q.visibility_order == 0]
        ax.set_xticks(range(len(cols)), labels=cols.duration_bin, rotation=55, ha='right', fontsize=8)
        ax.set_yticks(range(5), labels=LABELS['visibility_km'], fontsize=9)
        ax.set_ylabel('能见度（km）')
        ax.grid(False)
        for (i, j), value in np.ndenumerate(array):
            ax.text(j, i, f'{value*100:.0f}', va='center', ha='center', size=8,
                    color='white' if value > vmax*.60 else INK)
    cax = fig.add_axes([.925,.29,.012,.50])
    cb = fig.colorbar(img, cax=cax, format=PercentFormatter(1))
    cb.set_label('组内比例')
    return fig


def adjusted_chart(df, contrasts):
    fig, axes = panels('气象关联在分层标准化前后的变化',
                       '点为比例差，横线为州与季度分块的 95% 区间。粗比例差和标准化差使用相同共同支持样本。',
                       '相对参照天气的比例差（百分点）', sharex=True, height=8.0)
    fig.subplots_adjust(left=.24, right=.96, wspace=.88, top=.82, bottom=.16)
    levels = np.arange(len(contrasts) * 2)
    for ax, scope in zip(axes, ('A','B')):
        part = df[df.scope == scope].set_index(['outcome','contrast'])
        rows = part.loc[[(outcome, c) for outcome in ('high','long') for c in contrasts]]
        ax.set_yticks(levels, labels=[f'{t} · {c.split(" vs ")[0]}' for t in ('高影响','长时') for c in contrasts])
        ax.set_ylim(len(levels)-.36, -.64)
        ax.axvline(0, color=MUTED, lw=1)
        ax.axhline(len(contrasts)-.5, color=GRID, lw=1)
        for j, (mode, label, marker, color) in enumerate([('crude_on_same_support','粗比例差','o',ORANGE), ('difference','标准化','s',BLUE)]):
            y = levels + (j-.5)*.24
            lo, hi = ('crude_support_lo','crude_support_hi') if j == 0 else ('block_lo','block_hi')
            ax.hlines(y, rows[lo]*100, rows[hi]*100, color=color, lw=1.3)
            ax.scatter(rows[mode]*100, y, color=color, s=21, marker=marker, label=label, zorder=3)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', bbox_to_anchor=(.96,.969), frameon=False, ncol=2)
    return fig


def plot_all(out):
    set_style()
    figures = out/'figures'
    figures.mkdir(parents=True, exist_ok=True)
    tables = out/'tables'
    sev = pd.read_csv(tables/'severity_by_weather.csv')
    dur = pd.read_csv(tables/'duration_by_weather.csv')
    weather_sev = sev[(sev.field == 'weather_condition') & (sev.stratum == '全部')]
    weather_dur = dur[(dur.field == 'weather_condition') & (dur.stratum == '全部')]
    index = ['# 图表索引', '', '图中 A 为清洗表历史匹配天气，B 为观测不晚于事故且相差 0–30 分钟、七项天气字段最多缺一项的记录。数值分组使用逐字段实测值，分类图保留缺失或未知组。`n` 为当前图目标的组内有效分母。', '']

    def save(number, slug, title, description, data, fig):
        stem = f'{number:02d}_{slug}'
        data.to_csv(tables/f'{stem}.csv', index=False, encoding='utf-8-sig')
        for fmt in ('png', 'svg'):
            fig.savefig(figures/f'{stem}.{fmt}', dpi=240)
        plt.close(fig)
        index.append(f'- **{title}**　{description} [PNG](figures/{stem}.png) · [SVG](figures/{stem}.svg) · [数据](tables/{stem}.csv)')

    note = '点为组内比例，横线为 95% Wilson 区间，虚线为同口径、同变量有效分母的总体比例。'
    title = '不同天气类别的四等级构成'
    save(1, 'severity_composition', title, '比较四等级的完整构成。未知天气作为单独组显示。', weather_sev,
         stacked_chart(weather_sev, title, [(f'level{i}_p',f'{i} 级',c) for i,c in enumerate(['#A9BCC8',BLUE,ORANGE,PURPLE],1)],
                       '按各天气组的有效等级记录归一。完整构成比例及区间见配套数据。'))
    title = '不同天气类别的高影响等级占比'
    save(2, 'severity_weather', title, '高影响包括三级和四级。', weather_sev,
         rate_chart(weather_sev, title, 'high', '三级与四级占比', note))
    for i, field in enumerate(('visibility_km','precipitation_mm','wind_speed_kmh','temperature_c'), 3):
        title = f'{FIELD_AX[field]}与高影响等级占比'
        data = sev[(sev.field == field) & (sev.stratum == '全部')]
        save(i, 'severity_'+field, title, '逐变量有效分母。降水量和风速将零值单独成组。', data,
             rate_chart(data, title, 'high', '三级与四级占比', note))
    data = sev[(sev.field == 'weather_condition') & sev.stratum.isin(SOURCE_NAMES[:3])]
    save(7, 'severity_by_source', '分来源比较天气类别与高影响等级', '各源独立计算天气构成与总体基准。', data, source_chart(data))
    data = sev[(sev.field == 'weather_condition') & (sev.stratum == 'Source1 仅二/四级')]
    title = 'Source1 二级与四级记录中的四级占比'
    save(8, 'severity_source1_grade4', title, '分母限 Source1 二级与四级记录之和。', data,
         rate_chart(data, title, 'level4', '四级占比（四级 / 二级与四级）', note))
    save(9, 'duration_box', '不同天气类别的记录起止间隔',
         '箱体为四分位距，须为 1.5 倍四分位距内的实测端点，组内最大值显示为菱形；其余须外点计数见表。', weather_dur, duration_box(weather_dur))
    title = '不同天气类别的短、中、长时构成'
    save(10, 'duration_composition', title, '短时 [0,60]、中时 (60,120]、长时 (120,1440] 分钟。', weather_dur,
         stacked_chart(weather_dur, title, [('short_p','短时',BLUE),('middle_p','中时','#729CA3'),('long_p','长时',ORANGE)],
                       '分母为各天气组起止间隔在 0–1440 分钟的记录。'))
    data = dur[(dur.field == 'visibility_km') & (dur.stratum == '全部')]
    save(11, 'duration_visibility_iqr', '能见度分组与记录间隔中位数', '四分位区间描述组内离散程度。', data, duration_iqr(data))
    for i, field in enumerate(('precipitation_mm','wind_speed_kmh','temperature_c'), 12):
        title = f'{FIELD_AX[field]}与长时记录占比'
        data = dur[(dur.field == field) & (dur.stratum == '全部')]
        save(i, 'duration_'+field, title, '长时为超过 120 分钟至 1440 分钟。', data,
             rate_chart(data, title, 'long', '长时记录占比', note))
    data = pd.read_csv(tables/'duration_ecdf.csv')
    save(15, 'duration_ecdf', '不同天气类别的记录间隔累积分布', '完整覆盖 0–1440 分钟，保留整时长堆积。', data, ecdf(data))
    data = pd.read_csv(tables/'visibility_duration_joint.csv')
    save(16, 'duration_visibility_joint', '能见度与记录起止间隔的联合分布', '每行以同一能见度区间的有效时长记录为分母。图内数字为四舍五入后的百分数。', data, joint_heatmap(data))
    contrasts = ['降雨 vs 晴朗','降雪 vs 晴朗','能见度≤3 vs >10 km','降水量>0 vs 0 mm','风速>30 vs ≤15 km/h']
    effects = pd.read_csv(tables/'stratified_contrasts.csv')
    data = effects[effects.outcome.isin(['high','long']) & effects.contrast.isin(contrasts) &
                   effects['subset'].eq('合并') & effects.adjustment.eq('来源×州×年月×6小时时段')]
    save(17, 'adjusted_effects', '气象关联在分层标准化前后的变化', '比较在同一支持样本中，控制来源、州、年月和时段前后的比例差。', data, adjusted_chart(data, contrasts))
    (out/'图表索引.md').write_text('\n'.join(index)+'\n', encoding='utf-8')
