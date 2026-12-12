from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import PercentFormatter

from .common import OUT, TABLES


BLUE, ORANGE, GRAY, GREEN = "#235789", "#cc7340", "#697586", "#32795a"
COLORS = [BLUE, ORANGE, GRAY, GREEN]
METHOD = {"model": "候选模型", "baseline": "重训基线", "historical": "历史时空比例",
          "majority": "训练多数类", "random": "随机基线", "history": "历史时空比例",
          "FIFO": "先到先核实"}
TASK = {"severity": "等级", "duration": "时长", "four": "四等级"}
NAMES = {"tree": "浅层LightGBM", "logistic": "逻辑回归", "history": "历史5与20公里",
         "history20": "历史20公里", "no_facilities": "去设施", "no_road": "去道路类别",
         "no_weather": "去天气", "weighted": "四级加权", "time_geo": "时间与地理", "time": "仅时间",
         "geo": "仅地理", "known_source": "含已知来源", "catboost_portable": "轻量CatBoost",
         "ordinal": "累积有序分类", "quantiles": "分位数回归分档"}


def font_setup():
    windows = Path(r"C:\Windows\Fonts\msyh.ttc")
    if windows.exists():
        font_manager.fontManager.addfont(str(windows))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=windows).get_name()
    else:
        plt.rcParams["font.family"] = ["Noto Sans CJK SC", "Microsoft YaHei", "sans-serif"]
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False,
                         "font.size": 10, "savefig.dpi": 160})


def save(fig, name):
    directory = OUT / "figures"
    directory.mkdir(exist_ok=True)
    fig.savefig(directory / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def panel(title, widths=(1, 1)):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.25), layout="constrained", width_ratios=widths)
    fig.suptitle(title, fontweight="bold", fontsize=15)
    return fig, axes


def render(evidence, states, matrix):
    font_setup()
    values = pd.read_csv(TABLES / "all_candidate_metrics.csv")
    dev = values[(values.method == "model") & (values.scope.isin(["severity", "duration"])) & (values.fold != "confirmation")]
    metrics = {"severity": ("top10_coverage", "前10%四级覆盖率"), "duration": ("macro_f1", "Macro-F1")}
    fig, axes = panel("两项预测研究的实验路线")
    for (task, info), ax in zip(states.items(), axes, strict=True):
        rs = info["rounds"]
        ticks = list(range(1, len(rs)+1))
        ax.plot(ticks, [1]*len(rs), "o-", color=BLUE)
        for i, r in zip(ticks, rs, strict=True):
            text = r["hypothesis"]
            ax.annotate(f"第{i}轮\n{text[:11]}\n{text[11:22]}",
                        (i, 1), xytext=(0, 10 if i % 2 else -48), textcoords="offset points", ha="center")
        ax.set(xlim=(.5, len(rs)+.5), ylim=(0, 2), title=TASK[task], yticks=[], xticks=[])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
    save(fig, "01_实验路线")
    fig, axes = panel("每轮开发窗上的候选与指标")
    for (task, (metric, label)), ax in zip(metrics.items(), axes, strict=True):
        sub = dev[dev.task == task]
        for fold, rows in sub.groupby("fold"):
            center = rows.groupby("round")[metric].median()
            ax.plot(center.index, center.values, "o-", label=fold)
        ax.set(xlabel="研究轮次", ylabel=label, title=TASK[task])
        ax.legend(frameon=False)
    save(fig, "02_轮次指标")
    fig, axes = panel("嵌套训练样本规模与2021年第三季度表现")
    baseline_by_task = {"severity": "tree", "duration": "tree"}
    for (task, (metric, label)), ax in zip(metrics.items(), axes, strict=True):
        sub = dev[(dev.task == task) & (dev.fold == "2021Q3")]
        sub = sub[sub.candidate.str.startswith("size_") | (sub.candidate == baseline_by_task[task])].sort_values("train_n")
        ax.plot(sub.train_n, sub[metric], "o-", color=BLUE)
        ax.set(xlabel="实际训练样本数", ylabel=label, title=TASK[task])
    save(fig, "03_学习曲线")
    fig, axes = panel("训练与时间外评价差距")
    for (task, (metric, label)), ax in zip(metrics.items(), axes, strict=True):
        from .analysis import load_result
        refs = [load_result(exp) for exp in states[task]["best"]]
        def get(m):
            return m["top10"]["coverage"] if metric == "top10_coverage" else m["macro_f1"]
        ax.plot([r["fold"] for r in refs], [get(r["train_metrics"]) for r in refs], "o-", label="训练")
        ax.plot([r["fold"] for r in refs], [get(r["periods"][r["fold"]]["model"]) for r in refs], "o-", label="时间外评价")
        ax.set(xlabel="开发季度", ylabel=label, title=TASK[task])
        ax.legend(frameon=False)
    save(fig, "04_训练与时间外差距")
    fig, axes = panel("主要候选的开发窗中位数")
    for (task, (metric, label)), ax in zip(metrics.items(), axes, strict=True):
        rows = dev[(dev.task == task) & ~dev.candidate.str.startswith("size_")].groupby("candidate")[metric].median()
        rows = rows.sort_values().tail(9)
        ax.barh([NAMES.get(x, x) for x in rows.index], rows, color=BLUE)
        ax.set(xlabel=label, title=TASK[task])
    save(fig, "05_候选模型")
    fig, axes = panel("2023年第一季度的混淆矩阵")
    for (task, trials), ax in zip(((k, evidence[k]) for k in ("severity", "duration")), axes, strict=True):
        m = np.array(trials[-1]["model"]["confusion"])
        image = ax.imshow(m, cmap="Blues")
        labels = ["二级", "四级"] if task == "severity" else ["短时", "中时", "长时"]
        ax.set(xticks=range(len(m)), yticks=range(len(m)), xticklabels=labels, yticklabels=labels,
               title=TASK[task], xlabel="预测类别", ylabel="真实类别")
        for (i, j), n in np.ndenumerate(m):
            ax.text(j, i, f"{n:,}", ha="center", va="center",
                    color="white" if n > m.max()/2 else "#152238", fontsize=10)
    save(fig, "06_混淆矩阵")
    fig, axes = panel("2023年第一季度的精确率与召回率")
    for task, ax in zip(("severity", "duration"), axes, strict=True):
        pr = pd.read_csv(TABLES / f"{task}_pr_curve.csv")
        pr = pr[pr.period == "2023Q1"]
        for color, (name, df) in zip(COLORS, pr.groupby("method"), strict=False):
            ax.plot(df.recall, df.precision, label=METHOD[name], c=color)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="召回率", ylabel="精确率", title=TASK[task])
        ax.legend(frameon=False)
    save(fig, "07_PR曲线")
    fig, axes = panel("2023年第一季度的核实预算、四级覆盖率与提升倍数")
    cov = pd.read_csv(TABLES / "severity_coverage_curve.csv")
    cov = cov[cov.period == "2023Q1"]
    for name, d in cov.groupby("method"):
        axes[0].plot(d.fraction, d.coverage, "o-", label=METHOD[name])
        axes[1].plot(d.fraction, d.lift, "o-", label=METHOD[name])
    axes[0].plot([0, 1], [0, 1], ":", c=GRAY, label="随机期望")
    axes[1].axhline(1, linestyle=":", c=GRAY, label="随机期望")
    for ax, label in zip(axes, ("四级覆盖率", "提升倍数"), strict=True):
        ax.set(xlabel="核实预算占比", ylabel=label)
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.legend(frameon=False)
    save(fig, "08_预算覆盖与提升")
    fig, axes = panel("锁定候选的分季度稳定性")
    for (task, (metric, label)), ax in zip(metrics.items(), axes, strict=True):
        from .analysis import load_result
        refs = [load_result(exp) for exp in states[task]["best"]]
        def get(m):
            return m["top10"]["coverage"] if metric == "top10_coverage" else m["macro_f1"]
        ax.plot([r["fold"] for r in refs], [get(r["periods"][r["fold"]]["model"]) for r in refs], "o-", label="开发窗")
        for method, color in (("model", BLUE), ("historical", GREEN), ("baseline", ORANGE)):
            ax.plot([r["period"] for r in evidence[task]], [get(r[method]) for r in evidence[task]], "s--",
                    c=color, label="确认窗"+METHOD[method])
        ax.set(ylabel=label, title=TASK[task])
        ax.legend(frameon=False, fontsize=8)
    save(fig, "09_跨季度稳定性")
    fig, axes = panel("去掉单组字段后的开发窗指标变化")
    for (task, (metric, label)), ax in zip(metrics.items(), axes, strict=True):
        d = dev[dev.task == task].pivot_table(index="fold", columns="candidate", values=metric)
        names = [n for n in ("no_facilities", "no_road", "no_weather") if n in d.columns]
        if not names:
            names = [n for n in ("time", "geo", "time_geo") if n in d.columns]
        delta = (d[names].subtract(d["tree"], axis=0)).mean()
        ax.bar([NAMES[n] for n in names], delta, color=[GREEN if x > 0 else ORANGE for x in delta])
        ax.axhline(0, color=GRAY, lw=.8)
        ax.set(ylabel=f"{label}变化", title=TASK[task])
    save(fig, "10_关键特征消融")
    fig, axes = panel("典型误报与时长边界错误")
    err = pd.read_csv(TABLES / "severity_errors.csv")
    for typ, name in (("false_positive", "真实二级"), ("false_negative", "真实四级")):
        subset = err[err.kind == typ]
        axes[0].scatter(range(len(subset)), subset.target_score, label=name, s=13)
    axes[0].set(xlabel="同类错误样本序号", ylabel="四级评分", title="每季度两端极值各20条")
    axes[0].legend(frameon=False)
    err = pd.read_csv(TABLES / "duration_boundary_and_extreme_errors.csv")
    subset = err[err.dimension == "distance_to_boundary"].copy()
    mp = {"at": "恰在边界", "within_1": "相差≤1分钟", "within_5": "相差1–5分钟", "above_5": "相差>5分钟"}
    for title, d in subset.groupby("period"):
        x = d.set_index("value").reindex(mp)
        axes[1].plot(list(mp.values()), x.error_rate, "o-", label=title)
    axes[1].set(ylabel="误分类比例", title="按距离60或120分钟的最近边界分组")
    axes[1].legend(frameon=False)
    save(fig, "11_典型错误")
    fig, axes = panel("时长三分类的极端错误")
    for (period, df), ax in zip(err[err.dimension == "source"].groupby("period"), axes, strict=True):
        codes = df.value.astype(str)
        places = np.arange(len(codes))
        ax.bar(places-.17, df.long_to_short, .34, label="长→短", color=ORANGE)
        ax.bar(places+.17, df.short_to_long, .34, label="短→长", color=BLUE)
        ax.set(xticks=places, xticklabels=[f"来源{x}" for x in codes], ylabel="真实类别内的错误比例", title=period)
        ax.legend(frameon=False)
    save(fig, "12_极端时长错误")
    fig, axes = panel("核实队列模拟与时长预测基线对照")
    q = pd.read_csv(TABLES / "queue_replay.csv")
    q = q[(q.period == "2023Q1") & (q.service_minutes == 15)]
    axes[0].bar([METHOD[v] for v in q.policy], q.grade4_timely_share, color=COLORS)
    axes[0].set(title="四级30分钟内核实", ylabel="四级报告比例")
    row = evidence["duration"][-1]
    order = ("model", "historical", "majority", "random")
    axes[1].bar([METHOD[k] for k in order], [row[k]["macro_f1"] for k in order], color=COLORS)
    axes[1].set(title="2023年第一季度时长", ylabel="Macro-F1")
    save(fig, "13_应用价值与基线")
    fig, ax = plt.subplots(figsize=(12, 5.4), layout="constrained")
    ax.axis("off")
    ax.set_title("最终验收与交付范围", fontsize=15, fontweight="bold")
    table = ax.table(cellText=[[r["模型或任务"], r["指标验收"], r["交付等级"], r["交付建议"]] for r in matrix],
                     colLabels=["模型或任务", "指标验收", "交付等级", "交付建议"], loc="center",
                     cellLoc="left", colLoc="left", colWidths=[.22, .12, .12, .54])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.55)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d5dce5")
        cell.set_facecolor("#e3eef7" if r == 0 else "#f4f7fa" if r % 2 == 0 else "white")
    save(fig, "14_最终验收")
