"""Render report-ready Chinese-language figures from audited outputs."""
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from summarize import csv, load, REPORT

FIG = REPORT / "figures"
PAL = ["#3e5269", "#008a88", "#3474b7", "#cc6a37", "#8866a5", "#6f7c47"]
FIG_LABELS = dict(zip(["A_clean", "B_weather", "C_severity", "D_duration", "E_logistic_actual", "F_utc_proxy"],
                      ["清洗后全部", "事前天气窗口", "公共等级", "公共时长", "最新等级模型已核成员", "时长 UTC 敏感性队列"]))
BG, INK, MUTED = "#fbfcfe", "#182a3d", "#4c5b6a"


def settings():
    font_path = Path(os.environ.get("AUDIT_CJK_FONT", "C:/Windows/Fonts/msyh.ttc"))
    if font_path.is_file():
        font_manager.fontManager.addfont(font_path)
        family = font_manager.FontProperties(fname=font_path).get_name()
    else:
        available = {f.name for f in font_manager.fontManager.ttflist}
        family = next((f for f in ["Noto Sans CJK SC", "Source Han Sans SC", "Microsoft YaHei"] if f in available), None)
        if family is None:
            raise RuntimeError("Install a Chinese font or set AUDIT_CJK_FONT")
    plt.rcParams.update({"font.family": family, "axes.unicode_minus": False, "text.color": INK,
                         "axes.labelcolor": INK, "axes.titleweight": "bold", "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c4d0dd", "axes.facecolor": BG,
                         "figure.facecolor": BG, "savefig.facecolor": BG, "grid.color": "#dce4ed",
                         "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", pad_inches=.28)
    plt.close(fig)


def title(ax, main, sub):
    ax.set_title(main, loc="left", fontsize=17, pad=32)
    ax.text(0, 1.022, sub, transform=ax.transAxes, fontsize=9, color=MUTED)


def node(ax, x, y, label, n, color):
    ax.text(x, y, f"{label}\n{n:,} 条", ha="center", va="center", fontsize=11, color=INK,
            bbox=dict(boxstyle="round,pad=.65", fc=BG, ec=color, lw=1.8))


def arrow(ax, x1, y1, x2, y2, label="", dx=0, dy=0):
    ax.annotate("", xy=(x2,y2), xytext=(x1,y1), arrowprops=dict(arrowstyle="-|>", color="#8195a8", lw=1.3))
    ax.text((x1+x2)/2+dx, (y1+y2)/2+dy, label, va="center", ha="center", fontsize=8, color=MUTED)


def flow(pub, raw):
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.set_axis_off()
    title(ax, "原始事故记录如何进入两项模型", "全量重放及归档计数；时长严格分支的上游成员仍待补齐")
    node(ax, .5, .91, "原始 CSV", raw, PAL[0])
    node(ax, .26, .72, "公共基础清洗表", pub["A_clean"], PAL[0])
    node(ax, .26, .53, "天气在事故前 0–30 分钟", pub["B_weather"], PAL[1])
    node(ax, .26, .36, "七项天气最多缺一项", pub["shared_weather_complete_enough"], PAL[1])
    node(ax, .12, .15, "公共等级表", pub["C_severity"], PAL[2])
    node(ax, .40, .15, "公共时长表", pub["D_duration"], PAL[3])
    arrow(ax,.46,.865,.29,.77,"同点同秒去重",dx=-.09)
    arrow(ax,.26,.665,.26,.58,f"天气时间排除 {pub['A_clean']-pub['B_weather']:,}",dx=.14)
    arrow(ax,.26,.48,.26,.41,f"缺失排除 {pub['weather_multimissing_net']:,}",dx=.13)
    arrow(ax,.24,.31,.13,.20,"等级有效",dx=-.04)
    arrow(ax,.28,.31,.40,.20,"时长有界",dx=.055)
    ax.text(.12,.035,"B_raw 测试 838,957\n逻辑回归训练 430,863",ha="center", fontsize=9, color=MUTED)
    ax.text(.40,.035,"名义公共测试 833,908",ha="center", fontsize=9, color=MUTED)
    ax.text(.79,.73,"独立的严格 UTC 重建\n原分区生成产物待补",ha="center",va="center", fontsize=11,
            bbox=dict(boxstyle="round,pad=.65", fc="#f5eee7", ec=PAL[3]))
    arrow(ax,.55,.865,.75,.78)
    arrow(ax,.79,.66,.79,.59)
    node(ax,.79,.52,"CatBoost 训练抽样",500000,PAL[3])
    node(ax,.79,.35,"早停 / 2021H1",308853,PAL[3])
    node(ax,.79,.21,"选型 / 2021H2",357188,PAL[3])
    node(ax,.79,.07,"CatBoost 历史测试",834416,PAL[3])
    save(fig, "01_样本流转")


def retention(pub, raw):
    fig, ax = plt.subplots(figsize=(10,4))
    levels = ["原始文件", "基础清洗", "通过时间窗口", "天气完整性", "等级建模表", "时长建模表"]
    numbers = [raw,*[pub[n] for n in ["A_clean","B_weather","shared_weather_complete_enough","C_severity","D_duration"]]]
    title(ax, "公共流程各阶段保留率", f"全部百分比以原始 {raw:,} 条为分母，末两项从共同天气母集分别生成")
    yy = np.arange(len(numbers))
    ax.barh(yy,np.array(numbers)/raw,color=[PAL[0],PAL[0],PAL[1],PAL[1],PAL[2],PAL[3]],height=.58)
    ax.set_yticks(yy,levels)
    ax.invert_yaxis()
    for at, n in zip(yy,numbers):
        ax.text(n/raw+.014,at,f"{n:,}  /  {n/raw:.2%}",va="center",fontsize=9)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0,1.24)
    save(fig, "02_各阶段样本保留率")


def targets(pub):
    fig, ax = plt.subplots(figsize=(11,4.1))
    ax.set_axis_off()
    title(ax,"公共两张建模表的成员构成","按重放后的稳定事故键核验，两个分支共用 45 个字段")
    node(ax,.49,.78,"公共等级表",pub["C_severity"],PAL[2])
    node(ax,.23,.47,"两表交集，也是时长全表",pub["both"],PAL[1])
    node(ax,.73,.47,"仅等级表，时长超过 24 小时",pub["severity_only"],PAL[3])
    arrow(ax,.46,.70,.27,.56)
    arrow(ax,.52,.70,.69,.56)
    ax.text(.23,.19,"仅时长表 0 条",fontsize=11,ha="center")
    ax.text(.73,.19,"公共 train / val / test 独有数量\n3,977 / 3,824 / 5,061",fontsize=10,ha="center", color=MUTED)
    save(fig,"03_等级和时长公共表差异")


def source(effect):
    f = effect.loc[effect.dimension.eq("source")].sort_values("level")
    fig, ax = plt.subplots(figsize=(9,5))
    use = list(FIG_LABELS)[:3]
    title(ax, "天气筛选前后事故来源占比", "分母为相应队列；横轴匿名来源身份需由原提供方确认")
    xx = np.arange(len(f))
    for i,k in enumerate(use):
        vals = f[k+"_composition"]
        bars = ax.bar(xx+(i-1)*.24,vals,width=.23,color=PAL[i],label=f"{FIG_LABELS[k]} · {f[k].sum():,} 条")
        ax.bar_label(bars,labels=[f"{n:.1%}" for n in vals],padding=3,fontsize=8)
    ax.set_xticks(xx,f.level)
    ax.set_ylim(0,.81)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper right",fontsize=8)
    ax.grid(axis="y",alpha=.65)
    save(fig,"04_各来源天气筛选前后占比")


def year(effect):
    f = effect.loc[effect.dimension.eq("year")].sort_values("level")
    fig,ax=plt.subplots(figsize=(11,4.7))
    title(ax,"分年份的样本保留率","每年清洗样本为分母，2023 仅含原始提取的第一季度")
    xx = np.arange(len(f))
    for j,key in enumerate(list(FIG_LABELS)[1:4],1):
        ax.plot(xx,f[key+"_retained_from_A"],marker=["o","s","D"][j-1],ms=5,lw=1.3,color=PAL[j],
                label=f"{FIG_LABELS[key]} · {f[key].sum():,} 条")
    ax.set_xticks(xx,[f"{y}\n{n:,}" for y,n in zip(f.level,f.A_clean)],fontsize=9)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel("年内保留率")
    ax.grid(axis="y")
    ax.legend(ncol=3,loc="upper center",bbox_to_anchor=(.5,-.16),fontsize=8)
    save(fig,"05_分年份保留率")


def state(effect):
    f = effect.loc[effect.dimension.eq("state")].sort_values("C_severity_retained_from_A")
    fig,ax = plt.subplots(figsize=(10,12))
    title(ax, "分州的样本保留率", f"分母为州内清洗事故；等级表 {f.C_severity.sum():,} 条、时长表 {f.D_duration.sum():,} 条")
    y = np.arange(len(f))
    ax.barh(y,f.C_severity_retained_from_A,height=.64,color=PAL[2],label="等级保留率")
    ax.scatter(f.D_duration_retained_from_A,y,c="#f9c178",s=14,label="时长保留率",zorder=3)
    ax.set_yticks(y,[f"{s}  ·  {n:,}" for s,n in zip(f.level,f.A_clean)],fontsize=7.8)
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0,.73)
    ax.set_xlabel("州内保留率")
    ax.grid(axis="x",alpha=.6)
    ax.legend(loc="lower right")
    save(fig,"06_分州保留率")


def severity(effect):
    f = effect.loc[effect.dimension.eq("severity")].sort_values("level")
    fig,ax=plt.subplots(figsize=(10,4.5))
    title(ax,"筛选前后等级构成变化","US-Accidents 的历史报告等级；最末队列按定义只包含 Source1 的 2、4 级")
    left = np.zeros(5)
    keys = list(FIG_LABELS)[:5]
    colors = ["#aabbd0","#4b78b2","#1a8e89","#cd7043"]
    for color, (_,r) in zip(colors, f.iterrows()):
        vals = [r[k+"_composition"] for k in keys]
        ax.barh(np.arange(5),vals,left=left,color=color,height=.63,label=f"{r.level} 级")
        for y,(l,v) in enumerate(zip(left,vals)):
            if v>.06:
                ax.text(l+v/2,y,f"{v:.1%}",color="white",ha="center",va="center",fontsize=8)
        left += vals
    ax.set_yticks(np.arange(5), [f"{FIG_LABELS[k]} · {f[k].sum():,}" for k in keys])
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(ncol=4,loc="lower center",bbox_to_anchor=(.5,-.22))
    save(fig,"07_筛选前后等级构成")


def duration():
    f = csv("duration_histogram.csv")
    fig,(ax,tail) = plt.subplots(1,2,figsize=(12,4.5),gridspec_kw={"width_ratios": [2.3,1]})
    title(ax,"筛选前后起止记录间隔分布","左图仅限 0–24 小时且显示前 6 小时，比例分母为各组的 0–24 小时样本")
    for k in ("A_clean","B_weather","D_duration","E_logistic_actual"):
        g = f.loc[f.cohort.eq(k)].sort_values("lo")
        color = PAL[list(FIG_LABELS).index(k)]
        show = g.hi.le(360)
        y = (g.n/g.n.sum()).where(g.n.gt(0))
        ax.step(g.loc[show,"lo"]+2.5,y[show],where="mid",color=color,label=f"{FIG_LABELS[k]} · {g.n.sum():,}")
    ax.set_ylabel("每 5 分钟箱所占比例")
    ax.set_xlabel("记录间隔（分钟）")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    ax.grid(axis="y",alpha=.65)
    ax.legend(fontsize=8)
    caps = csv("duration_upper_limits.csv")
    caps = caps.loc[caps.status.eq("above") & caps.limit_minutes.isin([1440,2880,4320,10080,43200])]
    for key,label,col in [("clean","清洗后",PAL[0]),("public_weather_eligible","公共天气合格",PAL[1])]:
        a=caps.loc[caps.cohort.eq(key)].sort_values("limit_minutes")
        tail.plot(range(len(a)),a.n,"o-",color=col,label=label)
        for i,n in enumerate(a.n):
            if i in (0,3):
                tail.annotate(f"{n:,}",(i,n),textcoords="offset points",xytext=(0,6 if key=="clean" else -14),ha="center",fontsize=8)
    tail.set_xticks(np.arange(5),["1天","2天","3天","7天","30天"])
    tail.set_yscale("log")
    tail.set_ylabel("超过相应上限的记录数")
    tail.legend(fontsize=8)
    tail.grid(axis="y",alpha=.65)
    save(fig,"08_筛选前后记录间隔分布")


def boundaries():
    f = csv("crossing_summary.csv")
    x = f.loc[f.cohort.eq("clean")]
    total = int(x.n.sum())
    moved = int(x.loc[x.original_split.ne(x.public_split),"n"].sum())
    fig,ax=plt.subplots(figsize=(11,4.5))
    title(ax,"公共划分如何处理跨截止事故",f"判断为 start < 截止 ≤ end；共标记 {total:,} 条，实际更改名义 split {moved:,} 条")
    ax.set_xlim(0,10)
    ax.set_ylim(0,1)
    ax.set_axis_off()
    for a,b,txt,color in [(0,3.65,"原 train  ·  2020 及以前","#dbe5ee"),(3.65,6.4,"原 val  ·  2021","#dff0ec"),
                         (6.4,10,"原 test  ·  2022–2023Q1","#f0e7df")]:
        ax.axvspan(a,b,ymin=.66,ymax=.81,color=color)
        ax.text((a+b)/2,.74,txt,ha="center",va="center")
    for a,label in [(3.65,"2021-01-01"),(6.4,"2022-01-01")]:
        ax.vlines(a,.13,.83,color="#8195a8",linestyle="--")
        ax.text(a,.87,label,ha="center",fontsize=9)
    for a,b,y,label,color in [(1.2,4.95,.50,"跨 2021 · 仍为 train",PAL[0]),
                              (4.32,8.07,.36,"2021 开始、跨 2022 · val 改 train",PAL[1]),
                              (1.2,8.07,.22,"跨两个截止点 · 仍为 train",PAL[3])]:
        ax.hlines(y,a,b,color=color,lw=2)
        ax.scatter([a,b],[y,y],color=color,s=20)
        ax.text(9.92,y,label,ha="right",va="center",fontsize=8,
                bbox=dict(fc=BG,ec="none",pad=1))
    ax.text(.1,.06,"线段示意代码判断；起止时间及样本 ID 见 boundary_rows.csv。",fontsize=9,color=MUTED)
    save(fig,"09_跨时间边界处理示意")


def main():
    FIG.mkdir(exist_ok=True)
    settings()
    P = load("public_replay.json")["counts"]
    raw = load("raw_replay.json")["rows_raw"]
    f = pd.read_csv(REPORT / "tables/cohort_selection_effects.csv", dtype={"level":"string"})
    flow(P,raw)
    retention(P,raw)
    targets(P)
    source(f)
    year(f)
    state(f)
    severity(f)
    duration()
    boundaries()
    print("nine Chinese audit figures complete",flush=True)


if __name__ == "__main__":
    main()
