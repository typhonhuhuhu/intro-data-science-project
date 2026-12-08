# -*- coding: utf-8 -*-
"""
美国交通事故数据 —— 时间维度统计分析与可视化

输入: Data_Preparation/03_Cleaned_Data.csv  (约 2.5GB / 718 万行)
输出: 时间分析输出/
        figures/   10 张 PNG 图表
        tables/    各维度统计表 CSV（可直接用 WPS 打开）
        时间统计分析结果.xlsx   (多工作表汇总)
        时间分析摘要.txt         (关键结论文字版)

运行方式:
    python 时间统计分析.py

依赖:
    pip install pandas numpy matplotlib openpyxl   # scipy 可选，用于显著性检验
"""

import os
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

# -------------------------- 路径与全局配置 --------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "Data_Preparation", "03_Cleaned_Data.csv")
OUTPUT_DIR = os.path.join(HERE, "时间分析输出")
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLE_DIR = os.path.join(OUTPUT_DIR, "tables")
for d in (OUTPUT_DIR, FIG_DIR, TABLE_DIR):
    os.makedirs(d, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei"]  # 中文显示
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 150
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.3
plt.rcParams["grid.linestyle"] = "--"

C_BLUE = "#2b6cb0"
C_ORANGE = "#dd6b20"
C_RED = "#c53030"
C_GRAY = "#718096"
C_GREEN = "#2f855a"

WEEKDAY_NAMES = ["周一", "周二", "周三", "周四", "周五", "周六", "周日"]
TIME_SLOT_BINS = [-1, 5, 9, 15, 19, 23]
TIME_SLOT_LABELS = ["凌晨(0-5时)", "早高峰(6-9时)", "日间平峰(10-15时)", "晚高峰(16-19时)", "夜间(20-23时)"]


def fmt_wan(x, _pos=None):
    """把大数格式化为「万」单位，便于坐标轴阅读。"""
    return f"{x / 10000:.0f}万" if x >= 10000 else f"{x:.0f}"


def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  已保存图表: {name}")


def save_table(df, name):
    df.to_csv(os.path.join(TABLE_DIR, f"{name}.csv"), index=False, encoding="utf-8-sig")


# -------------------------- 1. 读取数据（只读时间分析所需列） --------------------------
print("步骤 1/6: 读取数据（仅加载时间分析相关列，约需 1~3 分钟）...")
usecols = ["start_time", "severity", "duration_min", "sunrise_sunset", "source"]
dtypes = {
    "severity": "Int8",
    "duration_min": "float32",
    "sunrise_sunset": "category",
    "source": "category",
}
df = pd.read_csv(DATA_PATH, usecols=usecols, dtype=dtypes, encoding="utf-8-sig")
df["start_time"] = pd.to_datetime(df["start_time"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
n_raw = len(df)
df = df.dropna(subset=["start_time"]).copy()
print(f"  读取完成: {n_raw:,} 行, 时间字段有效 {len(df):,} 行")

# -------------------------- 2. 派生时间字段 --------------------------
print("步骤 2/6: 构建时间派生字段...")
t = df["start_time"]
df["year"] = t.dt.year.astype("int16")
df["month"] = t.dt.month.astype("int8")
df["quarter"] = t.dt.quarter.astype("int8")
df["hour"] = t.dt.hour.astype("int8")
df["weekday"] = t.dt.day_of_week.astype("int8")
df["is_weekend"] = df["weekday"] >= 5
df["date"] = t.dt.normalize()
df["ym"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)
df["yq"] = df["year"].astype(str) + "-Q" + df["quarter"].astype(str)
df["time_slot"] = pd.cut(df["hour"], bins=TIME_SLOT_BINS, labels=TIME_SLOT_LABELS)
df["high_sev"] = df["severity"].astype("float64") >= 3  # 严重度 3、4 定义为高严重事故

start_day, end_day = df["date"].min(), df["date"].max()
total_days = (end_day - start_day).days + 1
n_days_obs = df["date"].nunique()  # 实际有记录的观测天数，用于各类“平均每天”折算
n = len(df)
overall_high_sev = df["high_sev"].mean() * 100
valid_dur = df["duration_min"].where(df["duration_min"] > 0)  # 处理时长仅对正值统计
print(f"  时间范围: {start_day.date()} ~ {end_day.date()}，跨度 {total_days:,} 天"
      f"（有数据 {n_days_obs:,} 天），日均 {n / n_days_obs:,.0f} 起")

# 各数据源的时间覆盖（Source1 / Source2 覆盖期不同，趋势解读需注意）
source_span = (
    df.groupby("source", observed=True)["start_time"]
    .agg(最早="min", 最晚="max", 事故数="size")
    .reset_index()
)


def agg_block(keys, name):
    """按给定时段键聚合：事故数、占比、高严重度占比、处理时长中位数。"""
    g = df.groupby(keys, observed=True)
    out = pd.DataFrame({
        "事故数": g.size(),
        "高严重度占比(%)": g["high_sev"].mean() * 100,
        "处理时长中位数(分钟)": g["duration_min"].median(),
    }).reset_index()
    out["占比(%)"] = out["事故数"] / n * 100
    out = out[[keys, "事故数", "占比(%)", "高严重度占比(%)", "处理时长中位数(分钟)"]].round(2)
    save_table(out, f"{name}统计")
    return out


# -------------------------- 3. 各时间维度统计 --------------------------
print("步骤 3/6: 计算各时间维度统计量...")
yearly = agg_block("year", "年度")
quarterly = agg_block("yq", "季度")
monthly = agg_block("ym", "月度")
hourly = agg_block("hour", "小时")
weekday_tab = agg_block("weekday", "星期")
slot_tab = agg_block("time_slot", "时段")
daynight = agg_block("sunrise_sunset", "昼夜")

# 时段事故强度 = 事故数 ÷ 时段小时数 ÷ 观测天数
hours_per_slot = {lab: int(b - a) for lab, a, b in
                  zip(TIME_SLOT_LABELS, TIME_SLOT_BINS[:-1], TIME_SLOT_BINS[1:])}
slot_tab.insert(2, "平均每天每小时事故数",
                (slot_tab["事故数"] / (slot_tab["time_slot"].map(hours_per_slot) * n_days_obs)).round(1))
save_table(slot_tab, "时段统计")

# 各数据源严重度口径差异（重要：口径不同，跨源不可直接比较）
sev_by_source = pd.crosstab(df["source"], df["severity"], normalize="index") * 100
sev_by_source.columns = [f"严重度{int(c)}" for c in sev_by_source.columns]
sev_by_source = sev_by_source.round(2).reset_index()
save_table(sev_by_source, "严重度_数据源差异")
high_by_source = df.groupby("source", observed=True)["high_sev"].mean() * 100

# 敏感性：分数据源的小时高严重度占比
hisev_hour_s1 = df[df["source"] == "Source1"].groupby("hour", observed=True)["high_sev"].mean() * 100
hisev_hour_s23 = df[df["source"] != "Source1"].groupby("hour", observed=True)["high_sev"].mean() * 100
hisev_hour_s1 = hisev_hour_s1.reindex(range(24))
hisev_hour_s23 = hisev_hour_s23.reindex(range(24))
sev_hour_src = pd.DataFrame({
    "hour": range(24),
    "Source1高严重度占比(%)": hisev_hour_s1.round(2).values,
    "Source2/3高严重度占比(%)": hisev_hour_s23.round(2).values,
})
save_table(sev_hour_src, "敏感性_分源小时严重度")

# 年 × 月交叉表
ym_pivot = (
    df.pivot_table(index="year", columns="month", values="high_sev",
                   aggfunc="size", fill_value=0)
    .reindex(columns=range(1, 13), fill_value=0)
)
ym_pivot.columns = [f"{m}月" for m in ym_pivot.columns]
ym_pivot = ym_pivot.reset_index().rename(columns={"year": "年份"})
save_table(ym_pivot, "年×月交叉")

# 小时 × 星期交叉表（计数）
hw_counts = (
    df.pivot_table(index="hour", columns="weekday", values="high_sev",
                   aggfunc="size", fill_value=0)
    .reindex(index=range(24), columns=range(7), fill_value=0)
)
hw_counts.columns = WEEKDAY_NAMES

# 每个「星期几」在数据中出现的天数，用于折算“平均每天”口径
weekday_ndays = df.loc[~df["is_weekend"], "date"].nunique()
weekend_ndays = df.loc[df["is_weekend"], "date"].nunique()
days_per_weekday = df.groupby("weekday", observed=True)["date"].nunique()
hw_daily = hw_counts.astype("float64")
for wd in range(7):
    # 每一列除以「该星期几」自己的天数；不能用全部工作日/周末天数
    hw_daily.iloc[:, wd] = hw_daily.iloc[:, wd] / days_per_weekday[wd]
hw_daily_out = hw_daily.round(2).reset_index().rename(columns={"hour": "小时"})
save_table(hw_daily_out, "小时×星期交叉_平均每天")

# 月度「数据源构成」：（Source1/Source2 覆盖期不同，画堆叠柱状图如实展示）
src_month = (
    df.pivot_table(index="ym", columns="source", values="high_sev",
                   aggfunc="size", fill_value=0)
    .sort_index()
)
save_table(src_month.reset_index().rename(columns={"ym": "月份"}), "月度_数据源构成")

# 各严重度月度构成占比
sev_by_month = (
    df.pivot_table(index="ym", columns="severity", values="high_sev",
                   aggfunc="size", fill_value=0)
    .sort_index()
)
sev_share = sev_by_month.div(sev_by_month.sum(axis=1), axis=0) * 100
save_table(sev_share.round(2).reset_index().rename(columns={"ym": "月份"}), "月度_严重度构成占比")

# 月度处理时长分位数
dur_by_month = df.groupby("ym", observed=True)["duration_min"].agg(
    中位数="median",
    P25=lambda s: s.quantile(0.25),
    P75=lambda s: s.quantile(0.75),
).round(1)
save_table(dur_by_month.reset_index().rename(columns={"ym": "月份"}), "月度_处理时长分位数")

# 数据集整体概要
overview = pd.DataFrame({
    "指标": [
        "数据行数", "时间范围", "覆盖天数", "日均事故数",
        "事故数最多的年份", "事故数最多的月份", "事故数最多的小时",
        "事故数最多的星期", "高严重度(3/4级)事故占比(%)",
        "处理时长中位数(分钟)", "处理时长P25(分钟)", "处理时长P75(分钟)",
    ],
    "取值": [
        f"{n:,}",
        f"{start_day.date()} ~ {end_day.date()}",
        f"{total_days:,}（有数据 {n_days_obs:,} 天）",
        f"{n / n_days_obs:,.0f}",
        f"{int(yearly.loc[yearly['事故数'].idxmax(), 'year'])} 年",
        f"{monthly.loc[monthly['事故数'].idxmax(), 'ym']}（{monthly['事故数'].max():,} 起）",
        f"{int(hourly.loc[hourly['事故数'].idxmax(), 'hour'])} 时（{hourly['事故数'].max():,} 起）",
        f"{WEEKDAY_NAMES[int(weekday_tab.loc[weekday_tab['事故数'].idxmax(), 'weekday'])]}",
        f"{overall_high_sev:.2f}",
        f"{valid_dur.median():.1f}",
        f"{valid_dur.quantile(0.25):.1f}",
        f"{valid_dur.quantile(0.75):.1f}",
    ],
})
save_table(overview, "总览")

# -------------------------- 4. 显著性检验（可选 scipy） --------------------------
print("步骤 4/6: 进行显著性检验...")
test_rows = []
try:
    from scipy.stats import chi2_contingency, kruskal

    def chi2_test(row_var, label):
        tab = pd.crosstab(df[row_var], df["high_sev"])
        chi2, p, dof, _ = chi2_contingency(tab)
        cramers_v = np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))
        test_rows.append({
            "检验": f"卡方独立性检验: {label} × 是否高严重度",
            "统计量": round(chi2, 2),
            "自由度": dof,
            "p值": f"{p:.3e}",
            "效应量Cramér's V": round(cramers_v, 4),
        })

    chi2_test("hour", "小时")
    chi2_test("weekday", "星期")
    chi2_test("is_weekend", "是否周末")

    groups = [g["duration_min"].dropna().values
              for _, g in df.groupby("severity", observed=True)]
    h_stat, p_kw = kruskal(*groups)
    test_rows.append({
        "检验": "Kruskal-Wallis 检验: 不同严重度的事故处理时长",
        "统计量": round(float(h_stat), 2),
        "自由度": len(groups) - 1,
        "p值": f"{p_kw:.3e}",
        "效应量Cramér's V": "—",
    })
    tests = pd.DataFrame(test_rows)
    save_table(tests, "显著性检验")
    print("  scipy 可用，已完成 4 项检验（样本量极大，p 值仅供参考，重点看效应量 Cramér's V）")
except ImportError:
    tests = pd.DataFrame([{"提示": "未安装 scipy，已跳过显著性检验；可运行 pip install scipy 后重跑"}])
    save_table(tests, "显著性检验")
    print("  未安装 scipy，已跳过检验")

# -------------------------- 5. 可视化 --------------------------
print("步骤 5/6: 绘制图表...")

# 图1 月度事故趋势（按数据源堆叠 + 3 月滚动均值）
fig, ax = plt.subplots(figsize=(14, 5.5))
x = np.arange(len(src_month))
src_colors = {"Source1": "#4299e1", "Source2": "#f6ad55", "Source3": "#68d391", "Source4": "#b794f4"}
colors = [src_colors.get(str(c), "#a0aec0") for c in src_month.columns]
bottom = np.zeros(len(src_month))
for i, col in enumerate(src_month.columns):
    ax.bar(x, src_month[col].values, bottom=bottom, label=str(col),
           color=colors[i], width=0.8)
    bottom += src_month[col].values
total_month = src_month.sum(axis=1)
ax.plot(x, total_month.rolling(3, center=True).mean().values,
        color=C_RED, linewidth=2, label="3个月滚动平均")
dip_idx = [i for i, ym in enumerate(src_month.index) if ym in ("2020-07", "2020-08")]
if dip_idx:
    di = int(np.mean(dip_idx))
    ax.annotate("2020-07~08\nSource1 数据缺失",
                xy=(di, total_month.iloc[di]), xytext=(di, total_month.max() * 0.85),
                ha="center", fontsize=8, color=C_GRAY,
                arrowprops=dict(arrowstyle="->", color=C_GRAY, lw=1))
ax.set_xticks(x[::3])
ax.set_xticklabels(src_month.index[::3], rotation=45, ha="right")
ax.yaxis.set_major_formatter(FuncFormatter(fmt_wan))
ax.set_xlabel("月份")
ax.set_ylabel("事故数")
ax.set_title("图1  月度事故数量趋势（按数据源堆叠；数据源覆盖期不同，2023-03 为不完整月）")
ax.legend(frameon=False, ncol=3, loc="upper left")
save_fig(fig, "01_月度事故趋势.png")

# 图2 年 × 月热力图
fig, ax = plt.subplots(figsize=(11, 4.8))
mat = ym_pivot.set_index("年份").values / 1000  # 千起
im = ax.imshow(mat, aspect="auto", cmap="YlOrRd")
ax.set_xticks(range(12))
ax.set_xticklabels([f"{m}月" for m in range(1, 13)])
ax.set_yticks(range(len(ym_pivot)))
ax.set_yticklabels(ym_pivot["年份"])
for i in range(mat.shape[0]):
    for j in range(mat.shape[1]):
        v = mat[i, j]
        if v > 0:
            ax.text(j, i, f"{v:.1f}", ha="center", va="center",
                    fontsize=7.5, color="white" if v > mat.max() * 0.6 else "black")
ax.set_title("图2  年×月事故数量热力图（单位：千起；空白为该月无数据）")
ax.grid(False)
fig.colorbar(im, ax=ax, label="事故数（千起）", shrink=0.85)
save_fig(fig, "02_年×月事故热力图.png")

# 图3 24 小时事故分布（工作日 vs 周末，折算为平均每天）
hour_wd = df[~df["is_weekend"]].groupby("hour", observed=True).size().reindex(range(24), fill_value=0) / weekday_ndays
hour_we = df[df["is_weekend"]].groupby("hour", observed=True).size().reindex(range(24), fill_value=0) / weekend_ndays
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(range(24), hour_wd.values, marker="o", color=C_BLUE, linewidth=2, label=f"工作日（{weekday_ndays}天）")
ax.plot(range(24), hour_we.values, marker="s", color=C_ORANGE, linewidth=2, label=f"周末（{weekend_ndays}天）")
ax.axvspan(6, 9, color=C_RED, alpha=0.06)
ax.axvspan(16, 19, color=C_RED, alpha=0.06)
ax.text(7.5, ax.get_ylim()[1] * 0.95, "早高峰", ha="center", color=C_RED, fontsize=9)
ax.text(17.5, ax.get_ylim()[1] * 0.95, "晚高峰", ha="center", color=C_RED, fontsize=9)
ax.set_xticks(range(24))
ax.set_xlabel("小时（0 时 = 午夜）")
ax.set_ylabel("平均每天事故数（起）")
ax.set_title("图3  一天 24 小时事故分布：工作日 vs 周末（按天折算）")
ax.legend(frameon=False)
save_fig(fig, "03_24小时事故分布.png")

# 图4 星期事故分布（平均每天）
wd_counts = weekday_tab.set_index("weekday")["事故数"].reindex(range(7)).values
wd_days = np.array([df.loc[df["weekday"] == i, "date"].nunique() for i in range(7)])
wd_daily = wd_counts / wd_days
fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.bar(WEEKDAY_NAMES, wd_daily,
              color=[C_BLUE] * 5 + [C_ORANGE] * 2, width=0.65)
for b, v in zip(bars, wd_daily):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=9)
ax.set_ylabel("平均每天事故数（起）")
ax.set_title("图4  星期分布：工作日 vs 周末（按天折算）")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=C_BLUE),
                   plt.Rectangle((0, 0), 1, 1, color=C_ORANGE)],
          labels=["工作日", "周末"], frameon=False)
save_fig(fig, "04_星期事故分布.png")

# 图5 小时 × 星期热力图（平均每天口径）
fig, ax = plt.subplots(figsize=(10, 7.5))
im = ax.imshow(hw_daily.values, aspect="auto", cmap="YlOrRd", origin="lower")
ax.set_xticks(range(7))
ax.set_xticklabels(WEEKDAY_NAMES)
ax.set_yticks(range(0, 24, 2))
ax.set_yticklabels(range(0, 24, 2))
ax.set_xlabel("星期")
ax.set_ylabel("小时")
ax.set_title("图5  小时×星期事故热力图\n（单元格 = 该星期几该小时平均每天事故数）")
ax.grid(False)
fig.colorbar(im, ax=ax, label="平均每天事故数（起）", shrink=0.85)
save_fig(fig, "05_小时×星期热力图.png")

# 图6 严重度月度构成（堆叠面积百分比）
fig, ax = plt.subplots(figsize=(13, 5.2))
x = np.arange(len(sev_share))
sev_colors = {1: "#9ae6b4", 2: "#f6e05e", 3: "#ed8936", 4: "#c53030"}
ax.stackplot(x, *[sev_share[s].values for s in [1, 2, 3, 4]],
             labels=[f"严重度{s}" for s in [1, 2, 3, 4]],
             colors=[sev_colors[s] for s in [1, 2, 3, 4]], alpha=0.95)
ax.set_xticks(x[::3])
ax.set_xticklabels(sev_share.index[::3], rotation=45, ha="right")
ax.set_ylim(0, 100)
ax.set_ylabel("占比（%）")
ax.set_title("图6  各严重度等级事故的月度构成\n（严重度标签口径因数据源与覆盖范围而异，占比变化不等同于真实安全趋势）")
ax.legend(loc="lower left", frameon=False, ncol=4, fontsize=9)
save_fig(fig, "06_严重度月度构成.png")

# 图7 每小时事故量与高严重度占比
fig, ax1 = plt.subplots(figsize=(11, 5))
hour_counts = hourly.set_index("hour")["事故数"].reindex(range(24))
ax1.bar(range(24), hour_counts.values, color=C_BLUE, alpha=0.75, label="事故数")
ax1.yaxis.set_major_formatter(FuncFormatter(fmt_wan))
ax1.set_xlabel("小时")
ax1.set_ylabel("事故数", color=C_BLUE)
ax1.tick_params(axis="y", labelcolor=C_BLUE)
ax2 = ax1.twinx()
ax2.plot(range(24), hisev_hour_s1.values, color=C_GREEN, marker="o",
         linewidth=2, label="高严重度占比 - Source1")
ax2.plot(range(24), hisev_hour_s23.values, color=C_RED, marker="s",
         linewidth=2, label="高严重度占比 - Source2/3")
ax2.set_ylabel("高严重度(3/4级)占比（%）", color=C_RED)
ax2.tick_params(axis="y", labelcolor=C_RED)
ax2.grid(False)
ax1.set_xticks(range(24))
ax1.set_ylim(0, hour_counts.max() * 1.18)
ax2.set_ylim(0, 65)
ax1.set_title("图7  每小时事故量与高严重度事故占比（分数据源，口径不可直接比较）")
h1, l1 = ax1.get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, frameon=False, loc="upper left")
save_fig(fig, "07_每小时严重事故占比.png")

# 图8 月度处理时长（P25~P75 区间 + 中位数；早期数据存在 360 分钟采集上限）
dur_plot = dur_by_month.dropna()
fig, ax = plt.subplots(figsize=(13, 5.2))
x = np.arange(len(dur_plot))
ax.fill_between(x, dur_plot["P25"].values, dur_plot["P75"].values,
                color=C_BLUE, alpha=0.2, label="P25 ~ P75 区间")
ax.plot(x, dur_plot["中位数"].values, color=C_BLUE, linewidth=2, label="中位数")
ax.plot(x, dur_plot["P75"].values, color=C_GRAY, linewidth=0.8)
ax.plot(x, dur_plot["P25"].values, color=C_GRAY, linewidth=0.8)
ax.set_ylim(0, 200)
ax.annotate("注：2016 年约 31% 的事故时长恰为 360 分钟（采集上限），P75 超出纵轴范围",
            xy=(0.01, 0.95), xycoords="axes fraction", fontsize=8, color=C_GRAY)
ax.set_xticks(x[::3])
ax.set_xticklabels(dur_plot.index[::3], rotation=45, ha="right")
ax.set_ylabel("处理时长（分钟）")
ax.set_title("图8  事故处理时长的月度变化（中位数及四分位区间，仅统计正值；纵轴截断至 200 分钟）")
ax.legend(frameon=False)
save_fig(fig, "08_月度处理时长.png")

# 图9 昼 / 夜对比
daynight = daynight.set_index("sunrise_sunset").reindex(["Day", "Night"])
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
labels = ["白天 (Day)", "夜间 (Night)"]
axes[0].bar(labels, daynight["事故数"].values, color=[C_ORANGE, "#2c5282"], width=0.55)
for i, v in enumerate(daynight["事故数"].values):
    axes[0].text(i, v, f"{v:,.0f}\n({v / n * 100:.1f}%)", ha="center", va="bottom", fontsize=9)
axes[0].yaxis.set_major_formatter(FuncFormatter(fmt_wan))
axes[0].set_ylabel("事故数")
axes[0].set_title("事故数量")
axes[1].bar(labels, daynight["高严重度占比(%)"].values, color=[C_ORANGE, "#2c5282"], width=0.55)
for i, v in enumerate(daynight["高严重度占比(%)"].values):
    axes[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
axes[1].set_ylabel("高严重度占比（%）")
axes[1].set_title("高严重度(3/4级)占比")
fig.suptitle("图9  白天 vs 夜间事故对比", y=1.02)
fig.tight_layout()
save_fig(fig, "09_昼夜事故对比.png")

# 图10 时段分布（强度 = 事故数 ÷ 时段小时数 ÷ 观测天数；不同时段跨度 4/6 小时，须按时长折算）
slot = slot_tab.set_index("time_slot").reindex(TIME_SLOT_LABELS)
rate_col = "平均每天每小时事故数"
fig, ax1 = plt.subplots(figsize=(10, 5))
bars = ax1.bar(range(len(slot)), slot[rate_col].values, color=C_BLUE, alpha=0.8, width=0.6)
ax1.yaxis.set_major_formatter(FuncFormatter(fmt_wan))
ax1.set_xticks(range(len(slot)))
ax1.set_xticklabels(TIME_SLOT_LABELS, fontsize=9)
ax1.set_ylabel("平均每天每小时事故数（起/小时·天）", color=C_BLUE)
ax1.set_title("图10  分时段事故强度（平均每天每小时事故数）与高严重度占比")
for b, v in zip(bars, slot[rate_col].values):
    ax1.text(b.get_x() + b.get_width() / 2, v - 3, f"{v:.0f} 起/小时·天",
             ha="center", va="top", fontsize=8, color="white")
ax2 = ax1.twinx()
ax2.plot(range(len(slot)), slot["高严重度占比(%)"].values, color=C_RED,
         marker="o", linewidth=2, label="高严重度占比")
ax2.set_ylabel("高严重度占比（%）", color=C_RED)
ax2.tick_params(axis="y", labelcolor=C_RED)
ax2.grid(False)
ax1.set_ylim(0, slot[rate_col].max() * 1.18)
save_fig(fig, "10_时段事故分布.png")

# -------------------------- 6. 汇总导出 Excel + 摘要 --------------------------
print("步骤 6/6: 导出 Excel 与文字摘要...")
excel_path = os.path.join(OUTPUT_DIR, "时间统计分析结果.xlsx")
with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
    overview.to_excel(writer, sheet_name="总览", index=False)
    yearly.to_excel(writer, sheet_name="年度统计", index=False)
    quarterly.to_excel(writer, sheet_name="季度统计", index=False)
    monthly.to_excel(writer, sheet_name="月度统计", index=False)
    slot_tab.to_excel(writer, sheet_name="时段统计", index=False)
    hourly.to_excel(writer, sheet_name="小时统计", index=False)
    weekday_tab.to_excel(writer, sheet_name="星期统计", index=False)
    ym_pivot.to_excel(writer, sheet_name="年×月交叉", index=False)
    hw_daily_out.to_excel(writer, sheet_name="小时×星期", index=False)
    daynight.reset_index().to_excel(writer, sheet_name="昼夜统计", index=False)
    dur_by_month.reset_index().to_excel(writer, sheet_name="月度时长", index=False)
    tests.to_excel(writer, sheet_name="显著性检验", index=False)
    source_span.to_excel(writer, sheet_name="数据源覆盖", index=False)
    sev_by_source.to_excel(writer, sheet_name="严重度_源差异", index=False)
    sev_hour_src.to_excel(writer, sheet_name="敏感性_分源小时", index=False)

agg_by_hour = hourly.set_index("hour")["事故数"]
peak_hours = agg_by_hour.sort_values(ascending=False).head(3).index.tolist()
low_hour = agg_by_hour.idxmin()
peak_month_row = monthly.loc[monthly["事故数"].idxmax()]
peak_weekday = WEEKDAY_NAMES[int(weekday_tab.loc[weekday_tab["事故数"].idxmax(), "weekday"])]
slot_peak_row = slot_tab.loc[slot_tab["平均每天每小时事故数"].idxmax()]
peak_slot, peak_rate = slot_peak_row["time_slot"], slot_peak_row["平均每天每小时事故数"]
night_hisev = daynight.loc["Night", "高严重度占比(%)"]
day_hisev = daynight.loc["Day", "高严重度占比(%)"]
wd_avg = wd_daily[:5].mean()
we_avg = wd_daily[5:].mean()
s1_early, s1_day = hisev_hour_s1.loc[0:5].mean(), hisev_hour_s1.loc[10:15].mean()
s23_early, s23_day = hisev_hour_s23.loc[0:5].mean(), hisev_hour_s23.loc[10:15].mean()
dur_early = slot_tab.loc[slot_tab["time_slot"] == TIME_SLOT_LABELS[0], "处理时长中位数(分钟)"].iloc[0]
dur_am = slot_tab.loc[slot_tab["time_slot"] == TIME_SLOT_LABELS[1], "处理时长中位数(分钟)"].iloc[0]

summary_lines = [
    "=" * 66,
    "美国交通事故数据 —— 时间维度统计分析摘要",
    "=" * 66,
    f"数据文件: 03_Cleaned_Data.csv",
    f"样本量: {n:,} 条；时间范围: {start_day.date()} ~ {end_day.date()}"
    f"（跨度 {total_days:,} 天，有数据 {n_days_obs:,} 天）",
    f"日均事故数: {n / n_days_obs:,.0f} 起/天",
    "",
    "一、年度与月度趋势",
    f"  · 事故最多的年份: {int(yearly.loc[yearly['事故数'].idxmax(), 'year'])} 年"
    f"（{yearly['事故数'].max():,} 起，占 {yearly.loc[yearly['事故数'].idxmax(), '占比(%)']:.1f}%）",
    f"  · 事故最多的月份: {peak_month_row['ym']}（{peak_month_row['事故数']:,.0f} 起）",
    f"  · 注意: 首尾月份可能不完整；Source1/2/3 三个数据源覆盖期不同，",
    f"    月度堆叠图（图1）已如实展示数据源构成，跨源比较趋势时需谨慎。",
    "  · 2020-07~08 总量骤降主要是 Source1 在该期间几乎无数据（月内仅数百条），并非事故真实减少；",
    "  · 2016-01 仅 1 条记录、2023-03 为不完整月，属于边界月份，不参与趋势解读。",
    "",
    "二、小时规律（图3、图7、图10）",
    f"  · 事故最多的 3 个小时: " + "、".join(f"{h}时" for h in peak_hours) +
    f"；最少: {low_hour}时",
    f"  · 单位时间强度最高的时段: {peak_slot}（平均每天每小时 {peak_rate:,.0f} 起）",
    "  · 高严重度占比的小时规律（分数据源，口径不可跨源比较）:",
    f"      Source1: 凌晨0-5时 {s1_early:.1f}% vs 日间10-15时 {s1_day:.1f}%；",
    f"      Source2/3: 凌晨0-5时 {s23_early:.1f}% vs 日间10-15时 {s23_day:.1f}%"
    "——深夜事故更严重，两个源内部均成立。",
    "",
    "三、星期规律（图4、图5）",
    f"  · 事故最多的星期: {peak_weekday}",
    f"  · 工作日平均每天 {wd_avg:,.0f} 起，周末平均每天 {we_avg:,.0f} 起"
    f"（周末 / 工作日 = {we_avg / wd_avg * 100:.1f}%）",
    "",
    "四、严重度与处理时长（图6、图8、图9）",
    f"  · 高严重度(3/4级)事故整体占比: {overall_high_sev:.2f}%",
    f"  · 昼夜对比（整体口径，受数据源构成影响）: 夜间 {night_hisev:.2f}% vs 白天 {day_hisev:.2f}%"
    f"（相差 {night_hisev - day_hisev:+.2f} 个百分点）；分源看夜间反而更高，见第二节。",
    f"  · 处理时长中位数 {valid_dur.median():.1f} 分钟，"
    f"P25 = {valid_dur.quantile(0.25):.1f} 分钟，P75 = {valid_dur.quantile(0.75):.1f} 分钟",
    f"  · 深夜事故清障更慢: 凌晨(0-5时)中位 {dur_early:.0f} 分钟 vs 早高峰(6-9时) {dur_am:.0f} 分钟",
    "  · 重要口径提示（写报告时务必说明）:",
    f"      三个数据源严重度口径差异很大：整体高严重度占比 Source1 {high_by_source['Source1']:.1f}%、"
    f"Source2 {high_by_source['Source2']:.1f}%、Source3 {high_by_source['Source3']:.1f}%；",
    f"      年度高严重度占比从 {yearly.iloc[0]['高严重度占比(%)']:.1f}% 降至 "
    f"{yearly.iloc[-1]['高严重度占比(%)']:.1f}%，主要由数据源构成与覆盖范围变化造成，",
    "      不能解读为「安全性提升」；2016–2018 年处理时长受 360 分钟采集上限影响，同样需说明。",
]
if len(tests.columns) == 5:
    summary_lines.append("")
    summary_lines.append("五、显著性检验（样本量极大，p 值普遍趋近 0，应重点看效应量）")
    for _, r in tests.iterrows():
        summary_lines.append(f"  · {r['检验']}: χ²/H = {r['统计量']}, "
                             f"p {r['p值']}, Cramér's V = {r['效应量Cramér\'s V']}")
summary_lines += [
    "",
    "六、输出文件",
    f"  · 图表（10 张）: {FIG_DIR}",
    f"  · 统计表（CSV）: {TABLE_DIR}",
    f"  · Excel 汇总: {excel_path}",
    "=" * 66,
]
summary_text = "\n".join(summary_lines)
with open(os.path.join(OUTPUT_DIR, "时间分析摘要.txt"), "w", encoding="utf-8") as f:
    f.write(summary_text)
print()
print(summary_text)
print("\n全部完成！")