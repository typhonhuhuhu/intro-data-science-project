import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------- 路径配置 --------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "Data_Preparation", "03_Cleaned_Data.csv")
OUTPUT_DIR = os.path.join(HERE, "可视化输出")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 300_000

# 数值气象字段 + 对应取值区间 + 分箱数
numeric_config = {
    "temperature_c": {"range": (-50, 60), "bins": 55, "label": "气温 (℃)"},
    "humidity_pct": {"range": (0, 100), "bins": 50, "label": "相对湿度 (%)"},
    "pressure_hpa": {"range": (980, 1055), "bins": 50, "label": "气压 (hPa)"},
    "visibility_km": {"range": (0, 30), "bins": 30, "label": "能见度 (km)"},
    "wind_speed_kmh": {"range": (0, 60), "bins": 30, "label": "风速 (km/h)"},
    "precipitation_mm": {"range": (0, 20), "bins": 40, "label": "降水量 (mm)"},
}
# 分类气象字段
categorical_config = {
    "weather_condition": {"label": "天气现象", "top_n": 15},
    "wind_direction": {"label": "风向", "top_n": 16},
}

# -------------------------- 1. 分块统计直方图 + 分类计数 --------------------------
print("开始分块统计气象分布...")

# 初始化数值字段直方图计数器
hist_bins = {}
hist_counts = {}
for col, cfg in numeric_config.items():
    bins = np.linspace(cfg["range"][0], cfg["range"][1], cfg["bins"] + 1)
    hist_bins[col] = bins
    hist_counts[col] = np.zeros(cfg["bins"], dtype=np.int64)

# 初始化分类字段计数器
cat_counts = {col: pd.Series(dtype="int64") for col in categorical_config}
null_stats = {col: 0 for col in list(numeric_config.keys()) + list(categorical_config.keys())}
total_rows = 0

reader = pd.read_csv(
    DATA_PATH, chunksize=CHUNK_SIZE, encoding="utf-8-sig", low_memory=False
)

for chunk in reader:
    total_rows += len(chunk)

    # 数值字段：累计直方图
    for col, cfg in numeric_config.items():
        valid = chunk[col].dropna()
        null_stats[col] += chunk[col].isna().sum()
        if len(valid) > 0:
            counts, _ = np.histogram(valid, bins=hist_bins[col])
            hist_counts[col] += counts

    # 分类字段：累计频次
    for col in categorical_config:
        null_stats[col] += chunk[col].isna().sum()
        cat_counts[col] = cat_counts[col].add(chunk[col].value_counts(), fill_value=0)

print(f"统计完成，共处理 {total_rows:,} 行")

# -------------------------- 2. 绘图设置 --------------------------
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# -------------------------- 图1：气象字段缺失率对比（柱状阴影） --------------------------
fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
cols = list(null_stats.keys())
null_rates = [null_stats[c] / total_rows * 100 for c in cols]
labels = [numeric_config.get(c, {}).get("label", categorical_config.get(c, {}).get("label", c)) for c in cols]

bars = ax.bar(labels, null_rates, color="#c82423", alpha=0.35, edgecolor="#c82423", linewidth=1.2)
ax.set_title("各气象字段缺失率对比", fontsize=12)
ax.set_ylabel("缺失率 (%)", fontsize=10)
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.xticks(rotation=25, ha="right", fontsize=9)

# 柱子上加数值标签
for bar, rate in zip(bars, null_rates):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
            f"{rate:.1f}%", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "气象字段缺失率.png"), bbox_inches="tight")
plt.close()

# -------------------------- 图2-6：各数值字段分布直方图（阴影填充） --------------------------
for col, cfg in numeric_config.items():
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=150)
    bins = hist_bins[col]
    counts = hist_counts[col]

    # 填充阴影风格
    ax.fill_between(bins[:-1], counts, color="#1f77b4", alpha=0.25)
    ax.plot(bins[:-1], counts, color="#1f77b4", linewidth=1.2)

    ax.set_title(f"{cfg['label']} 分布（全量数据）", fontsize=12)
    ax.set_xlabel(cfg["label"], fontsize=10)
    ax.set_ylabel("事故数量", fontsize=10)
    ax.grid(alpha=0.3, linestyle="--")

    plt.tight_layout()
    fname = f"{col}_分布直方图.png"
    plt.savefig(os.path.join(OUTPUT_DIR, fname), bbox_inches="tight")
    plt.close()

# -------------------------- 图7：天气现象 Top15 柱状图 --------------------------
col = "weather_condition"
cfg = categorical_config[col]
top = cat_counts[col].sort_values(ascending=False).head(cfg["top_n"])

fig, ax = plt.subplots(figsize=(10, 5.5), dpi=150)
y_pos = np.arange(len(top))
ax.barh(y_pos, top.values, color="#2ca02c", alpha=0.35, edgecolor="#2ca02c", linewidth=1)
ax.set_yticks(y_pos)
ax.set_yticklabels(top.index, fontsize=9)
ax.invert_yaxis()
ax.set_title(f"{cfg['label']} 频次 Top {cfg['top_n']}", fontsize=12)
ax.set_xlabel("事故数量", fontsize=10)
ax.grid(axis="x", alpha=0.3, linestyle="--")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "天气现象分布Top15.png"), bbox_inches="tight")
plt.close()

# -------------------------- 图8：风向分布柱状图 --------------------------
col = "wind_direction"
cfg = categorical_config[col]
top = cat_counts[col].sort_values(ascending=False).head(cfg["top_n"])

fig, ax = plt.subplots(figsize=(10, 5), dpi=150)
ax.bar(top.index, top.values, color="#ff7f0e", alpha=0.35, edgecolor="#ff7f0e", linewidth=1)
ax.set_title(f"{cfg['label']} 分布", fontsize=12)
ax.set_ylabel("事故数量", fontsize=10)
ax.grid(axis="y", alpha=0.3, linestyle="--")
plt.xticks(rotation=0, fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "风向分布.png"), bbox_inches="tight")
plt.close()

print(f"所有气象可视化图片已保存到：{OUTPUT_DIR}")