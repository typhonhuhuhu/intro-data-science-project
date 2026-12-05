
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# -------------------------- 路径配置 --------------------------
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "Data_Preparation", "03_Cleaned_Data.csv")
OUTPUT_DIR = os.path.join(HERE, "可视化输出")
os.makedirs(OUTPUT_DIR, exist_ok=True)

CHUNK_SIZE = 300_000  # 单次读取行数，和原清洗脚本保持一致
SAMPLE_TARGET = 100_000  # 绘图采样点数

# -------------------------- 1. 全量气象条件统计 --------------------------
print("开始统计气象条件...")

# 数值型气象字段
numeric_weather = [
    "temperature_c", "wind_chill_c", "humidity_pct",
    "pressure_hpa", "visibility_km", "wind_speed_kmh", "precipitation_mm"
]
# 分类型气象字段
categorical_weather = ["weather_condition", "wind_direction"]

# 初始化统计容器
num_stats = {col: {"count": 0, "null": 0, "sum": 0.0, "min": np.inf, "max": -np.inf} for col in numeric_weather}
cat_counts = {col: pd.Series(dtype="int64") for col in categorical_weather}
total_rows = 0

reader = pd.read_csv(
    DATA_PATH, chunksize=CHUNK_SIZE, encoding="utf-8-sig", low_memory=False
)

for chunk in reader:
    total_rows += len(chunk)

    # 数值字段统计
    for col in numeric_weather:
        valid = chunk[col].dropna()
        num_stats[col]["count"] += len(valid)
        num_stats[col]["null"] += chunk[col].isna().sum()
        num_stats[col]["sum"] += valid.sum()
        num_stats[col]["min"] = min(num_stats[col]["min"], valid.min() if len(valid) else np.inf)
        num_stats[col]["max"] = max(num_stats[col]["max"], valid.max() if len(valid) else -np.inf)

    # 分类字段统计
    for col in categorical_weather:
        cat_counts[col] = cat_counts[col].add(chunk[col].value_counts(), fill_value=0)

# 整理数值统计结果
num_result = []
for col, stat in num_stats.items():
    num_result.append({
        "字段": col,
        "总行数": total_rows,
        "非空数": stat["count"],
        "缺失数": stat["null"],
        "缺失率(%)": round(stat["null"] / total_rows * 100, 2),
        "均值": round(stat["sum"] / stat["count"], 3) if stat["count"] else np.nan,
        "最小值": stat["min"],
        "最大值": stat["max"]
    })
num_df = pd.DataFrame(num_result)

# 整理分类统计结果
cat_dfs = {}
for col, counts in cat_counts.items():
    df = counts.sort_values(ascending=False).reset_index()
    df.columns = [col, "数量"]
    df["占比(%)"] = round(df["数量"] / total_rows * 100, 2)
    cat_dfs[col] = df

# 保存气象统计结果
with pd.ExcelWriter(os.path.join(OUTPUT_DIR, "气象条件统计结果.xlsx")) as writer:
    num_df.to_excel(writer, sheet_name="数值气象统计", index=False)
    for col, df in cat_dfs.items():
        df.to_excel(writer, sheet_name=f"{col}分布", index=False)

print(f"气象统计完成，共处理 {total_rows:,} 行")

# -------------------------- 2. 事故点位地图可视化 --------------------------
print("开始采样并绘制点位地图...")

# 分块均匀采样
sample_frac = SAMPLE_TARGET / total_rows
sample_points = []

reader2 = pd.read_csv(
    DATA_PATH, chunksize=CHUNK_SIZE, encoding="utf-8-sig",
    usecols=["start_lng", "start_lat", "state"], low_memory=False
)

for chunk in reader2:
    # 每块按比例抽样，保证全量分布均匀
    sample_points.append(chunk.sample(frac=sample_frac, random_state=42))
sample_df = pd.concat(sample_points, ignore_index=True)

# 绘制散点图（经纬度即坐标，可直接呈现美国地理轮廓）
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 解决中文显示
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(12, 8), dpi=150)
ax.scatter(
    sample_df["start_lng"], sample_df["start_lat"],
    s=0.5, alpha=0.3, color="#c82423", linewidths=0
)

ax.set_title(f"美国交通事故点位分布（采样 {len(sample_df):,} 个点）", fontsize=12)
ax.set_xlabel("经度 (Longitude)", fontsize=10)
ax.set_ylabel("纬度 (Latitude)", fontsize=10)
ax.set_xlim(-125, -65)  # 美国本土经纬度范围
ax.set_ylim(24, 50)
ax.grid(alpha=0.3, linestyle="--")
ax.set_aspect("equal", adjustable="box")  # 保持地理比例

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "事故点位分布图.png"), bbox_inches="tight")
plt.close()

print(f"绘图完成，采样 {len(sample_df):,} 个点")
print(f"所有结果已保存到：{OUTPUT_DIR}")