import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

file_path = r"C:\Users\lenovo\Desktop\数科导期末大作业\US_Accidents_March23.csv"
save_dir = r"C:\Users\lenovo\Desktop\数科导期末大作业"

# 原始列名 + 转换规则 + 绘图配置
numeric_config = {
    "Temperature(F)": {
        "convert": lambda x: (x - 32) * 5 / 9,
        "range": (-50, 60),
        "bins": 55,
        "label": "气温 (℃)"
    },
    "Wind_Chill(F)": {
        "convert": lambda x: (x - 32) * 5 / 9,
        "range": (-50, 60),
        "bins": 55,
        "label": "风寒温度 (℃)"
    },
    "Humidity(%)": {
        "convert": lambda x: x,
        "range": (0, 100),
        "bins": 50,
        "label": "相对湿度 (%)"
    },
    "Pressure(in)": {
        "convert": lambda x: x * 33.8639,
        "range": (800, 1060),
        "bins": 65,
        "label": "气压 (hPa)"
    },
    "Visibility(mi)": {
        "convert": lambda x: x * 1.60934,
        "range": (0, 160),
        "bins": 40,
        "label": "能见度 (km)"
    },
    "Wind_Speed(mph)": {
        "convert": lambda x: x * 1.60934,
        "range": (0, 120),
        "bins": 40,
        "label": "风速 (km/h)"
    },
    "Precipitation(in)": {
        "convert": lambda x: x * 25.4,
        "range": (0, 50),
        "bins": 50,
        "label": "降水量 (mm)"
    },
}

chunksize = 100000
field_stats = {}

for raw_col, cfg in numeric_config.items():
    valid_total = 0
    in_range_cnt = 0
    out_range_cnt = 0
    min_val = np.inf
    max_val = -np.inf
    low, high = cfg["range"]
    bin_edges = np.linspace(low, high, cfg["bins"] + 1)
    hist_sum = np.zeros(cfg["bins"], dtype=np.int64)

    for chunk in pd.read_csv(file_path, chunksize=chunksize):
        s_raw = chunk[raw_col].dropna()
        if len(s_raw) == 0:
            continue
        s = cfg["convert"](s_raw)
        valid_total += len(s)
        min_val = min(min_val, s.min())
        max_val = max(max_val, s.max())

        in_mask = (s >= low) & (s <= high)
        in_range_cnt += in_mask.sum()
        out_range_cnt += (~in_mask).sum()

        h, _ = np.histogram(s[in_mask], bins=bin_edges)
        hist_sum += h

    field_stats[raw_col] = {
        "hist": hist_sum,
        "bin_edges": bin_edges,
        "valid_total": valid_total,
        "in_range": in_range_cnt,
        "out_range": out_range_cnt,
        "data_min": min_val,
        "data_max": max_val,
        "cfg": cfg
    }

for raw_col, stat in field_stats.items():
    cfg = stat["cfg"]
    edges = stat["bin_edges"]
    counts = stat["hist"]
    out_ratio = stat["out_range"] / stat["valid_total"] if stat["valid_total"] > 0 else 0

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(edges[:-1], counts, width=np.diff(edges), alpha=0.6, color="#4472C4")

    note = (f"有效总数：{stat['valid_total']:,}，区间外：{stat['out_range']:,}"
            f"（占{out_ratio:.2%}）\n数据实际范围：[{stat['data_min']:.2f}, {stat['data_max']:.2f}]")
    ax.set_title(f"{cfg['label']} 分布直方图", fontsize=13)
    ax.set_xlabel(cfg["label"])
    ax.set_ylabel("样本数量")
    ax.text(0.98, 0.95, note, transform=ax.transAxes, ha="right", va="top",
            fontsize=9, bbox=dict(boxstyle="round", fc="white", alpha=0.7))
    plt.tight_layout()
    plt.savefig(f"{save_dir}/{raw_col}_dist.png", dpi=300, bbox_inches="tight")
    plt.close()

stat_df = pd.DataFrame([
    {
        "原始字段": k,
        "转换后指标": v["cfg"]["label"],
        "有效记录数": v["valid_total"],
        "绘图区间内数量": v["in_range"],
        "区间外数量": v["out_range"],
        "区间外占比": f"{v['out_range']/v['valid_total']:.4%}" if v["valid_total"] > 0 else "0",
        "数据最小值": v["data_min"],
        "数据最大值": v["data_max"],
        "绘图范围": v["cfg"]["range"]
    }
    for k, v in field_stats.items()
])
stat_df.to_csv(f"{save_dir}/气象分布统计结果.csv", index=False, encoding="utf-8-sig")
print("全部气象分布图 + 统计表格已生成完成")