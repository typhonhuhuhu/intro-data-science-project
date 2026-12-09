# 时空、气象与点位可视化

在项目根目录使用统一入口，默认输入为 `Data_Preparation/03_Cleaned_Data.csv`，默认输出为 `可视化输出/`。

```powershell
python -m visualization all
python -m visualization time
python -m visualization weather
python -m visualization all --input "数据目录/03_Cleaned_Data.csv" --output "结果目录"
```

`time` 生成时间统计及十张图，`weather` 生成气象统计、十张气象图及一张抽样点位图，`all` 顺序运行两项。代码包含两个 Python 文件，`__init__.py` 保存分析实现和统一 `run` 函数，`__main__.py` 提供命令入口。导入模块时只定义函数，运行命令时才读取数据并生成文件。两项分析各自使用独立绘图设置。

## 输出位置

| 目录或文件 | 内容 |
| --- | --- |
| `时间分析输出/figures/` | 01—10 时间图，包含来源构成、日内规律、等级和记录起止间隔 |
| `时间分析输出/tables/` | 各时间维度、分来源时段和昼夜统计 CSV |
| `时间分析输出/时间统计分析结果.xlsx` | 时间统计多表汇总 |
| `时间分析输出/时间分析摘要.txt` | 时间分析结论及解释边界 |
| `气象分析输出/` | 七张数值分布图、缺失率、天气现象和风向图 |
| `气象分布统计结果.csv` | 有效、缺失、区间内外计数及实际范围 |
| `气象条件统计结果.xlsx` | 气象统计、说明与完整类别频次 |
| `事故点位分布图.png` | 固定种子 42 的最多十万条合法坐标抽样 |

这些路径均位于选定输出目录下。同名成果会在再次运行时更新，比较不同输入时可指定不同输出目录。生成文件由本地保存，Git 忽略规则覆盖输出目录。

## 数据口径与核验

气象采用清洗后的公制字段。缺失率以清洗表记录为分母，可能包含上游异常置空。数值直方图保留区间外统计，图内只累计绘图区间中的有效值。点位抽样使用等概率无放回的随机优先级方法，散点概览表示被收录的事故位置。

时间分析包含来源覆盖说明，分来源时段与昼夜表记录有效等级分母。日均值使用实际有记录的观测天数。记录起止间隔仅统计清洗后有效正值，上游已置空的长间隔不会进入统计。车流暴露量、完整事故收录和真实交通恢复时点均缺少直接证据。

本轮全量复跑读取 7,186,782 条记录。十九份已有 CSV 与整理前指纹一致，生成十张时间图、十张气象图和一张点位图。核对了导入阶段不读取数据，并抽查时间和缺失率图的可读性。本地核验文件位于 `Analysis/visualization_refactor_20261209/`。

## 原入口与准备脚本

| 原入口 | 现入口 |
| --- | --- |
| `python 时间统计可视化.py` | `python -m visualization time` |
| `python 事故点位可视化与气象统计.py` | `python -m visualization weather` |
| `python 气象条件可视化.py` | `python -m visualization weather` |

原“时空分析数据准备与缺失值处理代码.py”实际执行清洗与文档生成，现保存为 `Data_Preparation/legacy_prepare.py`。其函数实现与整理前一致，数据路径仍指向项目根目录，去重自检通过。该变体的区域及文档生成逻辑与 `clean_data.py` 存在差异。日常准备沿用根目录的标准清洗入口，历史变体保留用于追溯，可使用 `python Data_Preparation/legacy_prepare.py --selftest` 自检。

依赖包括 pandas、numpy、matplotlib 和 openpyxl。scipy 用于时间分析中的可选检验，缺少时原流程会跳过并记录。旧准备脚本还需要 python-docx。Windows 中文图表依赖可用的中文字体，代码优先使用 SimHei 和 Microsoft YaHei。
