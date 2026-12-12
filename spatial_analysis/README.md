# US-Accidents 空间分析

从项目根目录运行

```powershell
python -m pip install -r spatial_analysis/requirements.txt
python -X utf8 -m spatial_analysis all --independent
```

读取 `Data_Preparation/03_Cleaned_Data.csv`，成果写入 `可视化输出/空间分析输出/`。生成分州、分地区、分来源的全量统计和坐标质检，EPSG:5070 等面积格网，州级地图与热点图，以及可离线打开的交互地图。原有时间、天气与点位输出仍使用原项目入口。

空间依赖由本目录 requirements.txt 管理。运行前准备下方所列州界文件和清洗表。

本模块取用官方 `assets/cb_2023_us_state_500k.zip` 作为州级制图与空间审核依据。文件可在美国人口普查局的公开下载地址取得，官方数据目录列明 CC0 许可。[美国人口普查局下载](https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_500k.zip) · [Data.gov 元数据和许可](https://catalog.data.gov/dataset/2023-cartographic-boundary-file-shp-state-and-equivalent-entities-for-united-states-1-5000)
