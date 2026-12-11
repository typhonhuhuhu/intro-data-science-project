# 最佳事故时长三分类模型

选定模型：历史时空77特征 + CatBoost直接三分类（707轮），验证期调整决策权重。

| 类别 | 范围（分钟） | 测试精确率 | 测试召回率 |
| --- | --- | --- | --- |
| 短时 | 0≤T≤60 | 34.66% | 54.08% |
| 中时 | 60<T≤120 | 51.07% | 35.79% |
| 长时 | 120<T≤1440 | 41.38% | 38.25% |

验证Macro-F1 0.4274；测试Macro-F1 0.4136，准确率41.45%。按argmax(2×P短, 1×P中, 0.70710678×P长)决策；调整得分不是校准概率。默认未调整的测试Macro-F1为0.3673。

## 安装与推理

Python 3.12，安装 `pip install -r requirements.txt`。

```bash
python predict.py --features features.npy --output predictions.csv
python predict.py --input normalized_accidents.csv --history data/history.sqlite --output predictions.csv
```

第一种方式输入模型规定顺序的N×77 float32特征矩阵，类别编码必须使用本包的冻结词表；普通数值编码不能替代。第二种输入为已清洗且尚未填补的规范化字段（不是原始Kaggle CSV），字段与单位见artifacts/feature_schema.json；street可选，也可提供road_type。事故ID/source_row不作为预测输入，结束时间和时长标签被忽略。

Git中包含模型、预处理状态、冻结特征代码、决策配置和评估证据。本地data/history.sqlite为大体积历史参考库，不提交Git；从原记录生成历史特征时需另行配置，详见data/README.md。直接77列特征推理不依赖历史库。

artifacts/model.cbm是主要原生模型，original_model.joblib保留原实验权重副本。preprocessing.joblib已转换为本包内的类，推理不依赖原实验目录。只加载可信来源的joblib文件。

## 评估范围

训练50万条2016—2020记录；2021H1早停，2021H2选模型及决策规则；2022—2023测试834,416条。标签是事故记录起止时间差，非实际救援耗时。样本限制时长0—1440分钟及天气可用性；历史计数使用预测时刻之前的事件，评估期历史时长标签冻结于2021年之前。

历史测试和验证已反复使用，当前领先差距较小，不证明未来稳定优越。2023测试Macro-F1为0.3823。该模型以Macro-F1为选择目标；准确率41.45%低于全部预测中时的42.31%，不能当作高准确率生产模型。

evaluation/记录完整对比、默认与选定工作点、原实验及本包核验；provenance/为训练源码快照。许可证及原数据使用条件需遵循项目和数据来源的授权，本包不擅自添加新的开源许可证。
