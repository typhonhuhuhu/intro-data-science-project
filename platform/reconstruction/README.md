# 源码重建能力与本次实际结果

2026-12-14。**能重建确定性的统计与接口定义；无法仅凭源码恢复缺失的训练权重、原归档评分和完整验收证据。**

| 缺失内容 | 能否通过现有源码重建 | 本次状态 / 依赖 |
|---|---|---|
| 字段字典fields.json | 可以，export函数中有完整字典定义 | 已提取到Final_Delivery/api_contract |
| platform_contract.json | 可以恢复源码定义；已安装模型清单仍依赖真实冻结包 | 已生成，replay模型列表为空；不当作模型验收证据 |
| historical_statistics | 可以，原历史统计函数不需要模型 | 已从全量清洗表重建并接入页面 |
| 完整请求响应样例 | 部分可以 | 仅生成通过实测的historical样例，命名request_response_examples.partial.json |
| 州、20km、原5km窗口与空间manifest | 可以，原spatial_analysis具备scan/render/verify入口 | 具备清洗表和官方州界；本轮未运行原空间全流程。当前平台原有独立聚合仍保留 |
| ranking_full及地区排序结果 | 当前不能准确恢复最终归档 | 缺best_models.json、实验result.json/predictions.npz、原队列索引、同版模型与预处理 |
| simulation结果 | 可做新的机制复算；当前不能恢复全部原归档策略 | FIFO/LIFO/随机不依赖模型评分；model/logistic等策略及公平对比依赖完整统一候选队列和归档评分 |
| 三任务catalog/observed/replay | 当前不能恢复合法匹配的模型回放包 | 案例选择依赖真实标签、原模型输出及误差类型；不能只生成ID和标签充当回放 |
| model_registry与验收矩阵 | 不能凭模板补成真实通过结论 | 需要实际冻结manifest、组件指纹及评价证据；不能复制默认等级宣称验收通过 |

## 本次已实际生成

来源：用户现有03_Cleaned_Data.csv，7,186,782条，SHA256见verification.json；指定仓库提交54b10cd。重用原model_optimization/data.py的utc_epoch/epoch和final_model_review/package.py的historical_stats/platform_contract函数，从AST提取函数执行，未导入训练流程。字段字典直接从原export函数的字面定义提取。

统计采用当地月份2022-01至2023-03；起止时间按原时区转换UTC；时长0≤T≤1440分钟，保留原float32数据类型。覆盖49州、15个月，共1,762,114条历史报告，7,513个有数据的条件组合。2,676个组合的有效时长分母小于30，其分位数及长时比例保持null。

输出目录 `Final_Delivery/` 目前是**部分重建的数据目录，不是完整最终冻结包**：49份州数据、index、接口定义、字段字典和部分请求样例。未写入模型登记、验收表、模型权重或虚构样例。

## 验证与平台接入

* 全部条件组合的计数、等级分母、时长分档守恒与低样本隐藏通过。
* 使用原runtime历史action执行NJ样例，独立数组筛选核对计数与分位数；非法小时被拒绝。
* 新API：POST `/api/historical-reconstructed`。保留旧清洗时长探索接口；原最终冻结接口单独保留。
* 历史页面优先使用可用的原冻结统计，否则使用本次通过验证的源码重建统计，并明确标注UTC口径。
* TypeScript及生产构建通过；11项HTTP集成回归通过，记录在tests/api-results-reconstructed.txt。
* 浏览器已实际加载重建页面，CA工作日/周末2351/596条及131.8/131.3分钟中位数正确显示。没有把此次重建宣称为原归档逐字节一致。

## 重建命令

```powershell
python platform/scripts/reconstruct_from_source.py --source "清洗表路径/03_Cleaned_Data.csv"
```

输出在本目录，原研究文件保持不变。完整重建原空间资产的源码入口是：

```powershell
# 在独立工作副本中运行；先安装源码所列空间依赖
python -m spatial_analysis all --input "清洗表路径" --output "独立空间输出目录" --boundary "官方州界zip" --independent
```

不要直接执行final_model_review all以为只是导出：其long阶段包含一次逻辑回归拟合。现有要求禁止重新训练改变验收范围，本轮只运行确定性的统计与定义生成函数。
