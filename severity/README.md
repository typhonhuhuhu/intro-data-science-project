# 等级模型代码

从项目根目录运行 `python -m severity`，通过同一入口选择训练、预测、服务、报告与验证。

| 操作 | 命令 |
| --- | --- |
| 查看入口 | `python -m severity --help` |
| 当前逻辑回归训练实验 | `python -m severity run simplification` |
| 两档模型 JSON 预测 | `python -m severity run binary --predict Analysis/severity_binary/request_example.json` |
| 原研究模型 JSON 预测 | `python -m severity run runtime --input 请求.json --output 结果.json` |
| 本地 B 模型服务 | `python -m severity run local_service --model b-research --port 8765` |
| 连续积压回放 | `python -m severity run operational` |
| 首报接入审计 | `python -m severity run operational --audit-first-reports 数据.jsonl` |
| 重建报告 | `python -m severity report queue_replay` |
| HTTP 与保存模型验证 | `python -m severity verify research_b` |
| 原接口综合验证 | `python -m severity verify runtime` |
| 冻结 Source1 历史目录回放 | `python -m severity delivery predict 请求.json` |
| 全部回归测试 | `python -m severity test` |

等级模块包含统一实验入口和独立的冻结回放接口。

| 文件 | 职责 |
| --- | --- |
| `__init__.py` | 项目路径、历史源码核验及旧模型兼容注册 |
| `__main__.py` | 训练、预测、服务、报告、验证和测试的统一命令入口 |
| `model.py` | 特征处理、模型类、训练实验、队列回放及首报审计 |
| `reports.py` | 从保存结果重建研究报告 |
| `tests.py` | 回归测试、模型和接口验证、历史安装及审核辅助命令 |
| `delivery.py` | 旧 Source1 逻辑回归历史目录评分与本机 HTTP 接口 |

`model.py` 中每个实验采用独立函数作用域保存其配置和实现，避免同名参数相互覆盖。原模型类名称和模块名称通过兼容注册保留。模型代码为普通 Python 源码，可直接阅读和修改。

旧命令 `python severity_NAME.py 参数` 对应 `python -m severity run NAME 参数`。旧命令 `python -m severity_reports NAME` 对应 `python -m severity report NAME`。辅助操作使用 `python -m severity tool 名称`，可用名称见帮助。

历史 joblib 包仍使用原模块名称。通过统一入口加载时会注册这些名称对应的模型类。在独立 Python 程序中直接读取已有模型前，先执行 `import severity`。

原始数据、训练缓存和模型包使用项目原有本地目录。部分已完成实验会保护现存结果，复现时应先查看对应协议。历史源码及指纹保存在本地 `Analysis/code_layout_20261209/`，本次五文件合并前源码保存在 `Analysis/code_fivefile_20261209/`。历史代码校验使用相应快照，当前实现通过模型概率、重新拟合、保存重载和行为测试复核。

已有原接口协议记录过一次源码修订，其旧源码指纹与整理前版本存在差异。综合验证会单独记录这项差异，并核对整理前快照、模型预测及 HTTP 行为。
