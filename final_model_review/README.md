# 最终模型复核

```powershell
python -X utf8 -m final_model_review --help
python -X utf8 -m model_optimization --help
python -X utf8 -m severity test
```

冻结协议和验收门槛位于 `Analysis/model_optimization/config/`。完整复核需恢复本地公共数据表、输入指纹、已保存预测、实验角色与历史快照。完整依赖清单随本地 `Analysis/final_model_review/separate_and_input_files.csv` 提供。独立回放需要本地冻结包，见 [接口源码](../Final_Delivery/README.md)。

`queue` 复算使用 Windows .NET Framework 的 C# 编译器。气象与空间分析另外使用清洗表及模块所列依赖。
