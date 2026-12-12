# 最终交付接口源码

此目录随源码发布 Python 离线接口、模型加载类型与锁定依赖。运行真实历史请求前，将本地同版交付包的冻结权重、目录 JSON、哈希清单、统计和模拟结果恢复到各自的子目录。

```powershell
python -m pip install -r Final_Delivery/requirements.txt
python -X utf8 Final_Delivery/runtime.py --help
```

接口提供 `ranking`、`queue`、`historical`、`replay` 和 `observed`。支持范围、字段和样例随本地交付资产的 `api_contract/` 目录提供。回放仅接受历史目录 ID。
