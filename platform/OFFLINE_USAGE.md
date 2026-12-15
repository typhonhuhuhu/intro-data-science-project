# 交通事故分析平台离线使用说明

这是当前平台的独立Windows离线运行包，包含七个页面、真实统计和地图、等级与时长模型、历史参考库、内置Python及所需依赖。保留“管理模拟 → 情景预测 → 模型研究”的导航顺序。

## 快速启动

将整个文件夹复制到Windows 10或11的64位电脑本地磁盘。双击“启动平台.cmd”，等待提示后浏览器会打开 http://127.0.0.1:8010/overview 。情景预测入口为 http://127.0.0.1:8010/predict 。首次推理要校验和加载模型及大型历史库，可能需要十几秒。

使用时无需网络、地图密钥、Node.js、系统Python或pip安装。必须完整复制所有子目录，不能只复制启动脚本。建议使用Edge或Chrome，并保证本地磁盘可写，至少留1GB额外工作空间。移动或复制运行包前先停止服务。

## PowerShell命令

在本文件夹中运行以下命令。

```powershell
.\start.ps1
.\start.ps1 -NoBrowser
.\start.ps1 -Port 8011
.\start.ps1 -Check -Verify
.\start.ps1 -NoBrowser -DenyExternalNetwork
.\stop.ps1
```

端口8010用于避开原开发平台的8002。更改端口后请按启动提示访问实际地址。停止脚本只关闭此运行包记录的进程。日志在logs目录，缺依赖或校验失败时请重新完整复制本运行包，启动脚本不会联网下载。

## 文件结构

|目录或文件|作用|
|---|---|
|启动平台.cmd / start.ps1 / stop.ps1|双击启动、环境检查、停止本包服务|
|runtime/python|独立Python 3.12及标准库与基础依赖|
|vendor / ml_vendor|FastAPI、地图数据处理、LightGBM、CatBoost等本地依赖|
|frontend/dist|已构建的前端，无需构建即可运行|
|frontend/src / backend|前后端源码|
|data|总览、气象、州界及格网等真实聚合文件|
|replication|等级独立实验、冻结角色、历史特征、模型和策略结果|
|scenario_models|既有时长三分类模型及约831MB历史库|
|reconstruction / research_source|重建历史统计和离线接口代码|
|docs / screenshots / tests|研究说明、任务书、截图及既有测试记录|
|offline|本包启动器、校验与离线功能测试|
|file_manifest.json|交付文件SHA256校验清单|
|offline-test-results.json|本次隔离外网及移动路径测试结果|

运行用不到的node_modules、Git仓库副本、训练中间队列文件、开发下载工具及数GB原始CSV未打包。当前功能使用已准备好的数据和权重。重新训练或重新汇总原始数据属于开发工作，需要原始资料与开发依赖。

## 离线验证

2026年12月15日，已在本机Windows环境使用包内Python，以-I -S模式忽略用户配置与外部Python安装。检查加载1706个模块，未发现包外Python模块。运行包临时移动到含中文和空格的新路径，随后成功启动并运行两套模型。测试时服务阻止外部socket连接及DNS查询，没有修改电脑的网络设置。

七组HTTP功能检查全部通过。浏览器实际显示短时分类、二级条件评分和本地地图，DOM资源链接中无外部地址，未观察到控制台错误。原项目及原模型文件保留。验收报告见OFFLINE_ACCEPTANCE.md。

本包关闭了FastAPI默认在线Swagger及ReDoc页面，避免其加载外部CDN。接口定义仍可通过本地 /openapi.json 获取，详细用法见docs与backend中的接口实现。

## 模型限制

时长只输出短、中、长三类，边界为0–60、超过60–120、超过120–1440分钟，沿用原CatBoost判别规则。等级仅支持二级与四级条件研究。两套模型都使用历史数据，当前不提供完整四级自由输入预测或未来实时交通预测。打包没有改变模型质量或原验收范围。

本次验证使用本机Windows 64位环境，尚未在另一台全新电脑或macOS、Linux上测试。内置运行环境面向Windows x64，不支持其他系统直接运行。
