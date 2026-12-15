# GitHub Codespaces 运行

[打开 main 分支的 Codespaces 创建页](https://codespaces.new/typhonhuhuhu/intro-data-science-project?ref=main)

1. 使用有权访问本仓库的 GitHub 账号登录。选择 main 分支、US Traffic Accident Analytics 配置和最小的 2 核机器。
2. 创建前检查页面显示的账号可用额度。仅使用剩余免费额度，不要启用付费用量。额度不足时停止创建，继续使用 Windows 离线版。
3. 创建后等待初始化结束。系统会恢复 LFS 模型资产，安装 Python 依赖并构建前端，启动完整平台。首次需下载约 1 GB，耗时取决于网络和镜像构建速度。
4. 在编辑器底部 PORTS 面板找到 10000，点击 Open in Browser，在网址后添加 `/overview`。端口默认保持 Private，需要登录所属账号。
5. 演示结束，在 GitHub 的 Codespaces 列表选择 Stop codespace。仅关闭浏览器或停止应用容器不会停止 Codespaces 计量。以后可重新打开同一个 Codespace。

七个页面和 Python 模型直接运行在同一 Codespace，不再构建嵌套 Docker 镜像，减少模型文件在镜像层中的重复占用。Render 的 Docker 路线保留。没有使用 GitHub Pages 托管 Python。无需购买独立服务器，也无需 Render 密钥。Codespaces 仍受 GitHub 的计算时长、存储及 LFS 配额约束，具体以账号设置显示为准。停止后的 Codespace 仍占存储，不再需要时可删除。

## 常用命令

在仓库根目录的 Codespaces 终端执行。

```bash
# 首次创建会自动运行。下载失败或更新代码后可重新运行
bash platform/deploy/codespaces-native.sh setup

# 后续打开 Codespace 会自动运行，手动启动也可使用
bash platform/deploy/codespaces-native.sh start

# 查看日志
bash platform/deploy/codespaces-native.sh logs

# Docker 未就绪时读取连接错误、初始化状态及 daemon 日志
bash platform/deploy/codespaces-native.sh doctor

# 停止应用，然后仍须在 GitHub 停止 Codespace
bash platform/deploy/codespaces-native.sh stop

# 运行完整平台冒烟核验
TRAFFIC_SMOKE_URL=http://127.0.0.1:10000 python3 platform/offline/check_platform.py
```

## 故障处理

- 没有创建按钮或提示权限不足：仓库为私有，确认登录账号有访问权限，并且 Codespaces 可用。
- LFS 下载失败：检查仓库 LFS 额度及网络。不要把只有几行文字的 LFS 指针当作 ZIP 解压。修复后重跑 setup。
- 旧版本出现 Docker 未就绪或 `no space left on device`：在终端先运行 `df -h`。更新 main 后执行 Codespaces: Rebuild Container，并在弹窗选择 Full Rebuild，清除旧 Docker 构建缓存并切换到原生运行配置。该操作会重建容器环境，工作区文件保留；容器内自行安装的软件需要重新安装。空间已满而 git 无法更新时，可先运行 `docker builder prune` 并在阅读提示后确认清理构建缓存，再更新代码。不要删除研究数据或模型目录。
- 创建日志出现 Yarn 的 `NO_PUBKEY 62D54FD4003F6525`：先更新 main，再执行 Codespaces: Rebuild Container。配置已移除基础镜像中与本应用无关的旧 Yarn 软件源，保留正常签名验证。
- 创建中断：在终端重跑 setup，随后查看 logs。初始化不会训练或改变模型权重。
- 初始化完成但页面打不开：运行 start，等待 `/api/ready` 通过。在 PORTS 中手动添加 10000。私有端口需要正确账号登录。
- 确需分享给其他人：先核查数据展示权限，再手动将端口可见性调整为 Public。该操作会使输入预测接口也能被外部访问，默认配置不会自动公开。
- 停止后网址打不开：Codespaces 停止时服务随之停止，重新启动即可。它适合课堂演示和开发，不提供永久在线承诺。

## 验证边界

工作流会校验配置和脚本，并在 Linux 实际构建同一 Dockerfile，验证七个页面、空间数据、历史查询、排序、队列、回放及情景预测。Codespaces 账号创建、浏览器私有端口访问需要该账号的实际授权，不能用 CI 通过代替这些验收项。
