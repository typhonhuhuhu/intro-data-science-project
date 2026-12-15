# 交通事故分析平台

## 直接在 GitHub 运行

[创建 Codespace](https://codespaces.new/typhonhuhuhu/intro-data-science-project?ref=main)，选择 main 分支和 2 核机器。初始化会自动恢复真实模型，使用原生 Python 启动完整平台（不再嵌套构建 Docker 镜像），完成后在 PORTS 打开 10000。默认私有访问。创建前检查免费额度，演示后停止 Codespace。详见 [Codespaces 操作说明](deploy/CODESPACES.md)。

## 线上版本

线上使用GitHub Actions验证后的Linux镜像和Render服务。七个页面、地图、统计查询及两套模型由同一服务运行。仓库根目录render.yaml提供部署配置，/api/ready提供资产就绪检查。详见[线上部署交付](deploy/ONLINE_STATUS.md)和[Render操作说明](deploy/README.md)。GitHub构建成功与Render公网网站上线分别核验，未连接Render时不会宣称已有线上网址。

每次成功的main工作流会提供traffic-platform-online-source源码ZIP，并发布带提交SHA及latest标签的GHCR镜像。大型模型保留在已有LFS交付资产和镜像中。

## Windows 离线版

在 GitHub 打开 [traffic-accident-platform-windows.zip](traffic-accident-platform-windows.zip)，点击下载。将 ZIP 完整解压后，双击解压目录中的 `启动平台.cmd`。浏览器会打开本地总览 `http://127.0.0.1:8010/overview`。

ZIP 包含预构建前端、Windows Python 运行环境、模型、历史库和配套说明。克隆时若跳过了 LFS 下载，可在仓库根目录运行 `git lfs pull --include="platform/traffic-accident-platform-windows.zip"` 获取完整 ZIP。操作细节见 [离线使用说明](OFFLINE_USAGE.md)。

## 平台源码

`frontend/` 是 React 前端，`backend/` 是 FastAPI 后端。仓库中的这些目录可直接浏览和编辑。运行完整平台请使用上面的 ZIP，其中保留了源码依赖的模型、历史库和离线环境。

## 长期上线

见 [Render 部署说明](deploy/README.md)。GitHub Actions 会构建和验证 Linux 镜像。
