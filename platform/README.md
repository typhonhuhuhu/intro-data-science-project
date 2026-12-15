# 交通事故分析平台

## Windows 离线版

在 GitHub 打开 [traffic-accident-platform-windows.zip](traffic-accident-platform-windows.zip)，点击下载。将 ZIP 完整解压后，双击解压目录中的 `启动平台.cmd`。浏览器会打开本地总览 `http://127.0.0.1:8010/overview`。

ZIP 包含预构建前端、Windows Python 运行环境、模型、历史库和配套说明。克隆时若跳过了 LFS 下载，可在仓库根目录运行 `git lfs pull --include="platform/traffic-accident-platform-windows.zip"` 获取完整 ZIP。操作细节见 [离线使用说明](OFFLINE_USAGE.md)。

## 平台源码

`frontend/` 是 React 前端，`backend/` 是 FastAPI 后端。仓库中的这些目录可直接浏览和编辑。运行完整平台请使用上面的 ZIP，其中保留了源码依赖的模型、历史库和离线环境。

## 长期上线

见 [Render 部署说明](deploy/README.md)。GitHub Actions 会构建和验证 Linux 镜像。
