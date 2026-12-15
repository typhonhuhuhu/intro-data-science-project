# 长期部署到 Render

仓库根目录render.yaml现已提供Blueprint配置。私有镜像凭据名称使用traffic-platform-ghcr，健康检查推荐/api/ready。配置与上线核验见[线上部署交付](ONLINE_STATUS.md)。本文的手动Existing Image流程也可继续使用。

GitHub Actions 从离线 ZIP 取出模型与历史库，在 Linux 上构建镜像，并验证网页、健康接口和两套模型。合并到 `main` 后，验证通过的镜像会发布到仓库关联的私有 GitHub Container Registry。

## 首次创建服务

1. 在仓库的 **Actions → Traffic platform image** 等待 `main` 的工作流通过。
2. 创建 GitHub classic personal access token，授权 `read:packages`。到 **Render → New → Web Service → Existing Image**，镜像填 `ghcr.io/typhonhuhuhu/intro-data-science-project-traffic-platform:latest`。新建 GitHub Registry Credential，用户名填 GitHub 用户名，密码填这个令牌。
3. 选择常驻的 **1 CPU / 2 GB** 实例。镜像内置了只读的 SQLite 历史库，部署无需另外购买磁盘。把 **Health Check Path** 设为 `/api/health`。确认 Render 的价格后创建服务。
4. 用 Render 分配的网址访问 `/overview` 和 `/predict`，实际跑一次情景预测并同时勾选等级研究。Render 的网址可以直接分享。
5. 在 Render 服务的 **Settings → Deploy Hook** 复制私密 URL，在 GitHub 仓库 **Settings → Secrets and variables → Actions** 新建名为 `RENDER_DEPLOY_HOOK` 的仓库密钥。以后合并平台改动时，GitHub Actions 会先验证新镜像，再通知 Render 部署。

更多细节见 [Render 镜像部署](https://render.com/docs/deploying-an-image)和 [部署钩子](https://render.com/docs/deploy-hooks)。
