# 线上部署交付

采用GitHub Actions构建并验证Linux镜像，再由Render常驻运行同一个前后端服务。前端与API同源，七个路由和自由输入模型推理均由同一服务提供。GitHub Pages不能运行本项目的Python服务。

## 本次新增

根目录render.yaml描述1 CPU、2GB内存的Render镜像服务，地区建议新加坡。创建前确认Render当前报价。实例名称、地区和资源档位是部署建议，不表示服务已经购买或创建。

Render工作区需要先登记名称为traffic-platform-ghcr的镜像仓库凭据，使用有read:packages权限的GitHub令牌。令牌通过Render凭据界面保存，不能写入仓库。然后在Blueprint创建界面选本仓库main及根目录render.yaml，或沿用Existing Image流程。

健康路径为/api/ready，检查页面、统计、模型及历史库文件是否就绪。/api/health保留存活检查。Docker使用非root用户，公开0.0.0.0:$PORT。镜像标签可使用Git提交SHA固定版本，回滚时选择上一个已通过测试的SHA。

CI在2GB内存限制下验证七个页面、全部格网、历史查询、排序、八策略队列、历史回放和两套情景模型，然后发布GHCR镜像。CI同时上传traffic-platform-online-source源码ZIP，保留30天，模型运行资产继续来自已存在的LFS交付包及镜像。

源码ZIP中的LFS文件是指针，不能当成完整模型包直接运行。需要完整文件时使用git lfs pull，或直接使用已发布镜像。未将Windows Python环境当作Linux依赖，容器从requirements文件安装对应Linux包。

## 发布与连接

1. 等待main对应的Traffic platform image工作流成功，使用其中公布的镜像SHA。
2. 连接Render账号，确认实例价格，配置上述私有镜像凭据后创建或更新服务。
3. 打开分配的onrender.com网址，检查/overview、/predict和/api/ready，运行一条样例预测。
4. 将Render服务的私密Deploy Hook保存在仓库Actions密钥RENDER_DEPLOY_HOOK中。没有该密钥时CI会明确提示尚未连接Render，仍可构建和发布镜像。

镜像推送成功只说明可部署，公开网站需要Render服务实际启动并通过网址验收。当前GitHub凭据有push权限，没有admin权限，不能代替仓库所有者配置Actions密钥。Render登录、镜像凭据及服务创建需要对应账号授权，不能使用GitHub源码仓库地址充当线上应用地址。

## 模型范围

复用已有CatBoost时长三分类和二级、四级条件等级模型。本次部署没有训练完整四分类，也没有改变等级分类的研究限制或时长模型准确率。所有模型仍仅用于历史情景研究。

## 参考

GitHub Pages说明 https://docs.github.com/en/pages/getting-started-with-github-pages/what-is-github-pages

Render预构建镜像 https://render.com/docs/deploying-an-image

Render Blueprint规范 https://render.com/docs/blueprint-spec
