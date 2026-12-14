# 方案一部署指南：无 GPU 主站 + 阿里云函数计算 (FC 3.0) GPU 弹性分轨

本架构把重计算的 **Meta Demucs (`htdemucs_6s`) 6 轨分轨** 拆到阿里云函数计算 FC 3.0 GPU 实例上执行：
- **没人使用时自动缩容到 0，零显卡待机费**
- **来请求时 T4 / Ada GPU 约 3–6 秒完成一首 3–4 分钟歌曲的 6 轨分离**
- **你的无 GPU 主站完全不需要安装 `torch` / CUDA**，2 核 2G–4G 内存即可稳定运行前端、Spotify Basic Pitch ONNX、Librosa DSP 与乐谱编排。

---

## 第 1 步：把 GPU 分轨镜像推到阿里云容器镜像服务 (ACR)

> 建议选择与你的主站**同一地域**（例如杭州 `cn-hangzhou` 或深圳 `cn-shenzhen`），延迟最低且免跨区带宽费。

1. 在 [阿里云 ACR 控制台](https://cr.console.aliyun.com/) 开通个人版（免费）并创建一个命名空间与镜像仓库 `tabcraft-demucs-gpu`。
2. 在本地电脑（或任意有 Docker 的机器）构建镜像并推送（镜像内已通过阿里源加速并**预打包好了 `htdemucs_6s` 权重**，冷启动极快）：

```bash
cd tabcraft/deploy/aliyun_fc_gpu

# 1. 登录阿里云 ACR（替换为你的地域和账号）
docker login --username=<你的阿里云账号> registry.cn-hangzhou.aliyuncs.com

# 2. 构建 GPU 镜像（国内镜像源加速）
docker build --platform linux/amd64 -t registry.cn-hangzhou.aliyuncs.com/<你的命名空间>/tabcraft-demucs-gpu:v1 .

# 3. 推送到 ACR
docker push registry.cn-hangzhou.aliyuncs.com/<你的命名空间>/tabcraft-demucs-gpu:v1
```

---

## 第 2 步：在阿里云函数计算 FC 3.0 创建 GPU 函数

### 方式 A：使用 Serverless Devs CLI 一键部署（推荐）
模板文件已准备好在 [`deploy/aliyun_fc_gpu/s.yaml`](aliyun_fc_gpu/s.yaml)：

```bash
# 修改 s.yaml 中的 image 为你刚推送的 ACR 地址后执行：
export DEMUCS_API_TOKEN="$(openssl rand -hex 24)"
echo "请记住你的密钥: $DEMUCS_API_TOKEN"
s deploy
```

部署成功后，终端会输出公网 HTTP 触发器 URL（形如 `https://tabcraft-demucs-gpu-xxx.cn-hangzhou.fcapp.run`）。

### 方式 B：在阿里云 FC 3.0 网页控制台手动创建
1. 进入 [阿里云函数计算 FC 3.0 控制台](https://fcnext.console.aliyun.com/) → **创建函数** → **Web 函数 / 容器镜像**。
2. **容器镜像**：选择刚刚推送到 ACR 的 `tabcraft-demucs-gpu:v1`，监听端口填 **`9000`**。
3. **实例配置（关键省钱项）**：
   - **实例类型**：弹性实例 GPU（`T4 16GB / fc.gpu.tesla.1` 性价比最高）
   - **规格**：`4 vCPU + 16 GB 内存 + 16 GB GPU 显存`
   - **最小实例数（预留）**：**`0`**（无人使用 0 费用）
   - **单实例并发度**：**`1`**（防止多个并发分轨同时争抢显存）
   - **请求超时**：**`300` 秒**
4. **健康检查与生命周期**：
   - 健康检查路径：`GET /health`
   - **Initializer 回调**：`POST /initialize`（超时 `60s`，让 FC 在冷启动阶段就把模型加载进显存）
5. **环境变量**：添加 `DEMUCS_API_TOKEN=<自定义随机长密钥>`（用于接口 Bearer 鉴权）。
6. **触发器**：创建 HTTP 触发器，复制公网访问域名。

---

## 第 3 步：在你现有的无 GPU 服务器部署主站

你的无 GPU 服务器上**无需安装 PyTorch 和 Demucs**（安装包从 4 GB 降到约 300 MB）：

### 方式 1：直接 Python 启动
```bash
git clone <你的仓库或上传 tabcraft 目录>
cd tabcraft

# 安装轻量无 PyTorch 主站依赖
python3 -m pip install -r deploy/main_cpu_server/requirements.txt
python3 -m pip install --no-deps basic-pitch

# 配置阿里云 FC GPU 地址与密钥
cp .env.example .env
vim .env
# 填入：
# DEMUCS_MODE=remote
# DEMUCS_REMOTE_URL=https://tabcraft-demucs-gpu-xxx.cn-hangzhou.fcapp.run
# DEMUCS_REMOTE_TOKEN=你刚才生成的密钥

python3 run.py
```

### 方式 2：Docker 启动（在 `tabcraft` 根目录执行）
```bash
docker build -f deploy/main_cpu_server/Dockerfile -t tabcraft-web:v1 .
docker run -d --name tabcraft -p 8000:8000 --env-file .env tabcraft-web:v1
```

---

## 第 4 步：Nginx 反向代理与验证

如果主站前面挂了 Nginx + HTTPS，请把超时调高，防止首次冷启动或长歌曲分轨报 504：

```nginx
location / {
    proxy_pass http://127.0.0.1:8000;
    client_max_body_size 55m;
    proxy_read_timeout 180s;
    proxy_send_timeout 180s;
}
```

配置完成后，访问主站：
1. 页面右下角 **「4. AI 6轨音源分离」** 徽章应显示 **`htdemucs_6s · 云端 GPU 加速`**。
2. 也可以直接请求 `/api/health` 检查返回中是否包含 `"demucs_backend": "remote"` 与 `"torch_device": "remote-gpu"`。
