# Colab Studio

[English](README.md) | **简体中文**

将 **Google Colab GPU + Google Drive** 整合为本机多卡推理、训练与微调工作台，内置自主 **Pi Agent** 与纯业务本机 API。

## 核心特性

- **多 GPU 并发与即时复用** — 支持多 Notebook 同时使用多台 Colab GPU（`T4`、`L4`、`A100`、`H100`、`G4`），内置显存预检、自动排队、保活、实时 CU 剩余时长，以及跨 Notebook 直接复用运行中的 GPU。
- **Google Drive 持久化缓存** — 将 Hugging Face 模型缓存在个人 Google Drive，Colab 开机直接拉取加载，免每次弹窗授权。
- **内置 Pi Agent 自动适配** — 粘贴模型地址、需求、图片或文件即可自动生成并适配 Notebook，开卡前自动预检，支持中途插话纠偏/停止以及测试报错自动排查。
- **富媒体交互预览** — 独立沙箱预览图片、视频、音频、代码/JSON、自定义 HTML/Canvas/SVG 界面与交互式 3D `.glb` 模型。
- **脚本热修改与纯业务 API** — Web 界面直接编辑脚本并在现有 GPU 上热重载；外部应用可通过 `POST /api/notebooks/{id}/run` 或 OpenAI 兼容接口 `/v1/chat/completions` 直接调用。
- **跨设备同步与中英文切换** — 设置、Notebooks 与 Pi 会话自动同步至 Google Drive，右上角一键切换英文（默认）与简体中文。

![Code-Any-Shape 控制面板与实时指标](docs/screenshots/code-any-shape-top-zh.png)

![Code-Any-Shape 3D 交互预览](docs/screenshots/code-any-shape-zh.png)

## 快速启动

需要 **macOS**、**Python 3.12+**（或 [`uv`](https://docs.astral.sh/uv/)）、**Node.js 20+** 以及支持 Colab 和 Drive 的 **Google 账号**。

```bash
git clone https://github.com/liiiiwh/colab-studio.git
cd colab-studio
./start.sh
```

也可以直接双击 `打开推理台.command`。脚本会自动安装隔离依赖并打开本机页面 `http://127.0.0.1:8870`（仅监听本机回环地址）。

## 首次使用

所有密钥和配置均在 Web 界面完成，无需手写 `.env`：

1. **关联 Google** — 点击顶部 **关联 Google** 授权 Colab 与 Drive（换新电脑自动拉回已有 Notebooks 与配置）。
2. **配置 Pi Agent** — 点击右侧 **模型配置** 选择模型并填入 API Key。
3. **适配并运行** — 在左侧粘贴模型地址或需求，点击 **自动适配**，再点击 **启动服务** 与 **执行测试**。
