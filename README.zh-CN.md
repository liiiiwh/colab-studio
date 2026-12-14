# Colab Studio

[English](README.md) | **简体中文**

一个轻量级本机 Web 控制台，将 **Google Colab GPU + Google Drive** 整合为支持多卡并发、跨项目复用 GPU 与持久缓存的通用推理、训练与微调工作台，内置具备自动预检能力的 **Pi Agent** 与纯业务本机 HTTP API。

## 核心特性与功能

| 特性 | 说明 |
| --- | --- |
| **多 GPU 并发与跨 Notebook 复用已有 GPU** | 支持同时运行多个 Notebook 与多台 Colab GPU（`T4`、`L4`、`A100`、`H100`、`G4`，刷新自动同步 Colab 新增可用 GPU）。内置显存预检、`AUTO` 自动轮询换卡、HTTP 503 自动排队、默认一直保活、实时 CU 剩余可用时长；当已有显存足够的运行中 GPU 时，可在其他 Notebook 直接选择**复用现有 GPU**（仅重启远程内核清显存、不释放 VM，避免释放后重新排队抢不到卡）。 |
| **Google Drive 持久化模型缓存（免逐机弹窗授权）** | 通过 Drive API v3 直接在 Google Drive 与 Colab 高速 NVMe 盘之间拉取/备份 Hugging Face 权重，免每次开机浏览器授权，支持断点扫描跳过重传、增量 manifest 落盘，以及大权重（> 2 GB）后台异步上传。 |
| **内置 Pi Agent 自动适配、预检自查与测试自修复** | 支持粘贴或拖拽图片、代码文件、Hugging Face 仓库地址或需求描述。Pi 可直读 `.safetensors` 权重头、`model_index.json` 与 GitHub 源码，在开卡前**零 CU 预检**权重映射、PyPI/HF 依赖与常见脚本陷阱；暖机上可 1 秒只读探针诊断，支持**执行中途插话纠偏与随时停止**；在你点击**执行测试**出现报错或日志异常时自动读取日志、更新 Notebook 并弹窗提醒，并在输入区提供**自动排错**与**自动 GPU 实测**开关及可配置超时（默认 `0` 不限时）。 |
| **富媒体沙箱交互预览** | 独立沙箱预览画布，支持 Agent 自定义 HTML/CSS/JS、Canvas、SVG、音视频、图片、折叠代码/JSON 预览以及内置 3D `.glb` 交互式模型查看器。 |
| **脚本热修改与纯业务 API** | 支持在 Web 界面直接查看和修改 Notebook 脚本并复用当前暖 GPU 热重载；外部业务应用可通过 `POST /api/notebooks/{id}/run` 或 OpenAI 兼容接口 `/v1/chat/completions` 直接调用，无需传入 GPU/Drive/保活配置。 |
| **跨设备自动同步与中英文切换** | 设置、Notebooks 与每个项目的 Pi 会话自动同步到你的 Google Drive；右上角一键切换英文（默认）与简体中文，Pi Agent 回复与运行日志同步跟随当前语言。 |

![Code-Any-Shape 控制面板与实时指标](docs/screenshots/code-any-shape-top-zh.png)

![Code-Any-Shape 3D 交互预览](docs/screenshots/code-any-shape-zh.png)

## 快速启动（macOS）

### 环境要求

- **macOS** + **Python 3.12+**（或 [`uv`](https://docs.astral.sh/uv/)）
- **Node.js 20+**（`npm`，用于内置 Pi Agent）
- 拥有 Google Colab 与 Google Drive 访问权限的 **Google 账号**

### 1. 克隆并一键启动

```bash
git clone https://github.com/liiiiwh/colab-studio.git
cd colab-studio
./start.sh
```

也可以在访达中直接双击 `打开推理台.command`。

启动脚本会自动完成：
1. 优先通过 `uv`（缺失时自动回退 `python3 -m venv`）创建独立虚拟环境（`../.runtime/venv`）。
2. 按 [`requirements.txt`](requirements.txt) 安装 Python 依赖。
3. 按 [`pi-runtime/package.json`](pi-runtime/package.json) 安装内置 Pi Agent SDK 依赖。
4. 启动仅监听本机回环地址的后台服务（`http://127.0.0.1:8870`）并自动打开浏览器。

> **提示**：运行数据（`.colab-panel/`、`.local-inference-key`、`.runtime/`）会生成在仓库目录的上一级目录，保持代码仓库干净；建议将仓库放在独立父目录（例如 `~/workspace/colab-studio`）下运行。

### 手动安装（可选）

```bash
python3 -m venv ../.runtime/venv
../.runtime/venv/bin/pip install -r requirements.txt
npm --prefix pi-runtime install --no-audit --no-fund
../.runtime/venv/bin/python start.py
```

## 首次配置（全部在 Web 界面完成）

无需手写 `.env` 或修改代码，所有账号授权与 API Key 均在 Web 界面配置，不会写入本仓库：

1. **关联 Google 账号**：点击顶部 **关联 Google** 完成 Colab 与 Google Drive 授权。换新电脑后授权同一账号即可自动拉回之前的设置、Notebooks 和 Pi 会话。
2. **配置 Pi Agent 模型**：点击右侧 Pi Agent 顶部的 **模型配置**，选择提供商与模型（或添加自定义 OpenAI/Anthropic/Gemini 协议接口）并填入 API Key。
3. **可选 Hugging Face 令牌**：如需下载受限模型，在右上角 **设置** 中填入 HF Token。
4. **适配并运行**：在左侧输入模型地址或需求并点击 **自动适配**，在 GPU 列表选择**新排队申请**或**复用现有 GPU**，点击 **启动服务** 与 **执行测试**。

## 安全说明

- 服务仅监听 `127.0.0.1`，本机 API 密钥保存在仓库外的 `../.local-inference-key`。
- Google OAuth 凭证保存在 macOS 钥匙串中，启用 Drive 缓存时仅向 Colab VM 传递短时效访问令牌。

## 开发与测试

```bash
# Python 单元测试
../.runtime/venv/bin/python -W error -m unittest discover -s tests -p 'test_*.py'

# 前端工作台测试
node --test tests/test_web_panel.mjs
```
