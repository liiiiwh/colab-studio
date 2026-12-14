# Colab Studio

[English](README.md) | **简体中文**

一个轻量级本机 Web 控制台，将 Google Colab GPU 与 Google Drive 整合为支持多卡并发、持久缓存的通用推理、训练与微调工作台，内置 AI 助手（Pi Agent）与本机 HTTP API。

![Code-Any-Shape 控制面板与实时指标](docs/screenshots/code-any-shape-top-zh.png)

![Code-Any-Shape 3D 交互预览](docs/screenshots/code-any-shape-zh.png)

## 核心功能

- **多 Notebook 多 GPU 并发管理**：支持同时启动多个 Notebook 与多个 Colab GPU（`T4`、`L4`、`A100`、`H100`、`G4`，点击刷新可自动同步 Colab 新增的可用 GPU），内置显存预检、`AUTO` 自动轮询换卡、HTTP 503 自动排队、默认一直保活及实时 CU 剩余可用时长。
- **Google Drive 持久化模型缓存（免逐机弹窗授权）**：通过 Drive API v3 直接在 Colab 高速 NVMe 盘与 Google Drive 之间拉取/备份 Hugging Face 模型，支持断点扫描跳过重传、增量 manifest 落盘，以及大权重（> 2 GB）后台异步备份。
- **内置 Pi Agent 自动适配与富媒体预览**：支持直接粘贴或拖拽图片、代码文件、Hugging Face 仓库地址或需求描述；Pi 会自动读取文档生成加载与运行脚本、依赖、可视化输入控件、实时指标 HUD，以及沙箱隔离的交互式输出预览（支持 HTML/JS/Canvas/SVG 与内置 3D GLB 模型交互预览），并可读取运行日志一键排错修复。
- **脚本热修改与纯业务 API**：可在工作台直接查看和编辑 Notebook 脚本（复用已启动的同一块 GPU 无需重建 VM），外部应用可通过 `POST /api/notebooks/{id}/run` 或 OpenAI 兼容接口 `/v1/chat/completions` 直接调用。
- **跨设备自动同步与中英文切换**：工作台设置、Notebooks 与每个项目的 Pi 会话自动同步至你的 Google Drive；右上角可一键切换英文（默认）与简体中文，Pi Agent 也会自动按当前界面语言回复。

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
4. **适配并运行**：在左侧输入模型地址或需求并点击 **自动适配**，完成后点击 **启动服务** 与 **执行测试**。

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
