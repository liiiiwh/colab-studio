# Colab Studio

[English](README.md) | **简体中文**

将 **Google Colab GPU + Google Drive** 变成你的本机多卡 AI 工作台，内置自主 **Pi Agent**、交互式预览与本机 API。

## 核心能力

- **多卡工作台** — 多 Notebook 并发调度与复用 Colab GPU（`T4` / `L4` / `A100` / `H100` / `G4`），支持排队与自动保活。
- **Pi Agent 自动适配** — 粘贴模型地址、需求、图片或文件即可自动生成 Notebook 并排查报错。
- **Google Drive 缓存与同步** — 持久化缓存模型权重，跨设备自动同步 Notebooks、配置与产物。
- **交互预览与本机 API** — 支持图片、音视频、3D `.glb` 与自定义网页/摄像头预览，提供 REST 与 OpenAI 兼容接口。

![Code-Any-Shape 控制面板与实时指标](docs/screenshots/code-any-shape-top-zh.png)

![Code-Any-Shape 3D 交互预览](docs/screenshots/code-any-shape-zh.png)

## 快速安装

### Homebrew 一键安装（推荐，macOS）

```bash
brew install liiiiwh/tap/colab-studio
mycolab start
```

常用命令：

```bash
mycolab start      # 启动服务并打开 Web 界面（http://127.0.0.1:8870）
mycolab status     # 查看服务状态、任务与活跃 GPU
mycolab restart    # 重启服务
mycolab stop       # 停止服务
mycolab logs -f    # 实时查看日志
```

### 源码启动

需要 macOS、Python 3.12+（或 `uv`）与 Node.js 20+：

```bash
git clone https://github.com/liiiiwh/colab-studio.git
cd colab-studio
./start.sh
```

## 首次配置

所有密钥和配置均在 Web 界面完成，无需 `.env`：

1. 点击顶部 **关联 Google** 授权 Colab 与 Google Drive。
2. 在右侧 **模型配置** 中选择 Pi Agent 模型并填入 API Key。
3. 在左侧粘贴模型地址或需求，点击 **自动适配**，随后 **启动服务** 并 **执行测试**。
