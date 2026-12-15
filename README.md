# Colab Studio

**English** | [简体中文](README.zh-CN.md)

Turn **Google Colab GPUs + Google Drive** into a local multi-GPU AI studio — with an autonomous **Pi Agent**, interactive previews, and local APIs.

## Highlights

- **Multi-GPU Workbench** — Run and reuse Colab GPUs (`T4` / `L4` / `A100` / `H100` / `G4`) concurrently with auto-queuing and keep-alive.
- **Autonomous Pi Agent** — Paste a model URL, prompt, image, or file to auto-adapt Notebooks and diagnose failures.
- **Drive-Backed Sync & Cache** — Cache model weights and sync Notebooks, settings, and outputs via Google Drive.
- **Rich Previews & Local APIs** — Preview images, video, audio, 3D `.glb`, and custom web/camera UIs; call any Notebook via REST or OpenAI-compatible API.

![Code-Any-Shape Workspace Controls & Live Metrics](docs/screenshots/code-any-shape-top.png)

![Code-Any-Shape Interactive 3D Preview](docs/screenshots/code-any-shape-workspace.png)

## Quick Start

### Homebrew (Recommended, macOS)

```bash
brew install liiiiwh/tap/colab-studio
mycolab start
```

Manage the service anytime:

```bash
mycolab start      # Start service and open Web UI (http://127.0.0.1:8870)
mycolab status     # Check service status, jobs, and active GPUs
mycolab restart    # Restart service
mycolab stop       # Stop service
mycolab logs -f    # Follow service logs
```

### From Source

Requires macOS, Python 3.12+ (or `uv`), and Node.js 20+:

```bash
git clone https://github.com/liiiiwh/colab-studio.git
cd colab-studio
./start.sh
```

## Setup

All keys and settings live in the Web UI (no `.env` required):

1. Click **Connect Google** to link Colab and Google Drive.
2. Open **Model** in the right panel to configure your Pi Agent provider and API key.
3. Paste a model URL or task on the left, click **Auto Adapt**, then **Start Service** and **Run Test**.
