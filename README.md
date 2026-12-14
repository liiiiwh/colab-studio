# Colab Studio

**English** | [简体中文](README.zh-CN.md)

A lightweight local web console that turns Google Colab GPUs + Google Drive into a persistent, multi-GPU inference, training, and fine-tuning studio — complete with a built-in AI coding agent (Pi Agent) and local HTTP APIs.

![Code-Any-Shape Workspace Controls & Live Metrics](docs/screenshots/code-any-shape-top.png)

![Code-Any-Shape Interactive 3D Preview](docs/screenshots/code-any-shape-workspace.png)

## Features

- **Multi-GPU Colab Runtime Control**: Run multiple Notebooks across multiple Colab GPUs concurrently (`T4`, `L4`, `A100`, `H100`, `G4`, and any new GPUs automatically synced from Colab on refresh), with VRAM pre-checks, `AUTO` GPU rotation, automatic HTTP 503 queuing, always-on keep-alive, and real-time CU remaining time.
- **Persistent Google Drive Cache (Zero Per-VM OAuth)**: Streams cached Hugging Face weights directly over Drive API v3 to Colab's local NVMe disk, with resumable folder scanning, incremental manifests, and non-blocking background upload for large models (> 2 GB).
- **Built-in Pi Agent**: Paste a Hugging Face repo URL, task prompt, images, or files (drag-and-drop or clipboard paste). Pi reads repo docs, writes `load_code` / `run_code` + dependencies + visual input forms + live HUD metrics + custom sandboxed interactive output previews (HTML/JS/Canvas/SVG/3D GLB viewers), and inspects Colab logs to fix errors.
- **Hot Script Editing & Local Business APIs**: Inspect and edit Notebook scripts directly in the Web UI (reusing the already-running GPU), or invoke any Notebook from external apps via `POST /api/notebooks/{id}/run` and OpenAI-compatible `/v1/chat/completions`.
- **Cross-Machine Sync & EN/ZH UI**: Settings, Notebooks, and per-Notebook Pi sessions automatically sync to your Google Drive. Switch between English (default) and Simplified Chinese anytime from the top bar.

## Quick Start (macOS)

### Prerequisites

- **macOS** with **Python 3.12+** (or [`uv`](https://docs.astral.sh/uv/))
- **Node.js 20+** (`npm`) for the built-in Pi Agent
- A **Google account** with Google Colab & Google Drive access

### 1. Clone & Launch

```bash
git clone https://github.com/liiiiwh/colab-studio.git
cd colab-studio
./start.sh
```

You can also double-click `打开推理台.command` in Finder.

`start.sh` automatically:
1. Creates an isolated Python virtual environment (`../.runtime/venv`) via `uv` or `python3 -m venv`.
2. Installs Python dependencies from [`requirements.txt`](requirements.txt).
3. Installs the embedded Pi Agent SDK from [`pi-runtime/package.json`](pi-runtime/package.json).
4. Starts the loopback-only local server (`http://127.0.0.1:8870`) and opens the Web UI in your browser.

> **Tip**: Runtime data (`.colab-panel/`, `.local-inference-key`, `.runtime/`) is stored in the parent directory of the cloned repo so the repository stays clean. Cloning into a dedicated folder (e.g., `~/workspace/colab-studio`) is recommended.

### Manual Install (Optional)

```bash
python3 -m venv ../.runtime/venv
../.runtime/venv/bin/pip install -r requirements.txt
npm --prefix pi-runtime install --no-audit --no-fund
../.runtime/venv/bin/python start.py
```

## First-Time Setup (All in the Web UI)

No `.env` files or hardcoded keys are needed — all credentials and settings are configured inside the Web UI and never stored in this repository:

1. **Connect Google**: Click **Connect Google** in the top bar to authorize Colab and Google Drive. If you switch Macs later, signing into the same Google account automatically restores your settings, Notebooks, and Pi sessions from Drive.
2. **Configure Pi Agent Model**: Click **Model** in the right-hand Pi Agent pane to choose a provider/model (or add a custom OpenAI/Anthropic/Gemini-compatible endpoint) and enter your API key.
3. **Optional Hugging Face Token**: Open **Settings** in the top-right corner if you need gated Hugging Face models.
4. **Adapt & Run**: Paste a Hugging Face model URL or task description in the left sidebar and click **Auto Adapt**, then click **Start Service** and **Run Test**.

## Security Notes

- The web server binds strictly to `127.0.0.1` (loopback only) and generates a per-machine API key outside the repo (`../.local-inference-key`).
- Google OAuth tokens are stored in macOS Keychain; only short-lived access tokens are passed to Colab VMs when Drive API caching is enabled.

## Development & Tests

```bash
# Python unit tests
../.runtime/venv/bin/python -W error -m unittest discover -s tests -p 'test_*.py'

# Frontend & studio tests
node --test tests/test_web_panel.mjs
```
