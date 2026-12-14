# Colab Studio

**English** | [简体中文](README.zh-CN.md)

A lightweight local web console that turns **Google Colab GPUs + Google Drive** into a persistent, multi-GPU inference, training, and fine-tuning studio — with an autonomous **Pi Agent** and clean local HTTP APIs.

## Key Features & Capabilities

| Capability | What It Does |
| --- | --- |
| **Multi-GPU Runtime & Instant GPU Reuse** | Run multiple Notebooks across multiple Colab GPUs concurrently (`T4`, `L4`, `A100`, `H100`, `G4`, plus any newly released Colab GPU synced on refresh). Built-in VRAM pre-checks, `AUTO` GPU rotation, automatic HTTP 503 queuing, always-on keep-alive, live CU remaining time, and **cross-Notebook existing GPU reuse** (take over a running GPU with sufficient VRAM by restarting only the remote Python kernel — no releasing or re-queuing hard-to-get GPUs). |
| **Zero-OAuth Google Drive Model Cache** | Streams Hugging Face weights directly over Drive API v3 between Google Drive and Colab's fast NVMe disk with zero per-VM OAuth prompts, resumable cache scanning, incremental manifests, and non-blocking background uploads for large checkpoints (> 2 GB). |
| **Autonomous Pi Agent with Self-Check & Auto-Fix** | Paste a Hugging Face URL, task prompt, images, or files (drag-and-drop or clipboard paste). Pi inspects `.safetensors` headers, `model_index.json`, and GitHub source code, verifies tensor mapping and PyPI/HF dependencies with **zero GPU cost** before launch, probes live warm GPUs in 1s, supports **mid-run message steering & stop**, auto-diagnoses failed/anomalous **Run Test** logs with visible reminders, and offers **Auto Fix** / **Auto GPU Test** toggles plus configurable timeout (default unlimited). |
| **Interactive Rich Output Previews** | Sandboxed preview frame supporting custom HTML/CSS/JS, Canvas, SVG, audio, video, images, collapsible code/JSON, and built-in interactive 3D `.glb` orbit/wireframe viewers. |
| **Hot Script Editing & Pure-Business APIs** | View and edit Notebook scripts directly in the Web UI (hot-reloading on the already-running GPU), or call any Notebook from external apps via `POST /api/notebooks/{id}/run` and OpenAI-compatible `/v1/chat/completions` without passing GPU/Drive/keep-alive config. |
| **Cross-Machine Sync & EN/ZH Interface** | Settings, Notebooks, and per-Notebook Pi sessions automatically sync to your Google Drive. Switch between English (default) and Simplified Chinese anytime; Pi replies automatically match the active UI language. |

![Code-Any-Shape Workspace Controls & Live Metrics](docs/screenshots/code-any-shape-top.png)

![Code-Any-Shape Interactive 3D Preview](docs/screenshots/code-any-shape-workspace.png)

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

1. **Connect Google**: Click **Connect Google** in the top bar to authorize Colab and Google Drive. On a new Mac, signing into the same Google account automatically restores your settings, Notebooks, and Pi sessions from Drive.
2. **Configure Pi Agent Model**: Click **Model** in the right-hand Pi Agent pane to choose a provider/model (or add a custom OpenAI/Anthropic/Gemini-compatible endpoint) and enter your API key.
3. **Optional Hugging Face Token**: Open **Settings** in the top-right corner if you need gated Hugging Face models.
4. **Adapt & Run**: Paste a Hugging Face model URL or task description in the left sidebar and click **Auto Adapt**, then choose **Queue New GPU** or **Use Existing GPU** and click **Start Service** / **Run Test**.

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
