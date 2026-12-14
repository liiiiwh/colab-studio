# Colab Studio

**English** | [简体中文](README.zh-CN.md)

Turn **Google Colab GPUs + Google Drive** into a local multi-GPU studio for AI inference, training, and fine-tuning — with an autonomous **Pi Agent** and clean local APIs.

## Features

- **Multi-GPU & Instant GPU Reuse** — Run multiple Notebooks across Colab GPUs (`T4`, `L4`, `A100`, `H100`, `G4`) concurrently with VRAM pre-checks, auto queuing, keep-alive, live CU countdown, and cross-Notebook reuse of already-running GPUs.
- **Persistent Google Drive Cache** — Cache Hugging Face models in your Google Drive and load them directly on Colab VMs without per-VM OAuth prompts.
- **Autonomous Pi Agent** — Paste a model URL, prompt, image, or file to auto-adapt Notebooks, verify compatibility before allocating GPUs, steer or stop mid-run, and auto-diagnose failed tests.
- **Interactive Output Previews** — Preview images, video, audio, code/JSON, custom HTML/Canvas/SVG UIs, and interactive 3D `.glb` models in a sandboxed pane.
- **Hot Script Editing & Clean Local APIs** — Edit Notebook scripts live on running GPUs, and call any Notebook from external apps via `POST /api/notebooks/{id}/run` or OpenAI-compatible `/v1/chat/completions`.
- **Cross-Mac Sync & EN / 中文** — Sync settings, Notebooks, and Pi sessions via Google Drive; switch between English (default) and Simplified Chinese anytime.

![Code-Any-Shape Workspace Controls & Live Metrics](docs/screenshots/code-any-shape-top.png)

![Code-Any-Shape Interactive 3D Preview](docs/screenshots/code-any-shape-workspace.png)

## Quick Start

Requires **macOS**, **Python 3.12+** (or [`uv`](https://docs.astral.sh/uv/)), **Node.js 20+**, and a **Google account** with Colab & Drive access.

```bash
git clone https://github.com/liiiiwh/colab-studio.git
cd colab-studio
./start.sh
```

Or double-click `打开推理台.command` in Finder. Dependencies are installed into an isolated environment automatically, and the Web UI opens at `http://127.0.0.1:8870` (loopback-only).

## First-Time Setup

All keys and settings are configured inside the Web UI — no `.env` files needed:

1. **Connect Google** — Authorize Colab and Google Drive in the top bar (automatically restores your Notebooks and settings on a new Mac).
2. **Configure Pi Agent** — Click **Model** in the right panel to select a provider/model and enter your API key.
3. **Adapt & Run** — Paste a Hugging Face URL or task description on the left, click **Auto Adapt**, then click **Start Service** and **Run Test**.
