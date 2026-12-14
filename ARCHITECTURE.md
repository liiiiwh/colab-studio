# ARCHITECTURE

Verified implemented architecture for `local-inference` (**Colab Studio**).

## Overview

`local-inference` is a single-process Python `ThreadingHTTPServer` bound strictly to `127.0.0.1` (default port `8870`) paired with an in-project Node.js Pi SDK bridge (`pi-runtime/pi-bridge.mjs`):
1. **Direct Platform Console (`app.py`, `web/`)**: User directly controls Google OAuth, GPU spec, keep-alive (30m default / always-on `-1`), Drive root & sync, Notebook CRUD/export, Run/Stop, HF token, and Pi model configuration without routing platform settings through an agent.
2. **Embedded Pi SDK Agent (`pi_agent.py`, `pi-runtime/pi-bridge.mjs`)**: Bundles `@earendil-works/pi-coding-agent` v1.8.0 locally with `noTools: "builtin"` + 9 safe native Studio tools (HF Hub search/docs, live runtime & job log inspection, Notebook CRUD).
3. **Google Drive Single Source of Truth (`drive_state.py`)**: All persistent data except local Google OAuth credentials and loopback API key are synced to Google Drive (`colab-inference-cache/`), enabling instant cross-machine restore upon Google sign-in.

Local cache & runtime state live in `..`:
- `../.colab-panel/` — `studio-settings.json`, `drive-sync-status.json`, `notebooks/<id>.json`, `pi-agent/{settings,models,auth}.json`, `pi-agent/sessions/<id>.jsonl`, `job-*.json`, `artifacts/<job_id>/*`, `runtime-state.json`, `last-account.json`, `account-attempt.json`, `address`, locks, launchd plist, `service.log`
- `../.local-inference-key` — primary loopback API Bearer token
- `../.runtime/venv/` — Python virtual environment (`google-colab-cli==0.8.1`)
- `pi-runtime/node_modules/` — project-local `@earendil-works/pi-coding-agent` SDK

## Modules

### Entry & HTTP Router (`打开推理台.command`, `start.py`, `app.py`)
- macOS launcher (auto-installs Python venv + `google-colab-cli==0.8.1` + `pi-runtime` npm deps), `launchctl bootout`/`bootstrap` lifecycle, loopback HTTP router (`GET`/`POST`/`PUT`/`DELETE`), redacted logging, same-origin auto-unlock (`panel_session` cookie), HTTP `206` Range artifact streaming, startup Drive auto-pull, and backward-compatible OpenAI/sync/async APIs.

### Google Drive Cloud State (`drive_state.py`)
- Canonical owner of cross-machine persistence via Google Drive v3 API (`drive.file` scope): syncs `state/{studio-settings,pi-settings,pi-models,pi-auth}.json`, `notebooks/<id>.{json,ipynb}`, and `pi-sessions/<id>.jsonl` with `0o600` local atomic writes and explicit `drive_scope_required`/`drive_sync_failed` error propagation.

### Notebook Store (`notebooks.py`)
- Canonical owner of Notebook CRUD, atomic persistence, URL-normalized `find_by_model` cache reuse, Python `compile()` syntax validation, `ui_schema` validation, `build_run_payload`, `export_ipynb` (nbformat 4.5), and per-Notebook chat history.

### Embedded Pi SDK Bridge (`pi_agent.py`, `pi-runtime/pi-bridge.mjs`)
- Discovers `node` reliably under `launchd` (`PANEL_NODE_BIN`, `PATH`, nvm semver desc, Homebrew, `/usr/local/bin`), invokes `pi-runtime/pi-bridge.mjs` over JSON stdin/stdout for `status`, `catalog`, `configure`, `chat` (with 9 Studio CRUD/read `customTools` + bounded 1-shot syntax/schema repair), and `reset-session`.

### Frontend (`web/index.html`, `web/style.css`, `web/panel.js`)
- Zero-build CSP-compliant 4-zone Studio UI: Top Bar (Account, Drive sync, Warm Runtime keep-alive, Settings), Left Notebooks Library, Center Dynamic Visual Workbench + Live HUD + Outputs + collapsed `脚本与配置`/`API` drawers, Right Pi Agent chat + native `模型配置` panel.

### Colab Backend, HF Hub, Runners, Kernel Executor & Job Queue
- `colab_backend.py`: Google OAuth (`PUBLIC_SCOPES`), Tunnel API (`Client.assign` with `COLAB_CLI_REQUEST_TIMEOUT=180`, `list_assignments`, `unassign`, `get_consumption_user_info`), `propagate_drive_credentials` (`dfs_ephemeral`), `check_connectivity`, `Problem`, `redact_secrets`.
- `hub.py`: HF URL/target resolution, `search_models`, `fetch_repo_docs` (HF metadata + `README.md` + `config.json`/`model_index.json` + linked GitHub `README.md`), runner auto-detection, HF token Keychain storage.
- `runners.py` (pure Python stdlib): 5 concrete runners (`transformers`, `sglang`, `ultralytics`, `diffusers`, `custom`), unified 8-dir Drive layout, on-demand package install, `emit_hud(dict)`, and Drive output mirroring.
- `kernel_step.py`: In-process `ColabRuntime` execution, cancel watcher, redacted log + `COLAB_HUD` streaming, `mount_drive`, file staging with guaranteed temp cleanup.
- `jobs.py`: Persistent FIFO queue, persistent warm runtime lease (`runtime-state.json`), live `job.hud`, artifact store, `infer_sync`, `openai_models`, `openai_chat_completions`.

## Dependencies

Strictly acyclic dependency graph:
```
web/{index.html, style.css, panel.js} --(HTTP/JSON)--> app.py
start.py --> app.py + launchctl + HTTP /health, /api/*
app.py --> colab_backend.py, drive_state.py, hub.py, notebooks.py, pi_agent.py, runners.py, jobs.py
pi_agent.py --> colab_backend.py, notebooks.py, pi-runtime/pi-bridge.mjs --(HTTP loopback tools)--> app.py
drive_state.py --> colab_backend.py, runners.py, requests
notebooks.py --> colab_backend.py, runners.py, requests
jobs.py --> colab_backend.py, hub.py, runners.py, kernel_step.py
kernel_step.py --> colab_backend.py, runners.py, colab_cli.runtime
hub.py --> colab_backend.py, keyring, requests
colab_backend.py --> colab_cli, google-auth, keyring, requests
runners.py --> (Python standard library only)
```
