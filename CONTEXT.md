# CONTEXT

Project-specific domain terminology for `local-inference` (**Colab Studio**).

## Domain Terms

**Panel (控制台 / Colab Studio)**
The local loopback web UI served by `app.py` from `web/` (default `http://127.0.0.1:8870`), split into 4 focused zones:
1. Top Bar: Google OAuth, CU balance, Drive sync status, warm GPU runtime keep-alive switcher, and settings drawer.
2. Left Sidebar (`Notebooks`): Saved/reusable Notebook library with quick auto-adapt, blank create, and search.
3. Center Workbench: Direct Colab runtime strip (`GPU`, `保活`, `Google Drive`), dynamic visual form rendered from `ui_schema`, Run/Stop, live HUD cards, stage/log/artifact viewer, one-click `交给 Pi 修复`, and collapsed `脚本与配置` / `API` drawers.
4. Right Sidebar (`Pi Agent`): Embedded Pi SDK multi-turn assistant with native `模型配置` panel.
_Avoid_: legacy mock page

**Notebook App (Notebook 应用)**
A reusable Colab workflow persisted locally at `../.colab-panel/notebooks/<id>.json` and synced automatically to Google Drive (`<drive_root>/notebooks/<id>.json` and `<id>.ipynb`). Supports any Colab workload (`inference`, `training`, `finetune`, `custom`), storing `title`, `kind`, `model`, `description`, `runner`, `recommended_gpu`, `recommended_shape`, `extra_packages`, `trust_remote_code`, `load_parameters`, `default_parameters`, `load_code`, `run_code`, declarative `ui_schema`, `api_example`, and `chat_history`.
_Avoid_: raw prompt preset, hardcoded template

**Embedded Pi Agent (内置 Pi SDK 助手)**
The project-bundled `@earendil-works/pi-coding-agent` TypeScript SDK (`pi-runtime/pi-bridge.mjs`, bridged by `pi_agent.py`) running with `noTools: "builtin"` plus 9 safe native Studio CRUD/read tools (`search_huggingface_models`, `fetch_model_docs`, `get_runtime_status`, `list_jobs`, `get_job_logs`, `list_notebooks`, `create_notebook`, `update_notebook`, `delete_notebook`). Exposes Pi's native 43+ providers, custom OpenAI/Anthropic/Google-compatible endpoints, and thinking levels directly in the Web UI.
_Avoid_: host global `pi` CLI dependency

**UI Schema (声明式可视化界面规范)**
A CSP-safe JSON schema inside each Notebook describing its visual input controls (`textarea`, `text`, `number`, `slider`, `select`, `checkbox`, `image`, `video`, `audio`, `file`), HUD metric definitions (`hud: [{key, label, unit}]`), and output type (`text`, `image`, `video`, `audio`, `boxes`, `json`, `file`). Rendered via DOM APIs in `web/panel.js` without inline scripts or HTML injection.
_Avoid_: raw HTML injection

**Live HUD (实时指标)**
Structured real-time metrics (e.g., `epoch`, `step`, `loss`, `vram_gb`, `progress`) emitted by remote Colab scripts via `emit_hud(dict)` (`COLAB_HUD <json>` stdout lines), parsed by `kernel_step.py`, persisted in `job.hud` by `jobs.py`, and displayed as live cards in the center workbench.
_Avoid_: raw log text

**Google Drive State & Cache (Google Drive 统一存储)**
Single source of truth for all user data beyond local Google OAuth credentials and loopback API key, managed by `drive_state.py` (Drive v3 API via `drive.file` scope) and mounted inside Colab VMs via `dfs_ephemeral` under `<drive_root>` (default `/content/drive/MyDrive/colab-inference-cache`):
- `state/`: `studio-settings.json`, `pi-settings.json`, `pi-models.json`, `pi-auth.json`
- `notebooks/`: `<id>.json`, `<id>.ipynb`
- `pi-sessions/`: `<id>.jsonl`
- `hf/`, `wheels/`, `ultralytics/`, `torch/`, `outputs/`, `datasets/`
Signing in with the same Google account on any computer pulls all settings, Pi model configuration, Notebooks, and sessions back automatically.

**Local API Key (本机 API 密钥)**
The shared Bearer secret stored in `../.local-inference-key` (or `LOCAL_INFERENCE_KEY` env var) for programmatic API clients (`/api/notebooks/{id}/run`, `/api/infer`, `/api/jobs`, `/v1/chat/completions`).
_Avoid_: Google token, HF token

**UI Session / Browser Ticket (浏览器会话 / 一次性票据)**
In-memory loopback tokens issued by `app.py` (`POST /api/ui-session` same-origin auto-unlock + `HttpOnly; SameSite=Strict` `panel_session` cookie for artifact and `.ipynb` downloads; `#ticket` + `/api/browser-claim` kept compatible).
_Avoid_: OAuth token

**Google Account Credentials (Google 账号凭据)**
OAuth2 user credentials stored in macOS Keychain (`local-colab-panel-<path-hash>`, fallback `google-colab-cli`), authorized with `colab_cli.auth.PUBLIC_SCOPES` (including `colaboratory` and `drive.file`).
_Avoid_: service account

**Colab Runtime & Warm Runtime (Colab 运行时 / 持久保活运行时)**
An on-demand remote GPU VM provisioned via `google-colab-cli` Tunnel API (`Client.assign` / `list_assignments` / `unassign`), retained according to `keep_alive_seconds` (default `1800`s = 30 min; `-1` = persistent always-on until manual release; `0` = immediate release; max `86400`s) and persisted across local service restarts in `../.colab-panel/runtime-state.json`.
_Avoid_: daemon VM

**Runner (执行引擎)**
Pluggable remote execution adapter (`runners.py`): `auto`, `transformers`, `sglang`, `ultralytics`, `diffusers`, `custom`.
_Avoid_: worker script

**Job & Artifact (作业 / 输出产物)**
Tracked Colab execution persisted in `../.colab-panel/job-<id>.json` with stages, live logs, `hud` metrics, and binary outputs stored under `../.colab-panel/artifacts/<job_id>/` (and mirrored to `<drive_root>/outputs/<job_id>/` when Drive is mounted).
_Avoid_: inline blob
