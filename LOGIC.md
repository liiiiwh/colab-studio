# LOGIC

Verified workflows, state transitions, rules, and error routes in `local-inference`.

## Workflows

### 1. First-Run / Cross-Machine Onboarding & Google Drive Sync (`app.py`, `drive_state.py`, `web/panel.js`)
1. Same-origin `POST /api/ui-session` unlocks the loopback browser session (`HttpOnly; SameSite=Strict` `panel_session` cookie).
2. **Step 1 — Connect Google Account**: `POST /api/login/start` -> `POST /api/login/finish` authorizes `colab_cli.auth.PUBLIC_SCOPES` (including `colaboratory` & `drive.file`), then automatically runs `DriveStateManager.pull_all(session)` to restore `studio-settings.json`, Pi SDK `settings.json`/`models.json`/`auth.json`, `notebooks/*.json`, `pi-sessions/*.jsonl`, and optional HF token from Google Drive.
3. On subsequent local restarts, `app.py` runs a background startup Drive pull; users can also trigger `POST /api/drive/pull` or `POST /api/drive/push` from the top bar at any time.
4. Every write to Studio settings (`PUT /api/settings`), Pi model config (`PUT /api/pi/config`), HF token (`POST /api/models/token`), or Notebooks (`POST/PUT/DELETE /api/notebooks*`, chat/reset) writes locally atomically (`0o600`) and syncs through to Google Drive, returning visible `drive_sync` status.

### 2. Native Embedded Pi Model Configuration (`pi_agent.py`, `pi-runtime/pi-bridge.mjs`)
- `GET /api/pi/status` and `GET /api/pi/catalog` read Pi SDK's native 43+ built-in providers, custom providers (`models.json`), stored credential flags (`auth.json`, never returning raw API keys), and default model/thinking settings (`settings.json`).
- `GET /api/pi/activity` exposes live Pi execution events (`PI_EVENT` lines streamed over `stderr`: doc fetch, tool start/end, text deltas) so left-side `自动适配`, right-side chat, and `交给 Pi 修复` all stream real-time logs into the right Pi Agent pane.
- `PUT /api/pi/config` updates `settings.json`, `auth.json`, and `models.json` atomically and pushes them to Drive `state/pi-*.json`.

### 3. Autonomous Pi Agent Collaboration & Notebook Caching (`pi_agent.py`, `notebooks.py`, `hub.py`, `app.py`)
1. **Model Search & Auto-Adapt**:
   - Quick-adapt (`POST /api/notebooks` with `auto_adapt: true`): if normalized `model` matches an existing cached Notebook and `force_regenerate` is false, returns the cached Notebook immediately (`cached: true`).
   - Otherwise, or via direct chat (`POST /api/pi/chat` without a Notebook or `POST /api/notebooks/{id}/chat` on the active Notebook), Pi runs via `@earendil-works/pi-coding-agent` with `noTools: "builtin"` + 9 Studio CRUD/read tools:
     - `search_huggingface_models`, `fetch_model_docs`
     - `get_runtime_status`, `list_jobs`, `get_job_logs`
     - `list_notebooks`, `create_notebook`, `update_notebook`, `delete_notebook`
   - When Pi creates or updates a Notebook, validation (`compile()` syntax check + `ui_schema` + `extra_packages`) runs immediately; errors return directly to Pi (or trigger a bounded 1-shot syntax-repair turn for `notebook-json` fallback), and the Web UI refreshes the library and switches active workbench + HUD automatically.
2. **Direct Editing & Export**:
   - Users can directly edit Notebook fields/scripts (`PUT /api/notebooks/{id}`), export `.ipynb` (`GET /api/notebooks/{id}/export.ipynb`), sync to Drive (`POST /api/notebooks/{id}/sync-drive`), or delete (`DELETE /api/notebooks/{id}`) without involving Pi.

### 4. Colab Service Start vs. Call, Live HUD, Persistent Keep-Alive & Drive Outputs (`jobs.py`, `runners.py`, `kernel_step.py`)
- **Start / Warm Service (`POST /api/notebooks/{id}/start`)**: Decoupled from user inputs (`load_only: true`, requires zero prompt/files). Allocates GPU, mounts Google Drive, installs deps, runs `load_code`, retains warm runtime (`keep_alive_seconds` default `1800`, `-1` always-on), and streams live HUD/logs until service is ready for Web quick-test OR any external local API client.
- **Call / Execute Service (`POST /api/notebooks/{id}/run`)**: Maps visual `values` + `files` against `ui_schema` into a `Jobs` execution (reusing the already-warm loaded service when running, or auto-starting on cold call; `async: true` -> HTTP 202 with live polling; default sync -> HTTP 200).
- On mount (`dfs_ephemeral`), Colab creates unified Drive subdirs: `hf/`, `wheels/`, `ultralytics/`, `torch/`, `notebooks/`, `outputs/`, `datasets/`.
- Remote scripts call `emit_hud(dict)` -> `COLAB_HUD <json>` stdout -> intercepted by `kernel_step._StreamLogForwarder` (`on_hud`, never polluting logs) -> persisted live in `job.hud` -> rendered as live metric cards in the UI.
- Artifacts are saved locally under `../.colab-panel/artifacts/<job_id>/` (served with HTTP `206` Range support) and mirrored to `<drive_root>/outputs/<job_id>/` inside the Colab VM.

### 5. Local Programmatic APIs (Backward-Compatible)
- `POST /api/notebooks/{id}/run`
- `POST /api/jobs`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`, `GET /api/jobs/{id}/artifacts/{name}`
- `POST /api/infer`, `GET /v1/models`, `POST /v1/chat/completions`

## Error Routes (Origin -> Intermediate -> Interaction Boundary)

1. **Pi SDK / Node Runtime / Model Config / Recipe Validation Failures**:
   - `pi_agent.py` raises `Problem(503/400/504/502, user_message, code="pi_unavailable"|"pi_model_not_configured"|"pi_timeout"|"pi_failed"|"pi_invalid_recipe", detail=redacted)` while keeping prior valid Notebooks untouched.
   - `app.py` returns exact HTTP status + JSON; `web/panel.js` renders inline chat errors (with a direct `模型配置` button on `pi_model_not_configured`).
2. **Google Drive Sync & Scope Failures**:
   - `drive_state.py` / `notebooks.py` raise `Problem(403/502/503/504, ..., code="drive_scope_required"|"drive_sync_failed"|"drive_network_error", detail=redacted)`.
   - Write-through sync failures return `drive_sync: {ok: false, error, code}` visibly in the response and top-bar Drive pill — never silently ignored.
3. **Google OAuth / Account / HF / Colab Execution / Runtime Release**:
   - Redacted causes propagate cleanly through `Problem`/`HubError` to HTTP JSON and visible UI banners (`drive_auth_required` opens validated `https://` consent link; failed runs show error detail + one-click `交给 Pi 修复`).
