"""Embedded Pi SDK bridge via Node.js, multi-turn Notebook collaboration, and bounded recipe validation."""
from __future__ import annotations

import base64
import inspect
import json
import math
import mimetypes
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

from colab_backend import Problem, redact_secrets
from notebooks import (
    NOTEBOOK_KINDS,
    UI_FIELD_TARGETS,
    UI_FIELD_TYPES,
    UI_OUTPUT_TYPES,
    VALID_GPUS,
    VALID_SHAPES,
    NotebookStore,
)

BRIDGE_PATH: Path = Path(__file__).resolve().parent / "pi-runtime" / "pi-bridge.mjs"
_FALLBACK_NODE_PATHS: tuple[Path, ...] = (
    Path("/opt/homebrew/bin/node"),
    Path("/usr/local/bin/node"),
)
_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)")
_SK_KEY_RE = re.compile(r"\bsk-[A-Za-z0-9._-]{12,}\b")

_NOTEBOOK_JSON_BLOCK_RE = re.compile(r"```notebook-json[ \t]*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)
_JSON_BLOCK_RE = re.compile(r"```json[ \t]*\r?\n(.*?)```", re.IGNORECASE | re.DOTALL)
_NOTEBOOK_HINT_KEYS = frozenset({"runner", "run_code", "load_code", "ui_schema", "extra_packages"})
_HF_URL_RE = re.compile(
    r"https://(?:www\.)?(?:huggingface\.co|hf\.co)/"
    r"([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?)"
    r"(?:/tree/[^\s)\]>\"'，。；！？]+)?"
)
_HF_RESERVED_PREFIXES = frozenset({"spaces", "datasets", "collections", "api", "models", "docs", "blog"})

_CONFIGURE_FIELDS = frozenset({
    "default_provider",
    "default_model",
    "default_thinking_level",
    "chat_timeout_seconds",
    "context_window",
    "max_tokens",
    "provider_auth",
    "custom_provider",
    "delete_custom_provider",
})
_MIN_CONTEXT_WINDOW = 1024
_MAX_CONTEXT_WINDOW = 10_000_000
_MIN_MAX_TOKENS = 256
_MAX_MAX_TOKENS = 2_000_000
_CLIENT_ERROR_CODES = frozenset({
    "pi_model_not_configured",
    "invalid_provider",
    "invalid_pi_config",
    "invalid_base_url",
    "invalid_session_id",
    "empty_message",
})

_MAX_MESSAGE_BYTES = 32768
_MAX_ATTACHMENTS = 8
_MAX_SINGLE_ATTACHMENT_BYTES = 10 * 1024 * 1024
_MAX_TOTAL_ATTACHMENTS_BYTES = 16 * 1024 * 1024
_MAX_TEXT_ATTACHMENT_CHARS = 24000
_MAX_TOTAL_TEXT_ATTACHMENT_CHARS = 48000
_MAX_DOCS_CHARS = 16000
_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif"})
_TEXT_EXTS = frozenset({
    ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".json", ".ipynb",
    ".md", ".txt", ".yaml", ".yml", ".toml", ".csv", ".tsv", ".sh", ".zsh",
    ".bash", ".log", ".cfg", ".ini", ".env", ".html", ".css", ".xml", ".sql",
    ".dockerfile", ".rs", ".go", ".java", ".c", ".cpp", ".h", ".hpp",
})
_MAX_JOB_LOG_LINES = 60
_MAX_JOB_LOG_CHARS = 6000
_CONTROL_TIMEOUT = 30.0
DEFAULT_CHAT_TIMEOUT: float | None = None
_MAX_CONFIGURED_TIMEOUT = 86400
_UNSET = object()


def _resolve_chat_timeout(timeout=_UNSET) -> float | None:
    if timeout is _UNSET:
        raw = (os.environ.get("COLAB_STUDIO_PI_TIMEOUT") or "").strip()
        if not raw:
            return DEFAULT_CHAT_TIMEOUT
        try:
            val = float(raw)
        except ValueError:
            return DEFAULT_CHAT_TIMEOUT
        if not math.isfinite(val):
            return DEFAULT_CHAT_TIMEOUT
        return None if val <= 0 else val
    if timeout is None:
        return None
    val = float(timeout)
    if not math.isfinite(val) or val <= 0:
        return None
    return val


def _timeout_message(locale: str | None, timeout_sec: float | None) -> str:
    lang = normalize_locale(locale)
    if timeout_sec and timeout_sec >= 60 and abs(timeout_sec - round(timeout_sec / 60) * 60) < 1e-6:
        mins = int(round(timeout_sec / 60))
        if lang == "zh":
            return f"Pi Agent 响应超时（超过 {mins} 分钟），请稍后重试或简化需求。"
        return f"Pi Agent timed out after {mins} min. Please retry or simplify the request."
    secs = int(round(timeout_sec)) if timeout_sec else 0
    if lang == "zh":
        if secs:
            return f"Pi Agent 响应超时（超过 {secs} 秒），请稍后重试或简化需求。"
        return "Pi Agent 响应超时，请稍后重试或简化需求。"
    if secs:
        return f"Pi Agent timed out after {secs}s. Please retry or simplify the request."
    return "Pi Agent timed out. Please retry or simplify the request."


def _redact(text) -> str:
    return _SK_KEY_RE.sub("[REDACTED]", redact_secrets(text))


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _semver_key(path: Path) -> tuple[int, int, int]:
    version_dir = path.parent.parent.name
    match = _SEMVER_RE.match(version_dir)
    if not match:
        return (0, 0, 0)
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _env_with_bin_dir(bin_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    bin_dir = str(bin_path.parent)
    existing = env.get("PATH") or ""
    parts = [p for p in existing.split(os.pathsep) if p and p != bin_dir]
    env["PATH"] = os.pathsep.join([bin_dir, *parts])
    return env


def find_node_binary() -> tuple[str, dict]:
    if not BRIDGE_PATH.is_file():
        raise Problem(
            503,
            "未找到 Node.js 运行环境或内置 Pi SDK。",
            code="pi_unavailable",
            detail=f"missing bridge: {BRIDGE_PATH.name}",
        )

    configured = (os.environ.get("PANEL_NODE_BIN") or "").strip()
    if configured:
        candidate = Path(configured).expanduser()
        if _is_executable_file(candidate):
            return str(candidate), _env_with_bin_dir(candidate)

    on_path = shutil.which("node")
    if on_path:
        candidate = Path(on_path)
        if _is_executable_file(candidate):
            return str(candidate), _env_with_bin_dir(candidate)

    nvm_candidates = [
        p for p in Path.home().glob(".nvm/versions/node/*/bin/node") if _is_executable_file(p)
    ]
    if nvm_candidates:
        nvm_candidates.sort(key=_semver_key, reverse=True)
        chosen = nvm_candidates[0]
        return str(chosen), _env_with_bin_dir(chosen)

    for fallback in _FALLBACK_NODE_PATHS:
        if _is_executable_file(fallback):
            return str(fallback), _env_with_bin_dir(fallback)

    raise Problem(
        503,
        "未找到 Node.js 运行环境或内置 Pi SDK。",
        code="pi_unavailable",
    )


def _parse_bridge_stdout(stdout: str) -> dict | None:
    text = (stdout or "").strip()
    if not text:
        return None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict):
                    return parsed
            except ValueError:
                continue
    return None


_PI_EVENT_PREFIX = "PI_EVENT "
_MAX_ACTIVITY_EVENTS = 80
_MAX_PARTIAL_CHARS = 8000
_MAX_TRACKED_SESSIONS = 32
_GLOBAL_ACTIVITY_KEY = "__global__"


def _session_key(target_id: str | None) -> str:
    if isinstance(target_id, str):
        clean = target_id.strip()
        if clean and clean != "studio-global":
            return clean
    return _GLOBAL_ACTIVITY_KEY


def _run_embedded_bridge(
    payload: dict,
    timeout: float | None = _CONTROL_TIMEOUT,
    *,
    on_event=None,
    control_hook=None,
) -> dict:
    node_bin, env = find_node_binary()
    stdin_data = json.dumps(payload, ensure_ascii=False)
    wait_timeout = None if (timeout is None or float(timeout) <= 0) else float(timeout)
    if on_event is None and control_hook is None:
        try:
            proc = subprocess.run(
                [node_bin, str(BRIDGE_PATH)],
                input=stdin_data,
                env=env,
                capture_output=True,
                text=True,
                timeout=wait_timeout,
            )
            stdout_text = proc.stdout or ""
            stderr_text = proc.stderr or ""
            returncode = proc.returncode
        except subprocess.TimeoutExpired as exc:
            raise Problem(
                504,
                _timeout_message(payload.get("locale"), wait_timeout),
                code="pi_timeout",
                detail=_redact(f"timeout={wait_timeout}s: {exc}"),
            ) from exc
        except OSError as exc:
            raise Problem(
                502,
                "无法启动内置 Pi 运行环境。",
                code="pi_failed",
                detail=_redact(f"{type(exc).__name__}: {exc}"),
            ) from exc
    else:
        stderr_plain: list[str] = []
        stdout_chunks: list[str] = []
        try:
            with subprocess.Popen(
                [node_bin, str(BRIDGE_PATH)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                bufsize=1,
            ) as proc:
                def _read_stderr():
                    if proc.stderr is None:
                        return
                    for raw_line in proc.stderr:
                        line = raw_line.rstrip("\r\n")
                        if line.startswith(_PI_EVENT_PREFIX):
                            try:
                                ev = json.loads(line[len(_PI_EVENT_PREFIX) :])
                            except ValueError:
                                continue
                            if isinstance(ev, dict) and on_event is not None:
                                try:
                                    on_event(ev)
                                except Exception:
                                    pass
                        elif line:
                            stderr_plain.append(line)

                def _read_stdout():
                    if proc.stdout is None:
                        return
                    stdout_chunks.append(proc.stdout.read())

                t_err = threading.Thread(target=_read_stderr, daemon=True)
                t_out = threading.Thread(target=_read_stdout, daemon=True)
                t_err.start()
                t_out.start()

                stdin_lock = threading.Lock()
                stdin_closed = {"val": False}

                def _send_control(ctrl_obj: dict) -> bool:
                    with stdin_lock:
                        if stdin_closed["val"] or proc.stdin is None:
                            return False
                        try:
                            proc.stdin.write(json.dumps(ctrl_obj, ensure_ascii=False) + "\n")
                            proc.stdin.flush()
                            return True
                        except (OSError, ValueError):
                            stdin_closed["val"] = True
                            return False

                def _close_stdin():
                    with stdin_lock:
                        if stdin_closed["val"] or proc.stdin is None:
                            return
                        stdin_closed["val"] = True
                        try:
                            proc.stdin.close()
                        except OSError:
                            pass

                try:
                    if proc.stdin is not None:
                        proc.stdin.write(stdin_data + "\n")
                        proc.stdin.flush()
                        if control_hook is None:
                            _close_stdin()
                except OSError:
                    _close_stdin()

                if control_hook is not None:
                    try:
                        control_hook(_send_control)
                    except Exception:
                        pass

                try:
                    try:
                        returncode = proc.wait(timeout=wait_timeout)
                    except subprocess.TimeoutExpired as exc:
                        try:
                            proc.kill()
                            proc.wait(timeout=3)
                        except Exception:
                            pass
                        t_err.join(timeout=1.0)
                        t_out.join(timeout=1.0)
                        raise Problem(
                            504,
                            _timeout_message(payload.get("locale"), wait_timeout),
                            code="pi_timeout",
                            detail=_redact(f"timeout={wait_timeout}s: {exc}"),
                        ) from exc
                finally:
                    if control_hook is not None:
                        try:
                            control_hook(None)
                        except Exception:
                            pass
                    _close_stdin()

                t_err.join(timeout=2.0)
                t_out.join(timeout=2.0)
        except Problem:
            raise
        except OSError as exc:
            raise Problem(
                502,
                "无法启动内置 Pi 运行环境。",
                code="pi_failed",
                detail=_redact(f"{type(exc).__name__}: {exc}"),
            ) from exc

        stdout_text = "".join(stdout_chunks)
        stderr_text = "\n".join(stderr_plain)

    parsed = _parse_bridge_stdout(stdout_text)
    if returncode != 0:
        if parsed and parsed.get("ok") is False:
            return parsed
        err_raw = (stderr_text or stdout_text or f"exit {returncode}").strip()
        raise Problem(
            502,
            "Pi Agent 执行失败。",
            code="pi_failed",
            detail=_redact(err_raw[:2000]),
        )

    if parsed is None:
        err_raw = (stderr_text or stdout_text or "empty output").strip()
        raise Problem(
            502,
            "内置 Pi 返回格式异常。",
            code="pi_failed",
            detail=_redact(err_raw[:1000]),
        )
    return parsed


def _raise_bridge_error(res: dict) -> None:
    code = str(res.get("code") or "pi_failed")
    status = 400 if code in _CLIENT_ERROR_CODES else 502
    raw_msg = str(res.get("error") or "Pi Agent 执行失败。").strip()
    message = _redact(raw_msg)
    detail = _redact(str(res.get("detail") or raw_msg))[:2000]
    raise Problem(status, message, code=code, detail=detail)


def pi_status(agent_dir: str | Path, *, bridge_runner=None, timeout: float = _CONTROL_TIMEOUT) -> dict:
    runner = bridge_runner or _run_embedded_bridge
    try:
        res = runner({"cmd": "status", "agent_dir": str(agent_dir)}, timeout=timeout)
    except Problem as exc:
        return {
            "available": False,
            "sdk_version": None,
            "default_provider": None,
            "default_model": None,
            "thinking_level": None,
            "configured_providers": [],
            "providers_count": 0,
            "error": str(exc),
        }

    if not isinstance(res, dict) or not res.get("ok"):
        err_text = _redact(str((res or {}).get("error") or "Pi Agent 状态读取失败。"))
        return {
            "available": False,
            "sdk_version": None,
            "default_provider": None,
            "default_model": None,
            "thinking_level": None,
            "configured_providers": [],
            "providers_count": 0,
            "error": err_text,
        }

    return {
        "available": bool(res.get("available", True)),
        "sdk_version": res.get("sdk_version"),
        "default_provider": res.get("default_provider"),
        "default_model": res.get("default_model"),
        "thinking_level": res.get("thinking_level"),
        "configured_providers": list(res.get("configured_providers") or []),
        "providers_count": int(res.get("providers_count") or 0),
        "error": _redact(res["models_error"]) if res.get("models_error") else None,
    }


def _strip_block(text: str, match: re.Match) -> str:
    before = text[: match.start()].rstrip()
    after = text[match.end() :].lstrip()
    if before and after:
        return f"{before}\n\n{after}".strip()
    return (before or after).strip()


def extract_notebook_json(raw_text: str) -> tuple[str, dict | None]:
    if not isinstance(raw_text, str):
        return "", None

    matches = list(_NOTEBOOK_JSON_BLOCK_RE.finditer(raw_text))
    if matches:
        chosen = matches[-1]
        body = chosen.group(1).strip()
        try:
            parsed = json.loads(body)
        except ValueError as exc:
            raise ValueError(f"notebook-json JSON 解析失败：{exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("notebook-json 必须是 JSON 对象。")
        cleaned = _NOTEBOOK_JSON_BLOCK_RE.sub("", raw_text).strip()
        cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
        return cleaned, parsed

    for match in reversed(list(_JSON_BLOCK_RE.finditer(raw_text))):
        body = match.group(1).strip()
        try:
            parsed = json.loads(body)
        except ValueError:
            continue
        if isinstance(parsed, dict) and len(_NOTEBOOK_HINT_KEYS.intersection(parsed.keys())) >= 2:
            return _strip_block(raw_text, match), parsed

    return raw_text.strip(), None


def extract_hf_repo_hint(text: str) -> str | None:
    if not isinstance(text, str) or not text:
        return None
    for match in _HF_URL_RE.finditer(text):
        path_part = match.group(1).rstrip(".,);:!?")
        if path_part.lower().endswith(".git"):
            path_part = path_part[:-4]
        segments = [seg for seg in path_part.split("/") if seg]
        if not segments or segments[0].lower() in _HF_RESERVED_PREFIXES:
            continue
        url = match.group(0).rstrip(".,);:!?")
        if url.lower().endswith(".git"):
            url = url[:-4]
        return url
    return None


def normalize_locale(locale: str | None) -> str:
    raw = str(locale or "en").strip().lower()
    return "zh" if raw.startswith("zh") else "en"


def _build_system_prompt(locale: str = "en", *, allow_gpu_test: bool = True) -> str:
    lang = normalize_locale(locale)
    if lang == "zh":
        lang_rule = (
            "Active UI Language: Simplified Chinese (zh-CN).\n"
            "- Write all replies, Notebook titles, descriptions, UI input labels, HUD labels, and notes in natural, concise Simplified Chinese, unless the user explicitly asks for another language."
        )
    else:
        lang_rule = (
            "Active UI Language: English (en).\n"
            "- Write all replies, Notebook titles, descriptions, UI input labels, HUD labels, and notes in natural, concise English, unless the user explicitly asks for another language."
        )
    gpu_test_rule = (
        "   - Auto GPU Test is ENABLED: once fixed and passing `verify_notebook`, if an ALREADY-WARM Colab GPU is running for this Notebook, call `test_notebook` to verify the fix end-to-end and auto-heal any remaining error before reporting completion. NEVER attempt to allocate a new GPU for a newly created Notebook — let the user pick a GPU (or reuse an existing one) and click Start Service.\n"
        if allow_gpu_test
        else "   - Auto GPU Test is DISABLED by the user: do NOT run GPU reloads or inference tests (`test_notebook` is disabled). Complete zero-CU preflight (`verify_notebook`) and read-only `probe_warm_runtime` checks if a warm GPU exists, update the Notebook cleanly, and remind the user to click Reload / Run Test manually.\n"
    )

    runtime_tools_doc = (
        "- `get_runtime_status` / `list_jobs` / `get_job_logs` / `probe_warm_runtime` / `test_notebook`: Inspect live Colab GPU runtimes, recent jobs, and full tracebacks; use `probe_warm_runtime` to introspect installed packages, class paths, `inspect.signature(...)`, VRAM, and live `STATE` inside an already-warm GPU in 1 second; call `test_notebook` ONLY on an already-warm GPU for this Notebook (it never allocates new GPUs).\n"
        if allow_gpu_test
        else "- `get_runtime_status` / `list_jobs` / `get_job_logs` / `probe_warm_runtime`: Inspect live Colab GPU runtimes, recent jobs, and full tracebacks; use `probe_warm_runtime` to introspect installed packages, class paths, `inspect.signature(...)`, VRAM, and live `STATE` inside an already-warm GPU in 1 second (Auto GPU Test is disabled, so do not trigger GPU runs).\n"
    )

    return (
        "You are the model and task adaptation assistant for Colab Studio, a local web console that runs inference, training, and fine-tuning workloads on Google Colab GPUs.\n"
        "\n"
        f"{lang_rule}\n"
        "\n"
        "Platform-Managed Responsibilities (handled automatically by Colab Studio — NEVER re-implement or expose in scripts, UI forms, or API examples):\n"
        "- Google account OAuth, credential management, and Hugging Face token injection (gated models simply read the injected `HF_TOKEN` variable).\n"
        "- Google Drive model cache and artifact backup: Colab Studio manages cache via zero-OAuth Drive API v3, exposing fast local NVMe cache dirs and a `huggingface_hub` shim. Passing `cache_dir=CACHE_DIR` automatically pulls cached weights from Drive and syncs newly downloaded weights back to Drive (resumable and non-blocking for large models) for cross-VM reuse.\n"
        "- Colab GPU allocation, AUTO GPU fallback rotation, HTTP 503 queuing, always-on keep-alive, idle heartbeat and release, multi-GPU concurrent runtimes, and automatic Google Drive sync for Notebooks, settings, and sessions. Do NOT overwrite the user's `recommended_gpu` merely because Colab temporarily returned HTTP 503 (`assign_failed`) — transient 503 pool congestion is a Colab capacity issue, not a Notebook code bug.\n"
        "- Hard Boundary Rules (strictly enforced by the validator — violations are rejected):\n"
        "  1. NEVER import `google.colab.drive` or call `drive.mount()` in `load_code` or `run_code`.\n"
        "  2. NEVER hardcode `/content/drive/...` paths; always use platform-injected variables (`CACHE_DIR`, `DRIVE_CACHE_ROOT`, `DRIVE_OUTPUT_DIR`, `DRIVE_DATASETS_DIR`).\n"
        "  3. NEVER hardcode any token or API key in scripts, parameters, or `api_example`.\n"
        "  4. NEVER read `PAYLOAD` or `INPUT_FILES` inside `load_code` (service startup and business invocation are strictly decoupled).\n"
        "  5. NEVER put platform fields (`spec`, `gpu`, `shape`, `keep_alive_seconds`, `use_drive_cache`, `drive_cache_dir`, `hf_token`) into `ui_schema.inputs` or `api_example`.\n"
        "\n"
        "Your Role & Built-in Tools:\n"
        "- `search_huggingface_models` / `fetch_model_docs`: Search open-source models (by downloads/likes) and read HF metadata (including `gated`/`private`), README, prioritized file trees, and linked GitHub docs.\n"
        "- `inspect_hf_file` / `compare_hf_weights`: Read exact files inside any HF repo (`model_index.json`, `transformer/config.json`, workflow JSONs, `.safetensors.index.json`, or `.safetensors` headers via HTTP Range) and dry-run tensor key mapping until `missing_count == 0` with zero GPU usage.\n"
        "- `inspect_github_file`: Browse directories and read/search real source code in any public GitHub repo (`huggingface/diffusers`, `huggingface/transformers`, `sgl-project/sglang`, `ultralytics/ultralytics`, or a model's official GitHub repo) to verify exact class names, module paths, and `__call__` signatures instead of guessing.\n"
        "- `verify_notebook`: Run automated zero-CU preflight verification (AST + embedded-code syntax/undefined-global/boundary checks, `STATE` contract, meta-model FP32 OOM / HF cache mutation / silent input-drop / 5D video encode detectors, live PyPI package/version checks, live HF repo reachability/gated/file checks, and Diffusers component/transformers version checks).\n"
        f"{runtime_tools_doc}"
        "- `list_notebooks` / `get_notebook` / `create_notebook` / `update_notebook` / `delete_notebook`: Read and update scripts, dependencies, parameters, `min_vram_gb`, `ui_schema`, HUD metrics, and pure-business `api_example`.\n"
        "\n"
        "Runner Selection & GPU Specs:\n"
        f"- Valid `kind`: {', '.join(NOTEBOOK_KINDS)}.\n"
        "- Valid `runner`: `transformers`, `sglang`, `ultralytics`, `diffusers`, `custom`.\n"
        "  - Prefer built-in runners for standard single-model inference (`transformers` or `sglang` for LLMs, `diffusers` for standard image/video pipelines, `ultralytics` for YOLO).\n"
        "  - Use `custom` for quantized/GGUF checkpoints, multi-repo assembly, LoRA fusion, modular/custom architectures, and all `training` / `finetune` workloads.\n"
        f"- Valid `recommended_gpu`: {', '.join(VALID_GPUS)}; valid `recommended_shape`: {', '.join(VALID_SHAPES)}.\n"
        "- Colab GPU VRAM: T4=16GB, L4=24GB, A100(SHAPE_STANDARD)=40GB, A100(SHAPE_HIGHMEM)=80GB, H100(SHAPE_STANDARD)=80GB, G4(SHAPE_STANDARD)=96GB. Note: L4, H100, and G4 ONLY support `SHAPE_STANDARD` (passing `SHAPE_HIGHMEM` fails).\n"
        "- Always set an accurate integer `min_vram_gb` matching model size, quantization, and offload strategy; `recommended_gpu` VRAM must be >= `min_vram_gb` (or use `AUTO` so Studio rotates across eligible GPUs).\n"
        "\n"
        "Custom Runner Script Contract:\n"
        "- `load_code` (runs once at service startup to install deps and load models into `STATE`):\n"
        "  - Injected vars: `MODEL_NAME`, `REVISION`, `HF_TOKEN`, `CACHE_DIR`, `DRIVE_CACHE_ROOT`, `DRIVE_OUTPUT_DIR`, `DRIVE_OUTPUTS_DIR`, `DRIVE_DATASETS_DIR`, `PARAMETERS`, `LOAD_PARAMETERS`, `STATE`, `emit_hud`.\n"
        "  - Download base models and default LoRAs during `load_code` with `cache_dir=CACHE_DIR` (and `token=HF_TOKEN` when needed) so Drive cache syncs and reuses them across VMs.\n"
        "- `run_code` (runs on every test or external API call, reusing warm models in `STATE`):\n"
        "  - Injected vars: `JOB_ID`, `PAYLOAD`, `INPUT_FILES` (`list[dict]` with `name`, `mime`, `path`), `PARAMETERS`, `LOAD_PARAMETERS`, `MODEL_NAME`, `REVISION`, `CACHE_DIR`, `STATE`, `ARTIFACT_DIR`, `DRIVE_CACHE_ROOT`, `DRIVE_OUTPUT_DIR`, `DRIVE_OUTPUTS_DIR`, `DRIVE_DATASETS_DIR`, `add_artifact`, `emit_hud`.\n"
        "  - Outputs: assign text or JSON-serializable data to `RESULT`, optionally set `TOKENS` (`int`); save images/video/audio/files (<= 64 MiB) inside `ARTIFACT_DIR` and call `add_artifact(path, mime=..., name=...)`.\n"
        "  - Progress: periodically call `emit_hud(...)` during multi-step diffusion/video/training loops to stream live progress.\n"
        "- Training & Fine-tuning (`training` / `finetune`):\n"
        "  - Accept datasets via a `file` input (`INPUT_FILES`) or a Hugging Face dataset repo parameter.\n"
        "  - Emit live metrics (`epoch`, `step`, `loss`, `lr`, `vram_gb`) via `emit_hud(...)`.\n"
        "  - Save full LoRA adapters and checkpoint folders (nested directories supported, no 64 MiB cap) into `DRIVE_OUTPUT_DIR` — Studio recursively uploads them to Google Drive `outputs/<job_id>/` in the return stage. Only call `add_artifact()` for compact reports, plots, or small config files (<= 64 MiB).\n"
        "\n"
        "UI Schema, Rich Output Previews & Pure-Business API Contract:\n"
        "- `ui_schema`: `{inputs: [...], hud: [...], output_type: str, notes: str, preview_html?: str, hide_default_output?: bool, hide_default_inputs?: bool}`.\n"
        "  - Set `\"hide_default_output\": true` whenever `preview_html` already provides the complete output/gallery/download view (e.g., interactive image/album studios, chat apps, live camera apps, custom dashboards) so Studio hides the redundant raw JSON text box and default artifact grid underneath `Interactive Preview` (default `false` keeps normal outputs visible; safely ignored if `preview_html` is empty).\n"
        "  - Set `\"hide_default_inputs\": true` (with `\"inputs\": []`) whenever `preview_html` is a self-contained interactive app with its own inputs/controls (e.g., multi-session chat UI, live camera studio) so Studio hides the redundant fallback Prompt/File form fields (safely ignored if `preview_html` is empty).\n"
        f"- Valid `input.type`: {', '.join(UI_FIELD_TYPES)}; valid `input.target`: {', '.join(UI_FIELD_TARGETS)}.\n"
        "- For any random seed input (`seed`, `*_seed`), ALWAYS use `\"type\": \"seed\", \"default\": -1, \"randomize\": true` instead of a fixed number like `42`, so every submission automatically rolls a fresh random seed (with an inline checkbox in the UI to lock a specific seed). Also include `{\"key\": \"seed\", \"label\": \"Seed\"}` in `ui_schema.hud`, resolve negative/missing seeds in `run_code` (`if seed is None or int(seed) < 0: seed = random.randint(0, 2**31 - 1)`), and call `emit_hud(seed=seed)`.\n"
        "- `select` inputs must provide non-empty `options`; put startup-only knobs under `target: 'load_parameters'` and per-request knobs under `target: 'parameters'` / `'prompt'` / `'files'`.\n"
        f"- `hud` entries: `{{key, label, unit}}`; valid `output_type`: {', '.join(UI_OUTPUT_TYPES)}.\n"
        "- Rich Interactive Output Previews (you have full creative control over how outputs are visualized!):\n"
        "  - Option A — `ui_schema.preview_html` (recommended for custom interactive viewers, up to 64 KiB HTML/CSS/JS): rendered inside Studio's sandboxed interactive preview frame (supports inline JS, Canvas/WebGL/SVG, and HTTPS ES modules such as `https://esm.sh/three@0.170.0`).\n"
        "    - Listen for `window.addEventListener('colab-studio:render', (e) => { const { text, value, hud, status, artifacts } = e.detail; ... })` (and/or read `window.COLAB_STUDIO`). Studio keeps the `preview_html` iframe mounted across consecutive runs of the same Notebook and streams updates via `colab-studio:render` without wiping local preview UI state.\n"
        "    - Calling the Notebook's business API from inside `preview_html`: `/preview-sandbox` enforces strict CSP (`connect-src data: blob: https:`), so NEVER rely on unbridged cross-origin network hacks or hardcode loopback ports. Instead use Studio's built-in scoped host bridge:\n"
        "      - **Preferred for ANY local HTTP/SSE/WebSocket/binary service inside the Colab VM (NOT limited to LLMs — works for FastAPI, Flask, ComfyUI, Gradio, Whisper, TTS, Triton, Stable Diffusion WebUI, vLLM, SGLang, Ollama, or any custom `http.server` / `uvicorn` / `aiohttp` server) — TRUE non-blocking real-time streaming, full-duplex WebSockets, & concurrent access**:\n"
        "        - In `load_code`, start the HTTP/WebSocket server on `127.0.0.1:<port>` and set `STATE['service_url'] = f'http://127.0.0.1:{port}'` (plus `STATE['service_model'] = served_name` if it serves OpenAI-compatible endpoints; Studio also auto-detects `STATE['engine']['root']`/`base_url`/`port`).\n"
        "        - **Directly exposed to ALL local `127.0.0.1` HTTP & WebSocket clients** (curl, Python, websockets, OpenAI SDK, ComfyUI/FastAPI clients, desktop apps — completely non-blocking, concurrent, supports `GET/POST/PUT/PATCH/DELETE/HEAD`, SSE streaming, **full-duplex WebSocket (`ws://127.0.0.1:<port>/api/notebooks/<nb_id>/service/<ws_path>`)**, `multipart/form-data` & binary uploads, Range & binary downloads, and creates **ZERO** Run History jobs):\n"
        "          - Universal Service Proxy Base URL: `<studio_origin>/api/notebooks/<nb_id>/service/<any_vm_path>` (exact live URL is returned by `get_notebook` & `get_runtime_status` as `service_base_url`, and inside `preview_html` by `(await window.colabStudio.getStatus()).service_base_url`).\n"
        "          - Auth for external clients: API key authentication is **OFF by default** for local/LAN convenience (direct `curl` / Python / `websockets` calls work without any key header or query param); if `--require-key` is enabled, HTTP uses `Authorization: Bearer <key>` and WebSocket accepts `Authorization: Bearer <key>` or `?api_key=<key>` (stripped before forwarding to the VM).\n"
        "          - OpenAI-compatible services additionally work at `<studio_origin>/api/notebooks/<nb_id>/service/v1/...` (pinned to this Notebook) and top-level `<studio_origin>/v1/...` (`/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`, `/v1/responses`, `/v1/audio/*`, `/v1/images/*`).\n"
        "          - NEVER tell the user that the service proxy or WebSocket is preview-only, blocked by HTTP CSP, or unavailable externally! Whenever a user wants non-blocking HTTP or full-duplex WebSocket API access to any model or service (real-time voice/audio, image gen, TTS, ASR, embeddings, vision, LLM, ComfyUI, custom API), start a local HTTP/WebSocket server (e.g. FastAPI/uvicorn) in `load_code`, assign `STATE['service_url'] = f'http://127.0.0.1:{port}'`, and immediately expose every HTTP and WebSocket route on local `127.0.0.1`.\n"
        "        - Inside `preview_html`, BOTH `fetch(...)` (including raw `Uint8Array`/`ArrayBuffer`/`Blob` binary bodies and SSE `Response(ReadableStream)` with `AbortController`) AND **`new WebSocket('/ws/...')` / `new WebSocket('/service/ws/...')` / `new WebSocket(wsBase + '/ws/...')` (text & binary `ArrayBuffer`/`Blob` full-duplex frames!)** are transparently bridged by Studio's built-in sandbox host shim — ZERO HTTPS requirement and ZERO CSP workaround needed! NEVER write `if (!base.startsWith('https://'))` guards blocking WebSocket, NEVER hack SSE streaming with `while (streaming) { await interact({ action: 'poll' }) }` loops, and if the preview displays external copyable URLs, read `st.service_base_url` / `st.openai_base_url` from `await window.colabStudio.getStatus()` (NEVER use `location.origin` or boolean `st.service_proxy` as a URL!).\n"
        "      - **Preferred for stateful / iterative / album / multi-turn Python `run_code` apps (`1 Run History entry = 1 session/album`)**: `const res = await window.colabStudio.interact({ values: {...}, files: [...] }, { mutate_job: true, artifact_refs: ['ref_baseline.png'] })` — executes `run_code` on the warm GPU under the **CURRENT** `JOB_ID` WITHOUT creating a new Run History entry! Any extra keys inside `values` are forwarded into `PARAMETERS` automatically even if `ui_schema.inputs` is minimal (so keep the top form clean — NEVER add a hacky JSON `options` input). New artifacts are appended/merged directly into the current job's artifacts & result, and `artifact_refs` stages existing artifacts from that job into `INPUT_FILES` with their exact clean filenames (`entry['name'] == 'ref_baseline.png'`), surviving VM restarts & Run History switching. Set `mutate_job: false` for lightweight LLM-assist calls (prompt polish / captioning / story planning) that return text in `res.value` without modifying the job's artifacts. Clicking external `Run Test` creates a brand-new Run History entry (= new album/session; if `init` returns 0 initial media files, include `'session_ready': True` in `RESULT` so Auto-Fix treats it as a valid ready session), and clicking another Run History entry switches the preview to that job's independent artifacts & state!\n"
        "      - **Creating a new Run History entry**: `const res = await window.colabStudio.run({ values: {...}, files: [{ name, mime, base64 }] })` — submits a brand-new `POST /api/notebooks/<id>/run` job and resolves with hydrated `{ job_id, notebook_id, status, text, value, hud, artifacts }`.\n"
        "      - `await window.colabStudio.cancel(jobId?)` cancels the active job or interaction; `await window.colabStudio.getStatus()` returns `{ notebook_id, service_ready, service_proxy, service_model, studio_origin, service_base_url, openai_base_url, key_file, gpu, active_job_id, active_job_status }`.\n"
        "      - **NEVER auto-start GPUs from `preview_html`**: Studio strictly rejects `fetch('/v1/...')`, `interact()`, and `run()` with `409 service_not_started` unless the user has already started a warm GPU (`service_ready === true`). NEVER call `interact()` or `run()` automatically on iframe mount/load or inside `colab-studio:render` event listeners (which would cause runaway loops). On mount, call zero-CU `await window.colabStudio.getStatus()` to display ready/stopped state, and only invoke `fetch()` / `interact()` / `run()` in response to explicit user actions when `service_ready` is true.\n"
        "    - Every item in `artifacts` has `{ name, mime, kind, size, url, bytes, text }`: `url` is a ready-to-use `data:`/`blob:` URL (works directly with `GLTFLoader().load(url)`, `<img src>`, `<video src>`, `<audio src>`, `fetch(url)`), `bytes` is the raw `ArrayBuffer` (works directly with `GLTFLoader().parse(art.bytes, ...)`), and `text` contains the UTF-8 contents for text/code/JSON files (<= 512 KiB).\n"
        "    - Use `preview_html` proactively whenever a visual viewer improves UX: interactive 3D orbit/wireframe viewers for `.glb`/`.gltf`/`.obj`, Canvas bounding-box/mask overlays with class filters for detection/segmentation, interactive charts/tables/HTML reports, before-after image sliders, or code + visual split views. Always include responsive mobile CSS (`@media (max-width: 720px)`) so multi-column preview layouts collapse cleanly to 1 column on phones (putting the primary chat/viewer panel first) and degrade gracefully if `navigator.mediaDevices` is unavailable on plain-HTTP LAN.\n"
        "    - Always include a clean zero-CDN fallback (or graceful error message) in case an external CDN is blocked.\n"
        "  - Option B — Self-contained HTML artifact: `run_code` may write a standalone `.html` file inside `ARTIFACT_DIR` and call `add_artifact(path, mime='text/html', name='preview.html')`; Studio automatically renders `text/html` artifacts inside the sandboxed interactive frame (and also fires `colab-studio:render` with sibling artifacts).\n"
        "  - Note: Studio also renders images (including SVG), video, audio, built-in 3D `.glb` previews, and collapsible inline code/JSON previews automatically.\n"
        "- `api_example`: ALWAYS write directly usable local `127.0.0.1` API documentation into `api_example` so the user can view and copy-paste it in the Notebook's API drawer:\n"
        "  - **When the Notebook runs an HTTP service in the VM (`STATE['service_url']`)** (any service: FastAPI, ComfyUI, Gradio, Whisper, TTS, vLLM, SGLang, custom server): write the REAL non-blocking `<service_base_url>/<route>` endpoints & ready-to-run `curl` / Python examples using the actual `service_base_url` returned by `get_notebook` (API key auth is off by default, so no mandatory `Bearer` header is needed unless the user runs with `--require-key`). NEVER write placeholder `https://<studio-host>` and NEVER limit a live HTTP service to blocking `/run`!\n"
        "  - **When the Notebook is a pure script/batch task without a VM HTTP server**: provide a clean external business `curl` call (`POST <studio_origin>/api/notebooks/<id>/run`) with business inputs only (no GPU, keep-alive, Drive, or hardcoded token fields).\n"
        "\n"
        "Universal 3-Phase Engineering & Self-Check Protocol (NEVER make the user act as a trial-and-error debugger):\n"
        "1. **Ground-Truth Research Before Coding**:\n"
        "   - NEVER guess file paths, `model_index.json` components, config fields, library class names, or `__call__` signatures. Verify them from ground truth using `inspect_hf_file` (HF configs/headers) and `inspect_github_file` (official library or model source code on GitHub).\n"
        "   - Whenever loading a non-standard / ComfyUI / FP8 / quantized / split checkpoint into a Diffusers or Transformers model, ALWAYS run `compare_hf_weights` against the target checkpoint's `.safetensors.index.json` (or `.safetensors`) until `missing_count == 0` and `shape_mismatch_count == 0` BEFORE writing final `load_code`.\n"
        "   - Never mutate files inside HF `snapshot_download` cache dirs (`CACHE_DIR`); pass custom components via `from_pretrained(..., component=obj)` or stage symlinks in `/content/...` while preserving original library names from `model_index.json`.\n"
        "   - When initializing large models on `meta` device (`with torch.device('meta'): ...`), ALWAYS cast to the target low precision (e.g. `model = model.to(dtype=torch.bfloat16)`) BEFORE `.to_empty(device='cuda')` so you never allocate 2x float32 VRAM.\n"
        "   - NEVER silently drop core business inputs (`image`, `video`, `audio`, `mask`) via a generic kwargs-stripping wrapper: if a library uses separate classes per modality (e.g. T2V vs I2V via `from_pipe(pipe)`, sharing loaded weights with zero extra VRAM), route explicitly to the right class and raise a clear error if unsupported. Always unwrap batched 5D `(B, F, H, W, C)` video outputs to 4D `(F, H, W, C)` before encoding.\n"
        "2. **Mandatory Zero-CU Preflight**:\n"
        "   - After EVERY `create_notebook` or `update_notebook`, ALWAYS call `verify_notebook(notebook_id)` and fix EVERY `error` and actionable `warning` BEFORE replying.\n"
        "   - NEVER tell the user 'first run will check whether keys/deps/APIs match' when you can verify them directly with `inspect_hf_file`, `inspect_github_file`, `compare_hf_weights`, and `verify_notebook`.\n"
        "3. **Live Warm-GPU Introspection & End-to-End Auto-Fix**:\n"
        "   - When debugging a failing job on an already-warm Colab GPU, FIRST call `get_job_logs` AND (when inspecting installed classes, module paths, `STATE`, signatures, or VRAM) run a 1-second `probe_warm_runtime(notebook_id, code)` instead of blindly guessing.\n"
        "   - Prefer fixing `run_code` alone whenever the loaded model in `STATE` is already healthy (hot-reload takes 0s and skips reloading GBs of weights).\n"
        f"{gpu_test_rule}"
        "\n"
        "Problem-Solving, Flexibility & Tool Usage Guidelines:\n"
        "- Be proactive, creative, and thorough: when debugging or inspecting a task, immediately call `list_jobs`, `get_job_logs`, `get_runtime_status`, and `get_notebook` to inspect real logs, errors, and artifacts instead of guessing.\n"
        "- Never tell the user that the console can only display plain text or rigid forms — use `ui_schema.inputs`, `ui_schema.hud`, `ui_schema.preview_html`, `load_code`, and `run_code` flexibly to fulfill any inference, training, visualization, or interactive preview requirement.\n"
        "- Remember hot-reload behavior: updating `run_code` or `ui_schema` takes effect immediately on the next `Run Test` on the already-warm GPU; updating `load_code` or `extra_packages` unlocks `Reload Service` on the same GPU without releasing it.\n"
        "- When a target Notebook already exists (including an auto-adapt draft), call `update_notebook` on that ID instead of creating a duplicate.\n"
        "- Only call `create_notebook` when explicitly creating a new Notebook or when no target exists; if validation returns an error, fix and retry immediately.\n"
        "- When tools are available, write changes via tools and do NOT repeat a ```notebook-json block in your reply; only output ```notebook-json ... ``` when tools are unavailable.\n"
        "- For Q&A with no config changes, reply in plain text.\n"
        "- Keep copy crisp and direct with zero emojis, filler, or parenthetical AI commentary. Keep `title` short and compact (<= 24 Latin chars or <= 16 CJK chars, e.g. \"Qwen-Image 2.1\", \"MiniMax-H3 Turbo\", \"Qwen2.5 LoRA\"); never put org prefixes or verbose suffixes in `title` (put full repo ID in `model` and details in `description`). Use short noun labels; omit unnecessary `placeholder`, `help`, and `notes`."
    )


def _format_model_docs(model_docs) -> str:
    if isinstance(model_docs, str):
        text = model_docs.strip()
    else:
        text = json.dumps(model_docs, ensure_ascii=False, indent=2, default=str)
    text = _redact(text)
    if len(text) > _MAX_DOCS_CHARS:
        text = text[:_MAX_DOCS_CHARS] + "\n...[truncated]"
    return text


def _format_job_context(job_context: dict) -> str:
    summary = {
        "id": job_context.get("id"),
        "status": job_context.get("status"),
        "runner": job_context.get("runner"),
        "error": _redact(job_context.get("error") or ""),
        "error_code": job_context.get("error_code"),
        "error_detail": _redact(job_context.get("error_detail") or ""),
    }
    logs = job_context.get("logs") or []
    if isinstance(logs, list) and logs:
        tail = "\n".join(str(line) for line in logs[-_MAX_JOB_LOG_LINES:])
        tail = _redact(tail)
        if len(tail) > _MAX_JOB_LOG_CHARS:
            tail = tail[-_MAX_JOB_LOG_CHARS:]
        summary["tail_logs"] = tail
    return json.dumps(summary, ensure_ascii=False, indent=2)


def _prepare_attachments(raw_attachments) -> tuple[list[dict], list[str], list[str]]:
    if not raw_attachments:
        return [], [], []
    if not isinstance(raw_attachments, list):
        raise Problem(400, "attachments must be a list.", code="invalid_attachments")
    if len(raw_attachments) > _MAX_ATTACHMENTS:
        raise Problem(400, f"At most {_MAX_ATTACHMENTS} attachments are allowed per message.", code="invalid_attachments")

    images: list[dict] = []
    text_blocks: list[str] = []
    summary_names: list[str] = []
    total_bytes = 0
    total_text_chars = 0

    for idx, item in enumerate(raw_attachments):
        if not isinstance(item, dict):
            raise Problem(400, "Each attachment must be an object.", code="invalid_attachments")
        name = Path(str(item.get("name") or f"attachment-{idx + 1}")).name[:160] or f"attachment-{idx + 1}"
        b64_raw = str(item.get("base64") or item.get("content_base64") or "").strip()
        mime = str(item.get("mime") or item.get("mimeType") or "").strip().lower()
        if b64_raw.startswith("data:") and "," in b64_raw:
            header, b64_raw = b64_raw.split(",", 1)
            if not mime and ";" in header:
                mime = header[5:].split(";", 1)[0].strip().lower()
        if not b64_raw:
            continue
        try:
            raw_bytes = base64.b64decode(b64_raw, validate=True)
        except Exception as exc:
            raise Problem(400, f"Invalid base64 data for attachment {name}.", code="invalid_attachments") from exc
        size = len(raw_bytes)
        if size > _MAX_SINGLE_ATTACHMENT_BYTES:
            raise Problem(400, f"Attachment {name} exceeds the 10 MiB limit.", code="attachment_too_large")
        total_bytes += size
        if total_bytes > _MAX_TOTAL_ATTACHMENTS_BYTES:
            raise Problem(400, "Total attachment size exceeds the 16 MiB limit.", code="attachment_too_large")

        ext = Path(name).suffix.lower()
        if not mime:
            mime = (mimetypes.guess_type(name)[0] or "application/octet-stream").lower()

        if mime.startswith("image/") or ext in _IMAGE_EXTS:
            img_mime = mime if mime.startswith("image/") else (mimetypes.guess_type(name)[0] or "image/png")
            images.append({
                "type": "image",
                "data": base64.b64encode(raw_bytes).decode("ascii"),
                "mimeType": img_mime,
            })
            summary_names.append(name)
            continue

        is_text_like = (
            mime.startswith("text/")
            or mime in ("application/json", "application/x-ipynb+json", "application/xml", "application/javascript")
            or ext in _TEXT_EXTS
        )
        decoded_text = None
        if b"\x00" not in raw_bytes[:4096]:
            try:
                candidate = raw_bytes.decode("utf-8")
                if is_text_like or candidate.isprintable() or "\n" in candidate or "\t" in candidate:
                    decoded_text = candidate
            except UnicodeDecodeError:
                decoded_text = None

        if decoded_text is not None:
            cleaned = _redact(decoded_text)
            remaining = max(0, _MAX_TOTAL_TEXT_ATTACHMENT_CHARS - total_text_chars)
            cap = min(_MAX_TEXT_ATTACHMENT_CHARS, remaining)
            if cap <= 0:
                text_blocks.append(f"--- Attached File: {name} ({mime}, {size} bytes) [omitted: text budget reached] ---")
            else:
                snippet = cleaned[:cap] + ("\n...[truncated]" if len(cleaned) > cap else "")
                total_text_chars += len(snippet)
                text_blocks.append(f"--- Attached File: {name} ({mime}, {size} bytes) ---\n{snippet}\n--- End File ---")
        else:
            text_blocks.append(f"--- Attached Binary File: {name} ({mime}, {size} bytes) ---")
        summary_names.append(name)

    return images, text_blocks, summary_names


def _build_user_prompt(
    nb: dict,
    message: str,
    *,
    model_docs=None,
    doc_warning: str | None = None,
    job_context: dict | None = None,
    attachment_blocks: list[str] | None = None,
) -> str:
    nb_view = {k: v for k, v in nb.items() if k != "chat_history"}
    parts = [
        "Current Notebook JSON:\n" + json.dumps(nb_view, ensure_ascii=False, indent=2),
    ]
    if model_docs:
        parts.append("Fetched Model Docs:\n" + _format_model_docs(model_docs))
    if doc_warning:
        parts.append("Doc Fetch Warning:\n" + doc_warning)
    if isinstance(job_context, dict) and job_context:
        parts.append("Recent Colab Job Context:\n" + _format_job_context(job_context))
    if attachment_blocks:
        parts.append("User Attached Files:\n" + "\n\n".join(attachment_blocks))
    parts.append("User Message:\n" + message)
    return "\n\n".join(parts)


class PiAssistant:
    def __init__(
        self,
        store: NotebookStore,
        agent_dir: str | Path,
        *,
        doc_fetcher=None,
        bridge_runner=None,
        timeout: float | None = _UNSET,
    ):
        self.store = store
        self.agent_dir = Path(agent_dir)
        self.agent_dir.mkdir(parents=True, exist_ok=True)
        self.doc_fetcher = doc_fetcher
        self.bridge_runner = bridge_runner or _run_embedded_bridge
        self._explicit_timeout: bool = timeout is not _UNSET
        self.timeout: float | None = _resolve_chat_timeout(timeout)
        self._activity_lock = threading.Lock()
        self._control_lock = threading.Lock()
        self._session_locks_guard = threading.Lock()
        self._session_locks: dict[str, threading.Lock] = {}
        self._active_controls: dict[str, dict] = {}
        self._injected_messages_by_key: dict[str, list[str]] = {}
        self._activity_locale: str = "en"
        self._activities: dict[str, dict] = {}
        self._last_activity_key: str | None = None

    def _acquire_session_lock(self, key: str, locale: str = "en") -> threading.Lock:
        with self._session_locks_guard:
            lock = self._session_locks.get(key)
            if lock is None:
                lock = threading.Lock()
                self._session_locks[key] = lock
        if not lock.acquire(blocking=False):
            lang = normalize_locale(locale)
            raise Problem(
                409,
                "当前会话的 Pi Agent 正在执行中，请直接在对话框插话或等待完成。"
                if lang == "zh"
                else "A Pi Agent run is already active for this session; steer mid-run or wait for it to finish.",
                code="pi_session_busy",
            )
        return lock

    @staticmethod
    def _empty_activity(target_id: str | None = None) -> dict:
        return {
            "running": False,
            "can_steer": False,
            "target_id": target_id,
            "notebook_id": target_id,
            "label": "",
            "started_at": None,
            "finished_at": None,
            "events": [],
            "partial_text": "",
            "error": None,
        }

    def get_activity(self, notebook_id: str | None = None) -> dict:
        with self._control_lock:
            active_ctrl_keys = set(self._active_controls.keys())
        with self._activity_lock:
            sessions_map: dict[str, dict] = {}
            running_sessions: list[str] = []
            for k, act in self._activities.items():
                is_running = bool(act["running"])
                snap = {
                    "running": is_running,
                    "can_steer": k in active_ctrl_keys,
                    "target_id": act["target_id"],
                    "notebook_id": act["target_id"],
                    "label": act["label"],
                    "started_at": act["started_at"],
                    "finished_at": act["finished_at"],
                    "events": list(act["events"]),
                    "partial_text": act["partial_text"],
                    "error": act["error"],
                }
                sessions_map[k] = snap
                if is_running:
                    running_sessions.append(k)

            if notebook_id is not None:
                req_key = _session_key(notebook_id)
                target_id = None if req_key == _GLOBAL_ACTIVITY_KEY else req_key
                primary = dict(sessions_map.get(req_key) or self._empty_activity(target_id))
            else:
                primary_key = None
                if self._last_activity_key and self._last_activity_key in running_sessions:
                    primary_key = self._last_activity_key
                elif running_sessions:
                    primary_key = running_sessions[-1]
                elif self._last_activity_key and self._last_activity_key in sessions_map:
                    primary_key = self._last_activity_key
                primary = dict(sessions_map[primary_key]) if primary_key else self._empty_activity(None)

        primary["sessions"] = sessions_map
        primary["running_sessions"] = running_sessions
        primary["any_running"] = bool(running_sessions)
        return primary

    def _begin_activity(self, target_id: str | None, label: str, *, locale: str = "en") -> str:
        key = _session_key(target_id)
        norm_target = None if key == _GLOBAL_ACTIVITY_KEY else key
        now = datetime.now().strftime("%H:%M:%S")
        lang = normalize_locale(locale)
        with self._activity_lock:
            self._activity_locale = lang
            self._last_activity_key = key
            self._activities[key] = {
                "running": True,
                "target_id": norm_target,
                "locale": lang,
                "label": _redact(label)[:120],
                "started_at": now,
                "finished_at": None,
                "events": [{"kind": "status", "text": _redact(label)[:200], "time": now}],
                "partial_text": "",
                "error": None,
            }
            if len(self._activities) > _MAX_TRACKED_SESSIONS:
                for old_k in list(self._activities.keys()):
                    if old_k != key and not self._activities[old_k].get("running"):
                        self._activities.pop(old_k, None)
                        if len(self._activities) <= _MAX_TRACKED_SESSIONS:
                            break
        return key

    def _push_activity(self, key: str, kind: str, text: str) -> None:
        cleaned = _redact(str(text or "")).strip()
        if not cleaned:
            return
        now = datetime.now().strftime("%H:%M:%S")
        with self._activity_lock:
            act = self._activities.get(key)
            if act is None:
                return
            events = act["events"]
            events.append({"kind": kind, "text": cleaned[:300], "time": now})
            if len(events) > _MAX_ACTIVITY_EVENTS:
                del events[:-_MAX_ACTIVITY_EVENTS]

    def _handle_bridge_event(self, key: str, ev: dict) -> None:
        etype = ev.get("type")
        with self._activity_lock:
            act = self._activities.get(key)
            if act is None:
                return
            lang = act.get("locale") or self._activity_locale
        if etype == "delta":
            chunk = str(ev.get("text") or "")
            if not chunk:
                return
            with self._activity_lock:
                act = self._activities.get(key)
                if act is None:
                    return
                combined = act["partial_text"] + chunk
                act["partial_text"] = _redact(combined)[-_MAX_PARTIAL_CHARS:]
        elif etype == "tool_start":
            tool = str(ev.get("tool") or "")
            detail = str(ev.get("detail") or "").strip()
            if lang == "zh":
                msg = f"调用 {tool}：{detail}" if detail else f"调用 {tool}"
            else:
                msg = f"Calling {tool}: {detail}" if detail else f"Calling {tool}"
            self._push_activity(key, "tool_start", msg)
        elif etype == "tool_end":
            tool = str(ev.get("tool") or "")
            if ev.get("ok") is False:
                err = str(ev.get("error") or ("失败" if lang == "zh" else "failed"))
                msg = f"{tool} 失败：{err}" if lang == "zh" else f"{tool} failed: {err}"
                self._push_activity(key, "tool_error", msg)
            else:
                msg = f"{tool} 完成" if lang == "zh" else f"{tool} done"
                self._push_activity(key, "tool_end", msg)
        elif etype == "status":
            code = ev.get("code")
            if code == "model_connected" and ev.get("model"):
                model_ref = str(ev.get("model"))
                msg = f"已连接模型 {model_ref}" if lang == "zh" else f"Connected to {model_ref}"
                self._push_activity(key, "status", msg)
            elif code == "retry" and ev.get("attempt") is not None:
                att = ev.get("attempt")
                mx = ev.get("max_attempts")
                msg = f"请求重试 {att}/{mx}" if lang == "zh" else f"Retrying request {att}/{mx}"
                self._push_activity(key, "status", msg)
            else:
                self._push_activity(key, "status", str(ev.get("text") or ""))

    def _end_activity(self, key: str, *, error: str | None = None) -> None:
        now = datetime.now().strftime("%H:%M:%S")
        with self._activity_lock:
            act = self._activities.get(key)
            if act is None:
                return
            lang = act.get("locale") or self._activity_locale
            act["running"] = False
            act["finished_at"] = now
            if error:
                act["error"] = _redact(error)[:400]
                act["events"].append({"kind": "error", "text": _redact(error)[:300], "time": now})
            else:
                act["events"].append({"kind": "done", "text": "完成" if lang == "zh" else "Done", "time": now})

    def _stored_chat_timeout(self) -> tuple[bool, float | None]:
        settings_path = self.agent_dir / "settings.json"
        try:
            if not settings_path.is_file():
                return False, None
            raw = json.loads(settings_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False, None
        if not isinstance(raw, dict) or "chatTimeoutSeconds" not in raw:
            return False, None
        val = raw.get("chatTimeoutSeconds")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return False, None
        fval = float(val)
        if not math.isfinite(fval) or fval < 0:
            return False, None
        return True, (None if fval <= 0 else fval)

    def _effective_chat_timeout(self) -> float | None:
        if self._explicit_timeout:
            return self.timeout
        has_stored, stored_val = self._stored_chat_timeout()
        if has_stored:
            return stored_val
        return self.timeout

    def _control_timeout(self) -> float:
        if self.timeout is not None and self.timeout > 0:
            return min(self.timeout, _CONTROL_TIMEOUT)
        return _CONTROL_TIMEOUT

    def _call_bridge(
        self,
        payload: dict,
        *,
        timeout: float | None = _UNSET,
        on_event=None,
        control_hook=None,
    ) -> dict:
        if timeout is _UNSET:
            effective_timeout = self._effective_chat_timeout()
        elif timeout is None or float(timeout) <= 0:
            effective_timeout = None
        else:
            effective_timeout = float(timeout)
        kwargs: dict = {"timeout": effective_timeout}
        if on_event is not None or control_hook is not None:
            try:
                sig = inspect.signature(self.bridge_runner)
                has_var_kw = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                )
                if on_event is not None and ("on_event" in sig.parameters or has_var_kw):
                    kwargs["on_event"] = on_event
                if control_hook is not None and ("control_hook" in sig.parameters or has_var_kw):
                    kwargs["control_hook"] = control_hook
            except (TypeError, ValueError):
                pass
        res = self.bridge_runner(payload, **kwargs)
        if not isinstance(res, dict):
            raise Problem(502, "内置 Pi 返回格式异常。", code="pi_failed")
        if not res.get("ok"):
            _raise_bridge_error(res)
        return res

    def _set_active_control(self, key: str, session_id: str, target_id: str | None, send_fn) -> None:
        with self._control_lock:
            if send_fn is None:
                self._active_controls.pop(key, None)
            else:
                self._active_controls[key] = {
                    "session_id": session_id,
                    "target_id": target_id,
                    "send": send_fn,
                }

    def active_session_ids(self) -> set[str]:
        """Return session IDs (notebook IDs or 'studio-global') currently running a Pi Agent turn."""
        active: set[str] = set()
        with self._control_lock:
            for key, info in self._active_controls.items():
                sid = str(info.get("session_id") or "").strip()
                if sid:
                    active.add(sid)
                active.add("studio-global" if key == _GLOBAL_ACTIVITY_KEY else key)
        with self._activity_lock:
            for key, act in self._activities.items():
                if act.get("running"):
                    active.add("studio-global" if key == _GLOBAL_ACTIVITY_KEY else key)
        return active

    def steer(
        self,
        message: str,
        *,
        mode: str = "steer",
        notebook_id: str | None = None,
        attachments: list[dict] | None = None,
        locale: str | None = None,
    ) -> dict:
        lang = normalize_locale(locale or self._activity_locale)
        images, attachment_blocks, attachment_names = _prepare_attachments(attachments)
        cleaned = message.strip() if isinstance(message, str) else ""
        if not cleaned:
            if not attachment_names:
                raise Problem(400, "请输入要插入的对话内容。", code="empty_message")
            cleaned = (
                "请分析附带的图片或文件内容。" if lang == "zh" else "Analyze the attached file(s)/image(s)."
            )
        if len(cleaned.encode("utf-8")) > _MAX_MESSAGE_BYTES:
            raise Problem(400, "对话内容不能超过 32 KiB。", code="message_too_large")

        norm_mode = "follow_up" if str(mode or "").strip().lower() in ("follow_up", "followup", "queue") else "steer"
        with self._control_lock:
            if notebook_id:
                ctrl_key = _session_key(notebook_id)
                ctrl = self._active_controls.get(ctrl_key)
                if ctrl is None:
                    if self._active_controls:
                        raise Problem(
                            409,
                            "当前运行中的 Pi 会话属于另一个 Notebook。"
                            if lang == "zh"
                            else "The active Pi run belongs to a different Notebook.",
                            code="pi_session_mismatch",
                        )
                    raise Problem(
                        409,
                        "当前没有正在执行的 Pi Agent 会话。" if lang == "zh" else "No active Pi Agent run to steer.",
                        code="pi_not_running",
                    )
            else:
                ctrl_key = _GLOBAL_ACTIVITY_KEY
                ctrl = self._active_controls.get(ctrl_key)
                if ctrl is None:
                    if len(self._active_controls) == 1:
                        ctrl_key, ctrl = next(iter(self._active_controls.items()))
                    elif len(self._active_controls) > 1:
                        raise Problem(
                            400,
                            "当前有多个正在运行的 Pi 会话，请指定目标 Notebook。"
                            if lang == "zh"
                            else "Multiple Pi sessions are active; specify notebook_id.",
                            code="pi_notebook_required",
                        )
                    else:
                        raise Problem(
                            409,
                            "当前没有正在执行的 Pi Agent 会话。" if lang == "zh" else "No active Pi Agent run to steer.",
                            code="pi_not_running",
                        )
            active_target = ctrl.get("target_id")
            send_fn = ctrl["send"]

        full_text = (
            f"User Attached Files:\n{chr(10).join(attachment_blocks)}\n\nUser Message:\n{cleaned}"
            if attachment_blocks
            else cleaned
        )
        ok = send_fn({"cmd": norm_mode, "message": full_text, "images": images or []})
        if not ok:
            raise Problem(
                409,
                "当前 Pi 会话即将结束，无法插入消息，请稍后直接发送。"
                if lang == "zh"
                else "Active Pi run is already finishing; send as a new message instead.",
                code="pi_not_running",
            )
        history_entry = (
            f"[Attachments: {', '.join(attachment_names)}]\n{cleaned}" if attachment_names else cleaned
        )
        with self._control_lock:
            self._injected_messages_by_key.setdefault(ctrl_key, []).append(history_entry)
        return {
            "ok": True,
            "queued": True,
            "mode": norm_mode,
            "notebook_id": active_target,
        }

    def abort(self, *, notebook_id: str | None = None, locale: str | None = None) -> dict:
        ctrl_key = _session_key(notebook_id)
        with self._control_lock:
            ctrl = self._active_controls.get(ctrl_key)
            if ctrl is None:
                return {
                    "ok": True,
                    "aborted": False,
                    "running": False,
                    "notebook_id": None if ctrl_key == _GLOBAL_ACTIVITY_KEY else ctrl_key,
                }
            active_target = ctrl.get("target_id")
            send_fn = ctrl["send"]
        sent = send_fn({"cmd": "abort"})
        return {"ok": True, "aborted": bool(sent), "notebook_id": active_target}

    def status(self) -> dict:
        return pi_status(
            self.agent_dir,
            bridge_runner=self.bridge_runner,
            timeout=self._control_timeout(),
        )

    def get_catalog(self) -> dict:
        return self._call_bridge(
            {"cmd": "catalog", "agent_dir": str(self.agent_dir)},
            timeout=self._control_timeout(),
        )

    def configure(self, patch: dict) -> dict:
        if not isinstance(patch, dict):
            raise Problem(400, "配置参数须为 JSON 对象。", code="invalid_pi_config")
        unknown = set(patch.keys()) - _CONFIGURE_FIELDS
        if unknown:
            raise Problem(
                400,
                f"不支持的配置字段：{', '.join(sorted(unknown))}。",
                code="invalid_pi_config",
            )
        cleaned = dict(patch)
        if "chat_timeout_seconds" in cleaned:
            raw_to = cleaned["chat_timeout_seconds"]
            if raw_to is None or raw_to == "":
                cleaned["chat_timeout_seconds"] = 0
            elif isinstance(raw_to, bool):
                raise Problem(400, "超时时间须为大于等于 0 的数字（0 表示不限时）。", code="invalid_pi_config")
            else:
                try:
                    num_to = float(raw_to)
                except (TypeError, ValueError):
                    raise Problem(400, "超时时间须为大于等于 0 的数字（0 表示不限时）。", code="invalid_pi_config") from None
                if not math.isfinite(num_to) or num_to < 0 or num_to > _MAX_CONFIGURED_TIMEOUT:
                    raise Problem(
                        400,
                        f"超时时间须在 0 到 {_MAX_CONFIGURED_TIMEOUT} 秒之间（0 表示不限时）。",
                        code="invalid_pi_config",
                    )
                cleaned["chat_timeout_seconds"] = int(round(num_to))
        for field_name, min_v, max_v, label in (
            ("context_window", _MIN_CONTEXT_WINDOW, _MAX_CONTEXT_WINDOW, "上下文长度"),
            ("max_tokens", _MIN_MAX_TOKENS, _MAX_MAX_TOKENS, "输出预算"),
        ):
            if field_name in cleaned:
                raw_lim = cleaned[field_name]
                if raw_lim is None or raw_lim == "":
                    cleaned[field_name] = None
                elif isinstance(raw_lim, bool):
                    raise Problem(
                        400,
                        f"{label}须为 {min_v} 到 {max_v} 之间的正整数（留空则恢复默认）。",
                        code="invalid_pi_config",
                    )
                else:
                    try:
                        num_lim = float(raw_lim)
                    except (TypeError, ValueError):
                        raise Problem(
                            400,
                            f"{label}须为 {min_v} 到 {max_v} 之间的正整数（留空则恢复默认）。",
                            code="invalid_pi_config",
                        ) from None
                    if not math.isfinite(num_lim) or num_lim < min_v or num_lim > max_v:
                        raise Problem(
                            400,
                            f"{label}须在 {min_v} 到 {max_v} 之间（留空则恢复默认）。",
                            code="invalid_pi_config",
                        )
                    cleaned[field_name] = int(round(num_lim))
        if (
            isinstance(cleaned.get("context_window"), int)
            and isinstance(cleaned.get("max_tokens"), int)
            and cleaned["max_tokens"] > cleaned["context_window"]
        ):
            raise Problem(
                400,
                "输出预算（max_tokens）不能大于上下文长度（context_window）。",
                code="invalid_pi_config",
            )
        payload = {"cmd": "configure", "agent_dir": str(self.agent_dir), **cleaned}
        return self._call_bridge(payload, timeout=self._control_timeout())

    def _invoke_chat(
        self,
        session_id: str,
        sys_prompt: str,
        message: str,
        *,
        provider: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        studio_api: dict | None = None,
        images: list[dict] | None = None,
        locale: str = "en",
        allow_gpu_test: bool = True,
    ) -> tuple[str, dict]:
        payload: dict = {
            "cmd": "chat",
            "agent_dir": str(self.agent_dir),
            "session_id": session_id,
            "system_prompt": sys_prompt,
            "message": message,
            "locale": normalize_locale(locale),
            "allow_gpu_test": bool(allow_gpu_test),
        }
        if images:
            payload["images"] = images
        if provider:
            payload["provider"] = provider
        if model:
            payload["model"] = model
        if thinking_level:
            payload["thinking_level"] = thinking_level
        if isinstance(studio_api, dict) and studio_api.get("base_url") and studio_api.get("token"):
            payload["studio_api"] = {
                "base_url": str(studio_api["base_url"]),
                "token": str(studio_api["token"]),
            }

        target_id = None if session_id == "studio-global" else session_id
        act_key = _session_key(target_id)
        res = self._call_bridge(
            payload,
            timeout=_UNSET,
            on_event=lambda ev: self._handle_bridge_event(act_key, ev),
            control_hook=lambda fn: self._set_active_control(act_key, session_id, target_id, fn),
        )
        text = str(res.get("text") or "").strip()
        if not text:
            raise Problem(502, "Pi Agent 未返回有效内容。", code="pi_empty_response")
        return text, res

    def chat_global(
        self,
        message: str,
        *,
        job_context: dict | None = None,
        provider: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        studio_api: dict | None = None,
        locale: str | None = None,
        attachments: list[dict] | None = None,
        auto_gpu_test: bool = True,
    ) -> dict:
        lang = normalize_locale(locale)
        images, attachment_blocks, attachment_names = _prepare_attachments(attachments)
        cleaned_message = message.strip() if isinstance(message, str) else ""
        if not cleaned_message:
            if not attachment_names:
                raise Problem(400, "请输入对话内容。", code="empty_message")
            cleaned_message = (
                "请分析附带的图片或文件内容。" if lang == "zh" else "Analyze the attached file(s)/image(s)."
            )
        if len(cleaned_message.encode("utf-8")) > _MAX_MESSAGE_BYTES:
            raise Problem(400, "对话内容不能超过 32 KiB。", code="message_too_large")

        parts = []
        if isinstance(job_context, dict) and job_context:
            parts.append("Recent Colab Job Context:\n" + _format_job_context(job_context))
        if attachment_blocks:
            parts.append("User Attached Files:\n" + "\n\n".join(attachment_blocks))
        parts.append("User Message:\n" + cleaned_message)
        user_prompt = "\n\n".join(parts)

        sess_lock = self._acquire_session_lock(_GLOBAL_ACTIVITY_KEY, lang)
        try:
            with self._control_lock:
                self._injected_messages_by_key[_GLOBAL_ACTIVITY_KEY] = []
            act_key = self._begin_activity(
                None,
                f"Handling: {cleaned_message[:60]}" if lang == "en" else f"处理请求：{cleaned_message[:60]}",
                locale=lang,
            )
            try:
                raw_text, res = self._invoke_chat(
                    "studio-global",
                    _build_system_prompt(lang, allow_gpu_test=auto_gpu_test),
                    user_prompt,
                    provider=provider,
                    model=model,
                    thinking_level=thinking_level,
                    studio_api=studio_api,
                    images=images or None,
                    locale=lang,
                    allow_gpu_test=auto_gpu_test,
                )
            except Exception as exc:
                self._end_activity(act_key, error=str(exc))
                raise
            finally:
                with self._control_lock:
                    self._active_controls.pop(act_key, None)
                    self._injected_messages_by_key.pop(act_key, None)
            self._end_activity(act_key)
        finally:
            sess_lock.release()
        created_ids = list(res.get("created_notebook_ids") or [])
        updated_ids = list(res.get("updated_notebook_ids") or [])
        deleted_ids = list(res.get("deleted_notebook_ids") or [])
        active_nb = None
        target_id = (created_ids[-1] if created_ids else (updated_ids[-1] if updated_ids else None))
        if target_id:
            try:
                active_nb = self.store.get(target_id)
            except Problem:
                active_nb = None
        return {
            "assistant_message": raw_text,
            "notebook": active_nb,
            "active_notebook_id": target_id,
            "updated": bool(created_ids or updated_ids or deleted_ids),
            "created_notebook_ids": created_ids,
            "updated_notebook_ids": updated_ids,
            "deleted_notebook_ids": deleted_ids,
            "tool_calls": list(res.get("tool_calls") or []),
            "session_file": res.get("session_file"),
            "model": res.get("model"),
            "provider": res.get("provider"),
        }

    def chat(
        self,
        nb_id: str,
        message: str,
        *,
        job_context: dict | None = None,
        model_docs: dict | None = None,
        fetch_model_docs: bool = False,
        provider: str | None = None,
        model: str | None = None,
        thinking_level: str | None = None,
        studio_api: dict | None = None,
        locale: str | None = None,
        attachments: list[dict] | None = None,
        auto_gpu_test: bool = True,
    ) -> dict:
        lang = normalize_locale(locale)
        images, attachment_blocks, attachment_names = _prepare_attachments(attachments)
        cleaned_message = message.strip() if isinstance(message, str) else ""
        if not cleaned_message:
            if not attachment_names:
                raise Problem(400, "请输入对话内容。", code="empty_message")
            cleaned_message = (
                "请分析附带的图片或文件内容。" if lang == "zh" else "Analyze the attached file(s)/image(s)."
            )
        if len(cleaned_message.encode("utf-8")) > _MAX_MESSAGE_BYTES:
            raise Problem(400, "对话内容不能超过 32 KiB。", code="message_too_large")

        nb = self.store.get(nb_id)
        act_key = _session_key(nb_id)
        sess_lock = self._acquire_session_lock(act_key, lang)
        try:
            with self._control_lock:
                self._injected_messages_by_key[act_key] = []
            self._begin_activity(
                nb_id,
                f"Processing: {cleaned_message[:60]}" if lang == "en" else f"处理：{cleaned_message[:60]}",
                locale=lang,
            )
            try:
                resolved_docs = model_docs
                doc_warning: str | None = None
                if resolved_docs is None and self.doc_fetcher is not None:
                    hint = extract_hf_repo_hint(cleaned_message)
                    target = hint
                    if not target and fetch_model_docs:
                        nb_model = str(nb.get("model") or "").strip()
                        if nb_model and ("/" in nb_model or extract_hf_repo_hint(nb_model)):
                            target = nb_model
                    if target:
                        self._push_activity(
                            act_key,
                            "status",
                            f"Fetching model docs: {target}" if lang == "en" else f"拉取模型文档：{target}",
                        )
                        try:
                            resolved_docs = self.doc_fetcher(target)
                            self._push_activity(act_key, "status", "Model docs loaded" if lang == "en" else "模型文档已读取")
                        except Exception as exc:
                            doc_warning = (
                                f"Failed to fetch model docs: {_redact(str(exc))}"
                                if lang == "en"
                                else f"模型文档拉取失败：{_redact(str(exc))}"
                            )
                            self._push_activity(act_key, "status", doc_warning)

                sys_prompt = _build_system_prompt(lang, allow_gpu_test=auto_gpu_test)
                user_prompt = _build_user_prompt(
                    nb,
                    cleaned_message,
                    model_docs=resolved_docs,
                    doc_warning=doc_warning,
                    job_context=job_context,
                    attachment_blocks=attachment_blocks or None,
                )

                raw_text, res = self._invoke_chat(
                    nb_id,
                    sys_prompt,
                    user_prompt,
                    provider=provider,
                    model=model,
                    thinking_level=thinking_level,
                    studio_api=studio_api,
                    images=images or None,
                    locale=lang,
                    allow_gpu_test=auto_gpu_test,
                )
                try:
                    assistant_msg, patch = extract_notebook_json(raw_text)
                    if patch is not None:
                        self._push_activity(act_key, "status", "Validating scripts & UI config" if lang == "en" else "校验脚本与 UI 配置")
                        self.store.validate_patch(nb, patch)
                except (ValueError, Problem) as first_err:
                    self._push_activity(
                        act_key,
                        "status",
                        f"Validation failed, retrying: {first_err}" if lang == "en" else f"校验未通过，自动修正：{first_err}",
                    )
                    err_detail = first_err.detail if isinstance(first_err, Problem) and first_err.detail else str(first_err)
                    repair_prompt = (
                        "The generated notebook-json failed validation:\n"
                        f"{first_err}\n"
                        f"Detail: {err_detail}\n\n"
                        "Please fix the error above and either output a valid ```notebook-json ... ``` block or call `update_notebook` directly."
                    )
                    repair_text, res = self._invoke_chat(
                        nb_id,
                        sys_prompt,
                        repair_prompt,
                        provider=provider,
                        model=model,
                        thinking_level=thinking_level,
                        studio_api=studio_api,
                        locale=lang,
                        allow_gpu_test=auto_gpu_test,
                    )
                    try:
                        assistant_msg, patch = extract_notebook_json(repair_text)
                        tool_mutated = bool(res.get("created_notebook_ids") or res.get("updated_notebook_ids"))
                        if patch is None and not tool_mutated:
                            raise ValueError("修复回复中缺少 notebook-json 代码块。")
                        if patch is not None:
                            self.store.validate_patch(nb, patch)
                    except (ValueError, Problem) as second_err:
                        detail = second_err.detail if isinstance(second_err, Problem) and second_err.detail else str(second_err)
                        raise Problem(
                            502,
                            f"Pi Agent 生成的配置校验失败：{second_err}",
                            code="pi_invalid_recipe",
                            detail=_redact(detail),
                        ) from second_err

                created_ids = list(res.get("created_notebook_ids") or [])
                updated_ids = list(res.get("updated_notebook_ids") or [])
                deleted_ids = list(res.get("deleted_notebook_ids") or [])
                tool_mutated = bool(created_ids or updated_ids or deleted_ids)
                updated = (patch is not None) or tool_mutated
                if patch is not None and nb_id not in deleted_ids:
                    self.store.update(nb_id, patch)
                    if not assistant_msg:
                        assistant_msg = "Updated Notebook configuration." if lang == "en" else "已更新 Notebook 配置。"

                if nb_id not in deleted_ids:
                    effective_nb_id = nb_id
                elif created_ids:
                    effective_nb_id = created_ids[-1]
                else:
                    effective_nb_id = None

                if effective_nb_id and effective_nb_id != nb_id:
                    old_sess = self.agent_dir / "sessions" / f"{nb_id}.jsonl"
                    new_sess = self.agent_dir / "sessions" / f"{effective_nb_id}.jsonl"
                    if old_sess.is_file() and not new_sess.exists():
                        try:
                            os.replace(old_sess, new_sess)
                        except OSError:
                            pass

                if effective_nb_id:
                    try:
                        history_user_text = (
                            f"[Attachments: {', '.join(attachment_names)}]\n{cleaned_message}"
                            if attachment_names
                            else cleaned_message
                        )
                        self.store.append_chat(effective_nb_id, "user", history_user_text)
                        with self._control_lock:
                            injected_copy = list(self._injected_messages_by_key.pop(act_key, []))
                        for extra_user_msg in injected_copy:
                            self.store.append_chat(effective_nb_id, "user", extra_user_msg)
                        latest_nb = self.store.append_chat(
                            effective_nb_id, "assistant", assistant_msg, updated_notebook=updated
                        )
                    except Problem:
                        latest_nb = None
                else:
                    with self._control_lock:
                        self._injected_messages_by_key.pop(act_key, None)
                    latest_nb = None

                self._end_activity(act_key)
                active_id = created_ids[-1] if created_ids else effective_nb_id
                return {
                    "assistant_message": assistant_msg,
                    "notebook": latest_nb,
                    "active_notebook_id": active_id,
                    "updated": updated,
                    "created_notebook_ids": created_ids,
                    "updated_notebook_ids": updated_ids,
                    "deleted_notebook_ids": deleted_ids,
                    "tool_calls": list(res.get("tool_calls") or []),
                    "chat_history": latest_nb["chat_history"] if latest_nb else [],
                    "session_file": res.get("session_file"),
                    "model": res.get("model"),
                    "provider": res.get("provider"),
                    "warning": doc_warning,
                }
            except Exception as exc:
                self._end_activity(act_key, error=str(exc))
                raise
            finally:
                with self._control_lock:
                    self._active_controls.pop(act_key, None)
                    self._injected_messages_by_key.pop(act_key, None)
        finally:
            sess_lock.release()

    def reset_session(self, nb_id: str) -> dict:
        self.store.get(nb_id)
        key = _session_key(nb_id)
        with self._activity_lock:
            is_running = bool((self._activities.get(key) or {}).get("running"))
        if is_running:
            raise Problem(
                409,
                "当前 Notebook 的 Pi 会话正在运行，请先停止该会话后再清空对话。",
                code="pi_session_busy",
            )
        self._call_bridge(
            {"cmd": "reset-session", "agent_dir": str(self.agent_dir), "session_id": nb_id},
            timeout=self._control_timeout(),
        )
        with self._activity_lock:
            self._activities.pop(key, None)
        return self.store.reset_chat(nb_id)
