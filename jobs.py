"""Persistent Colab job queue, warm runtime reuse, artifact store, and local inference APIs."""
from __future__ import annotations

import base64
import copy
import hashlib
import inspect
import json
import logging
import mimetypes
import os
import random
import re
import shutil
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from threading import Condition, Event, Thread
from uuid import UUID, uuid4

import colab_backend
import hub
import runners
from colab_backend import COST, Problem, redact_secrets

logger = logging.getLogger(__name__)

PHASES = ("allocate", "mount_drive", "load", "infer", "return", "release")
TERMINAL = {"succeeded", "cancelled", "failed"}
DEFAULT_KEEP_ALIVE_SECONDS = -1
MAX_KEEP_ALIVE_SECONDS = 86400
DEFAULT_MAX_CONCURRENT_RUNTIMES = 5
_ASSIGN_RETRY_DELAYS = (15.0, 30.0, 45.0, 60.0, 90.0)
DEFAULT_MAX_ASSIGN_ROUNDS = None
_QUEUE_ADOPT_POLL_INTERVAL = 5.0


def _escape_applescript(text: str) -> str:
    return str(text or "").replace("\\", "\\\\").replace('"', '\\"').replace("\r", " ").replace("\n", " ")


def _default_desktop_notify(title: str, subtitle: str, message: str) -> None:
    """Trigger a non-blocking macOS global notification banner when a service finishes loading."""
    if sys.platform != "darwin" or os.environ.get("COLAB_PANEL_NO_DESKTOP_NOTIFY"):
        return
    if not shutil.which("osascript"):
        return
    script = (
        f'display notification "{_escape_applescript(message)}" '
        f'with title "{_escape_applescript(title)}" '
        f'subtitle "{_escape_applescript(subtitle)}" '
        'sound name "Glass"'
    )
    try:
        subprocess.run(
            ["osascript", "-e", script],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=3,
            check=False,
        )
    except Exception as exc:
        logger.debug("Desktop notification failed: %s", exc)
MAX_LOGS = 200
MAX_FILES = 10
MAX_FILE_BYTES = 20 * 1024 * 1024
MAX_TOTAL_FILE_BYTES = 25 * 1024 * 1024
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
MAX_PARAMS_BYTES = 65536
SAFE_FILENAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
SUPPORTED_FIELDS = frozenset({
    "model",
    "prompt",
    "inputs",
    "messages",
    "parameters",
    "load_parameters",
    "spec",
    "candidate_specs",
    "confirm_cu",
    "image_base64",
    "files",
    "request_id",
    "confirmed_positive_balance",
    "backend",
    "revision",
    "allow_hf_runtime",
    "runner",
    "keep_alive_seconds",
    "use_drive_cache",
    "save_outputs_to_drive",
    "drive_cache_dir",
    "trust_remote_code",
    "extra_packages",
    "custom_load_code",
    "custom_infer_code",
    "timeout_seconds",
    "notebook_id",
    "load_only",
    "reuse_endpoint",
})
IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"RIFF", "image/webp"),
)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def elapsed(start):
    return round(1000 * (time.monotonic() - start), 2)


def _safe_filename(raw_name, fallback_prefix="artifact", mime="application/octet-stream", used=None):
    base = Path(str(raw_name or "")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    if not base or not SAFE_FILENAME_RE.fullmatch(base):
        ext = mimetypes.guess_extension(mime or "") or ".bin"
        if ext == ".jpe":
            ext = ".jpg"
        base = f"{fallback_prefix}{ext}"
    if used is None:
        return base
    candidate = base
    stem = Path(base).stem
    suffix = Path(base).suffix
    idx = 2
    while candidate in used:
        candidate = f"{stem}_{idx}{suffix}"
        idx += 1
    used.add(candidate)
    return candidate


def _validate_keep_alive(value):
    if value is None:
        return DEFAULT_KEEP_ALIVE_SECONDS
    if type(value) is not int or (value != -1 and not 0 <= value <= MAX_KEEP_ALIVE_SECONDS):
        raise Problem(400, f"keep_alive_seconds 须为 -1（一直保活）、0（用完即释放）或 1 到 {MAX_KEEP_ALIVE_SECONDS} 之间的整数。")
    return value


def _validate_param_dict(value, field_name):
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise Problem(400, f"{field_name} 须为 JSON 对象。")
    if len(json.dumps(value, ensure_ascii=False).encode("utf-8")) > MAX_PARAMS_BYTES:
        raise Problem(400, f"{field_name} 须在 64 KiB 以内。")
    if any(k in value for k in ("token", "hf_token")):
        raise Problem(400, f"{field_name} 不能包含凭据字段（请通过面板保存 HF 只读令牌）。")
    return value


def _validate_image_bytes(raw_b64):
    if not isinstance(raw_b64, str) or not raw_b64:
        raise Problem(400, "image_base64 须为有效的图片 Base64 数据。")
    try:
        data = base64.b64decode(raw_b64, validate=True)
    except ValueError:
        raise Problem(400, "image_base64 Base64 解码失败。") from None
    if not 1 <= len(data) <= MAX_IMAGE_BYTES:
        raise Problem(400, "图片大小须在 10 MiB 以内。")
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return data, "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return data, "image/jpeg"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return data, "image/webp"
    raise Problem(400, "image_base64 仅支持 PNG、JPEG 或 WebP 图片。")


def _validate_files(raw_files):
    if raw_files is None:
        return []
    if not isinstance(raw_files, list) or len(raw_files) > MAX_FILES:
        raise Problem(400, f"files 须为最多 {MAX_FILES} 个附件的数组。")
    total_bytes = 0
    cleaned = []
    for idx, item in enumerate(raw_files):
        if not isinstance(item, dict):
            raise Problem(400, "每个附件须为包含 name、mime、base64 的 JSON 对象。")
        b64 = item.get("base64")
        if not isinstance(b64, str) or not b64:
            raise Problem(400, f"附件 #{idx + 1} 缺少 base64 数据。")
        try:
            raw = base64.b64decode(b64, validate=True)
        except ValueError:
            raise Problem(400, f"附件 #{idx + 1} 的 base64 数据无效。") from None
        if len(raw) > MAX_FILE_BYTES:
            raise Problem(400, f"单个附件大小不能超过 {MAX_FILE_BYTES // (1024 * 1024)} MiB。")
        total_bytes += len(raw)
        if total_bytes > MAX_TOTAL_FILE_BYTES:
            raise Problem(400, f"所有附件总大小不能超过 {MAX_TOTAL_FILE_BYTES // (1024 * 1024)} MiB。")
        mime = str(item.get("mime") or "application/octet-stream").strip()[:128]
        name = _safe_filename(item.get("name") or f"file_{idx + 1}", f"file_{idx + 1}", mime)
        cleaned.append({"name": name, "mime": mime, "base64": b64, "size": len(raw)})
    return cleaned


def parse_input(body, *, require_confirm_cu=True):
    if not isinstance(body, dict):
        raise Problem(400, "请求体须为 JSON 对象。")
    unknown = set(body.keys()) - SUPPORTED_FIELDS
    if unknown:
        raise Problem(400, f"请求含有不支持的字段：{', '.join(sorted(unknown))}。")
    if "request_id" in body:
        try:
            val = UUID(body["request_id"])
            if val.version != 4:
                raise ValueError
        except (TypeError, ValueError, AttributeError):
            raise Problem(400, "request_id 须为 UUID v4。") from None

    if body.get("backend", "colab") != "colab":
        raise Problem(400, "执行位置仅支持个人 Colab。")

    runner = body.get("runner", "auto")
    if not isinstance(runner, str) or runner not in runners.VALID_RUNNER_INPUTS:
        raise Problem(400, f"不支持的 runner：{runner!r}。可选：{', '.join(runners.VALID_RUNNER_INPUTS)}。")

    model = body.get("model")
    if not isinstance(model, str) or not model.strip() or len(model) > 768:
        raise Problem(400, "请提供有效的模型仓库地址或权重名。")

    params = _validate_param_dict(body.get("parameters"), "parameters")
    load_params = _validate_param_dict(body.get("load_parameters"), "load_parameters")

    try:
        extra_packages = runners.validate_extra_packages(body.get("extra_packages"))
        drive_cache_dir = runners.validate_drive_cache_dir(body.get("drive_cache_dir"))
    except ValueError as exc:
        raise Problem(400, str(exc)) from None

    keep_alive = _validate_keep_alive(body.get("keep_alive_seconds", DEFAULT_KEEP_ALIVE_SECONDS))
    load_only = bool(body.get("load_only", False))
    if load_only and keep_alive == 0:
        keep_alive = DEFAULT_KEEP_ALIVE_SECONDS

    use_drive_cache = bool(body.get("use_drive_cache", False))
    save_outputs_to_drive = bool(body.get("save_outputs_to_drive", use_drive_cache))
    trust_remote_code = bool(body.get("trust_remote_code", False))

    custom_load = body.get("custom_load_code", "")
    custom_infer = body.get("custom_infer_code", "")
    if not isinstance(custom_load, str) or not isinstance(custom_infer, str):
        raise Problem(400, "custom_load_code 与 custom_infer_code 须为字符串。")
    if len(custom_load.encode("utf-8")) > 131072 or len(custom_infer.encode("utf-8")) > 131072:
        raise Problem(400, "自定义脚本长度不能超过 128 KiB。")

    files = _validate_files(body.get("files"))
    image_sha256 = None
    if "image_base64" in body and body["image_base64"] is not None:
        img_bytes, _ = _validate_image_bytes(body["image_base64"])
        image_sha256 = hashlib.sha256(img_bytes).hexdigest()

    has_inputs = "inputs" in body and body["inputs"] is not None
    has_prompt = isinstance(body.get("prompt"), str) and bool(body["prompt"].strip())
    has_messages = isinstance(body.get("messages"), list) and len(body["messages"]) > 0
    if has_inputs and len(json.dumps(body["inputs"], ensure_ascii=False).encode("utf-8")) > 262144:
        raise Problem(400, "inputs 须在 256 KiB 以内。")
    if "messages" in body and not has_messages:
        raise Problem(400, "messages 须为非空数组。")
    if not (load_only or has_inputs or has_prompt or has_messages or image_sha256 or files or (runner == "custom" and custom_infer.strip())):
        raise Problem(400, "请输入文本提示词、JSON 输入、消息列表，或附带图片/文件。")

    spec = body.get("spec")
    def _is_valid_spec(s):
        return (
            isinstance(s, dict)
            and set(s.keys()) == {"variant", "accelerator", "shape"}
            and s.get("variant") in ("VARIANT_GPU", "VARIANT_CPU", "VARIANT_TPU")
            and isinstance(s.get("accelerator"), str)
            and s.get("shape") in ("SHAPE_STANDARD", "SHAPE_HIGHMEM")
        )

    if not _is_valid_spec(spec):
        raise Problem(400, "请选择完整的运行时规格（variant / accelerator / shape）。")

    raw_candidates = body.get("candidate_specs")
    candidate_specs = []
    if raw_candidates is not None:
        if not isinstance(raw_candidates, list) or not (1 <= len(raw_candidates) <= 8):
            raise Problem(400, "candidate_specs 须为 1 到 8 个有效规格的数组。")
        seen_keys = set()
        for item in raw_candidates:
            if not _is_valid_spec(item):
                raise Problem(400, "candidate_specs 中包含无效的运行时规格。")
            key = (item["variant"], item["accelerator"], item["shape"])
            if key not in seen_keys:
                seen_keys.add(key)
                candidate_specs.append(dict(item))

    if "notebook_id" in body and body["notebook_id"] is not None:
        nb_id = body["notebook_id"]
        if not isinstance(nb_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", nb_id):
            raise Problem(400, "notebook_id 格式无效。")

    reuse_endpoint = None
    if "reuse_endpoint" in body and body["reuse_endpoint"] is not None:
        raw_reuse = body["reuse_endpoint"]
        if not isinstance(raw_reuse, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", raw_reuse.strip()):
            raise Problem(400, "reuse_endpoint 格式无效。", code="invalid_reuse_endpoint")
        reuse_endpoint = raw_reuse.strip()

    normalized = dict(body)
    normalized["confirm_cu"] = bool(body.get("confirm_cu", True))
    normalized["allow_hf_runtime"] = bool(body.get("allow_hf_runtime", True))
    normalized["runner"] = runner
    normalized["parameters"] = params
    normalized["load_parameters"] = load_params
    normalized["extra_packages"] = extra_packages
    normalized["drive_cache_dir"] = drive_cache_dir
    normalized["keep_alive_seconds"] = keep_alive
    normalized["load_only"] = load_only
    normalized["reuse_endpoint"] = reuse_endpoint
    normalized["use_drive_cache"] = use_drive_cache
    normalized["save_outputs_to_drive"] = save_outputs_to_drive
    normalized["trust_remote_code"] = trust_remote_code
    normalized["custom_load_code"] = custom_load
    normalized["custom_infer_code"] = custom_infer
    normalized["files"] = files
    normalized["candidate_specs"] = candidate_specs
    normalized["_image_sha256"] = image_sha256
    return normalized


def approved(info, spec, confirmed=False):
    if info.get("blocker"):
        raise Problem(info["blocker"]["status"], info["blocker"]["error"])
    if info.get("specs_source") == "public_api":
        if not any(s.get("eligible") and s.get("key") == spec for s in info.get("specs", [])):
            raise Problem(403, "当前账号没有所选规格的资格。")
    if info.get("usage") is not None and info["usage"].get("paid_compute_units_balance", 0) <= 0:
        if spec.get("variant") == "VARIANT_CPU":
            return
        raise Problem(403, "当前个人 Colab 付费 CU 余额为 0，请充值后重试。")


def _prompt_preview(body):
    if body.get("load_only"):
        return "启动服务"
    if isinstance(body.get("prompt"), str) and body["prompt"].strip():
        return body["prompt"].strip()[:400]
    if body.get("messages"):
        last = body["messages"][-1]
        content = last.get("content", "") if isinstance(last, dict) else str(last)
        if isinstance(content, list):
            texts = [part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") == "text"]
            return (" ".join(texts) or "[multimodal message]")[:400]
        return str(content)[:400]
    if "inputs" in body and body["inputs"] is not None:
        return json.dumps(body["inputs"], ensure_ascii=False)[:400]
    if body.get("files"):
        return "[文件] " + ", ".join(f["name"] for f in body["files"][:3])
    return "[任务]"


def _loc(locale, en_text: str, zh_text: str) -> str:
    return zh_text if str(locale or "en").strip().lower().startswith("zh") else en_text


class Jobs:
    def __init__(
        self,
        folder,
        *,
        backend=None,
        hub_client=None,
        executor=None,
        reaper_interval=30.0,
        heartbeat_interval=180.0,
        discover_interval=60.0,
        assign_retry_delays=_ASSIGN_RETRY_DELAYS,
        max_assign_rounds=DEFAULT_MAX_ASSIGN_ROUNDS,
        desktop_notifier=None,
        kernel_pinger=None,
        kernel_toucher=None,
        max_concurrent_runtimes=DEFAULT_MAX_CONCURRENT_RUNTIMES,
        locale_getter=None,
    ):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.artifacts_dir = self.folder / "artifacts"
        self.artifacts_dir.mkdir(exist_ok=True)
        self.runtime_state_path = self.folder / "runtime-state.json"
        self.backend = backend or colab_backend
        self.hub = hub_client or hub
        self._executor = executor
        self.reaper_interval = max(0.05, float(reaper_interval))
        self.heartbeat_interval = float(heartbeat_interval)
        self._last_heartbeat_monotonic = time.monotonic()
        self.discover_interval = float(discover_interval)
        self._last_discover_monotonic = 0.0
        self._kernel_pinger = kernel_pinger
        self._kernel_toucher = kernel_toucher
        self._assign_retry_delays = tuple(float(d) for d in assign_retry_delays) or (15.0,)
        self._max_assign_rounds = max(1, int(max_assign_rounds)) if max_assign_rounds is not None else None
        self._desktop_notifier = _default_desktop_notify if desktop_notifier is None else desktop_notifier
        self._last_ui_poll_monotonic = 0.0
        self.max_concurrent_runtimes = max(1, int(max_concurrent_runtimes))
        self.locale_getter = locale_getter

        self.changed = Condition()
        self.rows = {}
        self.waiting = deque()
        self.active_ids = {}  # job_id -> lane
        self._active_threads = {}  # job_id -> Thread
        self._active_interact_by_job = {}  # target_job_id -> step_id
        self._allocating_count = 0
        self.events = {}
        self.done_events = {}
        self.warm_runtimes = {}  # endpoint -> runtime state dict
        self.orphaned_endpoints = set()
        self.recovery_error = None
        self._stop = False

        self._load_persisted_state()
        self._worker = Thread(target=self.work, daemon=True)
        self._worker.start()

    @property
    def active(self):
        return next(iter(self.active_ids), None)

    @property
    def warm_runtime(self):
        return next(iter(self.warm_runtimes.values()), None)

    @warm_runtime.setter
    def warm_runtime(self, val):
        self.warm_runtimes.clear()
        if isinstance(val, dict) and val.get("endpoint"):
            self.warm_runtimes[val["endpoint"]] = val

    def _job_locale(self, row=None) -> str:
        if isinstance(row, dict) and isinstance(row.get("locale"), str) and row["locale"].strip():
            return "zh" if row["locale"].strip().lower().startswith("zh") else "en"
        if callable(self.locale_getter):
            try:
                raw = self.locale_getter()
                if isinstance(raw, str) and raw.strip():
                    return "zh" if raw.strip().lower().startswith("zh") else "en"
            except Exception:
                pass
        return "en"

    def mark_ui_active(self):
        self._last_ui_poll_monotonic = time.monotonic()

    def notify_desktop(self, title: str, subtitle: str, message: str) -> bool:
        if not callable(self._desktop_notifier):
            return False
        self._desktop_notifier(
            str(title or "Colab Studio")[:120],
            str(subtitle or "")[:160],
            str(message or "")[:300],
        )
        return True

    def _get_executor(self):
        if self._executor is not None:
            return self._executor
        import kernel_step
        return kernel_step

    def _load_persisted_state(self):
        preserved_endpoints = set()
        runtime_state_dirty = False
        if self.runtime_state_path.is_file():
            try:
                raw_state = json.loads(self.runtime_state_path.read_text())
                if isinstance(raw_state, dict) and isinstance(raw_state.get("runtimes"), list):
                    entries = [e for e in raw_state["runtimes"] if isinstance(e, dict)]
                elif isinstance(raw_state, dict) and raw_state.get("endpoint"):
                    entries = [raw_state]
                else:
                    entries = []
                for state in entries:
                    ep = state.get("endpoint")
                    if not isinstance(ep, str) or not ep:
                        continue
                    ka = state.get("keep_alive_seconds", 0)
                    deadline_epoch = state.get("idle_deadline_epoch")
                    has_spec = isinstance(state.get("spec"), dict)
                    is_persistent_idle = (
                        state.get("state") == "idle"
                        and has_spec
                        and (ka == -1 or (isinstance(deadline_epoch, (int, float)) and deadline_epoch > time.time()))
                    )
                    is_persistent_busy = (
                        state.get("state") == "busy"
                        and has_spec
                        and (ka == -1 or (isinstance(ka, (int, float)) and ka > 0))
                    )
                    if is_persistent_idle:
                        state["token"] = None
                        state["url"] = state.get("url")
                        state["expires_at"] = None
                        self.warm_runtimes[ep] = state
                        preserved_endpoints.add(ep)
                        logger.info("Restored persisted warm runtime %s (keep_alive=%s)", ep, ka)
                    elif is_persistent_busy:
                        state["token"] = None
                        state["url"] = state.get("url")
                        state["expires_at"] = None
                        state["state"] = "idle"
                        state["loaded_runner"] = None
                        state["loaded_model"] = None
                        state["loaded_revision"] = None
                        state["loaded_fingerprint"] = None
                        state["loaded_at"] = None
                        state["drive_mounted"] = False
                        state["needs_kernel_restart"] = True
                        state["recovered"] = True
                        state["idle_deadline_epoch"] = None if ka == -1 else time.time() + float(ka)
                        self.warm_runtimes[ep] = state
                        preserved_endpoints.add(ep)
                        runtime_state_dirty = True
                        logger.info(
                            "Recovered busy persistent runtime %s after restart (keep_alive=%s); kernel will reset on next use",
                            ep,
                            ka,
                        )
                    else:
                        self.orphaned_endpoints.add(ep)
            except (OSError, ValueError) as exc:
                logger.warning("Could not parse persisted runtime-state.json: %s", exc)
        if self.warm_runtimes:
            # Fire a keep-alive heartbeat shortly after restart to refresh restored GPUs.
            self._last_heartbeat_monotonic = time.monotonic() - self.heartbeat_interval + 3.0

        for p in sorted(self.folder.glob("job-*.json"), key=lambda x: x.stat().st_mtime):
            try:
                row = json.loads(p.read_text())
            except (OSError, ValueError) as exc:
                logger.warning("Skipping corrupt job record %s: %s", p.name, exc)
                continue
            if row.get("backend") == "local-cpu":
                continue
            row.setdefault("logs", [])
            row.setdefault("runner", "transformers")
            row.setdefault("keep_alive_seconds", 0)
            row.setdefault("use_drive_cache", False)
            row.setdefault("save_outputs_to_drive", bool(row.get("use_drive_cache", False)))
            row.setdefault("drive_cache_dir", runners.DEFAULT_DRIVE_CACHE_DIR)
            row.setdefault("error_code", None)
            row.setdefault("error_detail", None)
            row.setdefault("cache_source", None)
            row.setdefault("hud", {})
            row.setdefault("notebook_id", None)
            row.setdefault("drive_output_dir", None)
            row.setdefault("drive_auth_url", None)
            if row.get("resource_state") == "released" and isinstance(row.get("error"), str) and "释放待核实" in row["error"]:
                self._clear_stale_release_warning(row)
                self.save(row)
            self.rows[row["id"]] = row
            if row["status"] not in TERMINAL:
                ep = row.get("endpoint")
                ka = row.get("keep_alive_seconds", 0)
                can_preserve_from_row = (
                    isinstance(ep, str)
                    and bool(ep)
                    and ep not in self.orphaned_endpoints
                    and (ka == -1 or (isinstance(ka, (int, float)) and ka > 0))
                    and isinstance(row.get("spec"), dict)
                    and bool(row.get("owner"))
                )
                if ep and ep not in preserved_endpoints and can_preserve_from_row:
                    self.warm_runtimes[ep] = {
                        "endpoint": ep,
                        "url": None,
                        "token": None,
                        "expires_at": None,
                        "spec": dict(row["spec"]),
                        "owner": row.get("owner"),
                        "notebook_id": row.get("notebook_id"),
                        "kernel_id": None,
                        "loaded_runner": None,
                        "loaded_model": None,
                        "loaded_revision": None,
                        "loaded_fingerprint": None,
                        "loaded_at": None,
                        "gpu": row.get("gpu") or (row.get("spec") or {}).get("accelerator"),
                        "drive_mounted": False,
                        "drive_cache_dir": row.get("drive_cache_dir"),
                        "state": "idle",
                        "keep_alive_seconds": int(ka),
                        "idle_deadline_epoch": None if ka == -1 else time.time() + float(ka),
                        "needs_kernel_restart": True,
                        "recovered": True,
                    }
                    preserved_endpoints.add(ep)
                    runtime_state_dirty = True
                    logger.info("Recovered persistent runtime %s from interrupted job %s", ep, row["id"])

                if ep and ep in preserved_endpoints:
                    job_loc = self._job_locale(row)
                    row.update(
                        status="failed",
                        finished_at=utc(),
                        phase=None,
                        resource_state="retained",
                        error=_loc(
                            job_loc,
                            "Local server restarted during execution; persistent GPU runtime was preserved and can be reloaded or reused.",
                            "本机服务在执行期间重启；常驻 GPU 运行时已保留，可直接重新加载或被其他 Notebook 复用。",
                        ),
                    )
                else:
                    row.update(
                        status="failed",
                        finished_at=utc(),
                        phase=None,
                        error="本机服务意外中断；正在核实运行时释放状态。",
                    )
                    if row.get("resource_state") not in ("not_acquired", "released"):
                        row["resource_state"] = "cleanup_pending"
                self.save(row)

        if runtime_state_dirty:
            self._persist_runtime_state()

    def _persist_runtime_state(self):
        if not self.warm_runtimes:
            try:
                self.runtime_state_path.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning("Failed to remove runtime-state.json: %s", exc)
            return
        safe_list = [
            {k: v for k, v in rt.items() if k != "token"}
            for rt in self.warm_runtimes.values()
        ]
        payload = {"version": 2, "runtimes": safe_list}
        tmp = self.runtime_state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False))
        os.replace(tmp, self.runtime_state_path)

    def save(self, row):
        if row.get("_ephemeral"):
            return
        target = self.folder / ("job-" + row["id"] + ".json")
        temp = target.with_suffix(".tmp")
        temp.write_text(json.dumps(row, ensure_ascii=False))
        os.replace(temp, target)

    def update(self, row, **fields):
        with self.changed:
            row.update(fields)
            self.save(row)

    def append_log(self, row, line):
        cleaned = redact_secrets(str(line)).rstrip()
        if not cleaned:
            return
        with self.changed:
            logs = row.setdefault("logs", [])
            logs.append(cleaned[:1000])
            if len(logs) > MAX_LOGS:
                del logs[:-MAX_LOGS]
            self.save(row)
            target_jid = row.get("_target_job_id")
            if target_jid and row.get("_mutate_job", True):
                target_row = self.rows.get(target_jid)
                if target_row is not None:
                    t_logs = target_row.setdefault("logs", [])
                    t_logs.append(cleaned[:1000])
                    if len(t_logs) > MAX_LOGS:
                        del t_logs[:-MAX_LOGS]
                    self.save(target_row)

    def update_hud(self, row, metrics):
        if not isinstance(metrics, dict) or not metrics:
            return
        with self.changed:
            targets = [row]
            target_jid = row.get("_target_job_id")
            if target_jid:
                target_row = self.rows.get(target_jid)
                if target_row is not None:
                    targets.append(target_row)
            now_iso = utc()
            for cur in targets:
                hud = cur.setdefault("hud", {})
                for key, val in metrics.items():
                    k = str(key).strip()[:64]
                    if not k or k.startswith("_"):
                        continue
                    if isinstance(val, str):
                        hud[k] = redact_secrets(val)[:300]
                    elif isinstance(val, (int, float, bool)) or val is None:
                        hud[k] = val
                    else:
                        hud[k] = redact_secrets(json.dumps(val, ensure_ascii=False, default=str))[:300]
                    if len(hud) >= 40:
                        break
                hud["_updated_at"] = now_iso
                self.save(cur)

    def _format_runtime_view(self, w):
        if not w:
            return None
        always_on = w.get("keep_alive_seconds") == -1
        remaining = None
        if not always_on and w.get("state") == "idle" and w.get("idle_deadline_epoch") is not None:
            remaining = max(0, int(round(w["idle_deadline_epoch"] - time.time())))
        return {
            "endpoint": w["endpoint"],
            "runtime_name": w.get("runtime_name"),
            "spec": copy.deepcopy(w["spec"]),
            "runner": w.get("loaded_runner"),
            "model": w.get("loaded_model"),
            "revision": w.get("loaded_revision"),
            "notebook_id": w.get("notebook_id"),
            "gpu": w.get("gpu"),
            "drive_mounted": bool(w.get("drive_mounted")),
            "drive_cache_dir": w.get("drive_cache_dir"),
            "state": w.get("state"),
            "always_on": always_on,
            "keep_alive_seconds": w.get("keep_alive_seconds", 0),
            "idle_remaining_seconds": remaining,
            "loaded_at": w.get("loaded_at"),
            "adopted": bool(w.get("adopted")),
            "recovered": bool(w.get("recovered")),
            "needs_kernel_restart": bool(w.get("needs_kernel_restart")),
            "service_port": w.get("service_port"),
            "service_url": w.get("service_url"),
            "service_model": w.get("service_model"),
            "service_proxy": bool(w.get("service_port")),
        }

    def _runtimes_public_list(self):
        return [self._format_runtime_view(w) for w in self.warm_runtimes.values()]

    def _warm_public_view(self):
        return self._format_runtime_view(next(iter(self.warm_runtimes.values()), None))

    def snapshot(self, row):
        view = {k: copy.deepcopy(v) for k, v in row.items() if not str(k).startswith("_")}
        view.pop("owner", None)
        view["queue_position"] = next((i for i, item in enumerate(self.waiting, 1) if item[0] is row), None)
        view["interacting"] = row.get("id") in self._active_interact_by_job
        return view

    def list(self):
        with self.changed:
            active_res = sum(
                r["resource_state"] in ("allocated", "cleanup_pending", "allocating", "retained")
                for r in self.rows.values()
            )
            if len(self.warm_runtimes) > active_res:
                active_res = len(self.warm_runtimes)
            interact_step_to_target = {sid: tid for tid, sid in self._active_interact_by_job.items()}
            public_active_ids = []
            for aid in self.active_ids.keys():
                mapped = interact_step_to_target.get(aid, aid)
                if mapped not in public_active_ids:
                    public_active_ids.append(mapped)
            return {
                "mock": False,
                "active_id": public_active_ids[0] if public_active_ids else None,
                "active_ids": public_active_ids,
                "waiting_ids": [interact_step_to_target.get(it[0]["id"], it[0]["id"]) for it in self.waiting],
                "active_resources": active_res,
                "recovery_error": self.recovery_error,
                "warm_runtime": self._warm_public_view(),
                "warm_runtimes": self._runtimes_public_list(),
                "jobs": [self.snapshot(r) for r in reversed(self.rows.values())],
            }

    def _remove_job_files(self, job_id: str) -> None:
        job_file = self.folder / f"job-{job_id}.json"
        try:
            job_file.unlink(missing_ok=True)
        except OSError:
            pass
        art_dir = self.artifacts_dir / job_id
        if art_dir.exists():
            shutil.rmtree(art_dir, ignore_errors=True)

    def _is_job_deletable(self, row: dict) -> bool:
        jid = row.get("id")
        if row.get("status") not in TERMINAL:
            return False
        if jid in self.active_ids or jid == self.active or jid in self._active_interact_by_job:
            return False
        if row.get("resource_state") == "cleanup_pending":
            return False
        return True

    def delete(self, job_id: str) -> dict:
        loc = self._job_locale()
        if not re.fullmatch(r"[0-9a-f]{32}", str(job_id or "")):
            raise Problem(400, _loc(loc, "Invalid job ID.", "无效的任务 ID。"), code="invalid_job_id")
        with self.changed:
            row = self.rows.get(job_id)
            if row is None:
                raise Problem(404, _loc(loc, "Job not found.", "未找到任务。"), code="job_not_found")
            if not self._is_job_deletable(row):
                raise Problem(
                    409,
                    _loc(
                        loc,
                        "Active jobs or jobs pending GPU cleanup cannot be deleted.",
                        "运行中或待核实释放的任务暂不支持删除。",
                    ),
                    code="job_active",
                )
            self.rows.pop(job_id, None)
            self.events.pop(job_id, None)
            self._remove_job_files(job_id)
        return {"deleted": True, "id": job_id}

    def clear_history(self, notebook_id: str | None = None) -> dict:
        target_nb = str(notebook_id).strip() if isinstance(notebook_id, str) and notebook_id.strip() else None
        removed: list[str] = []
        skipped_active = 0
        with self.changed:
            for jid in list(self.rows.keys()):
                row = self.rows.get(jid)
                if row is None:
                    continue
                if target_nb is not None and row.get("notebook_id") != target_nb:
                    continue
                if not self._is_job_deletable(row):
                    skipped_active += 1
                    continue
                self.rows.pop(jid, None)
                self.events.pop(jid, None)
                self._remove_job_files(jid)
                removed.append(jid)
        return {
            "deleted": len(removed),
            "deleted_ids": removed,
            "skipped_active": skipped_active,
            "notebook_id": target_nb,
        }

    def artifact_path(self, job_id, filename):
        if not re.fullmatch(r"[0-9a-f]{32}", str(job_id)) or not SAFE_FILENAME_RE.fullmatch(str(filename)):
            raise Problem(400, "无效的产物路径。")
        with self.changed:
            row = self.rows.get(job_id)
            if row is None:
                raise Problem(404, "未找到任务。")
            artifacts = (row.get("result") or {}).get("artifacts") or []
            meta = next((a for a in artifacts if a.get("name") == filename), None)
        if meta is None:
            raise Problem(404, "未找到该产物文件。")
        path = (self.artifacts_dir / job_id / filename).resolve()
        expected_root = (self.artifacts_dir / job_id).resolve()
        if not path.is_file() or expected_root not in path.parents:
            raise Problem(404, "产物文件不存在。")
        return path, meta.get("mime") or "application/octet-stream"

    def _save_artifacts(self, job_id, raw_artifacts):
        if not raw_artifacts:
            return []
        job_dir = self.artifacts_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        used = set()
        saved = []
        for idx, item in enumerate(raw_artifacts):
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("bytes"), (bytes, bytearray)):
                raw_bytes = bytes(item["bytes"])
            elif isinstance(item.get("base64"), str):
                try:
                    raw_bytes = base64.b64decode(item["base64"], validate=True)
                except ValueError as exc:
                    raise Problem(502, f"产物 #{idx + 1} Base64 解码失败。", detail=str(exc)) from exc
            else:
                continue
            if len(raw_bytes) > MAX_ARTIFACT_BYTES:
                raise Problem(502, f"产物 #{idx + 1} 超过 {MAX_ARTIFACT_BYTES // (1024 * 1024)} MiB 限制。")
            mime = str(item.get("mime") or "application/octet-stream")
            kind = str(item.get("kind") or ("image" if mime.startswith("image/") else "video" if mime.startswith("video/") else "audio" if mime.startswith("audio/") else "file"))
            name = _safe_filename(item.get("name") or f"output_{idx + 1}", f"output_{idx + 1}", mime, used=used)
            out_path = job_dir / name
            tmp = out_path.with_suffix(out_path.suffix + ".tmp")
            tmp.write_bytes(raw_bytes)
            os.replace(tmp, out_path)
            saved.append({
                "name": name,
                "kind": kind,
                "mime": mime,
                "size": len(raw_bytes),
                "url": f"/api/jobs/{job_id}/artifacts/{name}",
            })
        return saved

    def submit(self, body, source="api", *, _skip_confirm_cu=False):
        body = parse_input(body, require_confirm_cu=not _skip_confirm_cu)
        has_custom = bool(body["custom_load_code"].strip() or body["custom_infer_code"].strip())
        try:
            selection = self.hub.resolve_model_target(body["model"], runner=body["runner"], revision=body.get("revision"))
            self.hub.validate_selection(selection, body)
        except hub.HubError as exc:
            if (body["runner"] == "custom" or has_custom) and exc.status == 503:
                clean_repo = str(body["model"]).strip()
                try:
                    if hasattr(self.hub, "repo_ref"):
                        clean_repo, _ = self.hub.repo_ref(clean_repo)
                except Exception:
                    pass
                logger.warning(
                    "Local HF lookup timed out for custom runner (%s); proceeding with Colab-side download.",
                    redact_secrets(clean_repo),
                )
                selection = {
                    "repo": clean_repo,
                    "revision": body.get("revision"),
                    "kind": "custom",
                    "architecture": "",
                    "restricted": False,
                    "suggested_runner": "custom",
                    "source": "custom_offline_fallback",
                    "pt_files": [],
                }
            else:
                raise
        try:
            effective_runner = runners.resolve_runner(body["runner"], selection, has_custom_code=has_custom)
        except ValueError as exc:
            raise Problem(400, str(exc)) from None
        if effective_runner == "custom" and not body["load_only"] and not body["custom_infer_code"].strip():
            raise Problem(400, "使用 custom 引擎时须提供 custom_infer_code。")

        session = self.backend.credentials()
        try:
            info = self.backend.account(session)
            approved(info, body["spec"], body.get("confirmed_positive_balance"))
        finally:
            session.close()

        job_id = UUID(body["request_id"]).hex if "request_id" in body else uuid4().hex
        digest_input = {k: v for k, v in body.items() if not k.startswith("_")}
        digest = hashlib.sha256(json.dumps(digest_input, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

        with self.changed:
            if job_id in self.rows:
                row = self.rows[job_id]
                if row.get("request_digest") != digest or row["owner"] != info["owner"]:
                    raise Problem(409, "该 request_id 已关联其他请求。")
                return self.snapshot(row)
            if len(self.waiting) >= 32:
                raise Problem(429, "队列已满（最多等待 32 个任务）。")
            if any(r["resource_state"] == "cleanup_pending" for r in self.rows.values()) or self.orphaned_endpoints:
                raise Problem(409, "上一台运行时释放待核实，请先完成清理后再提交新任务。", code="cleanup_pending")

            row = {
                "source": source,
                "id": job_id,
                "model": body["model"],
                "model_label": selection["repo"],
                "runner": effective_runner,
                "mock": False,
                "selection": selection,
                "backend": "colab",
                "prompt": _prompt_preview(body),
                "parameters": body["parameters"],
                "load_parameters": body["load_parameters"],
                "spec": body["spec"],
                "candidate_specs": body.get("candidate_specs") or [],
                "keep_alive_seconds": body["keep_alive_seconds"],
                "use_drive_cache": body["use_drive_cache"],
                "save_outputs_to_drive": body["save_outputs_to_drive"],
                "drive_cache_dir": body["drive_cache_dir"],
                "trust_remote_code": body["trust_remote_code"],
                "extra_packages": body["extra_packages"],
                "status": "queued",
                "phase": None,
                "created_at": utc(),
                "stages": dict.fromkeys(PHASES),
                "started_at": None,
                "finished_at": None,
                "queue_ms": None,
                "total_ms": None,
                "runtime": None,
                "endpoint": None,
                "resource_state": "not_acquired",
                "gpu": None,
                "task": None,
                "output_tokens": None,
                "cache_source": None,
                "owner": info["owner"],
                "request_digest": digest,
                "confirm_cu": bool(body.get("confirm_cu", False)),
                "balance_source": "account" if info.get("usage") else "operator",
                "image_sha256": body["_image_sha256"],
                "file_names": [f["name"] for f in body["files"]],
                "notebook_id": body.get("notebook_id"),
                "load_only": bool(body.get("load_only", False)),
                "reuse_endpoint": body.get("reuse_endpoint"),
                "locale": self._job_locale(),
                "drive_output_dir": None,
                "drive_auth_url": None,
                "hud": {},
                "logs": [],
                "error": None,
                "error_code": None,
                "error_detail": None,
                "result": None,
            }
            self.save(row)
            self.rows[job_id] = row
            self.events[job_id] = Event()
            self.done_events[job_id] = Event()
            self.waiting.append((row, body, time.monotonic()))
            self.changed.notify_all()
            return self.snapshot(row)

    @staticmethod
    def _merge_artifacts(existing, incoming):
        merged = [dict(a) for a in (existing or []) if isinstance(a, dict)]
        index_by_name = {a.get("name"): i for i, a in enumerate(merged) if a.get("name")}
        for item in incoming or []:
            if not isinstance(item, dict):
                continue
            name = item.get("name")
            if name and name in index_by_name:
                merged[index_by_name[name]] = dict(item)
            else:
                if name:
                    index_by_name[name] = len(merged)
                merged.append(dict(item))
        return merged

    def interact(
        self,
        target_job_id: str,
        body: dict,
        *,
        source: str = "panel",
        mutate_job: bool = True,
        artifact_refs: list[str] | None = None,
        timeout: float = 900.0,
    ) -> dict:
        if not re.fullmatch(r"[0-9a-f]{32}", str(target_job_id)):
            raise Problem(400, "无效的任务 ID。")
        loc = self._job_locale()
        with self.changed:
            target_row = self.rows.get(target_job_id)
            if target_row is None:
                raise Problem(404, _loc(loc, "Job not found.", "未找到任务。"))
            if target_row.get("load_only"):
                raise Problem(
                    400,
                    _loc(
                        loc,
                        "Service startup records cannot accept interactive steps; run a test first to create a job session.",
                        "服务启动记录不支持交互追加，请先执行一次测试创建任务会话。",
                    ),
                    code="invalid_interact_target",
                )
            if target_row.get("status") != "succeeded":
                raise Problem(
                    400,
                    _loc(
                        loc,
                        "Only succeeded job sessions accept interactive steps; start a new run for failed or cancelled records.",
                        "仅支持对已成功建立的任务会话执行交互追加，失败或已取消的记录请重新运行创建新会话。",
                    ),
                    code="invalid_interact_target",
                )
            if target_job_id in self._active_interact_by_job:
                raise Problem(
                    409,
                    _loc(
                        loc,
                        "An interactive step is already running on this job session; wait for it to finish or stop it first.",
                        "当前任务会话正在执行交互步骤，请等待完成或先停止。",
                    ),
                    code="interact_busy",
                )
            target_nb_id = target_row.get("notebook_id")
            cached_selection = copy.deepcopy(target_row.get("selection")) if isinstance(target_row.get("selection"), dict) else None
            cached_model = target_row.get("model")
            cached_runner = target_row.get("runner")
            cached_owner = target_row.get("owner")
            has_warm_owner = bool(
                cached_owner
                and any(
                    rt.get("owner") in (None, cached_owner)
                    and rt.get("state") in ("idle", "busy")
                    and (
                        (target_nb_id and rt.get("notebook_id") == target_nb_id)
                        or (not target_nb_id and rt.get("loaded_model") == (cached_selection or {}).get("repo"))
                    )
                    for rt in self.warm_runtimes.values()
                )
            )

        req_body = copy.deepcopy(body) if isinstance(body, dict) else {}
        if artifact_refs is not None:
            if not isinstance(artifact_refs, list):
                raise Problem(400, "artifact_refs 须为文件名数组。")
            staged_refs = []
            for raw_name in artifact_refs[:8]:
                fname = str(raw_name or "").strip()
                if not fname:
                    continue
                art_path, mime = self.artifact_path(target_job_id, fname)
                raw_bytes = art_path.read_bytes()
                staged_refs.append({
                    "name": fname,
                    "mime": mime,
                    "base64": base64.b64encode(raw_bytes).decode("ascii"),
                })
            if staged_refs:
                existing_files = list(req_body.get("files") or [])
                req_body["files"] = staged_refs + existing_files

        parsed = parse_input(req_body, require_confirm_cu=False)
        has_custom = bool(parsed["custom_load_code"].strip() or parsed["custom_infer_code"].strip())
        req_rev = parsed.get("revision")
        reuse_cached_sel = bool(
            cached_selection
            and parsed["model"] in (cached_model, cached_selection.get("repo"))
            and (req_rev is None or req_rev == cached_selection.get("revision"))
            and (parsed["runner"] in ("auto", cached_runner))
        )
        if reuse_cached_sel:
            selection = cached_selection
        else:
            try:
                selection = self.hub.resolve_model_target(parsed["model"], runner=parsed["runner"], revision=parsed.get("revision"))
                self.hub.validate_selection(selection, parsed)
            except hub.HubError as exc:
                if (parsed["runner"] == "custom" or has_custom) and exc.status == 503:
                    clean_repo = str(parsed["model"]).strip()
                    selection = {
                        "repo": clean_repo,
                        "revision": parsed.get("revision"),
                        "kind": "custom",
                        "architecture": "",
                        "restricted": False,
                        "suggested_runner": "custom",
                        "source": "custom_offline_fallback",
                        "pt_files": [],
                    }
                else:
                    raise
        try:
            effective_runner = runners.resolve_runner(parsed["runner"], selection, has_custom_code=has_custom)
        except ValueError as exc:
            raise Problem(400, str(exc)) from None
        if effective_runner == "custom" and not parsed["custom_infer_code"].strip():
            raise Problem(400, "使用 custom 引擎时须提供 custom_infer_code。")

        if has_warm_owner and cached_owner:
            info = {"owner": cached_owner, "usage": None}
        else:
            session = self.backend.credentials()
            try:
                info = self.backend.account(session)
                approved(info, parsed["spec"], parsed.get("confirmed_positive_balance"))
            finally:
                session.close()

        step_id = "interact-" + uuid4().hex[:16]
        done_ev = Event()
        with self.changed:
            cur_target = self.rows.get(target_job_id)
            if cur_target is None:
                raise Problem(404, _loc(loc, "Job not found.", "未找到任务。"))
            if cur_target.get("load_only") or cur_target.get("status") != "succeeded":
                raise Problem(
                    400,
                    _loc(
                        loc,
                        "Only succeeded job sessions accept interactive steps; start a new run for failed or cancelled records.",
                        "仅支持对已成功建立的任务会话执行交互追加，失败或已取消的记录请重新运行创建新会话。",
                    ),
                    code="invalid_interact_target",
                )
            if target_job_id in self._active_interact_by_job:
                raise Problem(
                    409,
                    _loc(
                        loc,
                        "An interactive step is already running on this job session; wait for it to finish or stop it first.",
                        "当前任务会话正在执行交互步骤，请等待完成或先停止。",
                    ),
                    code="interact_busy",
                )
            if len(self.waiting) >= 32:
                raise Problem(429, "队列已满（最多等待 32 个任务）。")
            if any(r["resource_state"] == "cleanup_pending" for r in self.rows.values()) or self.orphaned_endpoints:
                raise Problem(409, "上一台运行时释放待核实，请先完成清理后再提交新任务。", code="cleanup_pending")

            step_row = {
                "source": source,
                "id": step_id,
                "_ephemeral": True,
                "_target_job_id": target_job_id,
                "_mutate_job": bool(mutate_job),
                "model": parsed["model"],
                "model_label": selection["repo"],
                "runner": effective_runner,
                "mock": False,
                "selection": selection,
                "backend": "colab",
                "prompt": _prompt_preview(parsed),
                "parameters": parsed["parameters"],
                "load_parameters": parsed["load_parameters"],
                "spec": parsed["spec"],
                "candidate_specs": parsed.get("candidate_specs") or [],
                "keep_alive_seconds": parsed["keep_alive_seconds"],
                "use_drive_cache": parsed["use_drive_cache"],
                "save_outputs_to_drive": parsed["save_outputs_to_drive"] if mutate_job else False,
                "drive_cache_dir": parsed["drive_cache_dir"],
                "trust_remote_code": parsed["trust_remote_code"],
                "extra_packages": parsed["extra_packages"],
                "status": "queued",
                "phase": None,
                "created_at": utc(),
                "stages": dict.fromkeys(PHASES),
                "started_at": None,
                "finished_at": None,
                "queue_ms": None,
                "total_ms": None,
                "runtime": None,
                "endpoint": None,
                "resource_state": "not_acquired",
                "gpu": None,
                "task": None,
                "output_tokens": None,
                "cache_source": None,
                "owner": info["owner"],
                "confirm_cu": bool(parsed.get("confirm_cu", False)),
                "balance_source": "account" if info.get("usage") else "operator",
                "image_sha256": parsed["_image_sha256"],
                "file_names": [f["name"] for f in parsed["files"]],
                "notebook_id": target_nb_id or parsed.get("notebook_id"),
                "load_only": False,
                "reuse_endpoint": parsed.get("reuse_endpoint"),
                "locale": self._job_locale(),
                "drive_output_dir": None,
                "drive_auth_url": None,
                "hud": {},
                "logs": [],
                "error": None,
                "error_code": None,
                "error_detail": None,
                "result": None,
            }
            self.events[step_id] = Event()
            self.done_events[step_id] = done_ev
            self._active_interact_by_job[target_job_id] = step_id
            self.waiting.append((step_row, parsed, time.monotonic()))
            self.changed.notify_all()

        finished = done_ev.wait(max(5.0, float(timeout)))
        with self.changed:
            self.done_events.pop(step_id, None)
            if self._active_interact_by_job.get(target_job_id) == step_id:
                self._active_interact_by_job.pop(target_job_id, None)
            target_snap = self.snapshot(self.rows[target_job_id]) if target_job_id in self.rows else None

        if not finished:
            ev = self.events.get(step_id)
            if ev:
                ev.set()
            raise Problem(504, "交互请求执行超时。", code="interact_timeout")

        if step_row["status"] == "cancelled":
            raise Problem(499, "交互请求已取消。", code="cancelled")
        if step_row["status"] != "succeeded":
            raise Problem(
                502,
                step_row.get("error") or "交互执行失败。",
                code=step_row.get("error_code") or "interact_failed",
                detail=step_row.get("error_detail"),
            )
        return {
            "ok": True,
            "job_id": target_job_id,
            "status": "succeeded",
            "mutated": bool(mutate_job),
            "job": target_snap,
            "step_result": step_row.get("result") or {},
        }

    def get(self, job_id, cancel=False):
        with self.changed:
            row = self.rows.get(job_id)
            if row is None:
                raise Problem(404, "未找到任务。")
            if cancel:
                active_step_id = self._active_interact_by_job.get(job_id)
                if active_step_id:
                    step_ev = self.events.get(active_step_id)
                    if step_ev:
                        step_ev.set()
                    queued_step = next((it for it in self.waiting if it[0].get("id") == active_step_id), None)
                    if queued_step is not None:
                        self.waiting.remove(queued_step)
                        self.events.pop(active_step_id, None)
                        if self._active_interact_by_job.get(job_id) == active_step_id:
                            self._active_interact_by_job.pop(job_id, None)
                        queued_step[0]["status"] = "cancelled"
                        done = self.done_events.get(active_step_id)
                        if done:
                            done.set()
                if row["status"] not in TERMINAL:
                    ev = self.events.get(job_id)
                    if ev:
                        ev.set()
                    if row["status"] == "queued":
                        item = next((it for it in self.waiting if it[0] is row), None)
                        if item is not None:
                            self.waiting.remove(item)
                            self.events.pop(job_id, None)
                            self.update(
                                row,
                                status="cancelled",
                                finished_at=utc(),
                                total_ms=elapsed(item[2]),
                                queue_ms=elapsed(item[2]),
                            )
                            done = self.done_events.get(job_id)
                            if done:
                                done.set()
                    else:
                        self.update(row, status="cancelling")
            return self.snapshot(row)

    def phase(self, row, name, fn):
        start = time.monotonic()
        stage = {"started_at": utc(), "finished_at": None, "duration_ms": None, "outcome": "running"}
        with self.changed:
            row["stages"][name] = stage
            self.update(row, phase=name)
        outcome = "completed"
        extra = {}
        try:
            result = fn()
            if isinstance(result, dict) and result.get("_stage_meta"):
                extra = result["_stage_meta"]
            return result
        except Exception as exc:
            if type(exc).__name__ == "Cancelled":
                outcome = "cancelled"
            else:
                outcome = "failed"
            raise
        finally:
            with self.changed:
                stage.update(outcome=outcome, duration_ms=elapsed(start), finished_at=utc(), **extra)
                self.save(row)

    def _is_token_expiring(self, expires_at_iso, margin_seconds=300):
        if not expires_at_iso:
            return True
        try:
            dt = datetime.fromisoformat(expires_at_iso.replace("Z", "+00:00"))
            return (dt - datetime.now(timezone.utc)).total_seconds() < margin_seconds
        except ValueError:
            return True

    @staticmethod
    def _format_spec_short(spec):
        acc = (spec or {}).get("accelerator") or "GPU"
        shape = (spec or {}).get("shape") or "SHAPE_STANDARD"
        return f"{acc} Highmem" if shape == "SHAPE_HIGHMEM" else str(acc)

    def _call_assign_runtime(self, session, spec, notebook_hash, *, cancel_event=None):
        fn = self.backend.assign_runtime
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        kwargs = {}
        if "cancel_event" in params or has_varkw:
            kwargs["cancel_event"] = cancel_event
        if "notebook_hash" in params:
            kwargs["notebook_hash"] = notebook_hash
        return fn(session, spec, **kwargs) if kwargs else fn(session, spec)

    def _call_release_runtime(self, session, endpoint, *, runtime_name=None):
        fn = self.backend.release_runtime
        rn = runtime_name
        if not rn:
            with self.changed:
                rn = (self.warm_runtimes.get(endpoint) or {}).get("runtime_name")
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if rn and ("runtime_name" in params or has_varkw):
            return fn(session, endpoint, runtime_name=rn)
        return fn(session, endpoint)

    def _call_refresh_runtime_connection(self, session, endpoint, *, runtime_name=None):
        fn = self.backend.refresh_runtime_connection
        rn = runtime_name
        if not rn:
            with self.changed:
                rn = (self.warm_runtimes.get(endpoint) or {}).get("runtime_name")
        try:
            params = inspect.signature(fn).parameters
        except (TypeError, ValueError):
            params = {}
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if rn and ("runtime_name" in params or has_varkw):
            return fn(session, endpoint, runtime_name=rn)
        return fn(session, endpoint)

    @staticmethod
    def _jitter_delay(delay: float) -> float:
        d = max(0.0, float(delay))
        if d < 2.0:
            return d
        return round(d * random.uniform(0.85, 1.15), 1)

    def _try_adopt_live_candidate_during_queue(self, row, session, candidates):
        """Detect and auto-adopt a matching unassigned live Colab GPU (e.g. just opened in Colab Web UI)."""
        list_fn = getattr(self.backend, "list_runtimes", None)
        if not callable(list_fn):
            return None
        try:
            live_items = list_fn(session)
        except Exception:
            return None
        if not isinstance(live_items, list) or not live_items:
            return None

        owner = row.get("owner")
        nb_id = row.get("notebook_id")
        claimed = None
        with self.changed:
            active_eps = {
                self.rows[jid].get("endpoint")
                for jid in self.active_ids
                if jid in self.rows and self.rows[jid].get("endpoint")
            }
            cleanup_eps = {
                r.get("endpoint")
                for r in self.rows.values()
                if r.get("resource_state") == "cleanup_pending" and r.get("endpoint")
            }
            for item in live_items:
                if not isinstance(item, dict):
                    continue
                ep = item.get("endpoint")
                if not isinstance(ep, str) or not ep:
                    continue
                if ep in self.orphaned_endpoints or ep in cleanup_eps or ep in active_eps:
                    continue
                if not item.get("url") or not item.get("token"):
                    continue

                raw_spec = item.get("spec") if isinstance(item.get("spec"), dict) else {}
                variant = item.get("variant") or raw_spec.get("variant") or "VARIANT_GPU"
                accelerator = str(item.get("accelerator") or raw_spec.get("accelerator") or "").strip().upper()
                shape = item.get("shape") or raw_spec.get("shape") or "SHAPE_STANDARD"
                item_spec = {"variant": variant, "accelerator": accelerator or "NONE", "shape": shape}

                matched_cand = None
                for cand in candidates:
                    if cand == item_spec:
                        matched_cand = dict(cand)
                        break
                if matched_cand is None and accelerator:
                    for cand in candidates:
                        if cand.get("variant") == variant and str(cand.get("accelerator") or "").upper() == accelerator:
                            matched_cand = dict(item_spec)
                            break
                if matched_cand is None:
                    continue

                existing = self.warm_runtimes.get(ep)
                if existing is not None:
                    if (
                        existing.get("state") != "idle"
                        or existing.get("notebook_id") is not None
                        or existing.get("loaded_model")
                        or existing.get("owner") not in (None, owner)
                    ):
                        continue
                    existing["url"] = item["url"]
                    existing["token"] = item["token"]
                    existing["expires_at"] = item.get("expires_at")
                    if item.get("runtime_name"):
                        existing["runtime_name"] = item["runtime_name"]
                    existing["owner"] = owner
                    existing["notebook_id"] = nb_id
                    existing["state"] = "busy"
                    existing["keep_alive_seconds"] = row["keep_alive_seconds"]
                    existing["idle_deadline_epoch"] = None
                    existing["needs_kernel_restart"] = True
                    claimed = dict(existing)
                else:
                    rt_entry = {
                        "endpoint": ep,
                        "runtime_name": item.get("runtime_name") or f"runtimes/{ep}",
                        "url": item["url"],
                        "token": item["token"],
                        "expires_at": item.get("expires_at"),
                        "spec": dict(item_spec),
                        "owner": owner,
                        "notebook_id": nb_id,
                        "kernel_id": None,
                        "loaded_runner": None,
                        "loaded_model": None,
                        "loaded_revision": None,
                        "loaded_fingerprint": None,
                        "loaded_at": None,
                        "gpu": accelerator or None,
                        "drive_mounted": False,
                        "drive_cache_dir": None,
                        "state": "busy",
                        "keep_alive_seconds": row["keep_alive_seconds"],
                        "idle_deadline_epoch": None,
                        "adopted": True,
                        "recovered": False,
                        "needs_kernel_restart": True,
                    }
                    self.warm_runtimes[ep] = rt_entry
                    claimed = dict(rt_entry)
                self._persist_runtime_state()
                break
        return claimed

    @staticmethod
    def _job_lane(row):
        nb_id = row.get("notebook_id")
        return f"nb:{nb_id}" if nb_id else "adhoc"

    def _select_runtime_for_job_unlocked(self, row, candidates):
        """Return (reusable_warm, same_scope_switch_warm) for this job without disturbing other Notebooks."""
        owner = row["owner"]
        nb_id = row.get("notebook_id")
        repo = (row.get("selection") or {}).get("repo") or row.get("model")

        reuse_ep = row.get("reuse_endpoint")
        if reuse_ep:
            rt = self.warm_runtimes.get(reuse_ep)
            if rt is None or rt.get("owner") not in (None, owner):
                raise Problem(
                    404,
                    _loc(
                        self._job_locale(row),
                        f"Selected GPU runtime ({reuse_ep}) is no longer running; choose another GPU or queue a new one.",
                        f"所选已有 GPU 运行时（{reuse_ep}）已释放或不存在，请改选其他 GPU 或重新排队申请。",
                    ),
                    code="reuse_runtime_not_found",
                )
            if rt.get("state") != "idle":
                raise Problem(
                    409,
                    _loc(
                        self._job_locale(row),
                        f"Selected GPU runtime ({reuse_ep}) is currently busy; wait until idle or queue a new GPU.",
                        f"所选已有 GPU 运行时（{reuse_ep}）正在执行任务，请等待空闲后再复用或改选排队申请新 GPU。",
                    ),
                    code="reuse_runtime_busy",
                )
            return rt, None

        scope_idles = []
        for rt in self.warm_runtimes.values():
            if rt.get("state") != "idle" or rt.get("owner") not in (None, owner):
                continue
            rt_nb = rt.get("notebook_id")
            if nb_id:
                if rt_nb == nb_id:
                    scope_idles.append((0, rt))
                elif rt_nb is None and repo and rt.get("loaded_model") == repo:
                    scope_idles.append((1, rt))
                elif rt_nb is None and not rt.get("loaded_model"):
                    scope_idles.append((2, rt))
            else:
                if rt_nb is None:
                    scope_idles.append((0, rt))
                elif repo and rt.get("loaded_model") == repo and any(rt.get("spec") == c for c in candidates):
                    scope_idles.append((1, rt))

        scope_idles.sort(key=lambda pair: pair[0])
        for _prio, rt in scope_idles:
            if any(rt.get("spec") == cand for cand in candidates):
                return rt, None

        # Colab console GPUs (e.g. A100 allocated with SHAPE_STANDARD in Colab Web UI) share the same
        # accelerator quota and often have the same 80GB GPU as SHAPE_HIGHMEM: auto-claim an idle
        # unassigned adopted GPU when (variant, accelerator) matches a requested candidate.
        for _prio, rt in scope_idles:
            if rt.get("notebook_id") is not None or rt.get("loaded_model") or not rt.get("adopted"):
                continue
            rt_spec = rt.get("spec") or {}
            rt_var = rt_spec.get("variant")
            rt_acc = rt_spec.get("accelerator")
            if rt_acc and any(
                cand.get("variant") == rt_var and cand.get("accelerator") == rt_acc
                for cand in candidates
            ):
                return rt, None

        # Only release a different-spec runtime if it belongs strictly to THIS Notebook (or adhoc scope)
        for _prio, rt in scope_idles:
            rt_nb = rt.get("notebook_id")
            if (nb_id and rt_nb == nb_id) or (not nb_id and rt_nb is None):
                return None, rt
        return None, None

    def _acquire_runtime(self, row, session, *, cancel_event=None, load_fp=None):
        candidates = []
        seen_cand = set()
        for item in (row.get("candidate_specs") or [row["spec"]]):
            if not isinstance(item, dict):
                continue
            key = (item.get("variant"), item.get("accelerator"), item.get("shape"))
            if key not in seen_cand:
                seen_cand.add(key)
                candidates.append(dict(item))
        if not candidates:
            candidates = [dict(row["spec"])]

        reuse_ep = row.get("reuse_endpoint")
        is_takeover = False
        prev_nb_id = None
        prev_model = None
        with self.changed:
            warm, switch_warm = self._select_runtime_for_job_unlocked(row, candidates)
            if warm is not None:
                prev_nb_id = warm.get("notebook_id")
                prev_model = warm.get("loaded_model")
                auto_claim_unassigned = bool(
                    not reuse_ep and prev_nb_id is None and row.get("notebook_id") and not prev_model
                )
                is_takeover = bool((reuse_ep or auto_claim_unassigned) and prev_nb_id != row.get("notebook_id"))
                warm["state"] = "busy"
                self._persist_runtime_state()
            elif switch_warm is not None:
                switch_warm["state"] = "releasing"
                self._persist_runtime_state()

        if warm is not None:
            endpoint = warm["endpoint"]
            if row.get("spec") != warm.get("spec"):
                self.update(row, spec=dict(warm["spec"]))
            need_refresh = not warm.get("token") or self._is_token_expiring(warm.get("expires_at"))
            if need_refresh:
                try:
                    refreshed = self._call_refresh_runtime_connection(session, endpoint, runtime_name=warm.get("runtime_name"))
                    warm["url"] = refreshed["url"]
                    warm["token"] = refreshed["token"]
                    warm["expires_at"] = refreshed["expires_at"]
                    if refreshed.get("runtime_name"):
                        warm["runtime_name"] = refreshed["runtime_name"]
                except Problem as exc:
                    if exc.status == 404 or exc.code == "runtime_not_found":
                        with self.changed:
                            self.warm_runtimes.pop(endpoint, None)
                            self._persist_runtime_state()
                        if reuse_ep:
                            raise Problem(
                                409,
                                _loc(
                                    self._job_locale(row),
                                    f"Existing GPU runtime {endpoint} was reclaimed by Colab; choose another GPU or queue a new one.",
                                    f"已有 GPU 运行时 {endpoint} 已被 Colab 回收，请改选其他 GPU 或排队申请新 GPU。",
                                ),
                                code="reuse_runtime_reclaimed",
                            ) from exc
                        self.append_log(
                            row,
                            _loc(
                                self._job_locale(row),
                                f"Warm runtime {endpoint} was reclaimed by Colab; allocating a new instance…",
                                f"保活运行时 {endpoint} 已被 Colab 回收，正在重新申请新实例…",
                            ),
                        )
                        warm = None
                    else:
                        with self.changed:
                            if endpoint in self.warm_runtimes:
                                self.warm_runtimes[endpoint]["state"] = "idle"
                                self._persist_runtime_state()
                        raise
            if warm is not None:
                next_kernel_id = warm.get("kernel_id")
                needs_reset = bool(warm.get("needs_kernel_restart"))
                already_loaded = bool(warm.get("loaded_at") or warm.get("loaded_fingerprint") or warm.get("loaded_model"))
                fp_matches = bool(load_fp and warm.get("loaded_fingerprint") and warm.get("loaded_fingerprint") == load_fp)
                legacy_matches = bool(
                    not warm.get("loaded_fingerprint")
                    and warm.get("loaded_runner") == row["runner"]
                    and warm.get("loaded_model") == row["selection"]["repo"]
                    and warm.get("loaded_revision") == row["selection"].get("revision")
                    and (not row.get("notebook_id") or warm.get("notebook_id") == row.get("notebook_id"))
                )
                needs_reload_reset = bool(
                    not is_takeover
                    and not needs_reset
                    and already_loaded
                    and next_kernel_id
                    and (bool(row.get("load_only")) or not (fp_matches or legacy_matches))
                )
                if is_takeover or needs_reset or needs_reload_reset:
                    gpu_label = warm.get("gpu") or (warm.get("spec") or {}).get("accelerator") or "GPU"
                    if is_takeover:
                        prev_label = prev_model or prev_nb_id or _loc(
                            self._job_locale(row),
                            "unassigned Colab GPU" if warm.get("adopted") else "previous Notebook",
                            "未绑定 Colab 活卡" if warm.get("adopted") else "上一个 Notebook",
                        )
                        self.append_log(
                            row,
                            _loc(
                                self._job_locale(row),
                                f"Reusing existing {gpu_label} runtime ({endpoint}, previously {prev_label}); restarting remote kernel to clear VRAM…",
                                f"正在复用已有 {gpu_label} 运行时（{endpoint}，原：{prev_label}），先重启远程内核清理显存…",
                            ),
                        )
                    elif needs_reload_reset:
                        self.append_log(
                            row,
                            _loc(
                                self._job_locale(row),
                                f"Reloading {gpu_label} runtime ({endpoint}); restarting remote kernel to clear previous VRAM…",
                                f"正在重新加载 {gpu_label} 运行时（{endpoint}），先重启远程内核清理旧显存…",
                            ),
                        )
                    else:
                        self.append_log(
                            row,
                            _loc(
                                self._job_locale(row),
                                f"Resetting remote kernel on recovered {gpu_label} runtime ({endpoint}) to clear VRAM…",
                                f"正在重置恢复的 {gpu_label} 运行时（{endpoint}）远程内核以清理显存…",
                            ),
                        )
                    executor = self._get_executor()
                    if callable(getattr(executor, "restart_kernel", None)):
                        _, next_kernel_id = executor.restart_kernel(
                            {"url": warm["url"], "token": warm["token"]},
                            warm.get("kernel_id"),
                        )
                    else:
                        next_kernel_id = None
                    with self.changed:
                        w_cur = self.warm_runtimes.get(endpoint)
                        if w_cur is not None:
                            w_cur["owner"] = row["owner"]
                            w_cur["notebook_id"] = row.get("notebook_id")
                            w_cur["kernel_id"] = next_kernel_id
                            w_cur["drive_mounted"] = False
                            w_cur["loaded_runner"] = None
                            w_cur["loaded_model"] = None
                            w_cur["loaded_revision"] = None
                            w_cur["loaded_fingerprint"] = None
                            w_cur["loaded_at"] = None
                            w_cur["service_port"] = None
                            w_cur["service_url"] = None
                            w_cur["service_model"] = None
                            w_cur["needs_kernel_restart"] = False
                            w_cur["recovered"] = False
                            w_cur["adopted"] = False
                            self._persist_runtime_state()
                    close_relays = getattr(executor, "close_service_relays", None)
                    if callable(close_relays):
                        close_relays(endpoint)
                self.update(row, endpoint=endpoint, runtime=f"runtimes/{endpoint}", resource_state="allocated")
                return {
                    "endpoint": endpoint,
                    "url": warm["url"],
                    "token": warm["token"],
                    "expires_at": warm["expires_at"],
                    "kernel_id": next_kernel_id,
                    "reused": True,
                    "taken_over": is_takeover,
                    "_stage_meta": {"reused": True, "taken_over": is_takeover},
                }

        if switch_warm is not None:
            old_ep = switch_warm["endpoint"]
            self.append_log(
                row,
                _loc(
                    self._job_locale(row),
                    f"Switching GPU spec; releasing previous warm runtime {old_ep}…",
                    f"切换规格，先释放旧保活运行时 {old_ep}…",
                ),
            )
            try:
                self._call_release_runtime(session, old_ep, runtime_name=switch_warm.get("runtime_name"))
            except Exception as exc:
                with self.changed:
                    self.orphaned_endpoints.add(old_ep)
                    self.warm_runtimes.pop(old_ep, None)
                    self._persist_runtime_state()
                raise Problem(503, f"切换规格前释放旧运行时失败：{exc}", code="release_before_switch_failed") from exc
            with self.changed:
                self.warm_runtimes.pop(old_ep, None)
                self._persist_runtime_state()

        with self.changed:
            if (len(self.warm_runtimes) + self._allocating_count) >= self.max_concurrent_runtimes:
                raise Problem(
                    409,
                    _loc(
                        self._job_locale(row),
                        f"Reached local max concurrent runtime limit ({self.max_concurrent_runtimes}); release an idle GPU first.",
                        f"已达到最大并行运行时上限（{self.max_concurrent_runtimes} 台），请先释放一个空闲 GPU 后再启动。",
                    ),
                    code="runtime_limit_reached",
                )
            running_accs = {
                str((rt.get("spec") or {}).get("accelerator") or "").upper()
                for rt in self.warm_runtimes.values()
                if rt.get("owner") in (None, row["owner"]) and rt.get("state") in ("idle", "busy")
            }
            running_accs.discard("")
            self._allocating_count += 1
        alloc_slot_held = True

        if len(candidates) > 1 and running_accs:
            # Prefer GPU types not already held by this account first (some Colab tiers cap per-GPU concurrency at 1),
            # while keeping already-running types at the end in case the account quota allows multiple.
            fresh_cands = [c for c in candidates if str(c.get("accelerator") or "").upper() not in running_accs]
            dup_cands = [c for c in candidates if str(c.get("accelerator") or "").upper() in running_accs]
            if fresh_cands and dup_cands:
                candidates = fresh_cands + dup_cands

        self.update(row, resource_state="allocating")
        job_loc = self._job_locale(row)
        multi_gpu = len(candidates) > 1
        if multi_gpu:
            names = " / ".join(self._format_spec_short(c) for c in candidates)
            self.append_log(
                row,
                _loc(
                    job_loc,
                    f"Auto-rotating eligible GPUs: {names} (cold start typically takes 30–120s)…",
                    f"正在自动轮询申请可用 GPU：{names}（冷启动通常需要 30~120 秒）…",
                ),
            )
        else:
            acc_label = self._format_spec_short(candidates[0])
            self.append_log(
                row,
                _loc(
                    job_loc,
                    f"Requesting Colab {acc_label} runtime (cold start typically takes 30–120s)…",
                    f"正在向 Colab 申请 {acc_label} 运行时（冷启动通常需要 30~120 秒）…",
                ),
            )
        queue_for_capacity = bool(row.get("load_only"))
        nbh_by_spec = {}
        attempt = 0
        cand_idx = 0
        round_num = 1
        winning_spec = dict(candidates[0])
        adopted_during_queue = None
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    self.update(row, resource_state="not_acquired")
                    raise self._get_executor().Cancelled()
                current_spec = candidates[cand_idx]
                acc_label = self._format_spec_short(current_spec)
                spec_key = (current_spec.get("variant"), current_spec.get("accelerator"), current_spec.get("shape"))
                nbh = nbh_by_spec.setdefault(spec_key, uuid4())
                if row.get("spec") != current_spec:
                    self.update(row, spec=dict(current_spec))
                if multi_gpu:
                    self.update_hud(
                        row,
                        {
                            "stage": _loc(
                                job_loc,
                                f"Requesting {acc_label} (#{attempt + 1})",
                                f"尝试申请 {acc_label} (#{attempt + 1})",
                            )
                        },
                    )
                try:
                    handle = self._call_assign_runtime(session, current_spec, nbh, cancel_event=cancel_event)
                    winning_spec = dict(current_spec)
                    break
                except Problem as exc:
                    if exc.code == "cancelled" or (cancel_event is not None and cancel_event.is_set()):
                        self.update(row, resource_state="not_acquired")
                        raise self._get_executor().Cancelled()

                    if exc.code == "too_many_assignments":
                        candidates.pop(cand_idx)
                        multi_gpu = len(candidates) > 1
                        if candidates and (queue_for_capacity or cand_idx < len(candidates)):
                            attempt += 1
                            wrapped = cand_idx >= len(candidates)
                            if wrapped:
                                cand_idx = 0
                                round_num += 1
                                delay = self._jitter_delay(
                                    self._assign_retry_delays[min(max(0, round_num - 2), len(self._assign_retry_delays) - 1)]
                                )
                            else:
                                delay = min(3.0, self._assign_retry_delays[0])
                            rem_names = " / ".join(self._format_spec_short(c) for c in candidates)
                            next_label = self._format_spec_short(candidates[cand_idx])
                            self.append_log(
                                row,
                                _loc(
                                    job_loc,
                                    f"Colab {acc_label} concurrency quota reached; skipping {acc_label} and continuing with {rem_names} in {delay:g}s…",
                                    f"Colab {acc_label} 并发配额已达上限，已跳过 {acc_label}，{delay:g} 秒后继续申请 {rem_names}…",
                                ),
                            )
                            self.update_hud(
                                row,
                                {
                                    "stage": _loc(
                                        job_loc,
                                        f"Skipped {acc_label} (quota) · next {next_label}",
                                        f"跳过 {acc_label}（配额满）· 下一个 {next_label}",
                                    )
                                },
                            )
                            wait_until = time.monotonic() + delay
                            while time.monotonic() < wait_until:
                                if cancel_event is not None and cancel_event.is_set():
                                    self.update(row, resource_state="not_acquired")
                                    raise self._get_executor().Cancelled()
                                time.sleep(min(0.2, max(0.01, wait_until - time.monotonic())))
                            continue
                        self.update(row, resource_state="not_acquired")
                        raise Problem(
                            409,
                            _loc(
                                job_loc,
                                f"Colab concurrency limit reached for {acc_label}. This account already hit its limit for this GPU type or total active runtimes — choose a different GPU, reuse an existing GPU, or release an idle runtime first.",
                                f"Colab {acc_label} 并发运行时数量已达上限。当前账号对此型号 GPU 或总并发数已达配额上限，请改选其他型号 GPU、复用已有 GPU，或先释放空闲运行时。",
                            ),
                            code="too_many_assignments",
                            detail=exc.detail,
                        ) from exc

                    non_retryable_codes = (
                        "account_denylisted",
                        "insufficient_quota",
                        "colab_api_not_enabled",
                        "colab_api_project_required",
                        "auth_expired",
                        "permission_denied",
                    )
                    is_capacity_err = (
                        exc.code not in non_retryable_codes
                        and (
                            exc.code == "no_runtimes"
                            or (exc.code in ("assign_failed", "colab_unavailable", "assign_timeout") and exc.status in (502, 503, 504))
                        )
                    )
                    next_idx = cand_idx + 1
                    can_try_other_candidate = next_idx < len(candidates)
                    retryable = is_capacity_err and (queue_for_capacity or can_try_other_candidate)
                    if not retryable:
                        self.update(row, resource_state="not_acquired")
                        raise

                    # Before waiting/failing, see if the user already grabbed a matching GPU on Colab Web UI
                    adopted_now = self._try_adopt_live_candidate_during_queue(row, session, candidates)
                    if adopted_now is not None:
                        adopted_during_queue = adopted_now
                        winning_spec = dict(adopted_now["spec"])
                        break

                    attempt += 1
                    if next_idx < len(candidates):
                        cand_idx = next_idx
                        next_label = self._format_spec_short(candidates[cand_idx])
                        delay = min(3.0, self._assign_retry_delays[0])
                        self.append_log(
                            row,
                            _loc(
                                job_loc,
                                f"Colab {acc_label} pool busy (HTTP {exc.status}); switching to {next_label} in {delay:g}s…",
                                f"Colab {acc_label} 算力池繁忙（HTTP {exc.status}），{delay:g} 秒后自动切换尝试 {next_label}…",
                            ),
                        )
                        self.update_hud(
                            row,
                            {
                                "stage": _loc(
                                    job_loc,
                                    f"Rotating · next {next_label} (#{attempt})",
                                    f"轮询排队 · 下一个 {next_label} (#{attempt})",
                                )
                            },
                        )
                    else:
                        completed_round = round_num
                        if self._max_assign_rounds is not None and completed_round >= self._max_assign_rounds:
                            self.update(row, resource_state="not_acquired")
                            raise Problem(
                                503,
                                _loc(
                                    job_loc,
                                    f"Colab {acc_label} has no free capacity after {completed_round} rounds ({exc.code or exc.status}). Stopped automatic retries. Retry later, pick another GPU, or open Colab Web UI to allocate a GPU and let Colab Studio adopt it.",
                                    f"已尝试 {completed_round} 轮仍无空闲 {acc_label} 算力（{exc.code or f'HTTP {exc.status}'}），已停止排队。你可稍后重试、切换其他型号 GPU，或在 Colab 网页端申请 GPU 后由本面板直接接管。",
                                ),
                                code=exc.code or "no_runtimes",
                                detail=exc.detail,
                            ) from exc
                        cand_idx = 0
                        round_num += 1
                        next_label = self._format_spec_short(candidates[cand_idx])
                        raw_delay = self._assign_retry_delays[min(completed_round - 1, len(self._assign_retry_delays) - 1)]
                        delay = self._jitter_delay(raw_delay)
                        round_suffix = f"/{self._max_assign_rounds}" if self._max_assign_rounds is not None else ""
                        if multi_gpu:
                            self.append_log(
                                row,
                                _loc(
                                    job_loc,
                                    f"Colab {acc_label} pool busy (HTTP {exc.status}); round {completed_round}{round_suffix} full, retrying {next_label} in {delay:g}s…",
                                    f"Colab {acc_label} 算力池繁忙（HTTP {exc.status}），第 {completed_round}{round_suffix} 轮均暂无空闲，{delay:g} 秒后继续轮询 {next_label}…",
                                ),
                            )
                            self.update_hud(
                                row,
                                {
                                    "stage": _loc(
                                        job_loc,
                                        f"Round {completed_round}{round_suffix} · next {next_label}",
                                        f"第 {completed_round}{round_suffix} 轮排队 · 下一个 {next_label}",
                                    )
                                },
                            )
                        else:
                            self.append_log(
                                row,
                                _loc(
                                    job_loc,
                                    f"Colab {acc_label} pool busy (HTTP {exc.status}); queue retry #{attempt}{round_suffix} in {delay:g}s…",
                                    f"Colab {acc_label} 算力池暂无空闲（HTTP {exc.status}），第 {attempt}{round_suffix} 次排队等待，{delay:g} 秒后继续申请…",
                                ),
                            )
                            self.update_hud(
                                row,
                                {
                                    "stage": _loc(
                                        job_loc,
                                        f"Queued {acc_label} (#{attempt}{round_suffix})",
                                        f"排队申请 {acc_label} (#{attempt}{round_suffix})",
                                    )
                                },
                            )
                        if attempt == 1:
                            self.append_log(
                                row,
                                _loc(
                                    job_loc,
                                    "Tip: if you connect a matching GPU in Colab Web UI (https://colab.research.google.com) while queued, Colab Studio will detect and auto-adopt it within seconds.",
                                    "提示：排队期间若在 Colab 网页端（https://colab.research.google.com）连上同型号 GPU，Colab Studio 会在几秒内自动发现并接管，无需取消排队。",
                                ),
                            )
                        elif attempt == 3:
                            self.append_log(
                                row,
                                _loc(
                                    job_loc,
                                    "Tip: persistent capacity errors can also be caused by a location-restricted proxy exit (e.g. HK/CN). Check the top-bar network status to verify your Google/Colab exit region.",
                                    "提示：若持续无空闲算力，也可检查顶部网络状态栏确认 Google/Colab 出口地区是否受限（如香港/内地直连）。",
                                ),
                            )
                    wait_until = time.monotonic() + delay
                    next_adopt_check = time.monotonic() + min(_QUEUE_ADOPT_POLL_INTERVAL, max(0.05, delay * 0.5))
                    while time.monotonic() < wait_until:
                        if cancel_event is not None and cancel_event.is_set():
                            self.update(row, resource_state="not_acquired")
                            raise self._get_executor().Cancelled()
                        now_m = time.monotonic()
                        if now_m >= next_adopt_check:
                            adopted_now = self._try_adopt_live_candidate_during_queue(row, session, candidates)
                            if adopted_now is not None:
                                adopted_during_queue = adopted_now
                                winning_spec = dict(adopted_now["spec"])
                                break
                            next_adopt_check = time.monotonic() + _QUEUE_ADOPT_POLL_INTERVAL
                        time.sleep(min(0.2, max(0.01, wait_until - time.monotonic())))
                    if adopted_during_queue is not None:
                        break
                except Exception:
                    self.update(row, resource_state="not_acquired")
                    raise

            if adopted_during_queue is not None:
                endpoint = adopted_during_queue["endpoint"]
                gpu_label = adopted_during_queue.get("gpu") or (adopted_during_queue.get("spec") or {}).get("accelerator") or "GPU"
                if alloc_slot_held:
                    with self.changed:
                        self._allocating_count = max(0, self._allocating_count - 1)
                        alloc_slot_held = False
                self.append_log(
                    row,
                    _loc(
                        job_loc,
                        f"Detected live Colab Web UI {gpu_label} runtime ({endpoint}); auto-adopting and restarting remote kernel to clear VRAM…",
                        f"检测到 Colab 网页端已分配可用 {gpu_label} 运行时（{endpoint}），已自动接管并先重置远程内核清理显存…",
                    ),
                )
                self.update_hud(
                    row,
                    {
                        "stage": _loc(
                            job_loc,
                            f"Adopted {gpu_label} · Loading…",
                            f"已接管 {gpu_label} · 加载中…",
                        )
                    },
                )
                executor = self._get_executor()
                next_kernel_id = None
                if callable(getattr(executor, "restart_kernel", None)):
                    _, next_kernel_id = executor.restart_kernel(
                        {"url": adopted_during_queue["url"], "token": adopted_during_queue["token"]},
                        adopted_during_queue.get("kernel_id"),
                    )
                with self.changed:
                    w_cur = self.warm_runtimes.get(endpoint)
                    if w_cur is not None:
                        w_cur["kernel_id"] = next_kernel_id
                        w_cur["needs_kernel_restart"] = False
                        w_cur["adopted"] = False
                        self._persist_runtime_state()
                    row.update(
                        spec=dict(winning_spec),
                        endpoint=endpoint,
                        runtime=adopted_during_queue.get("runtime_name") or f"runtimes/{endpoint}",
                        resource_state="allocated",
                    )
                    self.save(row)
                close_relays = getattr(executor, "close_service_relays", None)
                if callable(close_relays):
                    close_relays(endpoint)
                return {
                    "endpoint": endpoint,
                    "url": adopted_during_queue["url"],
                    "token": adopted_during_queue["token"],
                    "expires_at": adopted_during_queue["expires_at"],
                    "kernel_id": next_kernel_id,
                    "reused": True,
                    "taken_over": True,
                    "adopted_during_queue": True,
                    "_stage_meta": {"reused": True, "taken_over": True, "adopted_during_queue": True},
                }

            endpoint = handle["endpoint"]
            rt_name = handle.get("runtime_name") or f"runtimes/{endpoint}"
            with self.changed:
                self.warm_runtimes[endpoint] = {
                    "endpoint": endpoint,
                    "runtime_name": rt_name,
                    "url": handle["url"],
                    "token": handle["token"],
                    "expires_at": handle["expires_at"],
                    "spec": dict(winning_spec),
                    "owner": row["owner"],
                    "notebook_id": row.get("notebook_id"),
                    "kernel_id": None,
                    "loaded_runner": None,
                    "loaded_model": None,
                    "loaded_revision": None,
                    "gpu": None,
                    "drive_mounted": False,
                    "drive_cache_dir": None,
                    "state": "busy",
                    "keep_alive_seconds": row["keep_alive_seconds"],
                    "idle_deadline_epoch": None,
                }
                if alloc_slot_held:
                    self._allocating_count = max(0, self._allocating_count - 1)
                    alloc_slot_held = False
                self._persist_runtime_state()
                row.update(spec=dict(winning_spec), endpoint=endpoint, runtime=rt_name, resource_state="allocated")
                self.save(row)
            win_label = self._format_spec_short(winning_spec)
            self.append_log(
                row,
                _loc(
                    job_loc,
                    f"Allocated {win_label} runtime ({endpoint}); starting kernel and loading model…",
                    f"已分配 {win_label} 运行时（{endpoint}），开始启动内核并加载模型…",
                ),
            )
            self.update_hud(
                row,
                {
                    "stage": _loc(
                        job_loc,
                        f"Allocated {win_label} · Loading…",
                        f"已分配 {win_label} · 加载中…",
                    )
                },
            )
        finally:
            if alloc_slot_held:
                with self.changed:
                    self._allocating_count = max(0, self._allocating_count - 1)
        return {
            "endpoint": endpoint,
            "url": handle["url"],
            "token": handle["token"],
            "expires_at": handle["expires_at"],
            "kernel_id": None,
            "reused": False,
            "_stage_meta": {"reused": False},
        }

    @staticmethod
    def _clear_stale_release_warning(row):
        err = row.get("error")
        if not isinstance(err, str) or "释放待核实" not in err:
            return
        cleaned = re.sub(
            r"(?:\s*\|\s*)?释放待核实（.*?），运行时可能持续计费，系统将自动重试核对。",
            "",
            err,
        ).strip()
        row["error"] = f"{cleaned}（已核实 GPU 运行时已释放）" if cleaned else "已核实 GPU 运行时已释放。"

    def _release_endpoint(self, row, session, endpoint):
        self.update(row, resource_state="cleanup_pending")
        rn = row.get("runtime") if isinstance(row.get("runtime"), str) and row.get("runtime", "").startswith("runtimes/") else None
        self._call_release_runtime(session, endpoint, runtime_name=rn)
        with self.changed:
            if endpoint in self.warm_runtimes:
                self.warm_runtimes.pop(endpoint, None)
                self._persist_runtime_state()
            self.orphaned_endpoints.discard(endpoint)
            row.update(resource_state="released", release_verified_at=utc())
            self._clear_stale_release_warning(row)
            self.save(row)

    @staticmethod
    def _load_fingerprint(row, body):
        raw = json.dumps(
            {
                "runner": row["runner"],
                "model": row["selection"]["repo"],
                "revision": row["selection"].get("revision"),
                "trust_remote_code": bool(row.get("trust_remote_code", False)),
                "extra_packages": list(row.get("extra_packages") or []),
                "custom_load_code": body.get("custom_load_code") or "",
                "load_parameters": body.get("load_parameters") or {},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def execute(self, row, body, start):
        event = self.events[row["id"]]
        executor = self._get_executor()
        session = None
        endpoint = None
        reused_warm = False
        output = None
        err = None
        err_code = None
        err_detail = None
        status = "succeeded"
        try:
            with self.changed:
                has_pending = any(
                    r["resource_state"] == "cleanup_pending" and r["id"] != row["id"]
                    for r in self.rows.values()
                ) or bool(self.orphaned_endpoints)
            if has_pending:
                raise Problem(409, "已有运行时释放待核实，本任务未申请资源。", code="cleanup_pending")

            session = self.backend.credentials()
            skip_account_check = False
            if row.get("_ephemeral") and row.get("owner"):
                with self.changed:
                    ep_nb = row.get("notebook_id")
                    skip_account_check = any(
                        rt.get("owner") in (None, row["owner"])
                        and rt.get("state") == "idle"
                        and (not ep_nb or rt.get("notebook_id") == ep_nb)
                        for rt in self.warm_runtimes.values()
                    )
            if not skip_account_check:
                approved(self.backend.account(session), row["spec"], body.get("confirmed_positive_balance"))
            if event.is_set():
                raise executor.Cancelled()

            load_fp = self._load_fingerprint(row, body)
            conn = self.phase(row, "allocate", lambda: self._acquire_runtime(row, session, cancel_event=event, load_fp=load_fp))
            endpoint = conn["endpoint"]
            reused_warm = bool(conn.get("reused"))
            kernel_id = conn.get("kernel_id")

            drive_api_auth = None

            def _do_mount():
                nonlocal kernel_id, drive_api_auth
                if drive_api_auth is None and callable(getattr(self.backend, "drive_api_credentials", None)):
                    drive_api_auth = self.backend.drive_api_credentials(session)
                mount_kwargs = {
                    "kernel_id": kernel_id,
                    "drive_cache_dir": row["drive_cache_dir"],
                    "session": session,
                    "cancel_event": event,
                    "on_log": lambda line: self.append_log(row, line),
                }
                try:
                    sig = inspect.signature(executor.mount_drive)
                    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                    if drive_api_auth is not None and ("drive_api_auth" in sig.parameters or has_var_kw):
                        mount_kwargs["drive_api_auth"] = drive_api_auth
                    if "locale" in sig.parameters or has_var_kw:
                        mount_kwargs["locale"] = self._job_locale(row)
                    if "on_drive_auth" in sig.parameters or has_var_kw:
                        notified_auth = {"sent": False}

                        def _handle_drive_auth(url):
                            self.update(row, drive_auth_url=url)
                            if url and not notified_auth["sent"]:
                                notified_auth["sent"] = True
                                ui_open = (
                                    self._last_ui_poll_monotonic > 0.0
                                    and (time.monotonic() - self._last_ui_poll_monotonic) <= 8.0
                                )
                                if not ui_open:
                                    loc = self._job_locale(row)
                                    label = row.get("model_label") or row.get("model") or _loc(loc, "Colab Service", "Colab 服务")
                                    try:
                                        self.notify_desktop(
                                            "Colab Studio",
                                            _loc(loc, "Google Drive Authorization Required", "需要完成 Google Drive 授权"),
                                            _loc(
                                                loc,
                                                f"{label} allocated a GPU; return to authorize Google Drive.",
                                                f"{label} 已分配到 GPU，请返回控制台完成 Google Drive 授权。",
                                            ),
                                        )
                                    except Exception as notify_exc:
                                        logger.debug("Drive auth desktop notification error: %s", notify_exc)

                        mount_kwargs["on_drive_auth"] = _handle_drive_auth
                except (TypeError, ValueError):
                    pass
                kernel_id, mount_res = executor.mount_drive(conn, **mount_kwargs)
                with self.changed:
                    w_rt = self.warm_runtimes.get(endpoint)
                    if w_rt is not None:
                        w_rt["kernel_id"] = kernel_id
                        w_rt["drive_mounted"] = True
                        w_rt["drive_cache_dir"] = row["drive_cache_dir"]
                        w_rt["drive_mode"] = mount_res.get("mode") or "fuse"
                        self._persist_runtime_state()
                return {"_stage_meta": {"reused": bool(mount_res.get("reused"))}}

            if row["use_drive_cache"]:
                if event.is_set():
                    raise executor.Cancelled()
                if callable(getattr(self.backend, "drive_api_credentials", None)):
                    drive_api_auth = self.backend.drive_api_credentials(session)
                with self.changed:
                    w_mount = self.warm_runtimes.get(endpoint)
                    already_mounted = bool(
                        w_mount
                        and w_mount.get("drive_mounted")
                        and w_mount.get("drive_cache_dir") == row["drive_cache_dir"]
                    )
                if already_mounted:
                    self.phase(row, "mount_drive", lambda: {"mounted": True, "_stage_meta": {"reused": True}})
                else:
                    self.phase(row, "mount_drive", _do_mount)

            hf_read_token = self.hub.hf_token() if row["selection"].get("restricted") else None
            infer_payload = {
                k: body[k]
                for k in ("prompt", "inputs", "messages", "parameters", "load_parameters", "image_base64", "files")
                if k in body and body[k] is not None
            }
            artifact_owner_id = row.get("_target_job_id") or row["id"]
            infer_payload["_job_id"] = artifact_owner_id
            infer_payload["_save_outputs_to_drive"] = bool(row.get("save_outputs_to_drive", False))

            can_skip_load = False
            if not row.get("load_only") and reused_warm and kernel_id:
                with self.changed:
                    w = self.warm_runtimes.get(endpoint)
                    fp_matches = bool(w and w.get("loaded_fingerprint") == load_fp)
                    legacy_matches = bool(
                        w
                        and not w.get("loaded_fingerprint")
                        and w.get("loaded_runner") == row["runner"]
                        and w.get("loaded_model") == row["selection"]["repo"]
                        and w.get("loaded_revision") == row["selection"].get("revision")
                        and (not row.get("notebook_id") or w.get("notebook_id") == row.get("notebook_id"))
                    )
                    can_skip_load = bool(
                        w
                        and w.get("kernel_id") == kernel_id
                        and (fp_matches or legacy_matches)
                        and row["runner"] != "sglang"
                    )
                    warm_gpu = w.get("gpu") if can_skip_load else None
                    warm_task = w.get("loaded_task") if can_skip_load else None
            else:
                warm_gpu = None
                warm_task = None

            def _is_kernel_crash_error(exc):
                if not isinstance(exc, Problem):
                    return False
                if exc.code == "kernel_crashed":
                    return True
                if exc.code != "kernel_transport_error":
                    return False
                blob = f"{exc} {exc.detail or ''}".lower()
                return any(
                    k in blob
                    for k in (
                        "kernel restarting",
                        "kernel died",
                        "kernel dead",
                        "kernel has died",
                        "restarting before the code finished",
                    )
                )

            def _invalidate_warm_kernel_state():
                with self.changed:
                    w_rt = self.warm_runtimes.get(endpoint)
                    if w_rt is not None:
                        w_rt["kernel_id"] = None
                        w_rt["loaded_fingerprint"] = None
                        w_rt["loaded_runner"] = None
                        w_rt["loaded_model"] = None
                        w_rt["loaded_revision"] = None
                        w_rt["loaded_task"] = None
                        w_rt["drive_mounted"] = False
                        self._persist_runtime_state()

            def _is_dead_kernel_state_error(exc):
                if not isinstance(exc, Problem):
                    return False
                blob = f"{exc} {exc.detail or ''}".lower()
                if exc.code == "kernel_transport_error":
                    return any(k in blob for k in ("404", "kernel does not exist", "no such kernel", "kernel not found"))
                if exc.code == "remote_execution_error":
                    return any(
                        k in blob
                        for k in (
                            "is not loaded in kernel state",
                            "name '_panel_state' is not defined",
                            "name 'state' is not defined",
                            "name '_panel_model' is not defined",
                            "模型未加载",
                            "model is not loaded",
                            "pipeline is not loaded",
                        )
                    )
                return False

            def _execute_phase_and_apply(phase_name):
                nonlocal kernel_id, output

                def _run(p=phase_name):
                    nonlocal kernel_id, drive_api_auth
                    run_kwargs = {
                        "phase": p,
                        "runner": row["runner"],
                        "kernel_id": kernel_id,
                        "selection": row["selection"],
                        "payload": infer_payload,
                        "cancel_event": event,
                        "hf_token": hf_read_token if p == "load" else None,
                        "use_drive_cache": row["use_drive_cache"],
                        "drive_cache_dir": row["drive_cache_dir"],
                        "trust_remote_code": row["trust_remote_code"],
                        "extra_packages": row["extra_packages"],
                        "custom_load_code": body["custom_load_code"],
                        "custom_infer_code": body["custom_infer_code"],
                        "on_log": lambda line: self.append_log(row, line),
                        "on_hud": lambda metrics: self.update_hud(row, metrics),
                    }
                    try:
                        sig = inspect.signature(executor.run_phase)
                        has_var_kw = any(
                            param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values()
                        )
                        if "locale" in sig.parameters or has_var_kw:
                            run_kwargs["locale"] = self._job_locale(row)
                        if "save_outputs_to_drive" in sig.parameters or has_var_kw:
                            run_kwargs["save_outputs_to_drive"] = bool(row.get("save_outputs_to_drive", False))
                        need_drive_auth = (row["use_drive_cache"] and p == "load") or (
                            bool(row.get("save_outputs_to_drive", False)) and p == "return"
                        )
                        if need_drive_auth:
                            if p == "return" and callable(getattr(self.backend, "drive_api_credentials", None)):
                                try:
                                    drive_api_auth = self.backend.drive_api_credentials(session)
                                except Exception:
                                    pass
                            if drive_api_auth is not None and ("drive_api_auth" in sig.parameters or has_var_kw):
                                run_kwargs["drive_api_auth"] = drive_api_auth
                    except (TypeError, ValueError):
                        pass
                    kernel_id, val = executor.run_phase(conn, **run_kwargs)
                    return val

                val = self.phase(row, phase_name, _run)
                if phase_name == "load":
                    with self.changed:
                        w_rt = self.warm_runtimes.get(endpoint)
                        if w_rt is not None:
                            w_rt["kernel_id"] = kernel_id
                            w_rt["loaded_runner"] = row["runner"]
                            w_rt["loaded_model"] = row["selection"]["repo"]
                            w_rt["loaded_revision"] = row["selection"].get("revision")
                            w_rt["loaded_task"] = val.get("task") or row["selection"].get("kind")
                            w_rt["loaded_fingerprint"] = load_fp
                            w_rt["loaded_at"] = utc()
                            w_rt["notebook_id"] = row.get("notebook_id")
                            w_rt["gpu"] = val.get("gpu")
                            w_rt["service_port"] = val.get("service_port")
                            w_rt["service_url"] = val.get("service_url")
                            w_rt["service_model"] = val.get("service_model")
                            self._persist_runtime_state()
                    self.update(
                        row,
                        gpu=val.get("gpu"),
                        task=val.get("task") or row["selection"].get("kind"),
                        cache_source=val.get("cache_source"),
                    )
                    if row.get("load_only"):
                        gpu_label = val.get("gpu") or row["spec"]["accelerator"]
                        loc = self._job_locale(row)
                        output = {
                            "kind": "service",
                            "runner": row["runner"],
                            "mock": False,
                            "ready": True,
                            "text": _loc(
                                loc,
                                f"Service ready ({gpu_label} · {row['model_label']})",
                                f"服务已就绪（{gpu_label} · {row['model_label']}）",
                            ),
                            "value": {
                                "ready": True,
                                "gpu": gpu_label,
                                "model": row["model_label"],
                                "runner": row["runner"],
                                "cache_source": val.get("cache_source"),
                            },
                            "revision": row["selection"].get("revision"),
                            "artifacts": [],
                        }
                elif phase_name == "infer":
                    self.update(row, output_tokens=val.get("tokens"))
                else:
                    target_jid = row.get("_target_job_id")
                    mutate_target = bool(row.get("_mutate_job", True))
                    if target_jid and not mutate_target:
                        saved_artifacts = []
                    else:
                        saved_artifacts = self._save_artifacts(artifact_owner_id, val.get("artifacts") or [])
                    if val.get("service_port"):
                        with self.changed:
                            w_rt = self.warm_runtimes.get(endpoint)
                            if w_rt is not None:
                                w_rt["service_port"] = val.get("service_port")
                                w_rt["service_url"] = val.get("service_url")
                                if val.get("service_model"):
                                    w_rt["service_model"] = val.get("service_model")
                                self._persist_runtime_state()
                    drive_output_dir = val.get("drive_output_dir")
                    output = {
                        "kind": row.get("task") or row["selection"].get("kind") or row["runner"],
                        "runner": row["runner"],
                        "mock": False,
                        "text": val.get("text", ""),
                        "value": val.get("value", val.get("text", "")),
                        "revision": row["selection"].get("revision"),
                        "artifacts": saved_artifacts,
                        "drive_output_dir": drive_output_dir,
                    }
                    if target_jid and mutate_target:
                        with self.changed:
                            target_row = self.rows.get(target_jid)
                            if target_row is not None:
                                prev_res = target_row.get("result") if isinstance(target_row.get("result"), dict) else {}
                                merged_arts = self._merge_artifacts(prev_res.get("artifacts") or [], saved_artifacts)
                                target_row["result"] = {
                                    "kind": prev_res.get("kind") or output["kind"],
                                    "runner": prev_res.get("runner") or output["runner"],
                                    "mock": False,
                                    "text": output["text"] if output["text"] else prev_res.get("text", ""),
                                    "value": output["value"],
                                    "revision": output["revision"] or prev_res.get("revision"),
                                    "artifacts": merged_arts,
                                    "drive_output_dir": drive_output_dir or prev_res.get("drive_output_dir"),
                                }
                                if drive_output_dir:
                                    target_row["drive_output_dir"] = drive_output_dir
                                target_row["updated_at"] = utc()
                                self.save(target_row)
                    if drive_output_dir:
                        self.update(row, drive_output_dir=drive_output_dir)
                    if row.get("output_tokens") is None and val.get("tokens") is not None:
                        self.update(row, output_tokens=val.get("tokens"))

            if can_skip_load:
                self.phase(row, "load", lambda: {"_stage_meta": {"reused": True}})
                self.update(
                    row,
                    gpu=warm_gpu,
                    task=warm_task or row["selection"].get("kind"),
                    cache_source="memory",
                )
                try:
                    if event.is_set():
                        raise executor.Cancelled()
                    _execute_phase_and_apply("infer")
                    if event.is_set():
                        raise executor.Cancelled()
                    _execute_phase_and_apply("return")
                except Problem as infer_exc:
                    if not event.is_set() and _is_kernel_crash_error(infer_exc):
                        _invalidate_warm_kernel_state()
                        loc = self._job_locale(row)
                        raise Problem(
                            502,
                            _loc(
                                loc,
                                "Colab kernel crashed and restarted during execution (usually host RAM / GPU OOM or native crash). The warm GPU is preserved and will automatically reload on the next run.",
                                "Colab 内核在执行期间异常崩溃并重启（通常由内存/显存 OOM 或底层崩溃引起）。保活 GPU 已保留，下次运行将自动重新加载模型。",
                            ),
                            code="kernel_crashed",
                            detail=infer_exc.detail or str(infer_exc),
                        ) from infer_exc
                    if event.is_set() or not _is_dead_kernel_state_error(infer_exc):
                        raise
                    self.append_log(
                        row,
                        _loc(
                            self._job_locale(row),
                            "Warm kernel was reset; refreshing connection and reloading model…",
                            "检测到保活内核已重置，正在自动刷新连接并重新加载模型…",
                        ),
                    )
                    try:
                        refreshed = self._call_refresh_runtime_connection(session, endpoint)
                        conn["url"] = refreshed["url"]
                        conn["token"] = refreshed["token"]
                        conn["expires_at"] = refreshed["expires_at"]
                        with self.changed:
                            w_rt = self.warm_runtimes.get(endpoint)
                            if w_rt is not None:
                                w_rt["url"] = refreshed["url"]
                                w_rt["token"] = refreshed["token"]
                                w_rt["expires_at"] = refreshed["expires_at"]
                                w_rt["kernel_id"] = None
                                w_rt["loaded_fingerprint"] = None
                                w_rt["loaded_runner"] = None
                                w_rt["loaded_model"] = None
                                w_rt["loaded_revision"] = None
                                w_rt["loaded_task"] = None
                                w_rt["drive_mounted"] = False
                                self._persist_runtime_state()
                    except Problem as ref_exc:
                        if ref_exc.status == 404 or ref_exc.code == "runtime_not_found":
                            with self.changed:
                                if endpoint in self.warm_runtimes:
                                    self.warm_runtimes.pop(endpoint, None)
                                    self._persist_runtime_state()
                            endpoint = None
                            reused_warm = False
                            raise Problem(
                                410,
                                "保活 Colab 运行时已被回收，请重新启动服务。",
                                code="runtime_not_found",
                            ) from ref_exc
                        raise
                    kernel_id = None
                    if row["use_drive_cache"]:
                        if event.is_set():
                            raise executor.Cancelled()
                        self.phase(row, "mount_drive", _do_mount)
                    for retry_phase in ("load", "infer", "return"):
                        if event.is_set():
                            raise executor.Cancelled()
                        _execute_phase_and_apply(retry_phase)
            else:
                phases_to_run = ("load",) if row.get("load_only") else ("load", "infer", "return")
                try:
                    for phase_name in phases_to_run:
                        if event.is_set():
                            raise executor.Cancelled()
                        _execute_phase_and_apply(phase_name)
                except Problem as run_exc:
                    if not event.is_set() and _is_kernel_crash_error(run_exc):
                        _invalidate_warm_kernel_state()
                        loc = self._job_locale(row)
                        raise Problem(
                            502,
                            _loc(
                                loc,
                                "Colab kernel crashed and restarted during execution (usually host RAM / GPU OOM or native crash). The warm GPU is preserved and will automatically reload on the next run.",
                                "Colab 内核在执行期间异常崩溃并重启（通常由内存/显存 OOM 或底层崩溃引起）。保活 GPU 已保留，下次运行将自动重新加载模型。",
                            ),
                            code="kernel_crashed",
                            detail=run_exc.detail or str(run_exc),
                        ) from run_exc
                    raise
        except Exception as exc:
            if type(exc).__name__ == "Cancelled":
                status = "cancelled"
            elif isinstance(exc, (Problem, hub.HubError)):
                status = "failed"
                err = str(exc)
                err_code = getattr(exc, "code", None)
                err_detail = getattr(exc, "detail", None)
            else:
                logger.exception("Unexpected error executing job %s", row["id"])
                status = "failed"
                err = f"执行失败：{type(exc).__name__}: {redact_secrets(str(exc))}"
                err_code = "internal_error"
        finally:
            keep_reused_warm = bool(reused_warm and err_code != "runtime_not_found")
            keep_persistent_service_vm = bool(
                row.get("load_only")
                and row["keep_alive_seconds"] != 0
                and err_code != "runtime_not_found"
            )
            should_retain = (
                endpoint is not None
                and row["keep_alive_seconds"] != 0
                and (
                    keep_reused_warm
                    or keep_persistent_service_vm
                    or (
                        status != "cancelled"
                        and not event.is_set()
                        and (status == "succeeded" or err_code == "drive_auth_required")
                    )
                )
            )
            if should_retain:
                with self.changed:
                    w_rt = self.warm_runtimes.get(endpoint)
                    if w_rt is not None:
                        w_rt["state"] = "idle"
                        w_rt["keep_alive_seconds"] = row["keep_alive_seconds"]
                        w_rt["idle_deadline_epoch"] = (
                            None if row["keep_alive_seconds"] == -1 else time.time() + row["keep_alive_seconds"]
                        )
                        if status == "cancelled" or event.is_set():
                            w_rt["needs_kernel_restart"] = True
                            w_rt["loaded_runner"] = None
                            w_rt["loaded_model"] = None
                            w_rt["loaded_revision"] = None
                            w_rt["loaded_fingerprint"] = None
                            w_rt["loaded_at"] = None
                            w_rt["service_port"] = None
                            w_rt["service_url"] = None
                            w_rt["service_model"] = None
                        self._persist_runtime_state()
                    row["stages"]["release"] = {
                        "started_at": utc(),
                        "finished_at": utc(),
                        "duration_ms": 0.0,
                        "outcome": "retained",
                    }
                    row["resource_state"] = "retained"
                    self.save(row)
            elif endpoint is not None and row["resource_state"] != "not_acquired":
                try:
                    if session is None:
                        session = self.backend.credentials()
                    self.phase(row, "release", lambda: self._release_endpoint(row, session, endpoint))
                except Exception as rel_exc:
                    rel_msg = redact_secrets(str(rel_exc))
                    logger.error("Failed to release runtime %s: %s", endpoint, rel_msg)
                    status = "failed"
                    suffix = f"释放待核实（{rel_msg}），运行时可能持续计费，系统将自动重试核对。"
                    err = f"{err} | {suffix}" if err else suffix
                    with self.changed:
                        w_rt = self.warm_runtimes.get(endpoint)
                        if w_rt is not None:
                            w_rt["state"] = "cleanup_pending"
                            self._persist_runtime_state()
                        self.recovery_error = rel_msg

            with self.changed:
                if status == "succeeded" and event.is_set():
                    status = "cancelled"
                self.update(
                    row,
                    status=status,
                    result=output if status == "succeeded" else None,
                    error=err,
                    error_code=err_code,
                    error_detail=err_detail,
                    drive_auth_url=None,
                    phase=None,
                    finished_at=utc(),
                    total_ms=elapsed(start),
                )
                self.events.pop(row["id"], None)
                target_jid = row.get("_target_job_id")
                if target_jid and self._active_interact_by_job.get(target_jid) == row["id"]:
                    self._active_interact_by_job.pop(target_jid, None)
                done = self.done_events.get(row["id"])
                if done:
                    done.set()
                self.active_ids.pop(row["id"], None)
                self._active_threads.pop(row["id"], None)
                self.changed.notify_all()
            # Only fire backend macOS desktop notification directly if no browser tab is actively polling
            # (user closed/backgrounded the tab completely). When a tab is open, the frontend checks
            # document.hidden / document.hasFocus() / activeNotebook and calls POST /api/notify/desktop
            # strictly when the user is not viewing this Notebook's page.
            ui_actively_open = (
                self._last_ui_poll_monotonic > 0.0
                and (time.monotonic() - self._last_ui_poll_monotonic) <= 8.0
            )
            if status == "succeeded" and row.get("load_only") and not ui_actively_open:
                gpu_name = row.get("gpu") or (row.get("spec") or {}).get("accelerator") or "GPU"
                loc = self._job_locale(row)
                label = row.get("model_label") or row.get("model") or _loc(loc, "Colab Service", "Colab 服务")
                try:
                    self.notify_desktop(
                        "Colab Studio",
                        _loc(loc, "Service ready for testing", "服务启动完成，可以进行测试了"),
                        _loc(loc, f"{label} is ready on {gpu_name}.", f"{label} 已在 {gpu_name} 上加载就绪。"),
                    )
                except Exception as notify_exc:
                    logger.debug("Desktop notification callback error: %s", notify_exc)
            if session is not None:
                session.close()

    def recover(self):
        with self.changed:
            pending_rows = [
                r for r in self.rows.values()
                if r["resource_state"] == "cleanup_pending" and r["id"] not in self.active_ids and r.get("endpoint")
            ]
            orphans = list(self.orphaned_endpoints)
        if not pending_rows and not orphans:
            return
        session = None
        last_err = None
        try:
            session = self.backend.credentials()
            owner = self.backend.identity(session)["sub"]
            for row in pending_rows:
                if row.get("owner") != owner:
                    continue
                try:
                    self.phase(row, "release", lambda r=row: self._release_endpoint(r, session, r["endpoint"]))
                    self.update(row, phase=None)
                except Exception as exc:
                    last_err = redact_secrets(str(exc))
                    logger.warning("Recovery release failed for job %s (%s): %s", row["id"], row["endpoint"], last_err)
            for ep in orphans:
                try:
                    self._call_release_runtime(session, ep)
                    with self.changed:
                        self.orphaned_endpoints.discard(ep)
                        if ep in self.warm_runtimes:
                            self.warm_runtimes.pop(ep, None)
                            self._persist_runtime_state()
                except Exception as exc:
                    last_err = redact_secrets(str(exc))
                    logger.warning("Recovery release failed for orphan %s: %s", ep, last_err)
        except Exception as exc:
            last_err = redact_secrets(str(exc))
            logger.warning("Recovery session failed: %s", last_err)
        finally:
            if session is not None:
                session.close()
        with self.changed:
            self.recovery_error = last_err

    def _ping_warm_kernel(self, url, token, kernel_id):
        if callable(self._kernel_pinger):
            return self._kernel_pinger(url, token, kernel_id)
        import requests as _requests
        base = str(url or "").rstrip("/")
        if not base or not token or not kernel_id:
            return None
        resp = _requests.get(
            f"{base}/api/kernels/{kernel_id}",
            headers={"X-Colab-Runtime-Proxy-Token": token},
            timeout=(5, 10),
        )
        return resp.status_code

    def _touch_warm_kernel_activity(self, conn, kernel_id):
        """Ping Colab runtime proxy resources and execute a zero-VRAM no-op (`pass`) on an idle kernel
        to refresh Jupyter last_activity and proxy liveness so Always-On runtimes aren't idle-reaped —
        even when the runtime was adopted from Colab Web UI or retained after a failed/cancelled load."""
        if callable(self._kernel_toucher):
            return bool(self._kernel_toucher(conn, kernel_id))
        # Only run live HTTP/WebSocket keep-alive when using the real kernel_step executor (never in fake unit tests)
        if self._executor is not None:
            return False
        base = str(conn.get("url") or "").rstrip("/")
        token = str(conn.get("token") or "")
        if not base or not token:
            return False
        headers = {"X-Colab-Runtime-Proxy-Token": token}
        try:
            import requests as _requests
            proxy_ok = False
            # Always exercise Colab's resources endpoint (same keep-alive signal colab-vscode uses)
            try:
                res_r = _requests.get(
                    f"{base}/api/colab/resources",
                    headers=headers,
                    timeout=(5, 8),
                )
                proxy_ok = 200 <= res_r.status_code < 300
            except Exception:
                proxy_ok = False

            target_kid = kernel_id
            if target_kid:
                kr = _requests.get(
                    f"{base}/api/kernels/{target_kid}",
                    headers=headers,
                    timeout=(5, 8),
                )
                if kr.status_code != 200:
                    return proxy_ok
                kstate = str((kr.json() or {}).get("execution_state") or "").lower()
                if kstate != "idle":
                    return proxy_ok
            else:
                # No tracked kernel (e.g. adopted Web UI GPU or retained after failed/cancelled load):
                # discover an idle kernel on the VM or start a zero-VRAM idle python3 kernel to refresh last_activity.
                kl = _requests.get(
                    f"{base}/api/kernels",
                    headers=headers,
                    timeout=(5, 8),
                )
                if kl.status_code != 200:
                    return proxy_ok
                kernels = kl.json() if isinstance(kl.json(), list) else []
                if any(str(k.get("execution_state") or "").lower() in ("busy", "starting") for k in kernels if isinstance(k, dict)):
                    return proxy_ok
                idle_k = next(
                    (
                        k.get("id")
                        for k in kernels
                        if isinstance(k, dict) and k.get("id") and str(k.get("execution_state") or "").lower() == "idle"
                    ),
                    None,
                )
                if idle_k:
                    target_kid = idle_k
                elif kernels:
                    return proxy_ok

            executor = self._get_executor()
            if callable(getattr(executor, "probe_kernel", None)):
                _kid, res = executor.probe_kernel(conn, "pass", kernel_id=target_kid, timeout=10.0)
                if isinstance(res, dict) and res.get("ok"):
                    return True
            return proxy_ok
        except Exception as exc:
            logger.debug("Warm kernel no-op touch skipped: %s", redact_secrets(exc))
        return False

    def _heartbeat_warm_runtime(self):
        if self.heartbeat_interval <= 0:
            return
        now_mono = time.monotonic()
        if (now_mono - self._last_heartbeat_monotonic) < self.heartbeat_interval:
            return
        now_ts = time.time()
        with self.changed:
            targets = [
                (ep, w.get("kernel_id"), bool(w.get("needs_kernel_restart")))
                for ep, w in self.warm_runtimes.items()
                if w.get("state") == "idle"
                and w.get("keep_alive_seconds", 0) != 0
                and (
                    w.get("keep_alive_seconds") == -1
                    or w.get("idle_deadline_epoch") is None
                    or float(w.get("idle_deadline_epoch")) > now_ts
                )
            ]
            if not targets:
                return
            self._last_heartbeat_monotonic = now_mono

        session = None
        try:
            session = self.backend.credentials()
            keep_alive_fn = getattr(self.backend, "keep_alive_runtime", None)
            for endpoint, kernel_id, needs_restart in targets:
                try:
                    tfe_ok = None
                    if callable(keep_alive_fn):
                        tfe_ok = keep_alive_fn(session, endpoint)
                        if tfe_ok is False:
                            logger.info("Warm runtime %s returned 404 on TFE keep-alive; clearing stale warm state", endpoint)
                            with self.changed:
                                w_rt = self.warm_runtimes.get(endpoint)
                                if w_rt is not None and w_rt.get("state") == "idle":
                                    self.warm_runtimes.pop(endpoint, None)
                                    self._persist_runtime_state()
                            continue
                    refreshed = self._call_refresh_runtime_connection(session, endpoint)
                    with self.changed:
                        w_rt = self.warm_runtimes.get(endpoint)
                        if w_rt is not None:
                            w_rt["url"] = refreshed["url"]
                            w_rt["token"] = refreshed["token"]
                            w_rt["expires_at"] = refreshed["expires_at"]
                            if refreshed.get("runtime_name"):
                                w_rt["runtime_name"] = refreshed["runtime_name"]
                            self._persist_runtime_state()
                    touched = False
                    status_code = None
                    if kernel_id:
                        try:
                            status_code = self._ping_warm_kernel(refreshed["url"], refreshed["token"], kernel_id)
                            if status_code == 404:
                                logger.info("Warm runtime %s kernel %s returned 404 on heartbeat; clearing stale kernel state", endpoint, kernel_id)
                                with self.changed:
                                    w_rt = self.warm_runtimes.get(endpoint)
                                    if w_rt is not None and w_rt.get("kernel_id") == kernel_id:
                                        w_rt["kernel_id"] = None
                                        w_rt["loaded_fingerprint"] = None
                                        self._persist_runtime_state()
                                kernel_id = None
                        except Exception as ping_exc:
                            logger.debug("Warm kernel heartbeat ping ignored for %s: %s", endpoint, redact_secrets(ping_exc))
                    with self.changed:
                        still_idle = (
                            not self.waiting
                            and endpoint in self.warm_runtimes
                            and self.warm_runtimes[endpoint].get("state") == "idle"
                        )
                    if still_idle:
                        touch_kid = kernel_id if (kernel_id and status_code == 200 and not needs_restart) else None
                        try:
                            touched = self._touch_warm_kernel_activity(refreshed, touch_kid)
                        except Exception as touch_exc:
                            logger.debug("Warm kernel activity touch ignored for %s: %s", endpoint, redact_secrets(touch_exc))
                    logger.info(
                        "Keep-alive heartbeat for %s (tfe=%s, kernel_touch=%s)",
                        endpoint,
                        tfe_ok,
                        touched,
                    )
                except Problem as exc:
                    if exc.status == 404 or exc.code == "runtime_not_found":
                        logger.info("Warm runtime %s no longer exists in Colab; clearing stale warm state", endpoint)
                        with self.changed:
                            w_rt = self.warm_runtimes.get(endpoint)
                            if w_rt is not None and w_rt.get("state") == "idle":
                                self.warm_runtimes.pop(endpoint, None)
                                self._persist_runtime_state()
                    else:
                        logger.debug("Warm runtime heartbeat skipped for %s: %s", endpoint, redact_secrets(exc))
                except Exception as exc:
                    logger.debug("Warm runtime heartbeat skipped for %s: %s", endpoint, redact_secrets(exc))
        except Exception as exc:
            logger.debug("Warm runtime heartbeat session failed: %s", redact_secrets(exc))
        finally:
            if session is not None:
                session.close()

    def _reap_idle_warm_runtime(self):
        now_ts = time.time()
        expired_eps = []
        with self.changed:
            for ep, warm in list(self.warm_runtimes.items()):
                if warm.get("state") != "idle" or warm.get("keep_alive_seconds") == -1:
                    continue
                deadline_epoch = warm.get("idle_deadline_epoch")
                if deadline_epoch is not None and now_ts >= deadline_epoch:
                    warm["state"] = "releasing"
                    expired_eps.append(ep)
            if expired_eps:
                self._persist_runtime_state()
        if not expired_eps:
            return

        session = None
        try:
            session = self.backend.credentials()
            for endpoint in expired_eps:
                try:
                    self._call_release_runtime(session, endpoint)
                    with self.changed:
                        self.warm_runtimes.pop(endpoint, None)
                        self._persist_runtime_state()
                        self.recovery_error = None
                except Exception as exc:
                    err_msg = redact_secrets(str(exc))
                    logger.warning("Idle warm runtime release failed for %s: %s", endpoint, err_msg)
                    with self.changed:
                        self.orphaned_endpoints.add(endpoint)
                        w_rt = self.warm_runtimes.get(endpoint)
                        if w_rt is not None:
                            w_rt["state"] = "cleanup_pending"
                            self._persist_runtime_state()
                        self.recovery_error = err_msg
        except Exception as exc:
            err_msg = redact_secrets(str(exc))
            logger.warning("Idle warm runtime reaper credentials failed: %s", err_msg)
            with self.changed:
                for endpoint in expired_eps:
                    self.orphaned_endpoints.add(endpoint)
                    w_rt = self.warm_runtimes.get(endpoint)
                    if w_rt is not None:
                        w_rt["state"] = "cleanup_pending"
                self._persist_runtime_state()
                self.recovery_error = err_msg
        finally:
            if session is not None:
                session.close()

    def detach_notebook_runtimes(self, notebook_id: str) -> list[str]:
        """Detach warm runtimes from a deleted Notebook so they remain reusable or manually releasable."""
        if not notebook_id:
            return []
        detached = []
        with self.changed:
            for ep, rt in self.warm_runtimes.items():
                if rt.get("notebook_id") == notebook_id:
                    rt["notebook_id"] = None
                    rt["adopted"] = True
                    detached.append(ep)
            if detached:
                self._persist_runtime_state()
        return detached

    def _reconcile_cleanup_pending_locked(self, remaining_live_eps: set[str]) -> bool:
        """Clear stale cleanup_pending jobs and orphaned endpoints confirmed absent from Colab."""
        changed = False
        for ep in list(self.orphaned_endpoints):
            if ep not in remaining_live_eps:
                self.orphaned_endpoints.discard(ep)
                changed = True
                rt = self.warm_runtimes.get(ep)
                if rt is not None and rt.get("state") == "cleanup_pending":
                    self.warm_runtimes.pop(ep, None)
        for row in self.rows.values():
            if row.get("resource_state") != "cleanup_pending":
                continue
            ep = row.get("endpoint")
            if not ep:
                row.update(resource_state="not_acquired", release_verified_at=utc())
                self._clear_stale_release_warning(row)
                self.save(row)
                changed = True
            elif ep not in remaining_live_eps:
                row.update(resource_state="released", release_verified_at=utc())
                self._clear_stale_release_warning(row)
                self.save(row)
                changed = True
        has_pending = bool(self.orphaned_endpoints) or any(
            r.get("resource_state") == "cleanup_pending" for r in self.rows.values()
        )
        if not has_pending and self.recovery_error:
            self.recovery_error = None
            changed = True
        return changed

    def reconcile_live_assignments(
        self,
        live_items,
        *,
        owner=None,
        adopt_unmanaged=True,
        keep_alive_seconds=DEFAULT_KEEP_ALIVE_SECONDS,
        endpoints=None,
        notebook_id=None,
        prune_missing=False,
    ) -> list[str]:
        """Auto-discover and adopt unmanaged live Colab GPU runtimes without racing active allocations."""
        if not isinstance(live_items, list):
            return []
        target_eps = {str(ep).strip() for ep in endpoints if isinstance(ep, str) and ep.strip()} if endpoints is not None else None
        ka = _validate_keep_alive(keep_alive_seconds)
        if ka == 0:
            ka = DEFAULT_KEEP_ALIVE_SECONDS
        adopted = []
        live_ep_set = set()
        dirty = False
        with self.changed:
            if target_eps is None and self._allocating_count > 0:
                return []
            active_eps = {
                self.rows[jid].get("endpoint")
                for jid in self.active_ids
                if jid in self.rows and self.rows[jid].get("endpoint")
            }
            cleanup_eps = {
                r.get("endpoint")
                for r in self.rows.values()
                if r.get("resource_state") == "cleanup_pending" and r.get("endpoint")
            }
            for item in live_items:
                if not isinstance(item, dict):
                    continue
                ep = item.get("endpoint")
                if not isinstance(ep, str) or not ep:
                    continue
                live_ep_set.add(ep)
                if target_eps is not None and ep not in target_eps:
                    continue
                if ep in self.orphaned_endpoints or ep in cleanup_eps or ep in active_eps:
                    continue

                raw_spec = item.get("spec") if isinstance(item.get("spec"), dict) else {}
                variant = item.get("variant") or raw_spec.get("variant") or "VARIANT_GPU"
                accelerator = item.get("accelerator") or raw_spec.get("accelerator") or ""
                shape = item.get("shape") or raw_spec.get("shape") or "SHAPE_STANDARD"

                existing = self.warm_runtimes.get(ep)
                if existing is not None:
                    if existing.get("state") == "idle":
                        if owner and not existing.get("owner"):
                            existing["owner"] = owner
                            dirty = True
                        if item.get("url"):
                            existing["url"] = item["url"]
                        if item.get("token"):
                            existing["token"] = item["token"]
                        if item.get("expires_at"):
                            existing["expires_at"] = item["expires_at"]
                        if item.get("runtime_name") and existing.get("runtime_name") != item["runtime_name"]:
                            existing["runtime_name"] = item["runtime_name"]
                            dirty = True
                        if notebook_id and not existing.get("notebook_id") and target_eps is not None:
                            existing["notebook_id"] = notebook_id
                            dirty = True
                    continue

                if not adopt_unmanaged:
                    continue
                if target_eps is None and variant not in ("VARIANT_GPU", "VARIANT_TPU") and not accelerator:
                    continue

                self.warm_runtimes[ep] = {
                    "endpoint": ep,
                    "runtime_name": item.get("runtime_name") or f"runtimes/{ep}",
                    "url": item.get("url"),
                    "token": item.get("token"),
                    "expires_at": item.get("expires_at"),
                    "spec": {
                        "variant": variant,
                        "accelerator": accelerator,
                        "shape": shape,
                    },
                    "owner": owner,
                    "notebook_id": notebook_id,
                    "kernel_id": None,
                    "loaded_runner": None,
                    "loaded_model": None,
                    "loaded_revision": None,
                    "loaded_fingerprint": None,
                    "loaded_at": None,
                    "gpu": accelerator or None,
                    "drive_mounted": False,
                    "drive_cache_dir": None,
                    "state": "idle",
                    "keep_alive_seconds": ka,
                    "idle_deadline_epoch": None if ka == -1 else time.time() + ka,
                    "adopted": True,
                    "recovered": False,
                    "needs_kernel_restart": True,
                }
                adopted.append(ep)
                dirty = True
                logger.info(
                    "Auto-discovered and adopted live Colab runtime %s (%s)",
                    ep,
                    accelerator or variant,
                )

            if prune_missing and target_eps is None:
                for ep in list(self.warm_runtimes.keys()):
                    rt = self.warm_runtimes.get(ep)
                    if rt is None or rt.get("state") != "idle":
                        continue
                    if owner and rt.get("owner") not in (None, owner):
                        continue
                    if ep not in live_ep_set:
                        self.warm_runtimes.pop(ep, None)
                        dirty = True
                        logger.info("Removed stale warm runtime %s no longer listed by Colab", ep)
                if self._reconcile_cleanup_pending_locked(live_ep_set):
                    dirty = True

            if dirty:
                self._persist_runtime_state()
        return adopted

    def _discover_live_runtimes_background(self):
        if self.discover_interval <= 0:
            return
        now_mono = time.monotonic()
        if self._last_discover_monotonic > 0 and (now_mono - self._last_discover_monotonic) < self.discover_interval:
            return
        with self.changed:
            if self._stop or self._allocating_count > 0:
                return
            self._last_discover_monotonic = now_mono
        session = None
        try:
            session = self.backend.credentials()
            owner = None
            try:
                owner = (self.backend.identity(session) or {}).get("sub")
            except Exception:
                owner = None
            live_items = self.backend.list_runtimes(session)
            self.reconcile_live_assignments(
                live_items,
                owner=owner,
                adopt_unmanaged=True,
                prune_missing=True,
            )
        except Exception as exc:
            logger.debug("Background live runtime discovery skipped: %s", redact_secrets(exc))
        finally:
            if session is not None:
                session.close()

    def adopt_runtimes(self, *, endpoints=None, notebook_id=None, keep_alive_seconds=DEFAULT_KEEP_ALIVE_SECONDS):
        session = self.backend.credentials()
        try:
            owner = None
            try:
                owner = (self.backend.identity(session) or {}).get("sub")
            except Exception:
                owner = None
            live_items = self.backend.list_runtimes(session)
        finally:
            session.close()
        adopted = self.reconcile_live_assignments(
            live_items,
            owner=owner,
            adopt_unmanaged=True,
            keep_alive_seconds=keep_alive_seconds,
            endpoints=endpoints,
            notebook_id=notebook_id,
            prune_missing=False,
        )
        status = self.runtime_status(live=False)
        with self.changed:
            status["live_assignments"] = [
                self._decorate_live_assignment(item)
                for item in live_items
            ]
        status["adopted_endpoints"] = adopted
        return status

    def _decorate_live_assignment(self, item):
        clean = {k: v for k, v in item.items() if k not in ("token", "url")}
        ep = clean.get("endpoint")
        rt = self.warm_runtimes.get(ep) if ep else None
        clean["managed"] = rt is not None
        clean["notebook_id"] = rt.get("notebook_id") if rt else None
        clean["state"] = rt.get("state") if rt else "unmanaged"
        clean["adopted"] = bool(rt.get("adopted")) if rt else False
        clean["recovered"] = bool(rt.get("recovered")) if rt else False
        return clean

    def runtime_status(self, live=False, adopt=True):
        adopted = []
        live_items = None
        if live:
            session = self.backend.credentials()
            try:
                owner = None
                try:
                    owner = (self.backend.identity(session) or {}).get("sub")
                except Exception:
                    owner = None
                live_items = self.backend.list_runtimes(session)
            finally:
                session.close()
            adopted = self.reconcile_live_assignments(
                live_items,
                owner=owner,
                adopt_unmanaged=bool(adopt),
                prune_missing=True,
            )
        with self.changed:
            payload = {
                "warm": self._warm_public_view(),
                "runtimes": self._runtimes_public_list(),
                "max_concurrent_runtimes": self.max_concurrent_runtimes,
                "orphaned_endpoints": sorted(self.orphaned_endpoints),
                "recovery_error": self.recovery_error,
            }
            if live_items is not None:
                payload["live_assignments"] = [
                    self._decorate_live_assignment(item)
                    for item in live_items
                ]
                payload["adopted_endpoints"] = adopted
        return payload

    def update_keep_alive(self, keep_alive_seconds, *, endpoint=None, notebook_id=None):
        ka = _validate_keep_alive(keep_alive_seconds)
        if ka == 0:
            self.release_active_runtime(
                endpoint=endpoint,
                notebook_id=notebook_id,
                all_runtimes=(endpoint is None and notebook_id is None),
            )
            return self.runtime_status()
        with self.changed:
            matched_rts = []
            for ep, rt in self.warm_runtimes.items():
                if endpoint and ep != endpoint:
                    continue
                if notebook_id and rt.get("notebook_id") != notebook_id:
                    continue
                matched_rts.append(rt)
            matched_rows = []
            for jid in self.active_ids:
                r = self.rows.get(jid)
                if r is None:
                    continue
                if endpoint and r.get("endpoint") != endpoint:
                    continue
                if notebook_id and r.get("notebook_id") != notebook_id:
                    continue
                matched_rows.append(r)
            if not matched_rts and not matched_rows:
                raise Problem(404, "当前没有正在保活的运行时。", code="no_warm_runtime")
            for active_row in matched_rows:
                active_row["keep_alive_seconds"] = ka
                self.save(active_row)
            for rt in matched_rts:
                rt["keep_alive_seconds"] = ka
                if rt.get("state") == "idle":
                    rt["idle_deadline_epoch"] = None if ka == -1 else time.time() + ka
            if matched_rts:
                self._persist_runtime_state()
            self.changed.notify_all()
        return self.runtime_status()

    def probe_warm_runtime(
        self,
        code: str,
        *,
        notebook_id: str | None = None,
        endpoint: str | None = None,
        timeout: float = 30.0,
    ) -> dict:
        """Execute a short diagnostic Python snippet in an already-warm idle Colab kernel (zero new allocation)."""
        if not isinstance(code, str) or not code.strip():
            raise Problem(400, "请提供要执行的诊断 Python 代码。", code="empty_probe_code")
        if len(code.encode("utf-8")) > 8192:
            raise Problem(400, "诊断代码长度不能超过 8 KiB。", code="probe_code_too_large")
        import notebooks as _nb_mod

        _nb_mod.validate_python_code(code, "probe_code")

        target_ep = None
        with self.changed:
            candidates = list(self.warm_runtimes.values())
            if endpoint:
                rt = self.warm_runtimes.get(endpoint)
            elif notebook_id:
                rt = next((r for r in candidates if r.get("notebook_id") == notebook_id), None)
            else:
                rt = candidates[0] if candidates else None
            if rt is None:
                raise Problem(
                    404,
                    "当前没有该 Notebook 的运行中 GPU 实例，无法执行实时探测。",
                    code="no_warm_runtime",
                )
            if rt.get("state") != "idle":
                raise Problem(
                    409,
                    "当前 GPU 运行时正在执行任务，请等待空闲后再探测。",
                    code="runtime_busy",
                )
            target_ep = rt["endpoint"]
            rt["state"] = "busy"
            conn = {
                "endpoint": target_ep,
                "url": rt.get("url"),
                "token": rt.get("token"),
                "expires_at": rt.get("expires_at"),
            }
            kernel_id = rt.get("kernel_id")
            gpu_name = rt.get("gpu")
            spec = dict(rt.get("spec") or {})
            need_refresh = not conn.get("token") or self._is_token_expiring(conn.get("expires_at"))
            self._persist_runtime_state()

        try:
            if need_refresh:
                session = self.backend.credentials()
                try:
                    refreshed = self._call_refresh_runtime_connection(session, target_ep)
                finally:
                    session.close()
                conn["url"] = refreshed["url"]
                conn["token"] = refreshed["token"]
                conn["expires_at"] = refreshed["expires_at"]
                with self.changed:
                    w_cur = self.warm_runtimes.get(target_ep)
                    if w_cur is not None:
                        w_cur["url"] = refreshed["url"]
                        w_cur["token"] = refreshed["token"]
                        w_cur["expires_at"] = refreshed["expires_at"]
                        self._persist_runtime_state()

            executor = self._get_executor()
            if not callable(getattr(executor, "probe_kernel", None)):
                raise Problem(501, "当前执行器不支持实时内核探测。", code="probe_unsupported")
            next_kid, res = executor.probe_kernel(conn, code, kernel_id=kernel_id, timeout=timeout)
            with self.changed:
                w_cur = self.warm_runtimes.get(target_ep)
                if w_cur is not None and next_kid:
                    w_cur["kernel_id"] = next_kid
                    self._persist_runtime_state()
            return {
                "endpoint": target_ep,
                "gpu": gpu_name,
                "spec": spec,
                "notebook_id": notebook_id,
                **res,
            }
        finally:
            with self.changed:
                w_cur = self.warm_runtimes.get(target_ep)
                if w_cur is not None and w_cur.get("state") == "busy":
                    w_cur["state"] = "idle"
                    self._persist_runtime_state()
                self.changed.notify_all()

    def _close_service_relays_best_effort(self, endpoint: str | None = None):
        try:
            executor = self._get_executor()
            fn = getattr(executor, "close_service_relays", None)
            if callable(fn):
                fn(endpoint)
        except Exception:
            pass

    def _discover_service_port_via_probe(self, notebook_id: str | None, endpoint: str) -> tuple[int | None, str | None]:
        snippet = (
            "import json\n"
            "from urllib.parse import urlsplit\n"
            "_eng = STATE.get('engine') if isinstance(STATE.get('engine'), dict) else {}\n"
            "_port = None\n"
            "for _u in (STATE.get('service_url'), STATE.get('service_root'), _eng.get('root'), _eng.get('base_url'), _eng.get('url'), STATE.get('base_url'), STATE.get('url')):\n"
            "    if isinstance(_u, str) and _u.strip():\n"
            "        _sp = urlsplit(_u.strip())\n"
            "        if _sp.scheme in ('http', 'https') and _sp.hostname in ('127.0.0.1', 'localhost') and _sp.port:\n"
            "            _port = int(_sp.port)\n"
            "            break\n"
            "if _port is None:\n"
            "    for _p in (STATE.get('service_port'), _eng.get('port'), STATE.get('port')):\n"
            "        try:\n"
            "            _pi = int(_p)\n"
            "            if 1024 <= _pi <= 65535:\n"
            "                _port = _pi\n"
            "                break\n"
            "        except Exception:\n"
            "            pass\n"
            "_m = STATE.get('service_model') or _eng.get('served_name') or _eng.get('model') or STATE.get('served_name')\n"
            "print(json.dumps({'port': _port, 'model': _m}))\n"
        )
        try:
            res = self.probe_warm_runtime(snippet, notebook_id=notebook_id, endpoint=endpoint, timeout=15.0)
            if not res.get("ok"):
                return None, None
            raw = (res.get("stdout") or "").strip().splitlines()
            if not raw:
                return None, None
            parsed = json.loads(raw[-1])
            port = parsed.get("port")
            model = parsed.get("model")
            if isinstance(port, int) and 1024 <= port <= 65535:
                return port, (str(model).strip() if isinstance(model, str) and model.strip() else None)
        except Exception:
            pass
        return None, None

    def resolve_openai_service_runtime(self, model: str | None = None) -> dict | None:
        want = str(model or "").strip().lower()
        with self.changed:
            candidates = [
                rt for rt in self.warm_runtimes.values()
                if rt.get("state") in ("idle", "busy")
                and not rt.get("needs_kernel_restart")
                and (rt.get("loaded_at") or rt.get("loaded_model"))
            ]
            if want:
                for rt in candidates:
                    svc_m = str(rt.get("service_model") or "").strip().lower()
                    load_m = str(rt.get("loaded_model") or "").strip().lower()
                    if want in (svc_m, load_m) or (load_m and load_m.split("/")[-1] == want):
                        if rt.get("service_port") or rt.get("loaded_runner") in ("custom", "sglang"):
                            return dict(rt)
            svc_rts = [rt for rt in candidates if rt.get("service_port")]
            if len(svc_rts) == 1:
                return dict(svc_rts[0])
            if not want and len(candidates) == 1 and candidates[0].get("loaded_runner") in ("custom", "sglang"):
                return dict(candidates[0])
        return None

    def _resolve_service_target(
        self,
        *,
        notebook_id: str | None = None,
        model: str | None = None,
    ) -> tuple[dict, int]:
        """Resolve a warm Notebook VM's fresh connection info and local HTTP/WS service port."""
        loc = self._job_locale()
        target_ep = None
        rt_snapshot = None
        with self.changed:
            if notebook_id:
                rt_match = next(
                    (r for r in self.warm_runtimes.values() if r.get("notebook_id") == notebook_id),
                    None,
                )
            else:
                rt_match = None
            if rt_match is not None:
                target_ep = rt_match["endpoint"]
                rt_snapshot = dict(rt_match)
        if rt_snapshot is None and not notebook_id:
            rt_snapshot = self.resolve_openai_service_runtime(model)
            if rt_snapshot is not None:
                target_ep = rt_snapshot["endpoint"]

        if rt_snapshot is None or rt_snapshot.get("needs_kernel_restart") or not (rt_snapshot.get("loaded_at") or rt_snapshot.get("loaded_model")):
            raise Problem(
                409,
                _loc(
                    loc,
                    "Service is not started yet. Click Start Service first.",
                    "服务尚未启动就绪，请先点击「启动服务」。",
                ),
                code="service_not_started",
            )

        svc_port = rt_snapshot.get("service_port")
        if not svc_port:
            disc_port, disc_model = self._discover_service_port_via_probe(
                rt_snapshot.get("notebook_id"),
                target_ep,
            )
            if disc_port:
                svc_port = disc_port
                with self.changed:
                    w_cur = self.warm_runtimes.get(target_ep)
                    if w_cur is not None:
                        w_cur["service_port"] = disc_port
                        w_cur["service_url"] = f"http://127.0.0.1:{disc_port}"
                        if disc_model:
                            w_cur["service_model"] = disc_model
                        self._persist_runtime_state()
        if not svc_port:
            raise Problem(
                404,
                _loc(
                    loc,
                    "This Notebook has not exposed a local HTTP service port (set STATE['service_url'] in load_code).",
                    "当前 Notebook 未暴露内部 HTTP 服务端口（可在 load_code 中设置 STATE['service_url']）。",
                ),
                code="service_port_not_configured",
            )

        with self.changed:
            w_live = self.warm_runtimes.get(target_ep)
            if w_live is None:
                raise Problem(409, "GPU 运行时已释放，请重新启动服务。", code="service_not_started")
            conn = {
                "endpoint": target_ep,
                "url": w_live.get("url"),
                "token": w_live.get("token"),
                "expires_at": w_live.get("expires_at"),
            }
            need_refresh = not conn.get("token") or not conn.get("url") or self._is_token_expiring(conn.get("expires_at"))

        if need_refresh:
            session = self.backend.credentials()
            try:
                refreshed = self._call_refresh_runtime_connection(session, target_ep)
            finally:
                session.close()
            conn["url"] = refreshed["url"]
            conn["token"] = refreshed["token"]
            conn["expires_at"] = refreshed["expires_at"]
            with self.changed:
                w_cur = self.warm_runtimes.get(target_ep)
                if w_cur is not None:
                    w_cur["url"] = refreshed["url"]
                    w_cur["token"] = refreshed["token"]
                    w_cur["expires_at"] = refreshed["expires_at"]
                    self._persist_runtime_state()

        return conn, int(svc_port)

    def stream_service_request(
        self,
        *,
        notebook_id: str | None = None,
        model: str | None = None,
        method: str = "GET",
        path: str = "/health",
        headers: dict | None = None,
        body: bytes = b"",
        on_head,
        on_chunk,
        cancel_event: Event | None = None,
        timeout: float = 300.0,
    ) -> dict:
        """Stream an HTTP/SSE request to a Notebook's live local HTTP server inside its warm Colab VM."""
        conn, svc_port = self._resolve_service_target(notebook_id=notebook_id, model=model)
        executor = self._get_executor()
        stream_fn = getattr(executor, "stream_http_service", None)
        if not callable(stream_fn):
            raise Problem(501, "当前执行器不支持流式服务代理。", code="service_proxy_unsupported")

        return stream_fn(
            conn,
            port=svc_port,
            method=method,
            path=path,
            headers=headers or {},
            body=body or b"",
            on_head=on_head,
            on_chunk=on_chunk,
            cancel_event=cancel_event,
            timeout=timeout,
        )

    def open_service_websocket(
        self,
        *,
        notebook_id: str,
        path: str = "/ws",
        headers: dict | None = None,
        protocols: list[str] | None = None,
        on_text,
        on_bytes,
        on_close,
        connect_timeout: float = 15.0,
    ):
        """Open a full-duplex WebSocket tunnel to a Notebook's live local server inside its warm Colab VM."""
        conn, svc_port = self._resolve_service_target(notebook_id=notebook_id)
        executor = self._get_executor()
        open_fn = getattr(executor, "open_ws_service", None)
        if not callable(open_fn):
            raise Problem(501, "当前执行器不支持 WebSocket 服务代理。", code="ws_proxy_unsupported")

        return open_fn(
            conn,
            port=svc_port,
            path=path,
            headers=headers or {},
            protocols=protocols or [],
            on_text=on_text,
            on_bytes=on_bytes,
            on_close=on_close,
            connect_timeout=connect_timeout,
        )

    def release_active_runtime(self, endpoint=None, *, notebook_id=None, all_runtimes=False):
        targets = []
        skipped_busy = []
        with self.changed:
            busy_eps = {
                ep for ep, rt in self.warm_runtimes.items() if rt.get("state") == "busy"
            } | {
                self.rows[jid].get("endpoint")
                for jid in self.active_ids
                if jid in self.rows and self.rows[jid].get("endpoint")
            }
            if endpoint:
                if endpoint in busy_eps:
                    raise Problem(409, "该运行时正在执行任务，请先取消任务。", code="runtime_busy")
                targets = [endpoint]
                if endpoint in self.warm_runtimes:
                    self.warm_runtimes[endpoint]["state"] = "releasing"
                    self._persist_runtime_state()
            elif notebook_id:
                nb_eps = [ep for ep, rt in self.warm_runtimes.items() if rt.get("notebook_id") == notebook_id]
                nb_active_jobs = [
                    jid for jid in self.active_ids
                    if jid in self.rows and self.rows[jid].get("notebook_id") == notebook_id
                ]
                if nb_active_jobs or any(ep in busy_eps for ep in nb_eps):
                    raise Problem(409, "该 Notebook 运行时正在执行任务，请先取消任务。", code="runtime_busy")
                if not nb_eps:
                    return {"released": False, "endpoint": None, "released_endpoints": [], "reason": "该 Notebook 当前无活跃运行时。"}
                targets = nb_eps
                for ep in targets:
                    self.warm_runtimes[ep]["state"] = "releasing"
                self._persist_runtime_state()
            else:
                if not self.warm_runtimes:
                    if self.active_ids:
                        raise Problem(409, "当前有任务正在运行，请先取消任务再释放运行时。", code="runtime_busy")
                    return {"released": False, "endpoint": None, "released_endpoints": [], "reason": "当前无活跃保活运行时。"}
                for ep in list(self.warm_runtimes.keys()):
                    if ep in busy_eps:
                        skipped_busy.append(ep)
                    else:
                        targets.append(ep)
                if not targets:
                    raise Problem(409, "当前有任务正在运行，请先取消任务再释放运行时。", code="runtime_busy")
                for ep in targets:
                    self.warm_runtimes[ep]["state"] = "releasing"
                self._persist_runtime_state()

        released_eps = []
        session = self.backend.credentials()
        try:
            for target in targets:
                try:
                    self._call_release_runtime(session, target)
                    released_eps.append(target)
                except Exception:
                    with self.changed:
                        self.orphaned_endpoints.add(target)
                        w_rt = self.warm_runtimes.get(target)
                        if w_rt is not None:
                            w_rt["state"] = "cleanup_pending"
                            self._persist_runtime_state()
                    raise
        finally:
            session.close()

        with self.changed:
            for target in released_eps:
                self.warm_runtimes.pop(target, None)
                self.orphaned_endpoints.discard(target)
                for row in self.rows.values():
                    if row.get("endpoint") == target and row["resource_state"] in ("retained", "cleanup_pending"):
                        row.update(resource_state="released", release_verified_at=utc())
                        self._clear_stale_release_warning(row)
                        self.save(row)
            self._persist_runtime_state()
            self.recovery_error = None
        for target in released_eps:
            self._close_service_relays_best_effort(target)
        return {
            "released": bool(released_eps),
            "endpoint": released_eps[0] if released_eps else None,
            "released_endpoints": released_eps,
            "skipped_busy": skipped_busy,
        }

    def cleanup_orphans(self, endpoints=None):
        session = self.backend.credentials()
        released = []
        failed = []
        skipped = []
        try:
            live = self.backend.list_runtimes(session)
            live_by_ep = {item["endpoint"]: item for item in live if isinstance(item, dict) and item.get("endpoint")}
            live_eps = list(live_by_ep.keys())
            targets = list(endpoints) if endpoints is not None else live_eps
            with self.changed:
                busy_eps = {
                    ep for ep, rt in self.warm_runtimes.items() if rt.get("state") == "busy"
                } | {
                    self.rows[jid].get("endpoint")
                    for jid in self.active_ids
                    if jid in self.rows and self.rows[jid].get("endpoint")
                }
            for ep in targets:
                if ep in busy_eps:
                    skipped.append(ep)
                    continue
                try:
                    rn = (live_by_ep.get(ep) or {}).get("runtime_name")
                    self._call_release_runtime(session, ep, runtime_name=rn)
                    released.append(ep)
                    with self.changed:
                        if ep in self.warm_runtimes:
                            self.warm_runtimes.pop(ep, None)
                            self._persist_runtime_state()
                        self.orphaned_endpoints.discard(ep)
                        for row in self.rows.values():
                            if row.get("endpoint") == ep and row["resource_state"] in ("retained", "cleanup_pending"):
                                row.update(resource_state="released", release_verified_at=utc())
                                self._clear_stale_release_warning(row)
                                self.save(row)
                except Exception as exc:
                    failed.append({"endpoint": ep, "error": redact_secrets(str(exc))})
            remaining_live = set(live_eps) - set(released)
            with self.changed:
                reconciled = self._reconcile_cleanup_pending_locked(remaining_live)
                if not failed:
                    self.recovery_error = None
                if reconciled:
                    self._persist_runtime_state()
        finally:
            session.close()
        return {"released": released, "failed": failed, "skipped": skipped}

    def infer_sync(self, body, source="api", timeout_seconds=None, *, _skip_confirm_cu=False):
        timeout = body.get("timeout_seconds") if timeout_seconds is None else timeout_seconds
        if timeout is None:
            timeout = 600
        if not isinstance(timeout, (int, float)) or not 1 <= timeout <= 1800:
            raise Problem(400, "timeout_seconds 须在 1 到 1800 秒之间。")
        submitted = self.submit(body, source=source, _skip_confirm_cu=_skip_confirm_cu)
        job_id = submitted["id"]
        with self.changed:
            done_ev = self.done_events.get(job_id)
        if done_ev is not None and not done_ev.wait(timeout):
            raise Problem(
                504,
                f"同步推理超过 {timeout} 秒仍未完成，任务仍在后台运行（ID: {job_id}）。",
                code="sync_timeout",
                detail={"job_id": job_id},
            )
        final = self.get(job_id)
        if final["status"] == "succeeded":
            return {
                "job_id": final["id"],
                "status": final["status"],
                "runner": final["runner"],
                "model": final["model_label"],
                "runtime": final["runtime"],
                "resource_state": final["resource_state"],
                "cache_source": final["cache_source"],
                "output_tokens": final["output_tokens"],
                "stages": final["stages"],
                "hud": final.get("hud") or {},
                "drive_output_dir": final.get("drive_output_dir"),
                "logs": final["logs"],
                "result": final["result"],
                "artifacts": (final.get("result") or {}).get("artifacts", []),
            }
        err_status = 428 if final.get("error_code") == "drive_auth_required" else (409 if final["status"] == "cancelled" else 502)
        sync_detail = {
            "job_id": final["id"],
            "error_detail": final.get("error_detail"),
            "stages": final["stages"],
            "logs": final["logs"][-20:],
        }
        if isinstance(final.get("error_detail"), dict) and isinstance(final["error_detail"].get("auth_url"), str):
            sync_detail["auth_url"] = final["error_detail"]["auth_url"]
        raise Problem(
            err_status,
            final.get("error") or f"任务未成功（状态：{final['status']}）。",
            code=final.get("error_code") or f"job_{final['status']}",
            detail=sync_detail,
        )

    def openai_models(self):
        with self.changed:
            items = []
            seen = set()
            for w in self.warm_runtimes.values():
                has_svc = bool(w.get("service_port"))
                nb_id = w.get("notebook_id")
                for mid in (w.get("service_model"), w.get("loaded_model")):
                    if not mid or mid in seen:
                        continue
                    seen.add(mid)
                    entry = {
                        "id": mid,
                        "object": "model",
                        "owned_by": "local-colab",
                        "runner": w.get("loaded_runner"),
                        "loaded": True,
                    }
                    if nb_id:
                        entry["notebook_id"] = nb_id
                    if has_svc:
                        entry["service_proxy"] = True
                    items.append(entry)
            for row in reversed(self.rows.values()):
                mid = row.get("model_label") or row.get("model")
                if mid and mid not in seen:
                    seen.add(mid)
                    items.append({
                        "id": mid,
                        "object": "model",
                        "owned_by": "local-colab",
                        "runner": row.get("runner"),
                        "loaded": False,
                    })
        return {"object": "list", "data": items}

    def openai_chat_completions(self, body, source="api"):
        if not isinstance(body, dict):
            raise Problem(400, "请求体须为 JSON 对象。")
        if body.get("stream") is True:
            raise Problem(400, "暂不支持 stream=true，请传 stream=false。", code="stream_not_supported")
        model = body.get("model")
        messages = body.get("messages")
        if not isinstance(model, str) or not model.strip():
            raise Problem(400, "请提供 model 字段。")
        if not isinstance(messages, list) or not messages:
            raise Problem(400, "请提供非空 messages 数组。")

        colab_opts = body.get("colab")
        if colab_opts is None:
            colab_opts = {}
        if not isinstance(colab_opts, dict):
            raise Problem(400, "colab 扩展配置须为 JSON 对象。")

        passthrough_params = {
            k: v for k, v in body.items()
            if k not in ("model", "messages", "stream", "colab")
        }

        warm_hit = False
        warm_nb_id = None
        with self.changed:
            for w in self.warm_runtimes.values():
                if (
                    w.get("state") == "idle"
                    and w.get("loaded_model") == model.strip()
                    and w.get("loaded_runner") in ("sglang", "transformers")
                    and (not colab_opts.get("spec") or colab_opts["spec"] == w["spec"])
                    and (not colab_opts.get("runner") or colab_opts["runner"] in ("auto", w["loaded_runner"]))
                ):
                    warm_hit = True
                    warm_spec = dict(w["spec"])
                    warm_runner = w["loaded_runner"]
                    warm_keep = w.get("keep_alive_seconds") or 600
                    warm_drive = bool(w.get("drive_mounted"))
                    warm_drive_dir = w.get("drive_cache_dir") or runners.DEFAULT_DRIVE_CACHE_DIR
                    warm_nb_id = w.get("notebook_id")
                    break

        if warm_hit:
            job_body = {
                "model": model.strip(),
                "messages": messages,
                "parameters": passthrough_params,
                "load_parameters": colab_opts.get("load_parameters") or {},
                "spec": colab_opts.get("spec") or warm_spec,
                "runner": colab_opts.get("runner") or warm_runner,
                "keep_alive_seconds": colab_opts.get("keep_alive_seconds", warm_keep),
                "use_drive_cache": colab_opts.get("use_drive_cache", warm_drive),
                "drive_cache_dir": colab_opts.get("drive_cache_dir", warm_drive_dir),
                "trust_remote_code": colab_opts.get("trust_remote_code", False),
                "extra_packages": colab_opts.get("extra_packages") or [],
                "allow_hf_runtime": colab_opts.get("allow_hf_runtime", False),
                "confirm_cu": bool(colab_opts.get("confirm_cu", True)),
            }
            if warm_nb_id:
                job_body["notebook_id"] = warm_nb_id
            if colab_opts.get("files"):
                job_body["files"] = colab_opts["files"]
            if colab_opts.get("custom_load_code"):
                job_body["custom_load_code"] = colab_opts["custom_load_code"]
            if colab_opts.get("custom_infer_code"):
                job_body["custom_infer_code"] = colab_opts["custom_infer_code"]
            res = self.infer_sync(job_body, source=source, timeout_seconds=colab_opts.get("timeout_seconds"), _skip_confirm_cu=True)
        else:
            if not colab_opts.get("spec"):
                raise Problem(
                    400,
                    "当前无匹配的热加载模型。冷启动新 GPU 须提供 colab.spec。",
                    code="cold_start_requires_spec",
                )
            job_body = {
                "model": model.strip(),
                "messages": messages,
                "parameters": passthrough_params,
                "load_parameters": colab_opts.get("load_parameters") or {},
                "spec": colab_opts["spec"],
                "runner": colab_opts.get("runner", "auto"),
                "keep_alive_seconds": colab_opts.get("keep_alive_seconds", DEFAULT_KEEP_ALIVE_SECONDS),
                "use_drive_cache": colab_opts.get("use_drive_cache", False),
                "drive_cache_dir": colab_opts.get("drive_cache_dir", runners.DEFAULT_DRIVE_CACHE_DIR),
                "trust_remote_code": colab_opts.get("trust_remote_code", False),
                "extra_packages": colab_opts.get("extra_packages") or [],
                "allow_hf_runtime": colab_opts.get("allow_hf_runtime", True),
                "confirmed_positive_balance": colab_opts.get("confirmed_positive_balance", True),
                "confirm_cu": colab_opts.get("confirm_cu", True),
            }
            if colab_opts.get("files"):
                job_body["files"] = colab_opts["files"]
            if colab_opts.get("custom_load_code"):
                job_body["custom_load_code"] = colab_opts["custom_load_code"]
            if colab_opts.get("custom_infer_code"):
                job_body["custom_infer_code"] = colab_opts["custom_infer_code"]
            res = self.infer_sync(job_body, source=source, timeout_seconds=colab_opts.get("timeout_seconds"))

        raw_val = (res.get("result") or {}).get("value")
        if isinstance(raw_val, dict) and raw_val.get("object") == "chat.completion" and isinstance(raw_val.get("choices"), list):
            completion = copy.deepcopy(raw_val)
            completion["colab"] = {
                "job_id": res["job_id"],
                "runtime": res["runtime"],
                "runner": res["runner"],
                "cache_source": res["cache_source"],
            }
            return completion

        text = (res.get("result") or {}).get("text", "")
        tokens = res.get("output_tokens") or 0
        return {
            "id": f"chatcmpl-{res['job_id']}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": res["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": text},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": tokens, "total_tokens": tokens},
            "colab": {
                "job_id": res["job_id"],
                "runtime": res["runtime"],
                "runner": res["runner"],
                "cache_source": res["cache_source"],
            },
        }

    def shutdown(self):
        with self.changed:
            if self._stop:
                return
            self._stop = True
            self.changed.notify_all()
            worker_threads = list(self._active_threads.values())
        if self._worker.is_alive():
            self._worker.join(timeout=3.0)
        for t in worker_threads:
            if t.is_alive():
                t.join(timeout=3.0)
        expired_eps = []
        with self.changed:
            now_ts = time.time()
            for ep, warm in list(self.warm_runtimes.items()):
                if warm.get("state") != "idle":
                    continue
                ka = warm.get("keep_alive_seconds", 0)
                deadline_epoch = warm.get("idle_deadline_epoch")
                should_preserve = ka == -1 or (isinstance(deadline_epoch, (int, float)) and deadline_epoch > now_ts)
                if not should_preserve:
                    expired_eps.append(ep)
            self._persist_runtime_state()
        for idle_ep in expired_eps:
            try:
                self.release_active_runtime(idle_ep)
            except Exception as exc:
                logger.warning("Failed to release warm runtime %s on shutdown: %s", idle_ep, redact_secrets(exc))
        self._close_service_relays_best_effort(None)

    def _run_job_thread(self, row, body, start):
        try:
            self.execute(row, body, start)
        except Exception:
            logger.exception("Unhandled job thread crash for %s", row.get("id"))
            with self.changed:
                self.active_ids.pop(row.get("id"), None)
                self._active_threads.pop(row.get("id"), None)
                self.changed.notify_all()

    def work(self):
        while True:
            self.recover()
            self._reap_idle_warm_runtime()
            self._heartbeat_warm_runtime()
            self._discover_live_runtimes_background()
            dispatched = []
            with self.changed:
                if self._stop:
                    return
                busy_lanes = set(self.active_ids.values())
                for rt in self.warm_runtimes.values():
                    if rt.get("state") in ("busy", "releasing") and rt.get("notebook_id"):
                        busy_lanes.add(f"nb:{rt['notebook_id']}")
                remaining_wait = deque()
                while self.waiting:
                    item = self.waiting.popleft()
                    row, body, start = item
                    lane = self._job_lane(row)
                    if lane not in busy_lanes:
                        busy_lanes.add(lane)
                        self.active_ids[row["id"]] = lane
                        self.update(row, status="running", queue_ms=elapsed(start), started_at=utc())
                        t = Thread(
                            target=self._run_job_thread,
                            args=(row, body, start),
                            name=f"job-{row['id'][:8]}",
                            daemon=True,
                        )
                        self._active_threads[row["id"]] = t
                        dispatched.append(t)
                    else:
                        remaining_wait.append(item)
                self.waiting = remaining_wait
                if not dispatched:
                    wait_sec = self.reaper_interval
                    now_ts = time.time()
                    for rt in self.warm_runtimes.values():
                        if rt.get("state") == "idle" and rt.get("keep_alive_seconds") != -1:
                            deadline_epoch = rt.get("idle_deadline_epoch")
                            if deadline_epoch is not None:
                                wait_sec = max(0.05, min(wait_sec, deadline_epoch - now_ts))
                    self.changed.wait(wait_sec)
            for t in dispatched:
                t.start()
