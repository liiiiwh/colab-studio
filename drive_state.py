"""Google Drive single-source-of-truth state persistence for Studio settings, Pi SDK config, Notebooks, and sessions."""
from __future__ import annotations

import json
import logging
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock, RLock
from uuid import uuid4

import requests
try:
    from google.auth.exceptions import RefreshError as _GoogleRefreshError, TransportError as _GoogleTransportError
except Exception:  # pragma: no cover - defensive fallback when google-auth is absent
    class _GoogleRefreshError(Exception):
        pass

    class _GoogleTransportError(Exception):
        pass

_DRIVE_NET_ERRORS = (requests.RequestException, _GoogleTransportError)

import colab_backend
import runners
from colab_backend import Problem, is_valid_gpu_accelerator, redact_secrets

logger = logging.getLogger(__name__)

DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
CRM_PROJECTS_URL = "https://cloudresourcemanager.googleapis.com/v1/projects"
FOLDER_MIME = "application/vnd.google-apps.folder"
RESUMABLE_UPLOAD_THRESHOLD = 2 * 1024 * 1024  # 2 MiB (well below Drive's 5 MiB multipart limit)
RESUMABLE_CHUNK_SIZE = 2 * 1024 * 1024        # 2 MiB (exact multiple of 256 KiB per Drive v3 spec)
_TRANSIENT_HTTP_STATUSES = (429, 500, 502, 503, 504)
VALID_GPUS = ("T4", "L4", "G4", "A100", "H100")
VALID_SHAPES = ("SHAPE_STANDARD", "SHAPE_HIGHMEM")
VALID_LOCALES = ("en", "zh")
DEFAULT_LOCALE = "en"
SAFE_FILE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
PI_CONFIG_MAP = (
    ("pi-settings.json", "settings.json"),
    ("pi-models.json", "models.json"),
    ("pi-auth.json", "auth.json"),
)


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _parse_iso_epoch(raw: str | None) -> float | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.strip().replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _file_mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _file_sig(path: Path) -> tuple[float, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime, st.st_size)
    except OSError:
        return None


def _set_mtime(path: Path, epoch: float | None) -> None:
    if epoch is None:
        return
    try:
        os.utime(path, (epoch, epoch))
    except OSError:
        pass


def _write_bytes_atomic(path: Path, data: bytes, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{uuid4().hex[:8]}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    try:
        with os.fdopen(fd, "wb") as wf:
            wf.write(data)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.replace(tmp, path)


def _drive_query_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _check_drive_response(resp, action: str) -> None:
    if resp.ok:
        return
    status = getattr(resp, "status_code", 502)
    raw_text = redact_secrets(getattr(resp, "text", "")[:1000])
    if status in (401, 403):
        raise Problem(
            403,
            "Google Drive 权限不足，请重新连接 Google 账号并授予 Drive 权限。",
            code="drive_scope_required",
            detail=f"{action} HTTP {status}: {raw_text}",
        )
    raise Problem(
        502,
        f"Google Drive 同步失败（HTTP {status}）。",
        code="drive_sync_failed",
        detail=f"{action} HTTP {status}: {raw_text}",
    )


def _multipart_payload(meta: dict, body_bytes: bytes, content_type: str) -> tuple[dict[str, str], bytes]:
    boundary = f"colabstudio-{uuid4().hex}"
    meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
    parts = [
        f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n".encode("utf-8"),
        meta_bytes,
        f"\r\n--{boundary}\r\nContent-Type: {content_type}\r\n\r\n".encode("utf-8"),
        body_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    return {"Content-Type": f"multipart/related; boundary={boundary}"}, b"".join(parts)


def _drive_path_segments(drive_cache_dir: str) -> list[str]:
    norm = runners.validate_drive_cache_dir(drive_cache_dir)
    rel = norm.removeprefix("/content/drive/MyDrive").strip("/")
    if not rel:
        return ["colab-inference-cache"]
    return [seg for seg in rel.split("/") if seg]


class DriveStateManager:
    """Persists Studio settings, Pi SDK configs, Notebooks, and Pi sessions on Google Drive."""

    def __init__(
        self,
        data_dir: str | Path,
        pi_agent_dir: str | Path,
        notebooks_dir: str | Path,
        *,
        drive_root_name: str | None = None,
        timeout: tuple[float, float] = (10.0, 45.0),
        upload_timeout: tuple[float, float] = (10.0, 60.0),
        retry_delay: float = 1.0,
    ):
        self.data_dir = Path(data_dir)
        self.pi_agent_dir = Path(pi_agent_dir)
        self.notebooks_dir = Path(notebooks_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.pi_agent_dir.mkdir(parents=True, exist_ok=True)
        (self.pi_agent_dir / "sessions").mkdir(parents=True, exist_ok=True)
        self.notebooks_dir.mkdir(parents=True, exist_ok=True)

        self.settings_path = self.data_dir / "studio-settings.json"
        self.sync_status_path = self.data_dir / "drive-sync-status.json"
        self._drive_root_override = drive_root_name
        self._timeout = timeout
        self._upload_timeout = upload_timeout
        self._retry_delay = max(0.0, float(retry_delay))
        self._lock = Lock()
        self._sync_lock = RLock()
        self._folder_cache: dict[tuple[str, str], str] = {}
        self._synced_file_sigs: dict[str, tuple[float, int]] = {}
        self.active_sessions_getter = None
        init_qp = self._read_raw_settings().get("drive_quota_project")
        self._quota_project: str | None = init_qp.strip() if isinstance(init_qp, str) and init_qp.strip() else None
        self.last_sync = self._load_sync_status()

    def _load_sync_status(self) -> dict:
        if self.sync_status_path.is_file():
            try:
                data = json.loads(self.sync_status_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    return data
            except (OSError, ValueError):
                pass
        return {"ok": None, "synced_at": None, "error": None, "code": None, "detail": None, "summary": None}

    def _record_sync_status(
        self,
        *,
        ok: bool,
        error: str | None = None,
        code: str | None = None,
        detail=None,
        summary: dict | None = None,
    ) -> dict:
        status = {
            "ok": ok,
            "synced_at": _utc() if ok else self.last_sync.get("synced_at"),
            "error": redact_secrets(error) if error else None,
            "code": code,
            "detail": detail if not ok else None,
            "summary": summary if summary is not None else self.last_sync.get("summary"),
        }
        self.last_sync = status
        try:
            _write_bytes_atomic(self.sync_status_path, json.dumps(status, ensure_ascii=False).encode("utf-8"), 0o600)
        except OSError as exc:
            logger.warning("Failed to persist drive sync status: %s", exc)
        return dict(status)

    def _default_settings(self) -> dict:
        return {
            "default_gpu": "L4",
            "default_shape": "SHAPE_STANDARD",
            "keep_alive_seconds": -1,
            "use_drive_cache": False,
            "save_outputs_to_drive": True,
            "drive_cache_dir": runners.DEFAULT_DRIVE_CACHE_DIR,
            "drive_quota_project": None,
            "ui_locale": DEFAULT_LOCALE,
            "pi_auto_gpu_test": True,
            "pi_auto_diagnose": True,
            "hf_token": None,
            "updated_at": None,
        }

    def _read_raw_settings(self) -> dict:
        base = self._default_settings()
        if self.settings_path.is_file():
            try:
                loaded = json.loads(self.settings_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    base.update(loaded)
            except (OSError, ValueError) as exc:
                logger.warning("Could not parse studio-settings.json: %s", exc)
        return base

    def get_settings(self) -> dict:
        with self._lock:
            raw = self._read_raw_settings()
            return self._public_settings(raw)

    def _public_settings(self, raw: dict) -> dict:
        raw_loc = str(raw.get("ui_locale") or DEFAULT_LOCALE).strip().lower()
        ui_locale = "zh" if raw_loc.startswith("zh") else "en"
        return {
            "default_gpu": raw.get("default_gpu") or "L4",
            "default_shape": raw.get("default_shape") or "SHAPE_STANDARD",
            "keep_alive_seconds": raw.get("keep_alive_seconds", -1),
            "use_drive_cache": bool(raw.get("use_drive_cache", False)),
            "save_outputs_to_drive": bool(raw.get("save_outputs_to_drive", True)),
            "drive_cache_dir": raw.get("drive_cache_dir") or runners.DEFAULT_DRIVE_CACHE_DIR,
            "drive_quota_project": raw.get("drive_quota_project") or None,
            "ui_locale": ui_locale,
            "pi_auto_gpu_test": bool(raw.get("pi_auto_gpu_test", True)),
            "pi_auto_diagnose": bool(raw.get("pi_auto_diagnose", True)),
            "has_hf_token": bool(raw.get("hf_token")),
            "updated_at": raw.get("updated_at"),
            "drive_sync": dict(self.last_sync),
        }

    def get_hf_token(self) -> str | None:
        with self._lock:
            tok = self._read_raw_settings().get("hf_token")
            return tok if isinstance(tok, str) and tok.strip() else None

    def update_settings(self, patch: dict, *, session=None) -> tuple[dict, dict]:
        if not isinstance(patch, dict):
            raise Problem(400, "设置内容须为 JSON 对象。")
        with self._lock:
            cur = self._read_raw_settings()
            if "default_gpu" in patch and patch["default_gpu"] is not None:
                gpu = str(patch["default_gpu"]).strip().upper()
                if not is_valid_gpu_accelerator(gpu, allow_auto=False):
                    raise Problem(400, f"不支持的 GPU：{gpu}")
                cur["default_gpu"] = gpu
            if "default_shape" in patch and patch["default_shape"] is not None:
                shape = str(patch["default_shape"]).strip()
                if shape not in VALID_SHAPES:
                    raise Problem(400, f"不支持的内存规格：{shape}")
                cur["default_shape"] = shape
            if "keep_alive_seconds" in patch and patch["keep_alive_seconds"] is not None:
                ka = patch["keep_alive_seconds"]
                if type(ka) is not int or (ka != -1 and not 0 <= ka <= 86400):
                    raise Problem(400, "keep_alive_seconds 须为 -1、0 或 1~86400 的整数。")
                cur["keep_alive_seconds"] = ka
            if "use_drive_cache" in patch and patch["use_drive_cache"] is not None:
                cur["use_drive_cache"] = bool(patch["use_drive_cache"])
            if "save_outputs_to_drive" in patch and patch["save_outputs_to_drive"] is not None:
                cur["save_outputs_to_drive"] = bool(patch["save_outputs_to_drive"])
            if "pi_auto_gpu_test" in patch and patch["pi_auto_gpu_test"] is not None:
                cur["pi_auto_gpu_test"] = bool(patch["pi_auto_gpu_test"])
            if "pi_auto_diagnose" in patch and patch["pi_auto_diagnose"] is not None:
                cur["pi_auto_diagnose"] = bool(patch["pi_auto_diagnose"])
            if "drive_cache_dir" in patch and patch["drive_cache_dir"] is not None:
                try:
                    new_dir = runners.validate_drive_cache_dir(patch["drive_cache_dir"])
                except ValueError as exc:
                    raise Problem(400, str(exc)) from None
                if new_dir != cur.get("drive_cache_dir"):
                    self._folder_cache.clear()
                cur["drive_cache_dir"] = new_dir
            if "ui_locale" in patch and patch["ui_locale"] is not None:
                raw_loc = str(patch["ui_locale"]).strip().lower()
                if raw_loc in ("en", "en-us", "en_us"):
                    cur["ui_locale"] = "en"
                elif raw_loc in ("zh", "zh-cn", "zh_cn", "zh-hans"):
                    cur["ui_locale"] = "zh"
                else:
                    raise Problem(400, f"Unsupported UI locale: {raw_loc}")
            if "drive_quota_project" in patch:
                raw_qp = patch["drive_quota_project"]
                if raw_qp is None or raw_qp == "":
                    cur["drive_quota_project"] = None
                    self._quota_project = None
                    colab_backend.set_persisted_quota_project(None)
                elif isinstance(raw_qp, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{1,127}", raw_qp.strip()):
                    clean_qp = raw_qp.strip()
                    cur["drive_quota_project"] = clean_qp
                    self._quota_project = clean_qp
                    colab_backend.set_persisted_quota_project(clean_qp)
                else:
                    raise Problem(400, "Drive 配额项目 ID 格式无效。")
            if "hf_token" in patch:
                tok = patch["hf_token"]
                if tok is None or tok == "":
                    cur["hf_token"] = None
                elif isinstance(tok, str) and re.fullmatch(r"hf_[A-Za-z0-9]{12,256}", tok.strip()):
                    cur["hf_token"] = tok.strip()
                else:
                    raise Problem(400, "HF 令牌格式无效。")
            cur["updated_at"] = _utc()
            _write_bytes_atomic(self.settings_path, json.dumps(cur, ensure_ascii=False, indent=2).encode("utf-8"), 0o600)

        sync_res = {"ok": False, "skipped": True, "error": None}
        if session is not None:
            sync_res = self.push_settings(session)
        return self.get_settings(), sync_res

    def get_quota_project(self) -> str | None:
        return self._quota_project

    def set_quota_project(self, project_id: str | None, *, persist: bool = True) -> str | None:
        clean = project_id.strip() if isinstance(project_id, str) else ""
        if clean and not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{1,127}", clean):
            return self._quota_project
        val = clean or None
        self._quota_project = val
        colab_backend.set_persisted_quota_project(val)
        if persist:
            try:
                with self._lock:
                    cur = self._read_raw_settings()
                    if cur.get("drive_quota_project") != val:
                        cur["drive_quota_project"] = val
                        _write_bytes_atomic(
                            self.settings_path,
                            json.dumps(cur, ensure_ascii=False, indent=2).encode("utf-8"),
                            0o600,
                        )
            except OSError as exc:
                logger.warning("Failed to persist drive_quota_project: %s", exc)
        return val

    def _quota_headers(self, extra: dict | None = None) -> dict[str, str]:
        hdrs = dict(extra or {})
        if self._quota_project:
            hdrs["X-Goog-User-Project"] = self._quota_project
        return hdrs

    def _discover_quota_project(self, session) -> str | None:
        try:
            resp = session.get(CRM_PROJECTS_URL, params={"pageSize": 20}, timeout=self._timeout)
        except _GoogleRefreshError as exc:
            raise Problem(
                401,
                "Google 授权已失效，请重新关联 Google 账号。",
                code="auth_expired",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc
        except _DRIVE_NET_ERRORS as exc:
            raise Problem(
                503,
                "无法连接 Google Cloud（cloudresourcemanager.googleapis.com）自动发现 Drive 配额项目，请检查网络或代理规则后重试。",
                code="drive_network_error",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc
        except Exception:
            return None
        if not getattr(resp, "ok", False):
            return None
        try:
            projects = resp.json().get("projects") or []
        except Exception:
            return None
        active_pids = [
            str(p["projectId"])
            for p in projects
            if isinstance(p, dict) and p.get("lifecycleState") == "ACTIVE" and p.get("projectId")
        ]
        if not active_pids:
            return None
        for pid in active_pids:
            try:
                probe = session.get(
                    DRIVE_FILES_URL,
                    params={"pageSize": 1, "fields": "files(id)"},
                    headers={"X-Goog-User-Project": pid},
                    timeout=self._timeout,
                )
            except Exception:
                continue
            if getattr(probe, "ok", False):
                self.set_quota_project(pid, persist=True)
                return pid
        first_pid = active_pids[0]
        enable_url = f"https://console.developers.google.com/apis/api/drive.googleapis.com/overview?project={first_pid}"
        raise Problem(
            403,
            f"请在 Google Cloud 项目 {first_pid} 中启用免费的 Google Drive API，启用后系统会自动完成同步。",
            code="drive_api_not_enabled",
            detail={"project_id": first_pid, "projects": active_pids, "enable_url": enable_url},
        )

    def _is_quota_or_disabled_403(self, resp) -> bool:
        if getattr(resp, "status_code", 0) != 403:
            return False
        txt = (getattr(resp, "text", "") or "").lower()
        return "quota project" in txt or "has not been used in project" in txt or "service_disabled" in txt

    def _drive_get(self, session, url: str, *, params=None, action: str = "drive_get", timeout=None):
        eff_timeout = self._timeout if timeout is None else timeout
        resp = None
        for attempt in range(2):
            try:
                resp = session.get(url, params=params, headers=self._quota_headers(), timeout=eff_timeout)
            except _GoogleRefreshError as exc:
                raise Problem(
                    401,
                    "Google 授权已失效，请重新关联 Google 账号。",
                    code="auth_expired",
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            except _DRIVE_NET_ERRORS as exc:
                if attempt == 0:
                    if self._retry_delay > 0:
                        time.sleep(self._retry_delay)
                    continue
                raise Problem(
                    503,
                    "无法连接 Google Drive，请检查网络后重试。",
                    code="drive_network_error",
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            if getattr(resp, "status_code", 200) in _TRANSIENT_HTTP_STATUSES and attempt == 0:
                if self._retry_delay > 0:
                    time.sleep(self._retry_delay)
                continue
            break
        if self._is_quota_or_disabled_403(resp):
            if self._quota_project:
                self._quota_project = None
            discovered = self._discover_quota_project(session)
            if discovered:
                try:
                    resp = session.get(url, params=params, headers=self._quota_headers(), timeout=eff_timeout)
                except _GoogleRefreshError as exc:
                    raise Problem(
                        401,
                        "Google 授权已失效，请重新关联 Google 账号。",
                        code="auth_expired",
                        detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                    ) from exc
                except _DRIVE_NET_ERRORS as exc:
                    raise Problem(
                        503,
                        "无法连接 Google Drive，请检查网络后重试。",
                        code="drive_network_error",
                        detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                    ) from exc
        _check_drive_response(resp, action)
        return resp

    def _drive_list_children(self, session, parent_id: str, *, name: str | None = None, mime_type: str | None = None) -> list[dict]:
        clauses = [f"'{_drive_query_escape(parent_id)}' in parents", "trashed = false"]
        if name is not None:
            clauses.insert(0, f"name = '{_drive_query_escape(name)}'")
        if mime_type is not None:
            clauses.append(f"mimeType = '{_drive_query_escape(mime_type)}'")
        q = " and ".join(clauses)
        out: list[dict] = []
        page_token: str | None = None
        for _ in range(25):
            params = {
                "q": q,
                "fields": "nextPageToken,files(id,name,mimeType,modifiedTime,size)",
                "pageSize": 200,
            }
            if page_token:
                params["pageToken"] = page_token
            resp = self._drive_get(session, DRIVE_FILES_URL, params=params, action="list_files")
            data = resp.json() if hasattr(resp, "json") else {}
            out.extend(list(data.get("files") or []))
            page_token = data.get("nextPageToken")
            if not page_token:
                break
        return out

    def _ensure_folder(self, session, parent_id: str, name: str, *, create: bool = True) -> str | None:
        cache_key = (parent_id, name)
        if cache_key in self._folder_cache:
            return self._folder_cache[cache_key]
        found = self._drive_list_children(session, parent_id, name=name, mime_type=FOLDER_MIME)
        if found:
            fid = found[0]["id"]
            self._folder_cache[cache_key] = fid
            return fid
        if not create:
            return None
        try:
            resp = session.post(
                DRIVE_FILES_URL,
                params={"fields": "id,name"},
                headers=self._quota_headers(),
                json={"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]},
                timeout=self._timeout,
            )
        except _GoogleRefreshError as exc:
            raise Problem(
                401,
                "Google 授权已失效，请重新关联 Google 账号。",
                code="auth_expired",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc
        except _DRIVE_NET_ERRORS as exc:
            raise Problem(
                503,
                "创建 Google Drive 目录失败，请检查网络后重试。",
                code="drive_network_error",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc
        _check_drive_response(resp, f"create_folder({name})")
        fid = resp.json()["id"]
        self._folder_cache[cache_key] = fid
        return fid

    def _resolve_root_folder(self, session, *, create: bool = True) -> str | None:
        if self._drive_root_override:
            segments = [self._drive_root_override]
        else:
            raw = self._read_raw_settings()
            segments = _drive_path_segments(raw.get("drive_cache_dir") or runners.DEFAULT_DRIVE_CACHE_DIR)
        parent = "root"
        for seg in segments:
            fid = self._ensure_folder(session, parent, seg, create=create)
            if fid is None:
                return None
            parent = fid
        return parent

    def _resolve_subdir(self, session, sub_name: str, *, create: bool = True) -> str | None:
        root_id = self._resolve_root_folder(session, create=create)
        if root_id is None:
            return None
        return self._ensure_folder(session, root_id, sub_name, create=create)

    def _sync_local_mtime_after_upload(
        self,
        local_path: Path,
        sig_before: tuple[float, int] | None,
        remote_modified_iso: str | None,
    ) -> None:
        """Align local file mtime to Drive's modifiedTime if unchanged during upload, preventing push->pull loops."""
        if sig_before is None:
            return
        sig_after = _file_sig(local_path)
        if sig_after != sig_before:
            # File was modified locally while uploading; leave its newer mtime untouched so next sync pushes it.
            return
        remote_ts = _parse_iso_epoch(remote_modified_iso)
        if remote_ts is not None:
            _set_mtime(local_path, remote_ts)
        updated_sig = _file_sig(local_path)
        if updated_sig is not None:
            self._synced_file_sigs[str(local_path.resolve())] = updated_sig

    def _is_file_sig_synced(self, local_path: Path) -> bool:
        sig = _file_sig(local_path)
        if sig is None:
            return False
        return self._synced_file_sigs.get(str(local_path.resolve())) == sig

    def _upload_resumable(
        self,
        session,
        *,
        existing_file_id: str | None,
        parent_id: str,
        filename: str,
        content: bytes,
        mime_type: str,
    ) -> tuple[str, str | None]:
        """Upload large files (>2 MiB) via Google Drive v3 resumable chunked upload with chunk retry."""
        total = len(content)
        is_update = bool(existing_file_id)
        action = f"update_file({filename})" if is_update else f"create_file({filename})"
        err_msg = f"更新 Google Drive 文件 {filename} 失败。" if is_update else f"上传 Google Drive 文件 {filename} 失败。"
        init_url = f"{DRIVE_UPLOAD_URL}/{existing_file_id}" if is_update else DRIVE_UPLOAD_URL
        meta = {"name": filename, "mimeType": mime_type}
        if not is_update:
            meta["parents"] = [parent_id]
        meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")
        init_headers = self._quota_headers(
            {
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": mime_type,
                "X-Upload-Content-Length": str(total),
            }
        )
        init_params = {"uploadType": "resumable", "fields": "id,name,modifiedTime"}

        for session_restart in range(2):
            init_resp = None
            for attempt in range(2):
                try:
                    if is_update:
                        init_resp = session.patch(
                            init_url,
                            params=init_params,
                            headers=init_headers,
                            data=meta_bytes,
                            timeout=self._timeout,
                        )
                    else:
                        init_resp = session.post(
                            init_url,
                            params=init_params,
                            headers=init_headers,
                            data=meta_bytes,
                            timeout=self._timeout,
                        )
                except _GoogleRefreshError as exc:
                    raise Problem(
                        401,
                        "Google 授权已失效，请重新关联 Google 账号。",
                        code="auth_expired",
                        detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                    ) from exc
                except _DRIVE_NET_ERRORS as exc:
                    if attempt == 0:
                        if self._retry_delay > 0:
                            time.sleep(self._retry_delay)
                        continue
                    raise Problem(
                        503,
                        err_msg,
                        code="drive_network_error",
                        detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                    ) from exc
                if getattr(init_resp, "status_code", 200) in _TRANSIENT_HTTP_STATUSES and attempt == 0:
                    if self._retry_delay > 0:
                        time.sleep(self._retry_delay)
                    continue
                break
            _check_drive_response(init_resp, action)
            resp_headers = getattr(init_resp, "headers", None) or {}
            upload_uri = resp_headers.get("Location") or resp_headers.get("location")
            if not upload_uri:
                raise Problem(502, err_msg, code="drive_sync_failed", detail=f"{action}: missing resumable Location header")

            offset = 0
            restart_needed = False
            while offset < total:
                chunk_end = min(total, offset + RESUMABLE_CHUNK_SIZE)
                chunk = content[offset:chunk_end]
                range_hdr = f"bytes {offset}-{chunk_end - 1}/{total}"
                chunk_done = False
                for attempt in range(3):
                    try:
                        cresp = session.put(
                            upload_uri,
                            headers={"Content-Type": mime_type, "Content-Range": range_hdr},
                            data=chunk,
                            timeout=self._upload_timeout,
                        )
                    except _GoogleRefreshError as exc:
                        raise Problem(
                            401,
                            "Google 授权已失效，请重新关联 Google 账号。",
                            code="auth_expired",
                            detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                        ) from exc
                    except _DRIVE_NET_ERRORS as exc:
                        if attempt >= 2:
                            raise Problem(
                                503,
                                err_msg,
                                code="drive_network_error",
                                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                            ) from exc
                        if self._retry_delay > 0:
                            time.sleep(self._retry_delay * (attempt + 1))
                        # Probe committed byte offset before retrying this chunk
                        try:
                            probe = session.put(
                                upload_uri,
                                headers={"Content-Range": f"bytes */{total}"},
                                data=b"",
                                timeout=self._timeout,
                            )
                            pst = getattr(probe, "status_code", 0)
                            if pst in (200, 201):
                                pdata = probe.json() if hasattr(probe, "json") else {}
                                return (pdata.get("id") or existing_file_id or "", pdata.get("modifiedTime"))
                            if pst == 308:
                                prng = (getattr(probe, "headers", None) or {}).get("Range") or (getattr(probe, "headers", None) or {}).get("range")
                                if prng and "-" in prng:
                                    committed = int(prng.rsplit("-", 1)[-1].strip()) + 1
                                    if committed >= chunk_end:
                                        offset = committed
                                        chunk_done = True
                                        break
                                    if committed > offset:
                                        offset = committed
                                        chunk = content[offset:chunk_end]
                                        range_hdr = f"bytes {offset}-{chunk_end - 1}/{total}"
                            elif pst in (404, 410):
                                restart_needed = True
                                break
                        except Exception:
                            pass
                        continue

                    cst = getattr(cresp, "status_code", 0)
                    if cst in (200, 201):
                        cdata = cresp.json() if hasattr(cresp, "json") else {}
                        return (cdata.get("id") or existing_file_id or "", cdata.get("modifiedTime"))
                    if cst == 308:
                        crng = (getattr(cresp, "headers", None) or {}).get("Range") or (getattr(cresp, "headers", None) or {}).get("range")
                        if crng and "-" in crng:
                            try:
                                offset = int(crng.rsplit("-", 1)[-1].strip()) + 1
                            except ValueError:
                                offset = chunk_end
                        else:
                            offset = chunk_end
                        chunk_done = True
                        break
                    if cst in (404, 410) and session_restart == 0:
                        restart_needed = True
                        break
                    if cst in _TRANSIENT_HTTP_STATUSES and attempt < 2:
                        if self._retry_delay > 0:
                            time.sleep(self._retry_delay * (attempt + 1))
                        continue
                    _check_drive_response(cresp, action)
                if restart_needed:
                    break
                if not chunk_done:
                    raise Problem(503, err_msg, code="drive_network_error")
            if not restart_needed:
                break
        raise Problem(503, err_msg, code="drive_network_error")

    def _upsert_file_meta(
        self,
        session,
        parent_id: str,
        filename: str,
        content: bytes,
        mime_type: str,
    ) -> tuple[str, str | None]:
        existing = self._drive_list_children(session, parent_id, name=filename)
        existing_id = existing[0]["id"] if existing else None
        if len(content) > RESUMABLE_UPLOAD_THRESHOLD and hasattr(session, "put"):
            return self._upload_resumable(
                session,
                existing_file_id=existing_id,
                parent_id=parent_id,
                filename=filename,
                content=content,
                mime_type=mime_type,
            )

        is_update = bool(existing_id)
        action = f"update_file({filename})" if is_update else f"create_file({filename})"
        err_msg = f"更新 Google Drive 文件 {filename} 失败。" if is_update else f"上传 Google Drive 文件 {filename} 失败。"
        meta = {"name": filename, "mimeType": mime_type}
        if not is_update:
            meta["parents"] = [parent_id]
        headers, body = _multipart_payload(meta, content, mime_type)
        url = f"{DRIVE_UPLOAD_URL}/{existing_id}" if is_update else DRIVE_UPLOAD_URL
        params = {"uploadType": "multipart", "fields": "id,name,modifiedTime"}
        resp = None
        for attempt in range(2):
            try:
                if is_update:
                    resp = session.patch(
                        url,
                        params=params,
                        headers=self._quota_headers(headers),
                        data=body,
                        timeout=self._upload_timeout,
                    )
                else:
                    resp = session.post(
                        url,
                        params=params,
                        headers=self._quota_headers(headers),
                        data=body,
                        timeout=self._upload_timeout,
                    )
            except _GoogleRefreshError as exc:
                raise Problem(
                    401,
                    "Google 授权已失效，请重新关联 Google 账号。",
                    code="auth_expired",
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            except _DRIVE_NET_ERRORS as exc:
                if attempt == 0:
                    if self._retry_delay > 0:
                        time.sleep(self._retry_delay)
                    continue
                raise Problem(
                    503,
                    err_msg,
                    code="drive_network_error",
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            if getattr(resp, "status_code", 200) in _TRANSIENT_HTTP_STATUSES and attempt == 0:
                if self._retry_delay > 0:
                    time.sleep(self._retry_delay)
                continue
            break
        _check_drive_response(resp, action)
        data = resp.json() if hasattr(resp, "json") else {}
        return (data.get("id") or existing_id or "", data.get("modifiedTime"))

    def _upsert_file(self, session, parent_id: str, filename: str, content: bytes, mime_type: str) -> str:
        fid, _mod = self._upsert_file_meta(session, parent_id, filename, content, mime_type)
        return fid

    def _download_file(self, session, file_id: str) -> bytes:
        resp = self._drive_get(
            session,
            f"{DRIVE_FILES_URL}/{file_id}",
            params={"alt": "media"},
            action="download_file",
            timeout=self._upload_timeout,
        )
        return resp.content

    def _delete_named_file(self, session, parent_id: str, filename: str) -> bool:
        existing = self._drive_list_children(session, parent_id, name=filename)
        deleted = False
        for item in existing:
            try:
                resp = session.delete(
                    f"{DRIVE_FILES_URL}/{item['id']}",
                    headers=self._quota_headers(),
                    timeout=self._timeout,
                )
            except _GoogleRefreshError as exc:
                raise Problem(
                    401,
                    "Google 授权已失效，请重新关联 Google 账号。",
                    code="auth_expired",
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            except _DRIVE_NET_ERRORS as exc:
                raise Problem(
                    503,
                    f"删除 Google Drive 文件 {filename} 失败。",
                    code="drive_network_error",
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            if getattr(resp, "status_code", 200) != 404:
                _check_drive_response(resp, f"delete_file({filename})")
            deleted = True
        return deleted

    def push_settings(self, session) -> dict:
        with self._sync_lock:
            with self._lock:
                raw = self._read_raw_settings()
            payload = json.dumps(raw, ensure_ascii=False, indent=2).encode("utf-8")
            state_id = self._resolve_subdir(session, "state", create=True)
            fid = self._upsert_file(session, state_id, "studio-settings.json", payload, "application/json")
            st = self._record_sync_status(ok=True)
            return {"ok": True, "file_id": fid, "synced_at": st["synced_at"]}

    def push_pi_config(self, session) -> dict:
        with self._sync_lock:
            state_id = self._resolve_subdir(session, "state", create=True)
            uploaded = []
            for remote_name, local_name in PI_CONFIG_MAP:
                local_path = self.pi_agent_dir / local_name
                if local_path.is_file():
                    sig_before = _file_sig(local_path)
                    _fid, remote_mod = self._upsert_file_meta(
                        session, state_id, remote_name, local_path.read_bytes(), "application/json"
                    )
                    self._sync_local_mtime_after_upload(local_path, sig_before, remote_mod)
                    uploaded.append(remote_name)
            st = self._record_sync_status(ok=True)
            return {"ok": True, "uploaded": uploaded, "synced_at": st["synced_at"]}

    def push_notebook(self, session, nb: dict, *, ipynb: dict | None = None, session_file: Path | None = None) -> dict:
        with self._sync_lock:
            nb_id = str(nb.get("id") or "")
            if not SAFE_FILE_ID_RE.fullmatch(nb_id):
                raise Problem(400, "无效的 Notebook ID。")
            nb_folder = self._resolve_subdir(session, "notebooks", create=True)
            now_sync = _utc()
            nb_payload = dict(nb)
            if not nb_payload.get("synced_to_drive_at") or str(nb_payload.get("updated_at") or "") > str(nb_payload.get("synced_to_drive_at") or ""):
                nb_payload["synced_to_drive_at"] = now_sync
            json_id, _json_mod = self._upsert_file_meta(
                session,
                nb_folder,
                f"{nb_id}.json",
                json.dumps(nb_payload, ensure_ascii=False, indent=2).encode("utf-8"),
                "application/json",
            )
            ipynb_id = None
            if ipynb is not None:
                ipynb_id, _ipynb_mod = self._upsert_file_meta(
                    session,
                    nb_folder,
                    f"{nb_id}.ipynb",
                    json.dumps(ipynb, ensure_ascii=False, indent=2).encode("utf-8"),
                    "application/x-ipynb+json",
                )
            session_id = None
            if session_file is not None:
                sf_path = Path(session_file)
                if sf_path.is_file() and not self._is_file_sig_synced(sf_path):
                    sess_folder = self._resolve_subdir(session, "pi-sessions", create=True)
                    sig_before = _file_sig(sf_path)
                    session_id, sess_mod = self._upsert_file_meta(
                        session,
                        sess_folder,
                        f"{nb_id}.jsonl",
                        sf_path.read_bytes(),
                        "application/x-ndjson",
                    )
                    self._sync_local_mtime_after_upload(sf_path, sig_before, sess_mod)
            st = self._record_sync_status(ok=True)
            return {
                "ok": True,
                "drive_file_id": json_id,
                "drive_ipynb_file_id": ipynb_id,
                "drive_session_file_id": session_id,
                "synced_at": st["synced_at"],
            }

    def delete_notebook(self, session, nb_id: str) -> dict:
        with self._sync_lock:
            if not SAFE_FILE_ID_RE.fullmatch(str(nb_id)):
                raise Problem(400, "无效的 Notebook ID。")
            nb_folder = self._resolve_subdir(session, "notebooks", create=False)
            if nb_folder:
                self._delete_named_file(session, nb_folder, f"{nb_id}.json")
                self._delete_named_file(session, nb_folder, f"{nb_id}.ipynb")
            sess_folder = self._resolve_subdir(session, "pi-sessions", create=False)
            if sess_folder:
                self._delete_named_file(session, sess_folder, f"{nb_id}.jsonl")
            self._synced_file_sigs.pop(str((self.pi_agent_dir / "sessions" / f"{nb_id}.jsonl").resolve()), None)
            st = self._record_sync_status(ok=True)
            return {"ok": True, "deleted": True, "synced_at": st["synced_at"]}

    def push_session_file(self, session, session_id: str, session_file: str | Path) -> dict:
        with self._sync_lock:
            if not SAFE_FILE_ID_RE.fullmatch(str(session_id)):
                raise Problem(400, "无效的会话 ID。")
            path = Path(session_file)
            if not path.is_file():
                return {"ok": True, "skipped": True, "synced_at": self.last_sync.get("synced_at")}
            sess_folder = self._resolve_subdir(session, "pi-sessions", create=True)
            sig_before = _file_sig(path)
            fid, remote_mod = self._upsert_file_meta(
                session,
                sess_folder,
                f"{session_id}.jsonl",
                path.read_bytes(),
                "application/x-ndjson",
            )
            self._sync_local_mtime_after_upload(path, sig_before, remote_mod)
            st = self._record_sync_status(ok=True)
            return {"ok": True, "drive_session_file_id": fid, "synced_at": st["synced_at"]}

    def delete_session(self, session, session_id: str) -> dict:
        with self._sync_lock:
            if not SAFE_FILE_ID_RE.fullmatch(str(session_id)):
                raise Problem(400, "无效的会话 ID。")
            sess_folder = self._resolve_subdir(session, "pi-sessions", create=False)
            deleted = False
            if sess_folder:
                deleted = self._delete_named_file(session, sess_folder, f"{session_id}.jsonl")
            self._synced_file_sigs.pop(str((self.pi_agent_dir / "sessions" / f"{session_id}.jsonl").resolve()), None)
            st = self._record_sync_status(ok=True)
            return {"ok": True, "deleted": deleted, "synced_at": st["synced_at"]}

    def _delete_drive_item(self, session, file_id: str, label: str) -> None:
        try:
            resp = session.delete(
                f"{DRIVE_FILES_URL}/{file_id}",
                headers=self._quota_headers(),
                timeout=self._timeout,
            )
        except _GoogleRefreshError as exc:
            raise Problem(
                401,
                "Google 授权已失效，请重新关联 Google 账号。",
                code="auth_expired",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc
        except _DRIVE_NET_ERRORS as exc:
            raise Problem(
                503,
                f"删除 Google Drive 目录 {label} 失败。",
                code="drive_network_error",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc
        if getattr(resp, "status_code", 200) != 404:
            _check_drive_response(resp, f"delete_item({label})")

    def delete_job_outputs(self, session, job_ids: list[str] | set[str]) -> dict:
        """Delete Drive outputs/<job_id>/ folder(s) for deleted run history records."""
        with self._sync_lock:
            valid_ids = {
                str(jid).strip()
                for jid in (job_ids or [])
                if isinstance(jid, str) and re.fullmatch(r"[0-9a-f]{32}", jid.strip())
            }
            if not valid_ids:
                return {"ok": True, "deleted": 0, "deleted_job_ids": []}
            out_folder = self._resolve_subdir(session, "outputs", create=False)
            if not out_folder:
                return {"ok": True, "deleted": 0, "deleted_job_ids": []}
            children = self._drive_list_children(session, out_folder, mime_type=FOLDER_MIME)
            deleted_ids: list[str] = []
            for item in children:
                name = str(item.get("name") or "")
                fid = item.get("id")
                if name in valid_ids and isinstance(fid, str) and fid:
                    self._delete_drive_item(session, fid, f"outputs/{name}")
                    if name not in deleted_ids:
                        deleted_ids.append(name)
            st = self._record_sync_status(ok=True)
            return {
                "ok": True,
                "deleted": len(deleted_ids),
                "deleted_job_ids": deleted_ids,
                "synced_at": st["synced_at"],
            }

    def prune_orphan_job_outputs(self, session, existing_job_ids: set[str] | list[str]) -> dict:
        """Delete Drive outputs/<job_id>/ folders whose 32-hex job IDs no longer exist locally."""
        with self._sync_lock:
            keep = {
                str(jid).strip()
                for jid in (existing_job_ids or [])
                if isinstance(jid, str) and re.fullmatch(r"[0-9a-f]{32}", jid.strip())
            }
            out_folder = self._resolve_subdir(session, "outputs", create=False)
            if not out_folder:
                return {"ok": True, "deleted": 0, "deleted_job_ids": []}
            children = self._drive_list_children(session, out_folder, mime_type=FOLDER_MIME)
            deleted_ids: list[str] = []
            for item in children:
                name = str(item.get("name") or "")
                fid = item.get("id")
                if re.fullmatch(r"[0-9a-f]{32}", name) and name not in keep and isinstance(fid, str) and fid:
                    self._delete_drive_item(session, fid, f"outputs/{name}")
                    if name not in deleted_ids:
                        deleted_ids.append(name)
            st = self._record_sync_status(ok=True)
            return {
                "ok": True,
                "deleted": len(deleted_ids),
                "deleted_job_ids": deleted_ids,
                "synced_at": st["synced_at"],
            }

    def pull_all(self, session) -> dict:
        """Pull newer Studio settings, Pi SDK configs, Notebooks, and Pi sessions from Google Drive."""
        with self._sync_lock:
            return self._pull_all_locked(session)

    def _active_session_ids(self) -> set[str]:
        getter = getattr(self, "active_sessions_getter", None)
        if not callable(getter):
            return set()
        try:
            res = getter()
            return {str(x).strip() for x in (res or ()) if str(x).strip()}
        except Exception:
            return set()

    @staticmethod
    def _is_valid_jsonl_file(path: Path) -> bool:
        try:
            if not path.is_file() or path.stat().st_size <= 0:
                return False
            with path.open("rb") as f:
                first_line = f.readline().strip()
                if not first_line:
                    return False
                json.loads(first_line.decode("utf-8"))
                size = path.stat().st_size
                seek_pos = max(0, size - 65536)
                f.seek(seek_pos)
                tail = f.read().splitlines()
                last_line = next((ln.strip() for ln in reversed(tail) if ln.strip()), b"")
                if not last_line:
                    return False
                json.loads(last_line.decode("utf-8"))
            return True
        except Exception:
            return False

    def _pull_all_locked(self, session) -> dict:
        self._folder_cache.clear()
        root_id = self._resolve_root_folder(session, create=True)
        pulled_settings = False
        pulled_pi_files = 0
        pulled_notebooks = 0
        pulled_sessions = 0

        # 1. state/ (studio-settings.json + pi-*.json)
        state_id = self._ensure_folder(session, root_id, "state", create=False)
        if state_id:
            state_items = {item["name"]: item for item in self._drive_list_children(session, state_id)}
            if "studio-settings.json" in state_items:
                raw_bytes = self._download_file(session, state_items["studio-settings.json"]["id"])
                try:
                    remote_cfg = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    remote_cfg = None
                if isinstance(remote_cfg, dict):
                    with self._lock:
                        local_cfg = self._read_raw_settings()
                        local_ts = str(local_cfg.get("updated_at") or "")
                        remote_ts = str(remote_cfg.get("updated_at") or "")
                        if not local_ts or remote_ts > local_ts:
                            merged = self._default_settings()
                            merged.update(remote_cfg)
                            if not merged.get("drive_quota_project") and local_cfg.get("drive_quota_project"):
                                merged["drive_quota_project"] = local_cfg["drive_quota_project"]
                            if isinstance(merged.get("drive_quota_project"), str) and merged["drive_quota_project"].strip():
                                self._quota_project = merged["drive_quota_project"].strip()
                                colab_backend.set_persisted_quota_project(self._quota_project)
                            _write_bytes_atomic(
                                self.settings_path,
                                json.dumps(merged, ensure_ascii=False, indent=2).encode("utf-8"),
                                0o600,
                            )
                            pulled_settings = True

            for remote_name, local_name in PI_CONFIG_MAP:
                if remote_name in state_items:
                    item = state_items[remote_name]
                    local_path = self.pi_agent_dir / local_name
                    remote_ts = _parse_iso_epoch(item.get("modifiedTime"))
                    local_ts = _file_mtime(local_path)
                    if local_ts is not None and remote_ts is not None and local_ts >= remote_ts - 1.0:
                        continue
                    data = self._download_file(session, item["id"])
                    try:
                        json.loads(data.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        continue
                    _write_bytes_atomic(local_path, data, 0o600)
                    _set_mtime(local_path, remote_ts)
                    pulled_pi_files += 1

        # 2. notebooks/*.json (skip downloading unchanged notebooks already synced at >= remote modifiedTime)
        nb_id_folder = self._ensure_folder(session, root_id, "notebooks", create=False)
        if nb_id_folder:
            for item in self._drive_list_children(session, nb_id_folder):
                fname = item.get("name") or ""
                if not fname.endswith(".json") or not SAFE_FILE_ID_RE.fullmatch(fname):
                    continue
                local_path = self.notebooks_dir / fname
                remote_mod_ts = _parse_iso_epoch(item.get("modifiedTime"))
                if local_path.is_file() and remote_mod_ts is not None:
                    try:
                        local_nb_quick = json.loads(local_path.read_text(encoding="utf-8"))
                        local_sync_ts = _parse_iso_epoch(local_nb_quick.get("synced_to_drive_at"))
                        local_upd_ts = _parse_iso_epoch(local_nb_quick.get("updated_at"))
                        best_local_ts = max(
                            [t for t in (local_sync_ts, local_upd_ts) if t is not None],
                            default=None,
                        )
                        if best_local_ts is not None and best_local_ts >= remote_mod_ts - 1.0:
                            continue
                    except (OSError, ValueError):
                        pass
                data = self._download_file(session, item["id"])
                try:
                    remote_nb = json.loads(data.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if not isinstance(remote_nb, dict) or not remote_nb.get("id"):
                    continue
                should_write = True
                if local_path.is_file():
                    try:
                        local_nb = json.loads(local_path.read_text(encoding="utf-8"))
                        if str(local_nb.get("updated_at") or "") >= str(remote_nb.get("updated_at") or ""):
                            should_write = False
                    except (OSError, ValueError):
                        pass
                if should_write:
                    if not remote_nb.get("synced_to_drive_at"):
                        remote_nb["synced_to_drive_at"] = remote_nb.get("updated_at") or _utc()
                        data = json.dumps(remote_nb, ensure_ascii=False, indent=2).encode("utf-8")
                    _write_bytes_atomic(local_path, data, 0o600)
                    pulled_notebooks += 1

        # 3. pi-sessions/*.jsonl (never overwrite an active, newer, or longer valid local session with a stale remote copy)
        sess_folder = self._ensure_folder(session, root_id, "pi-sessions", create=False)
        if sess_folder:
            sess_dir = self.pi_agent_dir / "sessions"
            sess_dir.mkdir(parents=True, exist_ok=True)
            now_epoch = time.time()
            active_sids = self._active_session_ids()
            for item in self._drive_list_children(session, sess_folder):
                fname = item.get("name") or ""
                if not fname.endswith(".jsonl") or not SAFE_FILE_ID_RE.fullmatch(fname):
                    continue
                sid = fname[: -len(".jsonl")]
                if sid in active_sids:
                    # Never overwrite a session file while Pi Agent is actively executing a turn on it
                    continue
                local_path = sess_dir / fname
                remote_ts = _parse_iso_epoch(item.get("modifiedTime"))
                local_ts = _file_mtime(local_path)
                if local_ts is not None and remote_ts is not None and local_ts >= remote_ts - 1.0:
                    continue
                if local_ts is not None and (now_epoch - local_ts) < 15.0:
                    # Avoid clobbering a session file actively being appended to right now
                    continue
                try:
                    remote_size = int(item.get("size")) if item.get("size") is not None else None
                except (TypeError, ValueError):
                    remote_size = None
                local_size = None
                if local_path.is_file():
                    try:
                        local_size = local_path.stat().st_size
                    except OSError:
                        local_size = None
                if (
                    local_size is not None
                    and remote_size is not None
                    and local_size > remote_size
                    and self._is_valid_jsonl_file(local_path)
                ):
                    # Append-only session log is strictly longer locally than Drive (e.g. a slow earlier
                    # background upload finished after newer local turns); keep local and let push upload it.
                    continue
                data = self._download_file(session, item["id"])
                if sid in self._active_session_ids():
                    continue
                if local_path.is_file():
                    try:
                        cur_size = local_path.stat().st_size
                    except OSError:
                        cur_size = 0
                    if cur_size > len(data) and self._is_valid_jsonl_file(local_path):
                        continue
                _write_bytes_atomic(local_path, data, 0o600)
                _set_mtime(local_path, remote_ts)
                pulled_sig = _file_sig(local_path)
                if pulled_sig is not None:
                    self._synced_file_sigs[str(local_path.resolve())] = pulled_sig
                pulled_sessions += 1

        summary = {
            "pulled_settings": pulled_settings,
            "pulled_pi_files": pulled_pi_files,
            "pulled_notebooks": pulled_notebooks,
            "pulled_sessions": pulled_sessions,
        }
        st = self._record_sync_status(ok=True, summary=summary)
        return {"ok": True, **summary, "synced_at": st["synced_at"]}

    def reconcile_all(self, session, notebook_store=None, *, ipynb_builder=None) -> dict:
        """Bidirectional automatic sync: pull newer remote state, then push any unsynced local state."""
        with self._sync_lock:
            return self._reconcile_all_locked(session, notebook_store, ipynb_builder=ipynb_builder)

    def _reconcile_all_locked(self, session, notebook_store=None, *, ipynb_builder=None) -> dict:
        pulled = self._pull_all_locked(session)
        pushed_settings = False
        pushed_pi = False
        pushed_notebooks = 0
        pushed_sessions = 0

        root_id = self._resolve_root_folder(session, create=True)
        state_id = self._ensure_folder(session, root_id, "state", create=False)
        remote_state_items = (
            {item["name"]: item for item in self._drive_list_children(session, state_id)}
            if state_id
            else {}
        )

        if not pulled.get("pulled_settings"):
            with self._lock:
                local_cfg = self._read_raw_settings()
            if local_cfg.get("updated_at"):
                remote_item = remote_state_items.get("studio-settings.json")
                remote_ts = _parse_iso_epoch(remote_item.get("modifiedTime")) if remote_item else None
                local_ts = _parse_iso_epoch(local_cfg.get("updated_at"))
                if remote_item is None or (local_ts is not None and remote_ts is not None and local_ts > remote_ts + 1.0):
                    self.push_settings(session)
                    pushed_settings = True

        if pulled.get("pulled_pi_files", 0) == 0:
            need_push_pi = False
            for remote_name, local_name in PI_CONFIG_MAP:
                lp = self.pi_agent_dir / local_name
                if not lp.is_file():
                    continue
                ritem = remote_state_items.get(remote_name)
                if ritem is None:
                    need_push_pi = True
                    break
                r_ts = _parse_iso_epoch(ritem.get("modifiedTime"))
                l_ts = _file_mtime(lp)
                if l_ts is not None and r_ts is not None and l_ts > r_ts + 1.0:
                    need_push_pi = True
                    break
            if need_push_pi:
                self.push_pi_config(session)
                pushed_pi = True

        pushed_session_names: set[str] = set()
        active_sids = self._active_session_ids()
        if notebook_store is not None:
            for item in notebook_store.list():
                nb = notebook_store.get(item["id"])
                synced_at = str(nb.get("synced_to_drive_at") or "")
                updated_at = str(nb.get("updated_at") or "")
                if not synced_at or (updated_at and updated_at > synced_at):
                    sf = self.pi_agent_dir / "sessions" / f"{nb['id']}.jsonl"
                    allow_sess = sf.is_file() and str(nb["id"]) not in active_sids
                    res = self.push_notebook(
                        session,
                        nb,
                        ipynb=ipynb_builder(nb) if callable(ipynb_builder) else None,
                        session_file=sf if allow_sess else None,
                    )
                    if allow_sess:
                        pushed_session_names.add(sf.name)
                        if res.get("drive_session_file_id"):
                            pushed_sessions += 1
                    if hasattr(notebook_store, "mark_synced"):
                        notebook_store.mark_synced(
                            nb["id"],
                            drive_file_id=res.get("drive_file_id"),
                            drive_ipynb_file_id=res.get("drive_ipynb_file_id"),
                        )
                    pushed_notebooks += 1

        # Push any local Pi session files (per-notebook or studio-global.jsonl) newer or longer than Drive
        sess_dir = self.pi_agent_dir / "sessions"
        if sess_dir.is_dir():
            sess_folder = self._ensure_folder(session, root_id, "pi-sessions", create=False)
            remote_sessions = (
                {item["name"]: item for item in self._drive_list_children(session, sess_folder)}
                if sess_folder
                else {}
            )
            for lp in sorted(sess_dir.glob("*.jsonl")):
                fname = lp.name
                if fname in pushed_session_names or not SAFE_FILE_ID_RE.fullmatch(fname):
                    continue
                sid = fname[: -len(".jsonl")]
                if sid in active_sids:
                    # Defer uploading active session log until the Pi turn finishes
                    continue
                ritem = remote_sessions.get(fname)
                r_ts = _parse_iso_epoch(ritem.get("modifiedTime")) if ritem else None
                l_ts = _file_mtime(lp)
                try:
                    r_size = int(ritem.get("size")) if (ritem and ritem.get("size") is not None) else None
                except (TypeError, ValueError):
                    r_size = None
                try:
                    l_size = lp.stat().st_size
                except OSError:
                    continue
                local_newer = l_ts is not None and r_ts is not None and l_ts > r_ts + 1.0
                local_longer = r_size is not None and l_size > r_size
                if ritem is None or local_newer or local_longer:
                    self.push_session_file(session, sid, lp)
                    pushed_sessions += 1

        summary = {
            "pulled_settings": pulled.get("pulled_settings", False),
            "pulled_pi_files": pulled.get("pulled_pi_files", 0),
            "pulled_notebooks": pulled.get("pulled_notebooks", 0),
            "pulled_sessions": pulled.get("pulled_sessions", 0),
            "pushed_settings": pushed_settings,
            "pushed_pi": pushed_pi,
            "pushed_notebooks": pushed_notebooks,
            "pushed_sessions": pushed_sessions,
            "auto": True,
        }
        st = self._record_sync_status(ok=True, summary=summary)
        return {"ok": True, **summary, "synced_at": st["synced_at"]}

    def sync_best_effort(self, backend, op_fn) -> dict:
        """Run a Drive sync op using current Google credentials, returning visible ok/error status."""
        session = None
        try:
            session = backend.credentials()
        except Problem as exc:
            if exc.status == 401:
                return {"ok": False, "skipped": True, "code": "not_connected", "error": "尚未连接 Google 账号。"}
            self._record_sync_status(ok=False, error=str(exc), code=exc.code)
            return {"ok": False, "code": exc.code, "error": str(exc)}
        try:
            return op_fn(session)
        except Problem as exc:
            self._record_sync_status(ok=False, error=str(exc), code=exc.code, detail=exc.detail)
            return {"ok": False, "code": exc.code, "error": str(exc), "detail": exc.detail}
        except _GoogleRefreshError as exc:
            detail = redact_secrets(f"{type(exc).__name__}: {exc}")
            self._record_sync_status(ok=False, error="Google 授权已失效，请重新关联 Google 账号。", code="auth_expired", detail=detail)
            return {"ok": False, "code": "auth_expired", "error": "Google 授权已失效，请重新关联 Google 账号。", "detail": detail}
        except _DRIVE_NET_ERRORS as exc:
            detail = redact_secrets(f"{type(exc).__name__}: {exc}")
            self._record_sync_status(ok=False, error="无法连接 Google Drive，请检查网络或代理设置后重试。", code="drive_network_error", detail=detail)
            return {"ok": False, "code": "drive_network_error", "error": "无法连接 Google Drive，请检查网络或代理设置后重试。", "detail": detail}
        finally:
            if session is not None:
                session.close()
