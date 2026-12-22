"""In-process remote Colab Jupyter execution engine wrapping ColabRuntime."""
from __future__ import annotations

import base64
import binascii
from collections import deque
from contextlib import contextmanager
import hashlib
import inspect
import json
import logging
import mimetypes
import os
import posixpath
from pathlib import PurePosixPath
import re
import socket
import struct
import textwrap
import threading
import time
import urllib.parse
from uuid import uuid4

import requests
from colab_cli.runtime import ColabRuntime

import colab_backend
import runners

logger = logging.getLogger(__name__)
_REAL_COLAB_RUNTIME = ColabRuntime
_DEFAULT_MAX_ARTIFACT_BYTES = 64 * 1024 * 1024
_HTTP_ARTIFACT_CHUNK_BYTES = 256 * 1024
_HTTP_RANGE_MIN_BYTES = 256 * 1024
_HTTP_RANGE_SMALL_PART_BYTES = 128 * 1024
_HTTP_RANGE_LARGE_PART_BYTES = 256 * 1024
_HTTP_RANGE_MAX_WORKERS = 24
_HTTP_RANGE_PART_TIMEOUT = (8.0, 15.0)
_HTTP_RANGE_HEDGE_AFTER_SECONDS = 3.5
_HTTP_PROGRESS_LOG_INTERVAL = 4.0

_RESULT_PREFIX = "COLAB_RESULT "
_RESULT_BEGIN_PREFIX = "COLAB_RESULT_BEGIN "
_RESULT_CHUNK_PREFIX = "COLAB_RESULT_CHUNK "
_RESULT_END_PREFIX = "COLAB_RESULT_END "
_RESULT_LINE_PREFIXES = (
    _RESULT_PREFIX,
    _RESULT_BEGIN_PREFIX,
    _RESULT_CHUNK_PREFIX,
    _RESULT_END_PREFIX,
)
_HUD_PREFIX = "COLAB_HUD "
_HEARTBEAT_PREFIX = "COLAB_HEARTBEAT"
_PHASE_TIMEOUTS = {
    "load": 900.0,
    "infer": 900.0,
    "return": 300.0,
}
_HTTP_RECOVERY_POLL_SECONDS = 2.0
_HTTP_RECOVERY_KERNEL_CHECK_EVERY = 3


_WS_CONNECT_WAIT_SECONDS = 30.0


def _wait_ws_handshake(ws_client, max_wait: float = _WS_CONNECT_WAIT_SECONDS) -> bool:
    """Wait for KernelWebSocketClient handshake to finish if the socket thread is still connecting."""
    ready = getattr(ws_client, "connection_ready", None)
    if ready is None or not callable(getattr(ready, "is_set", None)):
        return False
    if ready.is_set():
        return True
    deadline = time.monotonic() + max(0.0, float(max_wait))
    while not ready.is_set() and not getattr(ws_client, "shutting_down", False):
        thread = getattr(ws_client, "connection_thread", None)
        if thread is None or not thread.is_alive():
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        ready.wait(timeout=min(0.25, remaining))
    return bool(ready.is_set())


def _configure_ws_keepalive() -> None:
    """Keep jupyter_kernel_client WebSocket connections alive through 60s-idle proxies
    and tolerate slower (>10s) cross-region/proxied TLS WebSocket handshakes to Colab.
    """
    try:
        from jupyter_kernel_client.wsclient import KernelWebSocketClient
    except Exception:
        return
    if getattr(KernelWebSocketClient, "_colab_panel_ws_patched", False):
        return
    orig_run = KernelWebSocketClient._run_websocket
    orig_start = KernelWebSocketClient.start_channels

    def _patched_run(self):
        cur = getattr(self, "ping_interval", 60)
        if cur is None or (isinstance(cur, (int, float)) and cur > 20):
            self.ping_interval = 15
        return orig_run(self)

    def _patched_start(self, *args, **kwargs):
        started = time.monotonic()
        res = orig_start(self, *args, **kwargs)
        elapsed = time.monotonic() - started
        extra_wait = max(0.0, _WS_CONNECT_WAIT_SECONDS - elapsed)
        if extra_wait > 0:
            _wait_ws_handshake(self, max_wait=extra_wait)
        return res

    KernelWebSocketClient._run_websocket = _patched_run
    KernelWebSocketClient.start_channels = _patched_start
    KernelWebSocketClient._colab_panel_ws_patched = True


_configure_ws_keepalive()
_ANSI_RE = re.compile(r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\))")
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_WHITESPACE_RE = re.compile(r"\s+")


class Cancelled(Exception):
    pass


def _strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


def _redact(text, extra_secrets: tuple[str, ...] = ()) -> str:
    cleaned = "" if text is None else str(text)
    for secret in extra_secrets:
        if isinstance(secret, str) and len(secret) >= 8:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return colab_backend.redact_secrets(cleaned)


class _StreamLogForwarder:
    """Line-buffered stream forwarder that hides COLAB_RESULT/COLAB_HUD lines and redacts secrets."""

    def __init__(self, on_log, extra_secrets: tuple[str, ...] = (), on_hud=None):
        self._on_log = on_log
        self._on_hud = on_hud
        self._extra_secrets = extra_secrets
        self._buffers: dict[str, str] = {}
        self._skipping_result: dict[str, bool] = {}
        self.lines_seen: int = 0

    def _emit_line(self, stream_name: str, raw_line: str) -> None:
        if stream_name == "stdout" and (
            raw_line.startswith(_RESULT_LINE_PREFIXES) or raw_line.strip() == _HEARTBEAT_PREFIX
        ):
            return
        self.lines_seen += 1
        if stream_name == "stdout" and raw_line.startswith(_HUD_PREFIX):
            if self._on_hud is not None:
                raw_json = raw_line[len(_HUD_PREFIX) :].strip()
                try:
                    parsed = json.loads(raw_json)
                except ValueError:
                    return
                if isinstance(parsed, dict):
                    self._on_hud(parsed)
            return
        if self._on_log is None:
            return
        if "\r" in raw_line:
            segments = [seg for seg in raw_line.split("\r") if seg]
            raw_line = segments[-1] if segments else ""
        cleaned = _strip_ansi(raw_line).strip()
        if not cleaned:
            return
        self._on_log(_redact(cleaned, self._extra_secrets))

    def feed(self, output: dict) -> None:
        if (self._on_log is None and self._on_hud is None) or not isinstance(output, dict):
            return
        name = output.get("name")
        if output.get("output_type") not in (None, "stream") or name not in ("stdout", "stderr"):
            return
        chunk = output.get("text")
        if not isinstance(chunk, str) or not chunk:
            return
        chunk = chunk.replace("\r\n", "\n")

        if self._skipping_result.get(name):
            nl = chunk.find("\n")
            if nl == -1:
                return
            self._skipping_result[name] = False
            chunk = chunk[nl + 1 :]
            if not chunk:
                return

        buf = self._buffers.get(name, "") + chunk
        while True:
            if name == "stdout" and buf.startswith(_RESULT_LINE_PREFIXES):
                nl = buf.find("\n")
                if nl == -1:
                    self._buffers[name] = ""
                    self._skipping_result[name] = True
                    return
                buf = buf[nl + 1 :]
                continue
            nl = buf.find("\n")
            if nl == -1:
                break
            line = buf[:nl]
            buf = buf[nl + 1 :]
            self._emit_line(name, line)

        self._buffers[name] = buf

    def flush(self) -> None:
        if self._on_log is None and self._on_hud is None:
            return
        for name in list(self._buffers):
            rem = self._buffers.pop(name, "")
            if rem and not self._skipping_result.get(name):
                self._emit_line(name, rem)
            self._skipping_result[name] = False


def _extract_error_problem(
    error_item: dict,
    phase: str,
    *,
    code: str = "remote_execution_error",
    extra_secrets: tuple[str, ...] = (),
) -> colab_backend.Problem:
    raw_ename = error_item.get("ename") or "Error"
    ename = _redact(_strip_ansi(str(raw_ename)), extra_secrets).strip() or "Error"
    raw_evalue = error_item.get("evalue") or ""
    evalue = _redact(_strip_ansi(str(raw_evalue)), extra_secrets).strip()
    short_evalue = " ".join(evalue.splitlines())[:300]
    message = f"Colab {phase} · {ename}: {short_evalue}" if short_evalue else f"Colab {phase} · {ename}"

    raw_tb = error_item.get("traceback")
    if isinstance(raw_tb, list):
        tb_text = "\n".join(str(line) for line in raw_tb)
    elif isinstance(raw_tb, str):
        tb_text = raw_tb
    else:
        tb_text = ""
    cleaned_tb = _redact(_strip_ansi(tb_text), extra_secrets)
    tb_lines = [line for line in cleaned_tb.splitlines() if line.strip()][-25:]
    detail = "\n".join(tb_lines)[-4000:] if tb_lines else (f"{ename}: {evalue}".strip(": ") or None)
    return colab_backend.Problem(502, message, code=code, detail=detail)


def _raise_if_remote_error(
    outputs: list[dict],
    phase: str,
    *,
    code: str = "remote_execution_error",
    extra_secrets: tuple[str, ...] = (),
) -> None:
    for item in outputs or ():
        if isinstance(item, dict) and item.get("output_type") == "error":
            raise _extract_error_problem(item, phase, code=code, extra_secrets=extra_secrets)


def _parse_colab_result(outputs: list[dict], phase: str, extra_secrets: tuple[str, ...] = ()) -> dict:
    stdout = "".join(
        item.get("text", "")
        for item in outputs
        if isinstance(item, dict) and item.get("name") == "stdout" and isinstance(item.get("text"), str)
    )
    lines = stdout.splitlines()

    chunk_totals: dict[str, int] = {}
    chunk_parts: dict[str, dict[int, str]] = {}
    last_raw_json: str | None = None
    incomplete_chunk_error: str | None = None

    for line in lines:
        if line.startswith(_RESULT_PREFIX):
            last_raw_json = line[len(_RESULT_PREFIX) :]
            incomplete_chunk_error = None
        elif line.startswith(_RESULT_BEGIN_PREFIX):
            rest = line[len(_RESULT_BEGIN_PREFIX) :].strip().split()
            if len(rest) == 2 and rest[1].isdigit():
                cid = rest[0]
                chunk_totals[cid] = int(rest[1])
                chunk_parts[cid] = {}
        elif line.startswith(_RESULT_CHUNK_PREFIX):
            rest = line[len(_RESULT_CHUNK_PREFIX) :].split(" ", 2)
            if len(rest) == 3 and rest[1].isdigit():
                cid, idx_s, piece = rest
                if cid in chunk_parts:
                    chunk_parts[cid][int(idx_s)] = piece
        elif line.startswith(_RESULT_END_PREFIX):
            cid = line[len(_RESULT_END_PREFIX) :].strip()
            total = chunk_totals.get(cid)
            parts = chunk_parts.get(cid)
            if total is not None and parts is not None:
                if len(parts) == total and all(i in parts for i in range(total)):
                    last_raw_json = "".join(parts[i] for i in range(total))
                    incomplete_chunk_error = None
                else:
                    incomplete_chunk_error = f"chunked result {cid} incomplete ({len(parts)}/{total} chunks)"

    if last_raw_json is not None:
        try:
            parsed = json.loads(last_raw_json)
        except ValueError as exc:
            raise colab_backend.Problem(
                502,
                f"Colab {phase} 返回了无法解析的结果。",
                code="invalid_kernel_result",
                detail=_redact(last_raw_json[:500], extra_secrets),
            ) from exc
        if not isinstance(parsed, dict):
            raise colab_backend.Problem(
                502,
                f"Colab {phase} 返回的结果格式无效。",
                code="invalid_kernel_result",
                detail=_redact(last_raw_json[:500], extra_secrets),
            )
        return parsed

    if incomplete_chunk_error:
        raise colab_backend.Problem(
            502,
            f"Colab {phase} 分片结果传输不完整。",
            code="invalid_kernel_result",
            detail=incomplete_chunk_error,
        )

    tail_lines = [line for line in _strip_ansi(stdout).splitlines() if line.strip()][-15:]
    tail = _redact("\n".join(tail_lines)[-2000:], extra_secrets) or None
    raise colab_backend.Problem(
        502,
        f"Colab {phase} 未返回结构化结果。",
        code="missing_kernel_result",
        detail=tail,
    )


def _clean_basename(raw_name, index: int) -> str:
    base = str(raw_name or "").replace("\\", "/").rsplit("/", 1)[-1]
    cleaned = _UNSAFE_FILENAME_RE.sub("_", base).strip("._")
    if not cleaned:
        cleaned = f"file_{index}"
    if len(cleaned) > 100:
        stem, dot, ext = cleaned.rpartition(".")
        if dot and 0 < len(ext) <= 16:
            cleaned = f"{stem[: 100 - len(ext) - 1]}.{ext}"
        else:
            cleaned = cleaned[:100]
    return cleaned


def _sanitize_filename(raw_name, index: int) -> str:
    return f"{index:02d}_{_clean_basename(raw_name, index)}"


def _prepare_infer_script(runner: str, payload: dict, custom_infer_code: str) -> str:
    raw_files = payload.get("files")
    if raw_files is None or raw_files == []:
        return runners.build_infer_script(
            runner,
            payload=payload,
            staged_files=[],
            custom_infer_code=custom_infer_code,
        )
    if not isinstance(raw_files, list):
        raise ValueError("payload['files'] must be a list of file objects.")

    stage_dir = f"/tmp/panel-in-{uuid4().hex}"
    staged_files: list[dict] = []
    staging_entries: list[tuple[str, str]] = []
    for idx, item in enumerate(raw_files):
        if not isinstance(item, dict):
            raise ValueError(f"payload['files'][{idx}] must be a dict.")
        raw_b64 = item.get("base64")
        if not isinstance(raw_b64, str) or not raw_b64.strip():
            raise ValueError(f"payload['files'][{idx}] requires a non-empty base64 string.")
        cleaned_b64 = _WHITESPACE_RE.sub("", raw_b64)
        try:
            base64.b64decode(cleaned_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"payload['files'][{idx}] contains invalid base64 data.") from exc

        clean_name = _clean_basename(item.get("name"), idx)
        unique_name = f"{idx:02d}_{clean_name}"
        raw_mime = item.get("mime")
        mime = (
            raw_mime.strip()
            if isinstance(raw_mime, str) and raw_mime.strip()
            else (mimetypes.guess_type(clean_name)[0] or "application/octet-stream")
        )
        remote_path = posixpath.join(stage_dir, unique_name)
        staged_files.append({"name": clean_name, "staged_name": unique_name, "mime": mime, "path": remote_path})
        staging_entries.append((remote_path, cleaned_b64))

    infer_payload = {k: v for k, v in payload.items() if k != "files"}
    if any(f["mime"].startswith("image/") for f in staged_files):
        infer_payload.pop("image_base64", None)

    infer_script = runners.build_infer_script(
        runner,
        payload=infer_payload,
        staged_files=staged_files,
        custom_infer_code=custom_infer_code,
    )
    indented_infer = textwrap.indent(infer_script.rstrip(), "    ")
    return (
        f"_panel_stage_dir = {stage_dir!r}\n"
        "try:\n"
        "    def _panel_stage_inputs(_stage_dir):\n"
        "        import base64, os\n"
        "        os.makedirs(_stage_dir, exist_ok=True)\n"
        f"        for _path, _b64 in {staging_entries!r}:\n"
        "            with open(_path, 'wb') as _wf:\n"
        "                _wf.write(base64.b64decode(_b64))\n"
        "    _panel_stage_inputs(_panel_stage_dir)\n"
        "    del _panel_stage_inputs\n"
        f"{indented_infer}\n"
        "finally:\n"
        "    import shutil as _panel_shutil\n"
        "    globals().pop('_panel_stage_inputs', None)\n"
        "    _panel_shutil.rmtree(_panel_stage_dir, ignore_errors=True)\n"
        "    del _panel_shutil\n"
        "    del _panel_stage_dir\n"
    )


def _send_colab_reply(wsclient, deserialize_msg: dict, msg_id) -> None:
    """Answer an intercepted colab_request so the remote kernel stops waiting."""
    reply = wsclient.session.msg(
        "input_reply",
        {"value": {"type": "colab_reply", "colab_msg_id": msg_id}},
    )
    if isinstance(deserialize_msg, dict) and "header" in deserialize_msg:
        reply["parent_header"] = deserialize_msg["header"]
    wsclient.stdin_channel.send(reply)


def _kernel_execution_state(
    connection: dict | None,
    kernel_id: str | None,
    *,
    timeout: float = 5.0,
    extra_secrets: tuple[str, ...] = (),
) -> str | None:
    if not kernel_id or not isinstance(connection, dict):
        return None
    base_url = str(connection.get("url") or "").strip().rstrip("/")
    token = str(connection.get("token") or "").strip()
    if not base_url.startswith(("http://", "https://")):
        return None
    headers = {"X-Colab-Client-Agent": "colab-cli"}
    if token:
        headers["X-Colab-Runtime-Proxy-Token"] = token
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.get(f"{base_url}/api/kernels/{kernel_id}", headers=headers, timeout=timeout)
        if resp.ok:
            data = resp.json()
            if isinstance(data, dict) and isinstance(data.get("execution_state"), str):
                return data["execution_state"]
    except Exception as exc:
        logger.debug("Kernel status check skipped: %s", _redact(exc, extra_secrets))
    return None


def _loc(locale: str | None, en_text: str, zh_text: str) -> str:
    return zh_text if str(locale or "en").strip().lower().startswith("zh") else en_text


def _ensure_kernel_idle(
    connection: dict | None,
    kernel_id: str | None,
    *,
    cancel_event=None,
    on_log=None,
    extra_secrets: tuple[str, ...] = (),
    max_wait: float = 12.0,
    locale: str = "en",
) -> None:
    """If a reused Colab kernel is still busy from a cancelled run, interrupt and wait for idle."""
    state = _kernel_execution_state(connection, kernel_id, timeout=4.0, extra_secrets=extra_secrets)
    if state != "busy":
        return
    if on_log is not None:
        on_log(
            _loc(
                locale,
                "Detected leftover task on remote GPU kernel; sending interrupt signal…",
                "检测到远端 GPU 内核仍有残留任务，正在发送中断信号…",
            )
        )
    interrupt_kernel(connection, kernel_id, allow_http=True, timeout=8.0, extra_secrets=extra_secrets)
    deadline = time.monotonic() + max_wait
    re_sent = False
    while time.monotonic() < deadline:
        if _sleep_cancelable(1.0, cancel_event):
            raise Cancelled()
        cur = _kernel_execution_state(connection, kernel_id, timeout=4.0, extra_secrets=extra_secrets)
        if cur != "busy":
            return
        if not re_sent and (deadline - time.monotonic()) < (max_wait / 2.0):
            re_sent = True
            interrupt_kernel(connection, kernel_id, allow_http=True, timeout=8.0, extra_secrets=extra_secrets)


def interrupt_kernel(
    connection: dict | None,
    kernel_id: str | None,
    *,
    rt=None,
    allow_http: bool = True,
    timeout: float = 8.0,
    extra_secrets: tuple[str, ...] = (),
) -> bool:
    """Send a Jupyter SIGINT interrupt to the remote Colab kernel so GPU work stops immediately."""
    manager = getattr(getattr(rt, "_kernel_client", None), "_manager", None)
    if manager is not None and callable(getattr(manager, "interrupt_kernel", None)):
        try:
            manager.interrupt_kernel(timeout=timeout)
            return True
        except Exception as exc:
            logger.debug("Kernel manager interrupt failed: %s", _redact(exc, extra_secrets))

    if not allow_http or not isinstance(connection, dict):
        return False
    kid = kernel_id or getattr(rt, "kernel_id", None)
    base_url = str(connection.get("url") or "").strip().rstrip("/")
    token = str(connection.get("token") or "").strip()
    if not kid or not base_url.startswith(("http://", "https://")):
        return False
    headers = {"X-Colab-Client-Agent": "colab-cli"}
    if token:
        headers["X-Colab-Runtime-Proxy-Token"] = token
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.post(
            f"{base_url}/api/kernels/{kid}/interrupt",
            headers=headers,
            timeout=timeout,
        )
        return 200 <= resp.status_code < 300
    except Exception as exc:
        logger.debug("HTTP kernel interrupt failed: %s", _redact(exc, extra_secrets))
        return False


def restart_kernel(
    connection: dict | None,
    kernel_id: str | None,
    *,
    timeout: float = 20.0,
    extra_secrets: tuple[str, ...] = (),
) -> tuple[bool, str | None]:
    """Restart the remote Colab Jupyter kernel to release GPU VRAM and Python state without dropping the VM.

    Returns (restarted_in_place, next_kernel_id). When restart fails, best-effort deletes the old kernel
    and returns (False, None) so the caller creates a clean kernel on the same Colab VM.
    """
    if not isinstance(connection, dict):
        return False, None
    kid = str(kernel_id or "").strip()
    base_url = str(connection.get("url") or "").strip().rstrip("/")
    token = str(connection.get("token") or "").strip()
    if not kid or not base_url.startswith(("http://", "https://")):
        return False, None
    headers = {"X-Colab-Client-Agent": "colab-cli"}
    if token:
        headers["X-Colab-Runtime-Proxy-Token"] = token
        headers["Authorization"] = f"Bearer {token}"

    try:
        resp = requests.post(
            f"{base_url}/api/kernels/{kid}/restart",
            headers=headers,
            timeout=min(timeout, 15.0),
        )
        if 200 <= resp.status_code < 300:
            deadline = time.monotonic() + max(2.0, float(timeout))
            while time.monotonic() < deadline:
                try:
                    st_resp = requests.get(
                        f"{base_url}/api/kernels/{kid}",
                        headers=headers,
                        timeout=5.0,
                    )
                    if 200 <= st_resp.status_code < 300:
                        state = str((st_resp.json() or {}).get("execution_state") or "").lower()
                        if state == "idle":
                            return True, kid
                    elif st_resp.status_code == 404:
                        return False, None
                except Exception:
                    pass
                time.sleep(0.4)
            return True, kid
    except Exception as exc:
        logger.debug("HTTP kernel restart failed: %s", _redact(exc, extra_secrets))

    # Fallback: delete old kernel so the next step creates a clean kernel on the same VM.
    try:
        requests.delete(f"{base_url}/api/kernels/{kid}", headers=headers, timeout=8.0)
    except Exception as exc:
        logger.debug("HTTP kernel delete fallback failed: %s", _redact(exc, extra_secrets))
    return False, None


def _inject_kernel_secret(
    rt,
    var_name: str,
    prompt_label: str,
    secret_value: str,
    *,
    timeout: float = 30.0,
    connection: dict | None = None,
    kernel_id: str | None = None,
    allow_http_interrupt: bool = False,
    extra_secrets: tuple[str, ...] = (),
):
    """Deliver a secret into kernel memory via Jupyter stdin without embedding it in code.

    jupyter_kernel_client.execute_interactive expects stdin_hook(msg) to call ws.input(val)
    directly rather than using its return value, while test fakes inspect the return value.
    If execution fails or drops mid-stdin, immediately interrupt the kernel so getpass()
    never leaves the remote kernel deadlocked waiting on stdin.
    """
    def _send_secret(_msg):
        manager = getattr(getattr(rt, "_kernel_client", None), "_manager", None)
        ws = getattr(manager, "client", None)
        if ws is not None and callable(getattr(ws, "input", None)):
            ws.input(secret_value)
        return secret_value

    try:
        return rt.execute_code(
            f"from getpass import getpass\n{var_name} = getpass({prompt_label!r})",
            allow_stdin=True,
            stdin_hook=_send_secret,
            timeout=timeout,
        )
    except Exception:
        interrupt_kernel(
            connection,
            getattr(rt, "kernel_id", None) or kernel_id,
            rt=rt,
            allow_http=allow_http_interrupt,
            timeout=6.0,
            extra_secrets=extra_secrets,
        )
        raise


def _build_mount_drive_script(subdirs: dict[str, str]) -> str:
    return (
        "def _panel_mount_drive():\n"
        "    import json, os\n"
        f"    subdirs = {subdirs!r}\n"
        "    already = os.path.ismount('/content/drive') or os.path.isdir('/content/drive/MyDrive')\n"
        "    if not already:\n"
        "        from google.colab import drive\n"
        "        drive.mount('/content/drive', timeout_ms=600000)\n"
        "        if not (os.path.ismount('/content/drive') or os.path.isdir('/content/drive/MyDrive')):\n"
        "            raise RuntimeError('Google Drive 挂载完成后未发现 /content/drive/MyDrive。')\n"
        "    for d in subdirs.values():\n"
        "        os.makedirs(d, exist_ok=True)\n"
        "    print(\n"
        "        'COLAB_RESULT '\n"
        "        + json.dumps(\n"
        "            {\n"
        "                'mounted': True,\n"
        "                'reused': bool(already),\n"
        "                'mode': 'fuse',\n"
        "                'cache_dir': subdirs['root'],\n"
        "                'subdirs': subdirs,\n"
        "            },\n"
        "            ensure_ascii=False,\n"
        "        )\n"
        "    )\n"
        "\n"
        "_panel_mount_drive()\n"
        "del _panel_mount_drive\n"
    )


def _build_drive_api_setup_script(
    drive_segments: list[str],
    local_subdirs: dict[str, str],
    drive_cache_dir: str,
    *,
    locale: str = "en",
) -> str:
    is_zh = str(locale or "en").strip().lower().startswith("zh")
    return (
        "def _panel_setup_drive_api():\n"
        "    import json, os, time\n"
        "    import requests\n"
        f"    is_zh = {is_zh!r}\n"
        f"    segments = {drive_segments!r}\n"
        f"    local_subdirs = {local_subdirs!r}\n"
        f"    drive_cache_dir = {drive_cache_dir!r}\n"
        "    raw_auth = globals().pop('_drive_api_auth_json', '')\n"
        "    try:\n"
        "        auth_info = json.loads(raw_auth) if raw_auth else {}\n"
        "    except Exception:\n"
        "        auth_info = {}\n"
        "    token = auth_info.get('access_token') or ''\n"
        "    quota_project = auth_info.get('quota_project') or ''\n"
        "    if not token:\n"
        "        raise RuntimeError('缺少 Google Drive API 访问令牌。')\n"
        "    try:\n"
        "        meta_path = os.path.join(local_subdirs['root'], '.drive_api_meta.json')\n"
        "        already = os.path.isfile(meta_path)\n"
        "        for d in local_subdirs.values():\n"
        "            os.makedirs(d, exist_ok=True)\n"
        "        # Optional compatibility symlink if /content exists and FUSE is not mounted\n"
        "        try:\n"
        "            if os.path.isdir('/content') and not os.path.ismount('/content/drive'):\n"
        "                parent_dir = os.path.dirname(drive_cache_dir)\n"
        "                os.makedirs(parent_dir, exist_ok=True)\n"
        "                if not os.path.lexists(drive_cache_dir):\n"
        "                    os.symlink(local_subdirs['root'], drive_cache_dir)\n"
        "        except OSError:\n"
        "            pass\n"
        "        headers = {'Authorization': 'Bearer ' + token}\n"
        "        if quota_project:\n"
        "            headers['X-Goog-User-Project'] = quota_project\n"
        "        sess = requests.Session()\n"
        "        sess.headers.update(headers)\n"
        "        files_url = 'https://www.googleapis.com/drive/v3/files'\n"
        "        folder_mime = 'application/vnd.google-apps.folder'\n"
        "        def _esc(val):\n"
        "            return str(val).replace('\\\\', '\\\\\\\\').replace(\"'\", \"\\\\'\")\n"
        "        def _req(method, url, **kw):\n"
        "            last = None\n"
        "            for attempt in range(4):\n"
        "                try:\n"
        "                    r = sess.request(method, url, timeout=(10, 30), **kw)\n"
        "                    if r.status_code in (429, 500, 502, 503, 504) and attempt < 3:\n"
        "                        time.sleep(0.5 * (2 ** attempt))\n"
        "                        continue\n"
        "                    return r\n"
        "                except requests.RequestException as exc:\n"
        "                    last = exc\n"
        "                    if attempt < 3:\n"
        "                        time.sleep(0.5 * (2 ** attempt))\n"
        "                        continue\n"
        "                    raise\n"
        "            raise last\n"
        "        def _ensure_folder(parent_id, name):\n"
        "            q = f\"'{_esc(parent_id)}' in parents and trashed = false and name = '{_esc(name)}' and mimeType = '{folder_mime}'\"\n"
        "            r = _req('GET', files_url, params={'q': q, 'spaces': 'drive', 'fields': 'files(id,name)', 'pageSize': 10})\n"
        "            if not r.ok:\n"
        "                raise RuntimeError(f'Google Drive API 查询目录失败（HTTP {r.status_code}）：{r.text[:240]}')\n"
        "            items = (r.json().get('files') or [])\n"
        "            if items:\n"
        "                return items[0]['id']\n"
        "            cr = _req('POST', files_url, params={'fields': 'id,name'}, json={'name': name, 'mimeType': folder_mime, 'parents': [parent_id]})\n"
        "            if not cr.ok:\n"
        "                raise RuntimeError(f'Google Drive API 创建目录失败（HTTP {cr.status_code}）：{cr.text[:240]}')\n"
        "            return cr.json()['id']\n"
        "        cur = 'root'\n"
        "        for seg in segments:\n"
        "            cur = _ensure_folder(cur, seg)\n"
        "        hf_cache_id = _ensure_folder(cur, 'hf-cache')\n"
        "        ultralytics_id = _ensure_folder(cur, 'ultralytics')\n"
        "        outputs_id = _ensure_folder(cur, 'outputs')\n"
        "        # List cached model repos in hf-cache\n"
        "        q_repos = f\"'{_esc(hf_cache_id)}' in parents and trashed = false and mimeType = '{folder_mime}'\"\n"
        "        rr = _req('GET', files_url, params={'q': q_repos, 'spaces': 'drive', 'fields': 'files(id,name)', 'pageSize': 100})\n"
        "        cached_repos = []\n"
        "        if rr.ok:\n"
        "            for f in (rr.json().get('files') or []):\n"
        "                n = f.get('name') or ''\n"
        "                if n.startswith('models--'):\n"
        "                    cached_repos.append(n[len('models--'):].replace('--', '/'))\n"
        "        meta = {\n"
        "            'mode': 'drive_api',\n"
        "            'drive_root_id': cur,\n"
        "            'hf_cache_folder_id': hf_cache_id,\n"
        "            'ultralytics_folder_id': ultralytics_id,\n"
        "            'outputs_folder_id': outputs_id,\n"
        "            'local_subdirs': local_subdirs,\n"
        "            'drive_cache_dir': drive_cache_dir,\n"
        "        }\n"
        "        with open(meta_path, 'w', encoding='utf-8') as mf:\n"
        "            json.dump(meta, mf, ensure_ascii=False)\n"
        "        if cached_repos:\n"
        "            if is_zh:\n"
        "                print(f\"[drive-api] 已直连 Google Drive 缓存（免浏览器授权），已有模型：{'、'.join(sorted(cached_repos)[:8])}\", flush=True)\n"
        "            else:\n"
        "                print(f\"[drive-api] Connected to Google Drive cache (zero OAuth), cached models: {', '.join(sorted(cached_repos)[:8])}\", flush=True)\n"
        "        else:\n"
        "            if is_zh:\n"
        "                print('[drive-api] 已直连 Google Drive 缓存（免浏览器授权），尚无模型缓存，将按需从远端下载并同步到 Drive', flush=True)\n"
        "            else:\n"
        "                print('[drive-api] Connected to Google Drive cache (zero OAuth), no cached models yet; will download and sync to Drive', flush=True)\n"
        "        print(\n"
        "            'COLAB_RESULT '\n"
        "            + json.dumps(\n"
        "                {\n"
        "                    'mounted': True,\n"
        "                    'reused': bool(already),\n"
        "                    'mode': 'drive_api',\n"
        "                    'cache_dir': local_subdirs['root'],\n"
        "                    'subdirs': local_subdirs,\n"
        "                    'drive_root_id': cur,\n"
        "                    'hf_cache_folder_id': hf_cache_id,\n"
        "                    'ultralytics_folder_id': ultralytics_id,\n"
        "                    'outputs_folder_id': outputs_id,\n"
        "                },\n"
        "                ensure_ascii=False,\n"
        "            )\n"
        "        )\n"
        "    finally:\n"
        "        token = None\n"
        "        auth_info = None\n"
        "        raw_auth = None\n"
        "        globals().pop('_drive_api_auth_json', None)\n"
        "\n"
        "_panel_setup_drive_api()\n"
        "del _panel_setup_drive_api\n"
    )


def _is_cancelled(cancel_event) -> bool:
    return cancel_event is not None and cancel_event.is_set()


@contextmanager
def _managed_runtime(
    connection,
    *,
    kernel_id,
    cancel_event,
    runtime_factory,
    extra_secrets: tuple[str, ...] = (),
    on_cancel_interrupt=None,
):
    if _is_cancelled(cancel_event):
        raise Cancelled()

    rt = runtime_factory(connection["url"], connection["token"], kernel_id=kernel_id)
    stop_lock = threading.Lock()
    stopped = False
    interrupted = False

    def interrupt_once() -> None:
        nonlocal interrupted
        with stop_lock:
            if interrupted:
                return
            interrupted = True
        kid = getattr(rt, "kernel_id", None) or kernel_id
        sent = interrupt_kernel(
            connection,
            kid,
            rt=rt,
            allow_http=(runtime_factory is ColabRuntime),
            timeout=8.0,
            extra_secrets=extra_secrets,
        )
        if sent and callable(on_cancel_interrupt):
            try:
                on_cancel_interrupt()
            except Exception:
                pass

    def stop_once() -> None:
        nonlocal stopped
        manager = getattr(getattr(rt, "_kernel_client", None), "_manager", None)
        ws = getattr(manager, "client", None)
        if ws is not None:
            # Wake jupyter_kernel_client.wsclient.execute_interactive() immediately:
            # ColabRuntime.stop() closes the socket without clearing connection_ready
            # or signaling _message_received, which otherwise leaves mount_drive
            # blocked until its 180s timeout expires.
            ready = getattr(ws, "connection_ready", None)
            if ready is not None and hasattr(ready, "clear"):
                ready.clear()
            received = getattr(ws, "_message_received", None)
            if received is not None and hasattr(received, "set"):
                received.set()
            conn_thread = getattr(ws, "connection_thread", None)
            if conn_thread is not None and threading.current_thread() is conn_thread:
                # Never call rt.stop() from inside ws.connection_thread (e.g., drivefs_hook),
                # because stop_channels() calls connection_thread.join() and raises
                # RuntimeError("cannot join current thread"). Close the socket here and let
                # _managed_runtime's finally block call rt.stop() on the worker thread.
                try:
                    ks = getattr(ws, "kernel_socket", None)
                    if ks is not None:
                        ks.close()
                except Exception as exc:
                    logger.debug("Error closing kernel socket from hook thread: %s", _redact(exc, extra_secrets))
                return
        with stop_lock:
            if stopped:
                return
            stopped = True
        try:
            rt.stop()
        except Exception as exc:
            logger.debug("Error stopping ColabRuntime: %s", _redact(exc, extra_secrets))

    done_event = threading.Event()
    watcher: threading.Thread | None = None
    if cancel_event is not None:

        def _watch_cancel() -> None:
            while not done_event.is_set():
                if cancel_event.wait(0.05):
                    if not done_event.is_set():
                        interrupt_once()
                        stop_once()
                    return

        watcher = threading.Thread(target=_watch_cancel, name="kernel-cancel-watcher", daemon=True)
        watcher.start()

    try:
        yield rt, stop_once
    finally:
        done_event.set()
        if _is_cancelled(cancel_event):
            interrupt_once()
        stop_once()
        if watcher is not None:
            watcher.join(timeout=0.5)


def mount_drive(
    connection,
    *,
    kernel_id,
    drive_cache_dir,
    session,
    cancel_event,
    on_log=None,
    on_drive_auth=None,
    drive_api_auth=None,
    runtime_factory=None,
    drive_propagator=None,
    timeout=180.0,
    auth_wait_timeout=300.0,
    auth_poll_interval=2.5,
    locale="en",
) -> tuple[str | None, dict]:
    runtime_factory = ColabRuntime if runtime_factory is None else runtime_factory
    drive_propagator = colab_backend.propagate_drive_credentials if drive_propagator is None else drive_propagator
    if on_drive_auth is not None and auth_wait_timeout > 0 and not drive_api_auth:
        timeout = max(float(timeout), float(auth_wait_timeout) + 90.0)
    try:
        subdirs = runners.drive_cache_subdirs(drive_cache_dir)
    except ValueError as exc:
        raise colab_backend.Problem(400, str(exc), code="invalid_drive_cache_dir") from exc

    drive_token = (
        drive_api_auth.get("access_token")
        if isinstance(drive_api_auth, dict) and isinstance(drive_api_auth.get("access_token"), str)
        else None
    )
    extra_secrets = tuple(s for s in (connection.get("token"), drive_token) if isinstance(s, str) and s)

    def _log(msg: str) -> None:
        if on_log is not None:
            on_log(_redact(msg, extra_secrets))

    if drive_token:
        _log(
            _loc(
                locale,
                "Connecting to Google Drive API cache (no browser auth needed)…",
                "正在直连 Google Drive API 缓存（免浏览器授权）…",
            )
        )
        drive_segments = runners.drive_folder_segments(drive_cache_dir)
        local_subdirs = runners.local_drive_cache_subdirs(drive_cache_dir)
        api_script = _build_drive_api_setup_script(drive_segments, local_subdirs, subdirs["root"], locale=locale)
        auth_json = json.dumps(
            {
                "access_token": drive_token,
                "quota_project": drive_api_auth.get("quota_project") or "",
            }
        )
        max_attempts = 3
        for attempt in range(max_attempts):
            forwarder = _StreamLogForwarder(on_log, extra_secrets)
            received_any = False

            def _feed_api(item):
                nonlocal received_any
                received_any = True
                forwarder.feed(item)

            with _managed_runtime(
                connection,
                kernel_id=kernel_id,
                cancel_event=cancel_event,
                runtime_factory=runtime_factory,
                extra_secrets=extra_secrets,
            ) as (rt, _stop_once):
                try:
                    auth_outputs = _inject_kernel_secret(
                        rt,
                        "_drive_api_auth_json",
                        "Drive API auth",
                        auth_json,
                        timeout=30,
                        connection=connection,
                        kernel_id=kernel_id,
                        allow_http_interrupt=(runtime_factory is ColabRuntime),
                        extra_secrets=extra_secrets,
                    )
                    if _is_cancelled(cancel_event):
                        raise Cancelled()
                    _raise_if_remote_error(
                        auth_outputs,
                        "mount_drive",
                        code="drive_mount_failed",
                        extra_secrets=extra_secrets,
                    )
                    outputs = rt.execute_code(api_script, output_hook=_feed_api, timeout=min(float(timeout), 120.0))
                except Cancelled:
                    raise
                except colab_backend.Problem:
                    raise
                except TimeoutError as exc:
                    forwarder.flush()
                    if _is_cancelled(cancel_event):
                        raise Cancelled() from exc
                    raise colab_backend.Problem(
                        504,
                        "Google Drive API 直连初始化超时。",
                        code="phase_timeout",
                        detail=_redact(str(exc), extra_secrets),
                    ) from exc
                except Exception as exc:
                    forwarder.flush()
                    if _is_cancelled(cancel_event):
                        raise Cancelled() from exc
                    if not received_any and attempt + 1 < max_attempts and _is_retryable_ws_connect_error(exc):
                        _log(
                            _loc(
                                locale,
                                f"Colab mount_drive kernel WebSocket blip ({type(exc).__name__}); reconnecting ({attempt + 1}/{max_attempts - 1})…",
                                f"Colab mount_drive 内核 WebSocket 连接抖动（{type(exc).__name__}），正在自动重连（第 {attempt + 1}/{max_attempts - 1} 次）…",
                            )
                        )
                        if _sleep_cancelable(1.5, cancel_event):
                            raise Cancelled() from exc
                        continue
                    raise colab_backend.Problem(
                        502,
                        f"Colab mount_drive 远端通信失败：{type(exc).__name__}",
                        code="kernel_transport_error",
                        detail=_redact(str(exc), extra_secrets),
                    ) from exc

                forwarder.flush()
                if _is_cancelled(cancel_event):
                    raise Cancelled()
                _raise_if_remote_error(outputs, "mount_drive", code="drive_mount_failed", extra_secrets=extra_secrets)
                result = _parse_colab_result(outputs, "mount_drive", extra_secrets)
                return rt.kernel_id, result
        raise colab_backend.Problem(502, "Colab mount_drive 多次重连仍失败。", code="kernel_transport_error")

    def _notify_drive_auth(url: str | None) -> None:
        if on_drive_auth is not None:
            try:
                on_drive_auth(url)
            except Exception as cb_exc:
                logger.debug("on_drive_auth callback failed: %s", _redact(cb_exc, extra_secrets))

    script = _build_mount_drive_script(subdirs)
    max_attempts = 3
    active_kernel_id = kernel_id
    for attempt in range(max_attempts):
        auth_needed: str | None = None
        hook_error: Exception | None = None
        authorized_in_hook = False
        reply_failed = False
        hook_triggered = False
        forwarder = _StreamLogForwarder(on_log, extra_secrets)
        with _managed_runtime(
            connection,
            kernel_id=active_kernel_id,
            cancel_event=cancel_event,
            runtime_factory=runtime_factory,
            extra_secrets=extra_secrets,
        ) as (rt, stop_once):

            def drivefs_hook(deserialize_msg, wsclient):
                nonlocal auth_needed, hook_error, authorized_in_hook, reply_failed, hook_triggered
                if not isinstance(deserialize_msg, dict):
                    return False
                content = deserialize_msg.get("content")
                req = content.get("request") if isinstance(content, dict) else None
                if not isinstance(req, dict) or req.get("authType") != "dfs_ephemeral":
                    return False

                hook_triggered = True
                metadata = deserialize_msg.get("metadata")
                msg_id = metadata.get("colab_msg_id") if isinstance(metadata, dict) else None
                _log(_loc(locale, "Propagating Google Drive credentials to Colab VM…", "正在向 Colab VM 传递 Google Drive 挂载凭据..."))
                should_stop = False
                try:
                    endpoint = connection.get("endpoint")
                    if not endpoint:
                        hook_error = colab_backend.Problem(
                            400,
                            "缺少 Colab 运行时 endpoint，无法传递 Google Drive 凭据。",
                            code="drive_mount_failed",
                        )
                        should_stop = True
                    else:
                        outcome = drive_propagator(session, endpoint)
                        if isinstance(outcome, dict) and outcome.get("authorized") is True:
                            authorized_in_hook = True
                            _log(_loc(locale, "Google Drive credentials propagated; finishing mount…", "Google Drive 凭据传递成功，正在完成挂载..."))
                        elif (
                            isinstance(outcome, dict)
                            and outcome.get("authorized") is False
                            and isinstance(outcome.get("auth_url"), str)
                            and outcome["auth_url"]
                        ):
                            latest_url = outcome["auth_url"]
                            if on_drive_auth is not None and auth_wait_timeout > 0:
                                _notify_drive_auth(latest_url)
                                _log(
                                    _loc(
                                        locale,
                                        "Complete Google Drive authorization in your browser; mounting will resume automatically…",
                                        "请在浏览器完成 Google Drive 授权，授权后系统会自动继续挂载…",
                                    )
                                )
                                deadline = time.monotonic() + float(auth_wait_timeout)
                                poll_step = max(0.05, float(auth_poll_interval))
                                authorized_after_wait = False
                                while time.monotonic() < deadline:
                                    wait_end = min(deadline, time.monotonic() + poll_step)
                                    while time.monotonic() < wait_end:
                                        if _is_cancelled(cancel_event):
                                            break
                                        time.sleep(min(0.15, max(0.01, wait_end - time.monotonic())))
                                    if _is_cancelled(cancel_event):
                                        should_stop = True
                                        break
                                    try:
                                        sig = inspect.signature(drive_propagator)
                                        supports_fetch_flag = "fetch_auth_url" in sig.parameters or any(
                                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                                        )
                                    except (TypeError, ValueError):
                                        supports_fetch_flag = False
                                    try:
                                        retry_out = (
                                            drive_propagator(session, endpoint, fetch_auth_url=False)
                                            if supports_fetch_flag
                                            else drive_propagator(session, endpoint)
                                        )
                                    except colab_backend.Problem as retry_exc:
                                        if retry_exc.status >= 500 or retry_exc.code == "network_error":
                                            continue
                                        hook_error = retry_exc
                                        should_stop = True
                                        break
                                    except (ConnectionError, TimeoutError, OSError):
                                        continue
                                    if isinstance(retry_out, dict) and retry_out.get("authorized") is True:
                                        authorized_after_wait = True
                                        authorized_in_hook = True
                                        _notify_drive_auth(None)
                                        _log(_loc(locale, "Google Drive authorization completed; finishing mount…", "Google Drive 授权已完成，正在完成挂载..."))
                                        break
                                    if (
                                        isinstance(retry_out, dict)
                                        and isinstance(retry_out.get("auth_url"), str)
                                        and retry_out["auth_url"]
                                    ):
                                        latest_url = retry_out["auth_url"]
                                if not authorized_after_wait and not should_stop:
                                    _notify_drive_auth(None)
                                    auth_needed = latest_url
                                    _log(_loc(locale, "Timed out waiting for Google Drive authorization.", "等待 Google Drive 授权超时。"))
                                    should_stop = True
                                elif should_stop:
                                    _notify_drive_auth(None)
                            else:
                                auth_needed = latest_url
                                _log(_loc(locale, "Google Drive authorization required on first use.", "首次使用 Google Drive 缓存需要授权访问权限。"))
                                should_stop = True
                        else:
                            hook_error = colab_backend.Problem(
                                502,
                                "Google Drive 凭据传播返回了异常结果。",
                                code="drive_mount_failed",
                                detail=_redact(repr(outcome)[:300], extra_secrets),
                            )
                            should_stop = True
                except Exception as exc:
                    hook_error = exc
                    should_stop = True
                finally:
                    try:
                        _send_colab_reply(wsclient, deserialize_msg, msg_id)
                    except Exception as reply_exc:
                        reply_failed = True
                        logger.warning("Failed to send colab_reply for Drive mount: %s", _redact(reply_exc, extra_secrets))
                        if authorized_in_hook:
                            should_stop = True
                    if should_stop:
                        stop_once()
                return True

            rt.colab_request_hook = drivefs_hook
            outputs: list[dict] = []
            exec_exc: Exception | None = None
            try:
                outputs = rt.execute_code(
                    script,
                    allow_stdin=True,
                    stdin_hook=lambda _prompt: "",
                    timeout=timeout,
                )
            except Exception as exc:
                exec_exc = exc

            for item in outputs or ():
                forwarder.feed(item)
            forwarder.flush()

            if _is_cancelled(cancel_event):
                raise Cancelled()
            if auth_needed:
                raise colab_backend.Problem(
                    428,
                    "首次使用 Google Drive 缓存需要授权 Drive 访问权限。请点击下方链接完成授权后重试。",
                    code="drive_auth_required",
                    detail={"auth_url": auth_needed},
                )
            if hook_error is not None:
                if isinstance(hook_error, colab_backend.Problem):
                    raise hook_error
                raise colab_backend.Problem(
                    502,
                    f"Google Drive 凭据传播失败：{type(hook_error).__name__}",
                    code="drive_mount_failed",
                    detail=_redact(str(hook_error), extra_secrets),
                ) from hook_error

            ws_dropped_after_auth = bool(
                authorized_in_hook and (reply_failed or (exec_exc is not None and _is_retryable_ws_connect_error(exec_exc)))
            )
            ws_dropped_before_work = bool(
                not hook_triggered and not outputs and exec_exc is not None and _is_retryable_ws_connect_error(exec_exc)
            )
            if (ws_dropped_after_auth or ws_dropped_before_work) and attempt + 1 < max_attempts:
                if ws_dropped_after_auth:
                    _log(
                        _loc(
                            locale,
                            "Google Drive authorized; kernel socket disconnected, reconnecting to finish mount…",
                            "Google Drive 授权已完成，检测到内核连接已断开，正在自动重连完成挂载…",
                        )
                    )
                    active_kernel_id = None
                else:
                    _log(
                        _loc(
                            locale,
                            f"Colab mount_drive kernel WebSocket blip ({type(exec_exc).__name__}); reconnecting ({attempt + 1}/{max_attempts - 1})…",
                            f"Colab mount_drive 内核 WebSocket 连接抖动（{type(exec_exc).__name__}），正在自动重连（第 {attempt + 1}/{max_attempts - 1} 次）…",
                        )
                    )
                if _sleep_cancelable(1.5, cancel_event):
                    raise Cancelled()
                continue

            if exec_exc is not None:
                if isinstance(exec_exc, TimeoutError):
                    raise colab_backend.Problem(
                        504,
                        "Colab mount_drive 阶段执行超时。",
                        code="phase_timeout",
                        detail=_redact(str(exec_exc), extra_secrets),
                    ) from exec_exc
                raise colab_backend.Problem(
                    502,
                    f"Colab mount_drive 远端通信失败：{type(exec_exc).__name__}",
                    code="kernel_transport_error",
                    detail=_redact(str(exec_exc), extra_secrets),
                ) from exec_exc

            _raise_if_remote_error(
                outputs,
                "mount_drive",
                code="drive_mount_failed",
                extra_secrets=extra_secrets,
            )
            result = _parse_colab_result(outputs, "mount_drive", extra_secrets)
            return rt.kernel_id, result
    raise colab_backend.Problem(502, "Colab mount_drive 多次重连仍失败。", code="kernel_transport_error")


def _is_retryable_ws_connect_error(exc: Exception) -> bool:
    if isinstance(exc, (ConnectionError, OSError)):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "connection was lost" in msg or "websocket" in msg or "connection" in msg
    name = type(exc).__name__.lower()
    return "websocket" in name or "connection" in name


def _sleep_cancelable(seconds: float, cancel_event) -> bool:
    deadline = time.monotonic() + max(0.0, float(seconds))
    while time.monotonic() < deadline:
        if _is_cancelled(cancel_event):
            return True
        time.sleep(min(0.1, max(0.01, deadline - time.monotonic())))
    return _is_cancelled(cancel_event)


class _ArtifactHttpUnavailable(Exception):
    """Raised when Colab Jupyter /files/ endpoint returns 403/404 so caller falls back to inline WebSocket."""


def _read_bounded_stream(
    resp,
    *,
    max_bytes: int,
    cancel_event=None,
    stop_check=None,
    chunk_size: int = _HTTP_ARTIFACT_CHUNK_BYTES,
) -> bytes | None:
    buf = bytearray()
    for chunk in resp.iter_content(chunk_size=chunk_size):
        if _is_cancelled(cancel_event):
            raise Cancelled()
        if stop_check is not None and stop_check():
            return None
        if not chunk:
            continue
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise colab_backend.Problem(
                502,
                f"产物大小超过 {max_bytes // (1024 * 1024)} MiB 限制。",
                code="artifact_too_large",
            )
    return bytes(buf)


def _download_remote_artifact_parallel(
    url: str,
    headers: dict[str, str],
    *,
    expected_size: int,
    max_bytes: int = _DEFAULT_MAX_ARTIFACT_BYTES,
    cancel_event=None,
    extra_secrets: tuple[str, ...] = (),
    http_session=None,
    on_progress=None,
    max_workers: int = _HTTP_RANGE_MAX_WORKERS,
    part_bytes: int | None = None,
    part_timeout: tuple[float, float] = _HTTP_RANGE_PART_TIMEOUT,
    hedge_after: float = _HTTP_RANGE_HEDGE_AFTER_SECONDS,
) -> tuple[bytes, int] | None:
    """Download an artifact using parallel multi-TCP HTTP Range requests with straggler hedging.

    Returns ``(data, worker_count)`` on success, or ``None`` if the remote endpoint ignores
    ``Range`` headers (HTTP 200) so the caller can fall back cleanly to single-stream download.
    """
    if expected_size > max_bytes:
        raise colab_backend.Problem(
            502,
            f"产物大小超过 {max_bytes // (1024 * 1024)} MiB 限制。",
            code="artifact_too_large",
        )
    if part_bytes is None:
        part_bytes = (
            _HTTP_RANGE_SMALL_PART_BYTES
            if expected_size <= 8 * 1024 * 1024
            else _HTTP_RANGE_LARGE_PART_BYTES
        )
    part_bytes = max(16 * 1024, int(part_bytes))
    ranges = [
        (off, min(expected_size - 1, off + part_bytes - 1))
        for off in range(0, expected_size, part_bytes)
    ]
    num_parts = len(ranges)
    if num_parts <= 1:
        return None
    workers = min(max(1, int(max_workers)), num_parts)

    lock = threading.Lock()
    pending: deque[int] = deque(range(num_parts))
    in_flight: dict[int, float] = {}
    hedged: set[int] = set()
    attempts: dict[int, int] = {}
    parts: list[bytes | None] = [None] * num_parts
    state = {
        "done_count": 0,
        "bytes_done": 0,
        "last_progress_t": time.monotonic(),
        "range_unsupported": False,
        "full_body_200": None,
        "abort_error": None,
    }
    t0 = time.monotonic()
    done_event = threading.Event()

    def _record_retry(idx: int, exc: Exception, is_hedge: bool, *, backoff: float = 0.25) -> None:
        with lock:
            if done_event.is_set() or parts[idx] is not None:
                return
            n_fail = attempts.get(idx, 0) + 1
            attempts[idx] = n_fail
            if n_fail >= 4:
                if state["abort_error"] is None:
                    state["abort_error"] = colab_backend.Problem(
                        502,
                        f"直连下载 Colab 产物分片失败：{type(exc).__name__}",
                        code="artifact_download_failed",
                        detail=_redact(f"chunk {idx}: {exc}", extra_secrets),
                    )
                done_event.set()
                return
            if not is_hedge:
                in_flight.pop(idx, None)
                hedged.discard(idx)
                pending.append(idx)
        if backoff > 0:
            _sleep_cancelable(backoff * min(n_fail, 3), cancel_event)

    def _worker() -> None:
        own_sess = http_session is None
        local_sess = requests.Session() if own_sess else http_session
        try:
            while not done_event.is_set():
                if _is_cancelled(cancel_event):
                    done_event.set()
                    return
                idx = None
                is_hedge = False
                with lock:
                    if done_event.is_set():
                        return
                    if pending:
                        idx = pending.popleft()
                        in_flight.setdefault(idx, time.monotonic())
                    else:
                        now = time.monotonic()
                        oldest_idx = None
                        oldest_t = now
                        for cand_idx, started_t in in_flight.items():
                            if (
                                parts[cand_idx] is None
                                and cand_idx not in hedged
                                and (now - started_t) >= hedge_after
                                and started_t < oldest_t
                            ):
                                oldest_t = started_t
                                oldest_idx = cand_idx
                        if oldest_idx is not None:
                            hedged.add(oldest_idx)
                            idx = oldest_idx
                            is_hedge = True
                if idx is None:
                    done_event.wait(0.15)
                    continue

                start, end = ranges[idx]
                expected_len = end - start + 1
                req_headers = dict(headers)
                req_headers["Range"] = f"bytes={start}-{end}"

                try:
                    resp = local_sess.get(url, headers=req_headers, timeout=part_timeout, stream=True)
                except requests.RequestException as exc:
                    if own_sess:
                        try:
                            local_sess.close()
                        except Exception:
                            pass
                        local_sess = requests.Session()
                    _record_retry(idx, exc, is_hedge)
                    continue

                try:
                    status = int(getattr(resp, "status_code", 0) or 0)
                    if status in (403, 404):
                        with lock:
                            if state["abort_error"] is None:
                                state["abort_error"] = _ArtifactHttpUnavailable(f"HTTP {status} for Range {start}-{end}")
                            done_event.set()
                        return
                    if status == 200:
                        with lock:
                            if state["range_unsupported"] or state["full_body_200"] is not None:
                                return
                        if idx == 0:
                            raw_full = _read_bounded_stream(resp, max_bytes=max_bytes, cancel_event=cancel_event)
                            with lock:
                                if raw_full is not None and len(raw_full) == expected_size:
                                    state["full_body_200"] = raw_full
                                else:
                                    state["range_unsupported"] = True
                                done_event.set()
                            return
                        with lock:
                            state["range_unsupported"] = True
                            done_event.set()
                        return
                    if status in (429, 502, 503, 504):
                        _record_retry(idx, RuntimeError(f"HTTP {status}"), is_hedge, backoff=0.5)
                        continue
                    if status != 206:
                        with lock:
                            if state["abort_error"] is None:
                                state["abort_error"] = colab_backend.Problem(
                                    502,
                                    f"直连下载 Colab 产物失败（HTTP {status}）。",
                                    code="artifact_download_failed",
                                    detail=_redact(f"GET {url} (Range {start}-{end}) -> HTTP {status}", extra_secrets),
                                )
                            done_event.set()
                        return

                    chunk_bytes = _read_bounded_stream(
                        resp,
                        max_bytes=expected_len,
                        cancel_event=cancel_event,
                        stop_check=lambda i=idx: done_event.is_set() or parts[i] is not None,
                        chunk_size=min(_HTTP_ARTIFACT_CHUNK_BYTES, expected_len),
                    )
                    if chunk_bytes is None:
                        continue
                    if len(chunk_bytes) != expected_len:
                        if own_sess:
                            try:
                                local_sess.close()
                            except Exception:
                                pass
                            local_sess = requests.Session()
                        _record_retry(
                            idx,
                            RuntimeError(f"Short Range read {len(chunk_bytes)} != {expected_len}"),
                            is_hedge,
                        )
                        continue
                except Cancelled:
                    done_event.set()
                    return
                except colab_backend.Problem as exc:
                    with lock:
                        if state["abort_error"] is None:
                            state["abort_error"] = exc
                        done_event.set()
                    return
                except requests.RequestException as exc:
                    if own_sess:
                        try:
                            local_sess.close()
                        except Exception:
                            pass
                        local_sess = requests.Session()
                    _record_retry(idx, exc, is_hedge)
                    continue
                finally:
                    try:
                        resp.close()
                    except Exception:
                        pass

                progress_snap = None
                with lock:
                    if parts[idx] is None:
                        parts[idx] = chunk_bytes
                        in_flight.pop(idx, None)
                        state["done_count"] += 1
                        state["bytes_done"] += len(chunk_bytes)
                        if state["done_count"] >= num_parts:
                            done_event.set()
                        elif on_progress is not None:
                            now = time.monotonic()
                            if now - state["last_progress_t"] >= _HTTP_PROGRESS_LOG_INTERVAL:
                                state["last_progress_t"] = now
                                progress_snap = (state["bytes_done"], expected_size, max(0.01, now - t0))
                if progress_snap is not None:
                    try:
                        on_progress(*progress_snap)
                    except Exception:
                        pass
        finally:
            if own_sess:
                try:
                    local_sess.close()
                except Exception:
                    pass

    threads = [
        threading.Thread(target=_worker, name=f"http-artifact-{i}", daemon=True)
        for i in range(workers)
    ]
    for t in threads:
        t.start()
    while not done_event.is_set():
        if _is_cancelled(cancel_event):
            done_event.set()
            raise Cancelled()
        done_event.wait(0.1)

    join_deadline = time.monotonic() + 1.5
    for t in threads:
        rem = join_deadline - time.monotonic()
        if rem > 0:
            t.join(timeout=rem)

    if _is_cancelled(cancel_event):
        raise Cancelled()
    if state["abort_error"] is not None:
        raise state["abort_error"]
    if state["full_body_200"] is not None:
        return state["full_body_200"], 1
    if state["range_unsupported"]:
        return None
    if any(p is None for p in parts):
        return None
    assembled = b"".join(parts)  # type: ignore[arg-type]
    if len(assembled) != expected_size:
        return None
    return assembled, workers


def _download_remote_artifact(
    connection: dict,
    remote_path: str,
    *,
    expected_size: int | None = None,
    max_bytes: int = _DEFAULT_MAX_ARTIFACT_BYTES,
    cancel_event=None,
    extra_secrets: tuple[str, ...] = (),
    timeout: float = 60.0,
    http_session=None,
    on_progress=None,
    max_workers: int = _HTTP_RANGE_MAX_WORKERS,
    return_meta: bool = False,
) -> bytes | tuple[bytes, int]:
    if not isinstance(remote_path, str) or not remote_path.startswith("/"):
        raise _ArtifactHttpUnavailable(f"Unsupported remote artifact path: {remote_path!r}")
    parts = PurePosixPath(remote_path).parts
    if ".." in parts:
        raise _ArtifactHttpUnavailable(f"Unsafe remote artifact path: {remote_path!r}")
    base = str(connection.get("url") or "").rstrip("/")
    token = str(connection.get("token") or "")
    if not base or not token:
        raise _ArtifactHttpUnavailable("Missing Colab runtime URL or token.")

    rel_path = remote_path.lstrip("/")
    url = f"{base}/files/{urllib.parse.quote(rel_path, safe='/')}"
    headers = {"X-Colab-Runtime-Proxy-Token": token}

    if (
        isinstance(expected_size, int)
        and expected_size >= _HTTP_RANGE_MIN_BYTES
        and max_workers > 1
    ):
        parallel_res = _download_remote_artifact_parallel(
            url,
            headers,
            expected_size=expected_size,
            max_bytes=max_bytes,
            cancel_event=cancel_event,
            extra_secrets=extra_secrets,
            http_session=http_session,
            on_progress=on_progress,
            max_workers=max_workers,
        )
        if parallel_res is not None:
            raw_bytes, used_workers = parallel_res
            return (raw_bytes, used_workers) if return_meta else raw_bytes

    own_session = http_session is None
    sess = requests.Session() if own_session else http_session
    last_exc: Exception | None = None
    try:
        for attempt in range(3):
            if _is_cancelled(cancel_event):
                raise Cancelled()
            try:
                resp = sess.get(url, headers=headers, timeout=(10, timeout), stream=True)
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < 2 and not _sleep_cancelable(1.0 * (attempt + 1), cancel_event):
                    continue
                raise colab_backend.Problem(
                    502,
                    f"直连下载 Colab 产物失败：{type(exc).__name__}",
                    code="artifact_download_failed",
                    detail=_redact(str(exc), extra_secrets),
                ) from exc
            try:
                status = int(getattr(resp, "status_code", 0) or 0)
                if status in (403, 404):
                    raise _ArtifactHttpUnavailable(f"HTTP {status} for {remote_path}")
                if status in (429, 502, 503, 504) and attempt < 2:
                    last_exc = RuntimeError(f"HTTP {status}")
                    if not _sleep_cancelable(1.0 * (attempt + 1), cancel_event):
                        continue
                if status != 200:
                    raise colab_backend.Problem(
                        502,
                        f"直连下载 Colab 产物失败（HTTP {status}）。",
                        code="artifact_download_failed",
                        detail=_redact(f"GET {url} -> HTTP {status}", extra_secrets),
                    )
                cl_hdr = (getattr(resp, "headers", None) or {}).get("Content-Length")
                if cl_hdr is not None:
                    try:
                        if int(cl_hdr) > max_bytes:
                            raise colab_backend.Problem(
                                502,
                                f"产物大小超过 {max_bytes // (1024 * 1024)} MiB 限制。",
                                code="artifact_too_large",
                            )
                    except ValueError:
                        pass
                raw_single = _read_bounded_stream(resp, max_bytes=max_bytes, cancel_event=cancel_event)
                assert raw_single is not None
                return (raw_single, 1) if return_meta else raw_single
            except (_ArtifactHttpUnavailable, Cancelled, colab_backend.Problem):
                raise
            except requests.RequestException as exc:
                last_exc = exc
                if attempt < 2 and not _sleep_cancelable(1.0 * (attempt + 1), cancel_event):
                    continue
                raise colab_backend.Problem(
                    502,
                    f"直连下载 Colab 产物流中断：{type(exc).__name__}",
                    code="artifact_download_failed",
                    detail=_redact(str(exc), extra_secrets),
                ) from exc
            finally:
                try:
                    resp.close()
                except Exception:
                    pass
    finally:
        if own_session:
            try:
                sess.close()
            except Exception:
                pass
    raise colab_backend.Problem(
        502,
        "直连下载 Colab 产物失败。",
        code="artifact_download_failed",
        detail=_redact(str(last_exc or ""), extra_secrets),
    )


def _hydrate_remote_artifacts(
    connection: dict,
    result: dict,
    *,
    max_bytes: int = _DEFAULT_MAX_ARTIFACT_BYTES,
    cancel_event=None,
    on_log=None,
    extra_secrets: tuple[str, ...] = (),
    locale: str = "en",
    http_session=None,
) -> dict:
    artifacts = result.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        return result
    needs_http = any(
        isinstance(a, dict) and isinstance(a.get("remote_path"), str) and not a.get("bytes") and not a.get("base64")
        for a in artifacts
    )
    if not needs_http:
        return result

    own_session = http_session is None
    sess = requests.Session() if own_session else http_session
    try:
        hydrated = []
        for item in artifacts:
            if not isinstance(item, dict):
                continue
            rpath = item.get("remote_path")
            if isinstance(rpath, str) and not item.get("bytes") and not item.get("base64"):
                name = item.get("name") or posixpath.basename(rpath)
                expected_size = item.get("size") if isinstance(item.get("size"), int) else None
                t0 = time.monotonic()

                def _emit_progress(done_b: int, total_b: int, elapsed_s: float, _name=name) -> None:
                    if not callable(on_log):
                        return
                    done_mb = done_b / (1024 * 1024)
                    total_mb = total_b / (1024 * 1024)
                    spd = done_mb / max(0.01, elapsed_s)
                    on_log(
                        _loc(
                            locale,
                            f"[http-files] Downloading {_name}: {done_mb:.2f} / {total_mb:.2f} MB ({spd:.2f} MB/s)…",
                            f"[http-files] 正在并行下载 {_name}：{done_mb:.2f} / {total_mb:.2f} MB（{spd:.2f} MB/s）…",
                        )
                    )

                raw, used_workers = _download_remote_artifact(
                    connection,
                    rpath,
                    expected_size=expected_size,
                    max_bytes=max_bytes,
                    cancel_event=cancel_event,
                    extra_secrets=extra_secrets,
                    http_session=None if own_session else sess,
                    on_progress=_emit_progress,
                    return_meta=True,
                )
                dt = max(0.01, time.monotonic() - t0)
                if callable(on_log):
                    mb = len(raw) / (1024 * 1024)
                    speed = mb / dt
                    if used_workers > 1:
                        on_log(
                            _loc(
                                locale,
                                f"[http-files] Downloaded {name} ({mb:.2f} MB in {dt:.1f}s, {speed:.2f} MB/s, {used_workers}x parallel)",
                                f"[http-files] 已并行直连下载 {name}（{mb:.2f} MB · {dt:.1f}s · {speed:.2f} MB/s · {used_workers} 并发）",
                            )
                        )
                    else:
                        on_log(
                            _loc(
                                locale,
                                f"[http-files] Downloaded {name} ({mb:.2f} MB in {dt:.1f}s, {speed:.2f} MB/s)",
                                f"[http-files] 已直连下载 {name}（{mb:.2f} MB · {dt:.1f}s · {speed:.2f} MB/s）",
                            )
                        )
                entry = {k: v for k, v in item.items() if k != "remote_path"}
                entry["bytes"] = raw
                hydrated.append(entry)
            else:
                hydrated.append(item)
        out = dict(result)
        out["artifacts"] = hydrated
        return out
    finally:
        if own_session:
            try:
                sess.close()
            except Exception:
                pass


def _wrap_recoverable_phase_script(script: str, exec_dir: str) -> str:
    """Wrap a load/infer script so stdout/stderr/HUD and completion status are mirrored to exec_dir.

    Normal WebSocket streaming is completely untouched; if the WebSocket drops mid-run while the
    Colab GPU kernel is still computing, the local host can tail events.log and collect done.json
    over stateless HTTP without failing or re-running the GPU task.
    """
    return (
        "def _panel_exec_recoverable():\n"
        "    import json as _j, os as _os, sys as _sys, threading as _th, traceback as _tb, time as _tm\n"
        f"    _exec_dir = {exec_dir!r}\n"
        f"    _inner_script = {script!r}\n"
        "    _os.makedirs(_exec_dir, exist_ok=True)\n"
        "    try:\n"
        "        with open(_os.path.join(_exec_dir, 'started.flag'), 'w', encoding='utf-8') as _sf:\n"
        "            _sf.write(str(_os.getpid()))\n"
        "    except OSError:\n"
        "        pass\n"
        "    # Best-effort cleanup of stale exec journals (>1h old)\n"
        "    try:\n"
        "        _now = _tm.time()\n"
        "        for _en in _os.listdir('/tmp'):\n"
        "            if _en.startswith('panel-exec-') and _os.path.join('/tmp', _en) != _exec_dir:\n"
        "                _ep = _os.path.join('/tmp', _en)\n"
        "                try:\n"
        "                    if _now - _os.path.getmtime(_ep) > 3600:\n"
        "                        import shutil as _sh\n"
        "                        _sh.rmtree(_ep, ignore_errors=True)\n"
        "                except OSError:\n"
        "                    pass\n"
        "    except OSError:\n"
        "        pass\n"
        "    _events_path = _os.path.join(_exec_dir, 'events.log')\n"
        "    _done_path = _os.path.join(_exec_dir, 'done.json')\n"
        "    _lock = _th.Lock()\n"
        "    _ef = open(_events_path, 'a', encoding='utf-8')\n"
        "    _result_state = {'result': None, 'chunks': {}}\n"
        "    _res_prefixes = ('COLAB_RESULT ', 'COLAB_RESULT_BEGIN ', 'COLAB_RESULT_CHUNK ', 'COLAB_RESULT_END ')\n"
        "\n"
        "    def _capture_line(_sname, _line):\n"
        "        if _sname == 'stdout':\n"
        "            if _line.strip() == 'COLAB_HEARTBEAT':\n"
        "                return\n"
        "            if _line.startswith('COLAB_RESULT '):\n"
        "                try:\n"
        "                    _result_state['result'] = _j.loads(_line[13:].strip())\n"
        "                except Exception:\n"
        "                    pass\n"
        "                return\n"
        "            if _line.startswith('COLAB_RESULT_BEGIN '):\n"
        "                _p = _line.split()\n"
        "                if len(_p) >= 3:\n"
        "                    _result_state['chunks'][_p[1]] = {'total': int(_p[2]), 'parts': {}}\n"
        "                return\n"
        "            if _line.startswith('COLAB_RESULT_CHUNK '):\n"
        "                _p = _line.split(' ', 3)\n"
        "                if len(_p) == 4 and _p[1] in _result_state['chunks']:\n"
        "                    _result_state['chunks'][_p[1]]['parts'][int(_p[2])] = _p[3]\n"
        "                return\n"
        "            if _line.startswith('COLAB_RESULT_END '):\n"
        "                _p = _line.split()\n"
        "                if len(_p) >= 2 and _p[1] in _result_state['chunks']:\n"
        "                    _ent = _result_state['chunks'][_p[1]]\n"
        "                    try:\n"
        "                        _joined = ''.join(_ent['parts'][_i] for _i in range(_ent['total']))\n"
        "                        _result_state['result'] = _j.loads(_joined)\n"
        "                    except Exception:\n"
        "                        pass\n"
        "                return\n"
        "            if _line.startswith(_res_prefixes):\n"
        "                return\n"
        "        try:\n"
        "            _ef.write(_j.dumps({'s': _sname, 't': _line}, ensure_ascii=False) + '\\n')\n"
        "            _ef.flush()\n"
        "        except Exception:\n"
        "            pass\n"
        "\n"
        "    class _PanelTee:\n"
        "        def __init__(self, orig, sname):\n"
        "            self._orig = orig\n"
        "            self._sname = sname\n"
        "            self._buf = ''\n"
        "        def write(self, data):\n"
        "            _ret = self._orig.write(data)\n"
        "            if isinstance(data, str) and data:\n"
        "                with _lock:\n"
        "                    self._buf += data.replace('\\r\\n', '\\n')\n"
        "                    while '\\n' in self._buf:\n"
        "                        _ln, self._buf = self._buf.split('\\n', 1)\n"
        "                        _capture_line(self._sname, _ln)\n"
        "            return _ret\n"
        "        def flush(self):\n"
        "            return self._orig.flush()\n"
        "        def flush_journal(self):\n"
        "            with _lock:\n"
        "                if self._buf:\n"
        "                    _capture_line(self._sname, self._buf)\n"
        "                    self._buf = ''\n"
        "        def __getattr__(self, name):\n"
        "            return getattr(self._orig, name)\n"
        "\n"
        "    def _write_done(_payload):\n"
        "        _tmp = _done_path + '.tmp'\n"
        "        try:\n"
        "            with open(_tmp, 'w', encoding='utf-8') as _df:\n"
        "                _j.dump(_payload, _df, ensure_ascii=False)\n"
        "            _os.replace(_tmp, _done_path)\n"
        "        except Exception:\n"
        "            pass\n"
        "\n"
        "    _orig_out, _orig_err = _sys.stdout, _sys.stderr\n"
        "    _tee_out = _PanelTee(_orig_out, 'stdout')\n"
        "    _tee_err = _PanelTee(_orig_err, 'stderr')\n"
        "    _sys.stdout, _sys.stderr = _tee_out, _tee_err\n"
        "    try:\n"
        "        exec(compile(_inner_script, '<panel-phase>', 'exec'), globals())\n"
        "    except BaseException as _exc:\n"
        "        _tee_out.flush_journal()\n"
        "        _tee_err.flush_journal()\n"
        "        _write_done({\n"
        "            'ok': False,\n"
        "            'ename': type(_exc).__name__,\n"
        "            'evalue': str(_exc),\n"
        "            'traceback': _tb.format_exception(type(_exc), _exc, _exc.__traceback__),\n"
        "        })\n"
        "        raise\n"
        "    else:\n"
        "        _tee_out.flush_journal()\n"
        "        _tee_err.flush_journal()\n"
        "        _write_done({'ok': True, 'result': _result_state['result']})\n"
        "    finally:\n"
        "        _sys.stdout, _sys.stderr = _orig_out, _orig_err\n"
        "        try:\n"
        "            _ef.close()\n"
        "        except Exception:\n"
        "            pass\n"
        "\n"
        "_panel_exec_recoverable()\n"
        "del _panel_exec_recoverable\n"
    )


def _http_file_exists(
    connection: dict,
    remote_path: str,
    *,
    http_session=None,
    timeout: tuple[float, float] = (6.0, 10.0),
) -> bool | None:
    base = str(connection.get("url") or "").rstrip("/")
    token = str(connection.get("token") or "")
    if not base or not token:
        return None
    rel_path = remote_path.lstrip("/")
    url = f"{base}/files/{urllib.parse.quote(rel_path, safe='/')}"
    headers = {"X-Colab-Runtime-Proxy-Token": token}
    own_session = http_session is None
    sess = requests.Session() if own_session else http_session
    try:
        resp = sess.get(url, headers=headers, timeout=timeout)
        status = int(getattr(resp, "status_code", 0) or 0)
        try:
            resp.close()
        except Exception:
            pass
        if status == 200:
            return True
        if status == 404:
            return False
        return None
    except requests.RequestException:
        return None
    finally:
        if own_session:
            try:
                sess.close()
            except Exception:
                pass


def _recover_detached_phase_via_http(
    connection: dict,
    *,
    kernel_id: str | None,
    exec_dir: str,
    phase: str,
    forwarder: _StreamLogForwarder,
    deadline: float,
    cancel_event=None,
    on_log=None,
    extra_secrets: tuple[str, ...] = (),
    locale: str = "en",
    http_session=None,
    allow_http_interrupt: bool = True,
    poll_interval: float = _HTTP_RECOVERY_POLL_SECONDS,
    kernel_check_every: int = _HTTP_RECOVERY_KERNEL_CHECK_EVERY,
) -> dict:
    """Track a running load/infer cell over stateless HTTP after its WebSocket dropped."""
    base = str(connection.get("url") or "").rstrip("/")
    token = str(connection.get("token") or "")
    if not base or not token:
        raise _ArtifactHttpUnavailable("Missing Colab runtime URL or token for HTTP recovery.")

    rel_dir = exec_dir.lstrip("/")
    events_url = f"{base}/files/{urllib.parse.quote(f'{rel_dir}/events.log', safe='/')}"
    done_url = f"{base}/files/{urllib.parse.quote(f'{rel_dir}/done.json', safe='/')}"
    kernel_url = f"{base}/api/kernels/{urllib.parse.quote(str(kernel_id), safe='')}" if kernel_id else None
    headers = {"X-Colab-Runtime-Proxy-Token": token}

    own_session = http_session is None
    sess = requests.Session() if own_session else http_session
    skip_lines = forwarder.lines_seen
    seen_event_lines = 0
    byte_offset = 0
    partial_bytes = b""
    idle_strikes = 0
    tick = 0

    def _read_resp_bytes(resp) -> bytes:
        raw = getattr(resp, "content", None)
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw)
        if hasattr(resp, "iter_content"):
            return b"".join(c for c in resp.iter_content(chunk_size=65536) if c)
        return b""

    def _tail_events() -> None:
        nonlocal byte_offset, partial_bytes, seen_event_lines
        req_headers = dict(headers)
        if byte_offset > 0:
            req_headers["Range"] = f"bytes={byte_offset}-"
        try:
            resp = sess.get(events_url, headers=req_headers, timeout=(8.0, 15.0))
        except requests.RequestException:
            return
        try:
            status = int(getattr(resp, "status_code", 0) or 0)
            if status in (404, 416):
                return
            if status not in (200, 206):
                return
            data = _read_resp_bytes(resp)
            if status == 200:
                if len(data) <= byte_offset:
                    return
                chunk = data[byte_offset:]
                byte_offset = len(data)
            else:
                if not data:
                    return
                chunk = data
                byte_offset += len(data)
        finally:
            try:
                resp.close()
            except Exception:
                pass
        buf = partial_bytes + chunk
        lines = buf.split(b"\n")
        partial_bytes = lines[-1]
        for raw_ln in lines[:-1]:
            if not raw_ln:
                continue
            try:
                rec = json.loads(raw_ln.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            seen_event_lines += 1
            if seen_event_lines <= skip_lines:
                continue
            sname = rec.get("s") if rec.get("s") in ("stdout", "stderr") else "stdout"
            txt = rec.get("t")
            if isinstance(txt, str):
                forwarder.feed({"output_type": "stream", "name": sname, "text": txt + "\n"})

    def _check_done() -> dict | None:
        try:
            resp = sess.get(done_url, headers=headers, timeout=(8.0, 15.0))
        except requests.RequestException:
            return None
        try:
            status = int(getattr(resp, "status_code", 0) or 0)
            if status == 404:
                return None
            if status == 403:
                raise _ArtifactHttpUnavailable("HTTP 403 accessing done.json")
            if status != 200:
                return None
            raw = _read_resp_bytes(resp)
            parsed = json.loads(raw.decode("utf-8", errors="replace"))
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            return None
        finally:
            try:
                resp.close()
            except Exception:
                pass

    def _check_kernel_state() -> str:
        if not kernel_url:
            return "unknown"
        try:
            resp = sess.get(kernel_url, headers=headers, timeout=(6.0, 10.0))
        except requests.RequestException:
            return "unknown"
        try:
            status = int(getattr(resp, "status_code", 0) or 0)
            if status == 404:
                return "gone"
            if status != 200:
                return "unknown"
            payload = resp.json() if hasattr(resp, "json") else json.loads(_read_resp_bytes(resp).decode("utf-8"))
            if isinstance(payload, dict):
                return str(payload.get("execution_state") or "unknown").lower()
            return "unknown"
        except Exception:
            return "unknown"
        finally:
            try:
                resp.close()
            except Exception:
                pass

    try:
        while True:
            if _is_cancelled(cancel_event):
                interrupt_kernel(
                    connection,
                    kernel_id,
                    allow_http=allow_http_interrupt,
                    timeout=8.0,
                    extra_secrets=extra_secrets,
                )
                raise Cancelled()

            _tail_events()
            done = _check_done()
            if done is not None:
                _tail_events()
                forwarder.flush()
                if done.get("ok"):
                    res = done.get("result")
                    if not isinstance(res, dict):
                        raise colab_backend.Problem(
                            502,
                            f"Colab {phase} 阶段未返回 COLAB_RESULT 结果。",
                            code="missing_kernel_result",
                            detail="Detached HTTP recovery completed without COLAB_RESULT JSON.",
                        )
                    if callable(on_log):
                        on_log(
                            _loc(
                                locale,
                                f"Colab {phase} completed and recovered cleanly over HTTP.",
                                f"Colab {phase} 阶段已通过 HTTP 接续完成并成功取回结果。",
                            )
                        )
                    return res
                raise _extract_error_problem(
                    {
                        "ename": done.get("ename") or "RuntimeError",
                        "evalue": done.get("evalue") or "",
                        "traceback": done.get("traceback") if isinstance(done.get("traceback"), list) else [],
                    },
                    phase,
                    extra_secrets=extra_secrets,
                )

            if tick == 0 or (tick % max(1, int(kernel_check_every)) == 0):
                kstate = _check_kernel_state()
                if kstate == "gone":
                    _tail_events()
                    forwarder.flush()
                    raise colab_backend.Problem(
                        502,
                        _loc(
                            locale,
                            f"Colab {phase} kernel terminated unexpectedly (likely host RAM or VRAM OOM).",
                            f"Colab {phase} 内核异常终止（可能因主机内存或显存不足 OOM 导致）。",
                        ),
                        code="kernel_crashed",
                        detail="Jupyter kernel vanished while recovering from mid-run WebSocket drop.",
                    )
                if kstate == "idle":
                    # Re-check done.json immediately in case the cell finished just before the kernel check.
                    done_recheck = _check_done()
                    if done_recheck is not None:
                        continue
                    idle_strikes += 1
                    if idle_strikes >= 2:
                        _tail_events()
                        forwarder.flush()
                        raise colab_backend.Problem(
                            502,
                            _loc(
                                locale,
                                f"Colab {phase} kernel crashed or restarted mid-run (likely host RAM or VRAM OOM).",
                                f"Colab {phase} 内核在执行中途崩溃重启（可能因主机内存或显存不足 OOM 导致）。",
                            ),
                            code="kernel_crashed",
                            detail="Kernel returned to idle without writing completion marker after WebSocket drop.",
                        )
                elif kstate in ("busy", "starting"):
                    idle_strikes = 0

            if time.monotonic() >= deadline:
                interrupt_kernel(
                    connection,
                    kernel_id,
                    allow_http=allow_http_interrupt,
                    timeout=8.0,
                    extra_secrets=extra_secrets,
                )
                raise colab_backend.Problem(
                    504,
                    f"Colab {phase} 阶段执行超时。",
                    code="phase_timeout",
                    detail="Timed out waiting for remote GPU task to complete over HTTP after WebSocket drop.",
                )

            tick += 1
            sleep_for = min(float(poll_interval), max(0.05, deadline - time.monotonic()))
            if _sleep_cancelable(sleep_for, cancel_event):
                interrupt_kernel(
                    connection,
                    kernel_id,
                    allow_http=allow_http_interrupt,
                    timeout=8.0,
                    extra_secrets=extra_secrets,
                )
                raise Cancelled()
    finally:
        if own_session:
            try:
                sess.close()
            except Exception:
                pass


def run_phase(
    connection,
    *,
    phase,
    runner,
    kernel_id,
    selection,
    payload,
    cancel_event,
    hf_token=None,
    drive_api_auth=None,
    use_drive_cache=False,
    save_outputs_to_drive=None,
    drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
    trust_remote_code=False,
    extra_packages=None,
    custom_load_code="",
    custom_infer_code="",
    on_log=None,
    on_hud=None,
    runtime_factory=None,
    timeout=None,
    locale="en",
    artifact_http_session=None,
) -> tuple[str | None, dict]:
    runtime_factory = ColabRuntime if runtime_factory is None else runtime_factory
    if phase not in _PHASE_TIMEOUTS:
        raise colab_backend.Problem(400, f"不支持的执行阶段：{phase!r}。", code="invalid_phase")
    if _is_cancelled(cancel_event):
        raise Cancelled()
    effective_timeout = _PHASE_TIMEOUTS[phase] if timeout is None else timeout
    payload_dict = payload if isinstance(payload, dict) else {}
    has_http_proxy = bool(connection.get("url") and connection.get("token")) and (
        runtime_factory is _REAL_COLAB_RUNTIME or artifact_http_session is not None
    )
    use_http_artifacts = phase == "return" and has_http_proxy
    use_http_recovery = phase in ("load", "infer") and has_http_proxy
    effective_save_outputs = (
        bool(use_drive_cache) if save_outputs_to_drive is None else bool(save_outputs_to_drive)
    )

    try:
        if phase == "load":
            script = runners.build_load_script(
                runner,
                selection=selection,
                use_drive_cache=use_drive_cache,
                drive_cache_dir=drive_cache_dir,
                trust_remote_code=trust_remote_code,
                extra_packages=extra_packages,
                has_hf_token=bool(hf_token),
                custom_load_code=custom_load_code,
                load_parameters=payload_dict.get("load_parameters"),
                locale=locale,
            )
        elif phase == "infer":
            script = _prepare_infer_script(runner, payload_dict, custom_infer_code)
        else:
            script = runners.build_return_script(
                locale=locale,
                save_outputs_to_drive=effective_save_outputs,
                drive_cache_dir=drive_cache_dir,
                inline_artifacts=not use_http_artifacts,
            )
    except ValueError as exc:
        raise colab_backend.Problem(400, str(exc), code="invalid_phase_input") from exc

    drive_token = (
        drive_api_auth.get("access_token")
        if isinstance(drive_api_auth, dict) and isinstance(drive_api_auth.get("access_token"), str)
        else None
    )
    drive_auth_json = (
        json.dumps(
            {
                "access_token": drive_token,
                "quota_project": drive_api_auth.get("quota_project") or "",
            }
        )
        if drive_token and phase in ("load", "return")
        else None
    )
    extra_secrets = tuple(s for s in (connection.get("token"), hf_token, drive_token) if isinstance(s, str) and s)
    if runtime_factory is ColabRuntime and kernel_id and phase in ("infer", "return"):
        _ensure_kernel_idle(
            connection,
            kernel_id,
            cancel_event=cancel_event,
            on_log=on_log,
            extra_secrets=extra_secrets,
            locale=locale,
        )
    max_connect_attempts = 3
    phase_deadline = time.monotonic() + float(effective_timeout)
    detached_recovery: dict | None = None
    for attempt in range(max_connect_attempts):
        forwarder = _StreamLogForwarder(on_log, extra_secrets, on_hud=on_hud)
        received_any_output = False
        exec_dir = f"/tmp/panel-exec-{uuid4().hex[:12]}" if use_http_recovery else None
        run_script = _wrap_recoverable_phase_script(script, exec_dir) if exec_dir else script

        def _feed_output(item):
            nonlocal received_any_output
            received_any_output = True
            forwarder.feed(item)

        with _managed_runtime(
            connection,
            kernel_id=kernel_id,
            cancel_event=cancel_event,
            runtime_factory=runtime_factory,
            extra_secrets=extra_secrets,
            on_cancel_interrupt=(
                (
                    lambda: on_log(
                        _loc(
                            locale,
                            "Sent interrupt signal to Colab GPU kernel; stopping remote task…",
                            "已向 Colab GPU 内核发送中断信号，正在停止远端任务…",
                        )
                    )
                )
                if on_log is not None
                else None
            ),
        ) as (rt, _stop_once):
            try:
                if phase == "load" and hf_token:
                    auth_outputs = _inject_kernel_secret(
                        rt,
                        "hf_read",
                        "HF token",
                        hf_token,
                        timeout=30,
                        connection=connection,
                        kernel_id=kernel_id,
                        allow_http_interrupt=(runtime_factory is ColabRuntime),
                        extra_secrets=extra_secrets,
                    )
                    if _is_cancelled(cancel_event):
                        raise Cancelled()
                    _raise_if_remote_error(
                        auth_outputs,
                        phase,
                        code="hf_token_inject_failed",
                        extra_secrets=extra_secrets,
                    )
                if drive_auth_json:
                    d_outputs = _inject_kernel_secret(
                        rt,
                        "_drive_api_auth_json",
                        "Drive API auth",
                        drive_auth_json,
                        timeout=30,
                        connection=connection,
                        kernel_id=kernel_id,
                        allow_http_interrupt=(runtime_factory is ColabRuntime),
                        extra_secrets=extra_secrets,
                    )
                    if _is_cancelled(cancel_event):
                        raise Cancelled()
                    _raise_if_remote_error(
                        d_outputs,
                        phase,
                        code="drive_auth_inject_failed",
                        extra_secrets=extra_secrets,
                    )
                outputs = rt.execute_code(run_script, output_hook=_feed_output, timeout=effective_timeout)
            except Cancelled:
                raise
            except colab_backend.Problem:
                raise
            except TimeoutError as exc:
                forwarder.flush()
                if _is_cancelled(cancel_event):
                    raise Cancelled() from exc
                interrupt_kernel(
                    connection,
                    getattr(rt, "kernel_id", None) or kernel_id,
                    rt=rt,
                    allow_http=(runtime_factory is ColabRuntime),
                    timeout=6.0,
                    extra_secrets=extra_secrets,
                )
                raise colab_backend.Problem(
                    504,
                    f"Colab {phase} 阶段执行超时。",
                    code="phase_timeout",
                    detail=_redact(str(exc), extra_secrets),
                ) from exc
            except Exception as exc:
                forwarder.flush()
                if _is_cancelled(cancel_event):
                    raise Cancelled() from exc
                active_kid = getattr(rt, "kernel_id", None) or kernel_id
                is_ws_drop = _is_retryable_ws_connect_error(exc)
                # If load/infer already started on the GPU kernel and WebSocket dropped,
                # switch cleanly to stateless HTTP recovery instead of failing or duplicating work!
                if is_ws_drop and exec_dir:
                    started_remotely = received_any_output or bool(
                        _http_file_exists(
                            connection,
                            f"{exec_dir}/started.flag",
                            http_session=artifact_http_session,
                        )
                    )
                    if started_remotely:
                        detached_recovery = {
                            "kernel_id": active_kid,
                            "exec_dir": exec_dir,
                            "forwarder": forwarder,
                            "exc": exc,
                        }
                        break
                can_retry_phase = (not received_any_output) or (phase == "return")
                if can_retry_phase and attempt + 1 < max_connect_attempts and is_ws_drop:
                    if phase == "return" and received_any_output:
                        interrupt_kernel(
                            connection,
                            active_kid,
                            rt=rt,
                            allow_http=(runtime_factory is ColabRuntime),
                            timeout=6.0,
                            extra_secrets=extra_secrets,
                        )
                    if on_log is not None:
                        on_log(
                            _loc(
                                locale,
                                f"Colab {phase} kernel WebSocket blip ({type(exc).__name__}); reconnecting ({attempt + 1}/{max_connect_attempts - 1})…",
                                f"Colab {phase} 内核 WebSocket 连接抖动（{type(exc).__name__}），正在自动重连（第 {attempt + 1}/{max_connect_attempts - 1} 次）…",
                            )
                        )
                    if _sleep_cancelable(1.5, cancel_event):
                        raise Cancelled() from exc
                    continue
                raise colab_backend.Problem(
                    502,
                    f"Colab {phase} 远端通信失败：{type(exc).__name__}",
                    code="kernel_transport_error",
                    detail=_redact(str(exc), extra_secrets),
                ) from exc

            forwarder.flush()
            if _is_cancelled(cancel_event):
                raise Cancelled()
            _raise_if_remote_error(outputs, phase, extra_secrets=extra_secrets)
            result = _parse_colab_result(outputs, phase, extra_secrets)
            final_kernel_id = rt.kernel_id
            break

    if detached_recovery is not None:
        final_kernel_id = detached_recovery["kernel_id"]
        drop_exc = detached_recovery["exc"]
        if callable(on_log):
            on_log(
                _loc(
                    locale,
                    f"Colab {phase} WebSocket dropped mid-run ({type(drop_exc).__name__}); remote GPU task is still running — tracking progress over HTTP…",
                    f"Colab {phase} 阶段 WebSocket 中途断开（{type(drop_exc).__name__}），远端 GPU 任务仍在执行，已自动切换为 HTTP 接续追踪…",
                )
            )
        try:
            result = _recover_detached_phase_via_http(
                connection,
                kernel_id=final_kernel_id,
                exec_dir=detached_recovery["exec_dir"],
                phase=phase,
                forwarder=detached_recovery["forwarder"],
                deadline=phase_deadline,
                cancel_event=cancel_event,
                on_log=on_log,
                extra_secrets=extra_secrets,
                locale=locale,
                http_session=artifact_http_session,
                allow_http_interrupt=(runtime_factory is ColabRuntime),
            )
        except _ArtifactHttpUnavailable:
            raise colab_backend.Problem(
                502,
                f"Colab {phase} 远端通信失败：{type(drop_exc).__name__}",
                code="kernel_transport_error",
                detail=_redact(str(drop_exc), extra_secrets),
            ) from drop_exc

    # Close kernel WebSocket cleanly before running parallel HTTP /files/ downloads.
    if phase == "return" and use_http_artifacts:
        try:
            result = _hydrate_remote_artifacts(
                connection,
                result,
                max_bytes=_DEFAULT_MAX_ARTIFACT_BYTES,
                cancel_event=cancel_event,
                on_log=on_log,
                extra_secrets=extra_secrets,
                locale=locale,
                http_session=artifact_http_session,
            )
        except _ArtifactHttpUnavailable:
            if callable(on_log):
                on_log(
                    _loc(
                        locale,
                        "[http-files] Direct HTTP file download unavailable; falling back to inline kernel return…",
                        "[http-files] 直连 HTTP 文件下载不可用，自动回退为内核内联回传…",
                    )
                )
            fallback_script = runners.build_return_script(
                locale=locale,
                save_outputs_to_drive=effective_save_outputs,
                drive_cache_dir=drive_cache_dir,
                inline_artifacts=True,
            )
            with _managed_runtime(
                connection,
                kernel_id=final_kernel_id,
                runtime_factory=runtime_factory,
                cancel_event=cancel_event,
                extra_secrets=extra_secrets,
            ) as (fb_rt, _fb_stop):
                fb_outputs = fb_rt.execute_code(fallback_script, timeout=effective_timeout)
                if _is_cancelled(cancel_event):
                    raise Cancelled()
                _raise_if_remote_error(fb_outputs, phase, extra_secrets=extra_secrets)
                result = _parse_colab_result(fb_outputs, phase, extra_secrets)
                final_kernel_id = fb_rt.kernel_id
    return final_kernel_id, result


def probe_kernel(
    connection: dict,
    code: str,
    *,
    kernel_id: str | None = None,
    timeout: float = 30.0,
    runtime_factory=ColabRuntime,
) -> tuple[str | None, dict]:
    """Run a short diagnostic Python snippet inside an already-warm Colab kernel."""
    extra_secrets = tuple(
        s for s in (connection.get("token"),) if isinstance(s, str) and len(s) >= 8
    )
    effective_timeout = max(5.0, min(float(timeout or 30.0), 45.0))
    wrapped = (
        "_ps = globals().get('_PANEL_STATE')\n"
        "_probe_ns = {\n"
        "    'STATE': (_ps.get('state') if isinstance(_ps, dict) and isinstance(_ps.get('state'), dict) else {}),\n"
        "    'PANEL_STATE_KEYS': (sorted(_ps.keys()) if isinstance(_ps, dict) else []),\n"
        "}\n"
        f"exec(compile({code!r}, '<probe>', 'exec'), _probe_ns)\n"
    )
    stdout_lines: list[str] = []
    stderr_lines: list[str] = []

    def _collect(item):
        if not isinstance(item, dict) or item.get("output_type") not in (None, "stream"):
            return
        txt = item.get("text")
        if not isinstance(txt, str) or not txt:
            return
        cleaned = _redact(_strip_ansi(txt), extra_secrets)
        if item.get("name") == "stderr":
            stderr_lines.append(cleaned)
        else:
            stdout_lines.append(cleaned)

    with _managed_runtime(
        connection,
        kernel_id=kernel_id,
        cancel_event=threading.Event(),
        runtime_factory=runtime_factory,
        extra_secrets=extra_secrets,
    ) as (rt, _stop_once):
        try:
            outputs = rt.execute_code(wrapped, output_hook=_collect, timeout=effective_timeout)
        except TimeoutError as exc:
            interrupt_kernel(
                connection,
                getattr(rt, "kernel_id", None) or kernel_id,
                rt=rt,
                allow_http=(runtime_factory is ColabRuntime),
                timeout=6.0,
                extra_secrets=extra_secrets,
            )
            return getattr(rt, "kernel_id", None) or kernel_id, {
                "ok": False,
                "stdout": "".join(stdout_lines)[:16000],
                "stderr": "".join(stderr_lines)[:8000],
                "error": f"Probe timed out after {int(effective_timeout)}s: {_redact(exc, extra_secrets)}",
                "traceback": None,
            }
        except Exception as exc:
            return getattr(rt, "kernel_id", None) or kernel_id, {
                "ok": False,
                "stdout": "".join(stdout_lines)[:16000],
                "stderr": "".join(stderr_lines)[:8000],
                "error": f"{type(exc).__name__}: {_redact(exc, extra_secrets)}",
                "traceback": None,
            }

        next_kid = getattr(rt, "kernel_id", None) or kernel_id
        for item in outputs or []:
            if isinstance(item, dict) and item.get("output_type") == "error":
                prob = _extract_error_problem(item, "probe", extra_secrets=extra_secrets)
                return next_kid, {
                    "ok": False,
                    "stdout": "".join(stdout_lines)[:16000],
                    "stderr": "".join(stderr_lines)[:8000],
                    "error": str(prob),
                    "traceback": prob.detail,
                }
        return next_kid, {
            "ok": True,
            "stdout": "".join(stdout_lines)[:16000],
            "stderr": "".join(stderr_lines)[:8000],
            "error": None,
            "traceback": None,
        }


_PROXY_HEAD_PREFIX = "COLAB_PROXY_HEAD "
_PROXY_CHUNK_PREFIX = "COLAB_PROXY_CHUNK "
_PROXY_END_PREFIX = "COLAB_PROXY_END"
_PROXY_ERR_PREFIX = "COLAB_PROXY_ERR "
_PROXY_ALLOWED_METHODS = frozenset({"GET", "POST", "PUT", "DELETE", "PATCH", "HEAD", "OPTIONS"})
_PROXY_SAFE_REQ_HEADERS = frozenset(
    {"content-type", "accept", "accept-language", "range", "if-none-match", "if-modified-since", "x-request-id"}
)
_PROXY_SAFE_RESP_HEADERS = frozenset(
    {
        "content-type",
        "content-disposition",
        "content-range",
        "accept-ranges",
        "etag",
        "cache-control",
        "x-request-id",
        "openai-model",
        "openai-processing-ms",
    }
)


def _validate_proxy_target(port: int, method: str, path: str) -> tuple[int, str, str]:
    try:
        p = int(port)
    except (TypeError, ValueError):
        raise colab_backend.Problem(400, "无效的本地服务端口。", code="invalid_service_port") from None
    if not (1024 <= p <= 65535):
        raise colab_backend.Problem(400, "本地服务端口必须在 1024~65535 之间。", code="invalid_service_port")
    m = str(method or "GET").strip().upper()
    if m not in _PROXY_ALLOWED_METHODS:
        raise colab_backend.Problem(405, f"不支持的代理方法：{m}。", code="method_not_allowed")
    raw_path = str(path or "/").strip()
    if not raw_path.startswith("/"):
        raw_path = "/" + raw_path
    if len(raw_path) > 4096 or "\r" in raw_path or "\n" in raw_path or "\x00" in raw_path:
        raise colab_backend.Problem(400, "无效的服务请求路径。", code="invalid_service_path")
    return p, m, raw_path


def _build_http_relay_script(
    port: int,
    method: str,
    path: str,
    headers: dict[str, str],
    body: bytes,
    timeout: float,
) -> str:
    safe_headers = {}
    for k, v in (headers or {}).items():
        lk = str(k or "").strip().lower()
        if lk in _PROXY_SAFE_REQ_HEADERS:
            sv = str(v or "").replace("\r", "").replace("\n", "").strip()
            if sv:
                safe_headers[str(k).strip()] = sv[:512]
    body_b64 = base64.b64encode(body or b"").decode("ascii")
    eff_timeout = max(5.0, min(float(timeout or 300.0), 1800.0))
    return (
        "def _colab_http_relay():\n"
        "    import base64, http.client, json, sys\n"
        f"    _port = {int(port)}\n"
        f"    _method = {method!r}\n"
        f"    _path = {path!r}\n"
        f"    _headers = {safe_headers!r}\n"
        f"    _body = base64.b64decode({body_b64!r})\n"
        f"    _safe_resp = {sorted(_PROXY_SAFE_RESP_HEADERS)!r}\n"
        "    _conn = None\n"
        "    try:\n"
        f"        _conn = http.client.HTTPConnection('127.0.0.1', _port, timeout={eff_timeout!r})\n"
        "        _req_h = dict(_headers)\n"
        "        if _body:\n"
        "            _req_h['Content-Length'] = str(len(_body))\n"
        "        _conn.request(_method, _path, body=(_body if _body else None), headers=_req_h)\n"
        "        _resp = _conn.getresponse()\n"
        "        _out_h = {}\n"
        "        for _hk, _hv in _resp.getheaders():\n"
        "            if _hk.lower() in _safe_resp:\n"
        "                _out_h[_hk] = _hv\n"
        "        sys.stdout.write('COLAB_PROXY_HEAD ' + json.dumps({'status': _resp.status, 'headers': _out_h}, ensure_ascii=False) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "        _read_fn = getattr(_resp, 'read1', None) or _resp.read\n"
        "        while True:\n"
        "            _chunk = _read_fn(4096)\n"
        "            if not _chunk:\n"
        "                break\n"
        "            sys.stdout.write('COLAB_PROXY_CHUNK ' + base64.b64encode(_chunk).decode('ascii') + '\\n')\n"
        "            sys.stdout.flush()\n"
        "        sys.stdout.write('COLAB_PROXY_END\\n')\n"
        "        sys.stdout.flush()\n"
        "    except KeyboardInterrupt:\n"
        "        pass\n"
        "    except Exception as _exc:\n"
        "        sys.stdout.write('COLAB_PROXY_ERR ' + json.dumps({'type': type(_exc).__name__, 'message': str(_exc)}, ensure_ascii=False) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "    finally:\n"
        "        if _conn is not None:\n"
        "            try:\n"
        "                _conn.close()\n"
        "            except Exception:\n"
        "                pass\n"
        "_colab_http_relay()\n"
        "del _colab_http_relay\n"
    )


def _ensure_runtime_connected(rt) -> None:
    """Connect a ColabRuntime (via lazy `kernel_client` property) or fake runtime (via `.connect()`)."""
    connect = getattr(rt, "connect", None)
    if callable(connect):
        connect()
        return
    if hasattr(type(rt), "kernel_client") or hasattr(rt, "kernel_client"):
        _ = rt.kernel_client


class _ServiceRelaySlot:
    def __init__(self, endpoint: str, url: str, token: str, rt, kernel_id: str | None):
        self.endpoint = endpoint
        self.url = url
        self.token = token
        self.rt = rt
        self.kernel_id = kernel_id
        self.last_used = time.monotonic()

    def is_ws_alive(self) -> bool:
        kc = getattr(self.rt, "_kernel_client", None)
        ws = (
            getattr(getattr(kc, "_manager", None), "client", None)
            or getattr(kc, "_ws_client", None)
            or getattr(kc, "ws_client", None)
        )
        if ws is None:
            return kc is not None
        if getattr(ws, "shutting_down", False):
            return False
        ready = getattr(ws, "connection_ready", None)
        if ready is not None and callable(getattr(ready, "is_set", None)) and not ready.is_set():
            return False
        ks = getattr(ws, "kernel_socket", None)
        if ks is not None:
            sock = getattr(ks, "sock", None)
            if sock is None or getattr(sock, "connected", True) is False:
                return False
        return True

    def close(self, *, delete_kernel: bool = False):
        kid = self.kernel_id or getattr(self.rt, "kernel_id", None)
        kc = getattr(self.rt, "_kernel_client", None)
        ws = getattr(getattr(kc, "_manager", None), "client", None)
        if ws is not None:
            try:
                ready = getattr(ws, "connection_ready", None)
                if ready is not None and hasattr(ready, "clear"):
                    ready.clear()
                ks = getattr(ws, "kernel_socket", None)
                if ks is not None:
                    ks.close()
            except Exception:
                pass
        try:
            self.rt.stop()
        except Exception:
            pass
        if delete_kernel and kid and self.url and self.token:
            try:
                requests.delete(
                    f"{self.url.rstrip('/')}/api/kernels/{kid}",
                    headers={
                        "X-Colab-Runtime-Proxy-Token": self.token,
                        "Authorization": f"Bearer {self.token}",
                        "X-Colab-Client-Agent": "colab-cli",
                    },
                    timeout=5.0,
                )
            except Exception:
                pass


class _ServiceRelayPool:
    """Thread-safe pool of lightweight 0-VRAM Jupyter relay kernels for concurrent HTTP/SSE proxying."""

    def __init__(self, *, max_idle_per_ep: int = 4, idle_ttl: float = 600.0):
        self._lock = threading.Lock()
        self._idle: dict[str, deque[_ServiceRelaySlot]] = {}
        self._max_idle = max(1, int(max_idle_per_ep))
        self._idle_ttl = float(idle_ttl)

    def acquire(self, connection: dict, *, runtime_factory=ColabRuntime) -> _ServiceRelaySlot:
        endpoint = str(connection.get("endpoint") or connection.get("url") or "default")
        url = str(connection.get("url") or "").strip()
        token = str(connection.get("token") or "").strip()
        now = time.monotonic()
        reuse_kid = None
        stale_to_close: list[_ServiceRelaySlot] = []

        with self._lock:
            q = self._idle.get(endpoint)
            if q:
                while q:
                    slot = q.popleft()
                    if (now - slot.last_used) > self._idle_ttl:
                        stale_to_close.append(slot)
                        continue
                    if slot.url == url and slot.is_ws_alive():
                        slot.token = token or slot.token
                        for s in stale_to_close:
                            s.close(delete_kernel=True)
                        return slot
                    if slot.url == url and slot.kernel_id and reuse_kid is None:
                        reuse_kid = slot.kernel_id
                        stale_to_close.append(slot)
                    else:
                        stale_to_close.append(slot)

        for s in stale_to_close:
            s.close(delete_kernel=(s.kernel_id != reuse_kid))

        rt = runtime_factory(url, token, kernel_id=reuse_kid)
        try:
            _ensure_runtime_connected(rt)
        except Exception:
            if reuse_kid is not None:
                try:
                    rt.stop()
                except Exception:
                    pass
                rt = runtime_factory(url, token, kernel_id=None)
                _ensure_runtime_connected(rt)
            else:
                raise
        return _ServiceRelaySlot(endpoint, url, token, rt, getattr(rt, "kernel_id", None) or reuse_kid)

    def release(self, slot: _ServiceRelaySlot, *, healthy: bool = True):
        if not healthy or not slot.is_ws_alive():
            slot.close(delete_kernel=True)
            return
        slot.last_used = time.monotonic()
        overflow = None
        with self._lock:
            q = self._idle.setdefault(slot.endpoint, deque())
            q.append(slot)
            if len(q) > self._max_idle:
                overflow = q.popleft()
        if overflow is not None:
            overflow.close(delete_kernel=True)

    def close_endpoint(self, endpoint: str | None = None):
        to_close: list[_ServiceRelaySlot] = []
        with self._lock:
            if endpoint is None:
                for q in self._idle.values():
                    to_close.extend(q)
                self._idle.clear()
            else:
                q = self._idle.pop(str(endpoint), None)
                if q:
                    to_close.extend(q)
        for slot in to_close:
            slot.close(delete_kernel=True)


_SERVICE_RELAY_POOL = _ServiceRelayPool()


def close_service_relays(endpoint: str | None = None) -> None:
    """Close pooled HTTP/SSE relay kernels for one endpoint (or all endpoints on shutdown)."""
    _SERVICE_RELAY_POOL.close_endpoint(endpoint)


def stream_http_service(
    connection: dict,
    *,
    port: int,
    method: str,
    path: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    on_head,
    on_chunk,
    cancel_event: threading.Event | None = None,
    timeout: float = 300.0,
    runtime_factory=None,
) -> dict:
    """Stream an HTTP/SSE request to 127.0.0.1:<port> inside a warm Colab VM over a pooled relay kernel."""
    p, m, clean_path = _validate_proxy_target(port, method, path)
    eff_factory = ColabRuntime if runtime_factory is None else runtime_factory
    use_pool = runtime_factory is None
    extra_secrets = tuple(s for s in (connection.get("token"),) if isinstance(s, str) and len(s) >= 8)
    script = _build_http_relay_script(p, m, clean_path, headers or {}, body or b"", timeout)
    cancel_ev = cancel_event if cancel_event is not None else threading.Event()
    max_attempts = 2 if use_pool else 1

    for attempt in range(max_attempts):
        if cancel_ev.is_set():
            raise Cancelled()
        head_sent = False
        ended = False
        proxy_err: dict | None = None
        resp_status = 200
        resp_headers: dict[str, str] = {}
        stdout_buf = ""
        slot: _ServiceRelaySlot | None = None
        rt = None
        healthy = False
        watch_stop = threading.Event()
        watch_thread = None

        try:
            if use_pool:
                slot = _SERVICE_RELAY_POOL.acquire(connection, runtime_factory=eff_factory)
                rt = slot.rt
            else:
                rt = eff_factory(connection["url"], connection["token"], kernel_id=None)
                _ensure_runtime_connected(rt)

            def _watch_cancel(active_rt=rt, active_slot=slot):
                while not watch_stop.is_set():
                    if cancel_ev.is_set():
                        interrupt_kernel(
                            connection,
                            getattr(active_rt, "kernel_id", None) or (active_slot.kernel_id if active_slot else None),
                            rt=active_rt,
                            allow_http=(eff_factory is ColabRuntime),
                            timeout=5.0,
                            extra_secrets=extra_secrets,
                        )
                        return
                    watch_stop.wait(0.1)

            watch_thread = threading.Thread(target=_watch_cancel, daemon=True)
            watch_thread.start()

            def _process_line(line: str):
                nonlocal head_sent, ended, proxy_err, resp_status, resp_headers
                if line.startswith(_PROXY_HEAD_PREFIX):
                    try:
                        meta = json.loads(line[len(_PROXY_HEAD_PREFIX) :])
                    except ValueError:
                        return
                    resp_status = int(meta.get("status") or 200)
                    raw_h = meta.get("headers")
                    resp_headers = dict(raw_h) if isinstance(raw_h, dict) else {}
                    if not head_sent:
                        head_sent = True
                        on_head(resp_status, resp_headers)
                elif line.startswith(_PROXY_CHUNK_PREFIX):
                    raw_b64 = line[len(_PROXY_CHUNK_PREFIX) :].strip()
                    if not raw_b64:
                        return
                    try:
                        chunk_bytes = base64.b64decode(raw_b64)
                    except (ValueError, binascii.Error):
                        return
                    if chunk_bytes:
                        if not head_sent:
                            head_sent = True
                            on_head(resp_status, resp_headers)
                        on_chunk(chunk_bytes)
                elif line.strip() == _PROXY_END_PREFIX:
                    ended = True
                elif line.startswith(_PROXY_ERR_PREFIX):
                    try:
                        proxy_err = json.loads(line[len(_PROXY_ERR_PREFIX) :])
                    except ValueError:
                        proxy_err = {"type": "ProxyError", "message": line[len(_PROXY_ERR_PREFIX) :]}

            def _on_output(item):
                nonlocal stdout_buf
                if not isinstance(item, dict) or item.get("output_type") not in (None, "stream"):
                    return
                if item.get("name") != "stdout":
                    return
                txt = item.get("text")
                if not isinstance(txt, str) or not txt:
                    return
                stdout_buf += txt.replace("\r\n", "\n")
                while "\n" in stdout_buf:
                    line, stdout_buf = stdout_buf.split("\n", 1)
                    _process_line(line)

            outputs = rt.execute_code(script, output_hook=_on_output, timeout=float(timeout or 300.0))
            if stdout_buf.strip():
                _process_line(stdout_buf.strip())
                stdout_buf = ""

            if cancel_ev.is_set():
                raise Cancelled()

            for item in outputs or []:
                if isinstance(item, dict) and item.get("output_type") == "error":
                    raise _extract_error_problem(item, "service_proxy", code="service_proxy_error", extra_secrets=extra_secrets)

            if proxy_err is not None:
                err_type = str(proxy_err.get("type") or "ProxyError")
                err_msg = _redact(proxy_err.get("message") or "", extra_secrets)
                healthy = True
                raise colab_backend.Problem(
                    502,
                    f"无法连接 Colab 内部服务（127.0.0.1:{p}）：{err_type}: {err_msg}",
                    code="service_unreachable",
                    detail=f"{err_type}: {err_msg}",
                )

            if not head_sent and not ended:
                raise colab_backend.Problem(
                    502,
                    f"Colab 内部服务（127.0.0.1:{p}）未返回响应。",
                    code="service_empty_response",
                )

            healthy = not cancel_ev.is_set()
            return {"status": resp_status, "headers": resp_headers, "ended": ended}
        except Cancelled:
            healthy = False
            raise
        except colab_backend.Problem:
            raise
        except Exception as exc:
            healthy = False
            if cancel_ev.is_set():
                raise Cancelled() from exc
            if not head_sent and attempt + 1 < max_attempts:
                continue
            raise colab_backend.Problem(
                502,
                f"Colab 服务流式代理通信失败：{type(exc).__name__}",
                code="service_proxy_transport_error",
                detail=_redact(str(exc), extra_secrets),
            ) from exc
        finally:
            watch_stop.set()
            if watch_thread is not None:
                watch_thread.join(timeout=0.5)
            if use_pool and slot is not None:
                _SERVICE_RELAY_POOL.release(slot, healthy=healthy)
            elif rt is not None:
                try:
                    rt.stop()
                except Exception:
                    pass
    raise colab_backend.Problem(502, "Colab 服务流式代理重试失败。", code="service_proxy_transport_error")


_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_WS_OPEN_PREFIX = "COLAB_WS_OPEN "
_WS_ERR_PREFIX = "COLAB_WS_ERR "
_WS_MAX_MESSAGE_BYTES = 16 * 1024 * 1024


def ws_compute_accept(sec_websocket_key: str) -> str:
    raw = (str(sec_websocket_key or "").strip() + _WS_MAGIC_GUID).encode("ascii")
    return base64.b64encode(hashlib.sha1(raw).digest()).decode("ascii")


def ws_encode_frame(opcode: int, payload: bytes = b"", *, masked: bool = False) -> bytes:
    data = bytes(payload or b"")
    length = len(data)
    b0 = 0x80 | (opcode & 0x0F)
    mask_bit = 0x80 if masked else 0x00
    if length < 126:
        header = bytes([b0, mask_bit | length])
    elif length < 65536:
        header = struct.pack("!BBH", b0, mask_bit | 126, length)
    else:
        header = struct.pack("!BBQ", b0, mask_bit | 127, length)
    if not masked:
        return header + data
    mask_key = os.urandom(4)
    masked_data = bytes(b ^ mask_key[i & 3] for i, b in enumerate(data))
    return header + mask_key + masked_data


def _ws_recv_exact(sock, n: int) -> bytes | None:
    if n <= 0:
        return b""
    buf = bytearray()
    while len(buf) < n:
        try:
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            continue
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def ws_read_message(
    sock,
    *,
    expect_masked: bool = True,
    max_bytes: int = _WS_MAX_MESSAGE_BYTES,
    on_ping=None,
) -> tuple[str, bytes | str | tuple[int, str]] | None:
    """Read one complete RFC 6455 WebSocket message from a TCP socket.

    Returns:
      - ('text', str)
      - ('bin', bytes)
      - ('close', (code: int, reason: str))
      - None on EOF / socket error.
    Automatically answers ping frames when ``on_ping`` is provided.
    """
    frag_op: int | None = None
    frag_buf = bytearray()
    while True:
        hdr = _ws_recv_exact(sock, 2)
        if hdr is None:
            return None
        b0, b1 = hdr[0], hdr[1]
        fin = bool(b0 & 0x80)
        opcode = b0 & 0x0F
        is_masked = bool(b1 & 0x80)
        if expect_masked and not is_masked:
            return ("close", (1002, "Client frames must be masked"))
        length = b1 & 0x7F
        if length == 126:
            ext = _ws_recv_exact(sock, 2)
            if ext is None:
                return None
            length = struct.unpack("!H", ext)[0]
        elif length == 127:
            ext = _ws_recv_exact(sock, 8)
            if ext is None:
                return None
            length = struct.unpack("!Q", ext)[0]
        if length > max_bytes or (len(frag_buf) + length) > max_bytes:
            return ("close", (1009, "Message too big"))
        mask_key = _ws_recv_exact(sock, 4) if is_masked else None
        if is_masked and mask_key is None:
            return None
        payload = _ws_recv_exact(sock, length)
        if payload is None:
            return None
        if is_masked and mask_key:
            payload = bytes(b ^ mask_key[i & 3] for i, b in enumerate(payload))

        if opcode == 0x8:  # Close
            code = 1000
            reason = ""
            if len(payload) >= 2:
                code = struct.unpack("!H", payload[:2])[0]
                reason = payload[2:].decode("utf-8", errors="replace")[:120]
            return ("close", (code, reason))
        if opcode == 0x9:  # Ping
            if callable(on_ping):
                try:
                    on_ping(payload)
                except Exception:
                    pass
            continue
        if opcode == 0xA:  # Pong
            continue
        if opcode in (0x1, 0x2):
            if fin and frag_op is None:
                if opcode == 0x1:
                    return ("text", payload.decode("utf-8", errors="replace"))
                return ("bin", payload)
            frag_op = opcode
            frag_buf = bytearray(payload)
            if fin:
                out = bytes(frag_buf)
                op = frag_op
                frag_op = None
                frag_buf = bytearray()
                return ("text", out.decode("utf-8", errors="replace")) if op == 0x1 else ("bin", out)
        elif opcode == 0x0 and frag_op is not None:
            frag_buf.extend(payload)
            if fin:
                out = bytes(frag_buf)
                op = frag_op
                frag_op = None
                frag_buf = bytearray()
                return ("text", out.decode("utf-8", errors="replace")) if op == 0x1 else ("bin", out)


def _build_ws_relay_script(
    port: int,
    path: str,
    comm_id: str,
    headers: dict[str, str] | None = None,
    protocols: list[str] | None = None,
    connect_timeout: float = 15.0,
) -> str:
    safe_headers = {}
    for k, v in (headers or {}).items():
        lk = str(k or "").strip().lower()
        if lk in ("accept-language", "x-request-id", "user-agent"):
            sv = str(v or "").replace("\r", "").replace("\n", "").strip()
            if sv:
                safe_headers[str(k).strip()] = sv[:256]
    clean_protos = [
        str(p).replace("\r", "").replace("\n", "").strip()[:64]
        for p in (protocols or [])
        if isinstance(p, str) and p.strip()
    ][:8]
    ct = max(3.0, min(float(connect_timeout or 15.0), 60.0))
    return (
        "def _colab_ws_relay_start():\n"
        "    import base64, hashlib, json, os, socket, struct, sys, threading\n"
        "    from ipykernel.comm import Comm\n"
        f"    _port = {int(port)}\n"
        f"    _path = {path!r}\n"
        f"    _cid = {comm_id!r}\n"
        f"    _extra_h = {safe_headers!r}\n"
        f"    _protos = {clean_protos!r}\n"
        f"    _timeout = {ct!r}\n"
        "    _MAGIC = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'\n"
        "    _MAX = 16 * 1024 * 1024\n"
        "    def _send_frame(sock, lock, opcode, data=b''):\n"
        "        data = bytes(data or b'')\n"
        "        ln = len(data)\n"
        "        b0 = 0x80 | (opcode & 0x0F)\n"
        "        if ln < 126:\n"
        "            hdr = bytes([b0, 0x80 | ln])\n"
        "        elif ln < 65536:\n"
        "            hdr = struct.pack('!BBH', b0, 0x80 | 126, ln)\n"
        "        else:\n"
        "            hdr = struct.pack('!BBQ', b0, 0x80 | 127, ln)\n"
        "        mk = os.urandom(4)\n"
        "        masked = bytes(b ^ mk[i & 3] for i, b in enumerate(data))\n"
        "        with lock:\n"
        "            sock.sendall(hdr + mk + masked)\n"
        "    try:\n"
        "        _sock = socket.create_connection(('127.0.0.1', _port), timeout=_timeout)\n"
        "        _sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)\n"
        "        _key = base64.b64encode(os.urandom(16)).decode('ascii')\n"
        "        _lines = [\n"
        "            f'GET {_path} HTTP/1.1',\n"
        "            f'Host: 127.0.0.1:{_port}',\n"
        "            'Upgrade: websocket',\n"
        "            'Connection: Upgrade',\n"
        "            f'Sec-WebSocket-Key: {_key}',\n"
        "            'Sec-WebSocket-Version: 13',\n"
        "        ]\n"
        "        if _protos:\n"
        "            _lines.append('Sec-WebSocket-Protocol: ' + ', '.join(_protos))\n"
        "        for _hk, _hv in _extra_h.items():\n"
        "            _lines.append(f'{_hk}: {_hv}')\n"
        "        _sock.sendall(('\\r\\n'.join(_lines) + '\\r\\n\\r\\n').encode('utf-8'))\n"
        "        _buf = bytearray()\n"
        "        while b'\\r\\n\\r\\n' not in _buf:\n"
        "            _c = _sock.recv(4096)\n"
        "            if not _c:\n"
        "                raise ConnectionError('VM service closed before WebSocket handshake completed')\n"
        "            _buf.extend(_c)\n"
        "            if len(_buf) > 65536:\n"
        "                raise ValueError('WebSocket handshake response header too large')\n"
        "        _sep = _buf.index(b'\\r\\n\\r\\n')\n"
        "        _head_bytes = bytes(_buf[:_sep])\n"
        "        _leftover = bytearray(_buf[_sep + 4:])\n"
        "        _hlines = _head_bytes.decode('latin-1', errors='replace').split('\\r\\n')\n"
        "        _status_parts = _hlines[0].split(' ', 2)\n"
        "        _status = int(_status_parts[1]) if len(_status_parts) >= 2 and _status_parts[1].isdigit() else 502\n"
        "        if _status != 101:\n"
        "            _sock.close()\n"
        "            sys.stdout.write('COLAB_WS_ERR ' + json.dumps({'status': _status, 'message': _hlines[0]}, ensure_ascii=False) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "            return\n"
        "        _resp_h = {}\n"
        "        for _hl in _hlines[1:]:\n"
        "            if ':' in _hl:\n"
        "                _k, _v = _hl.split(':', 1)\n"
        "                _resp_h[_k.strip().lower()] = _v.strip()\n"
        "        _exp_acc = base64.b64encode(hashlib.sha1((_key + _MAGIC).encode('ascii')).digest()).decode('ascii')\n"
        "        if _resp_h.get('sec-websocket-accept') != _exp_acc:\n"
        "            _sock.close()\n"
        "            sys.stdout.write('COLAB_WS_ERR ' + json.dumps({'status': 502, 'message': 'Invalid Sec-WebSocket-Accept from VM service'}, ensure_ascii=False) + '\\n')\n"
        "            sys.stdout.flush()\n"
        "            return\n"
        "        _sock.settimeout(None)\n"
        "    except Exception as _exc:\n"
        "        sys.stdout.write('COLAB_WS_ERR ' + json.dumps({'status': 502, 'type': type(_exc).__name__, 'message': str(_exc)}, ensure_ascii=False) + '\\n')\n"
        "        sys.stdout.flush()\n"
        "        return\n"
        "    _wlock = threading.Lock()\n"
        "    _closed = {'v': False}\n"
        "    _comm = Comm(target_name='colab_ws_relay', comm_id=_cid)\n"
        "    _reg = globals().setdefault('_COLAB_WS_RELAYS', {})\n"
        "    def _shutdown_sock():\n"
        "        if _closed['v']:\n"
        "            return\n"
        "        _closed['v'] = True\n"
        "        try:\n"
        "            _sock.shutdown(socket.SHUT_RDWR)\n"
        "        except Exception:\n"
        "            pass\n"
        "        try:\n"
        "            _sock.close()\n"
        "        except Exception:\n"
        "            pass\n"
        "        _reg.pop(_cid, None)\n"
        "    def _on_comm_msg(_msg):\n"
        "        _d = (_msg.get('content') or {}).get('data')\n"
        "        if not isinstance(_d, dict) or _closed['v']:\n"
        "            return\n"
        "        _op = _d.get('op')\n"
        "        try:\n"
        "            if _op == 'text':\n"
        "                _send_frame(_sock, _wlock, 0x1, str(_d.get('data') or '').encode('utf-8'))\n"
        "            elif _op == 'bin':\n"
        "                _raw = base64.b64decode(str(_d.get('b64') or ''))\n"
        "                _send_frame(_sock, _wlock, 0x2, _raw)\n"
        "            elif _op == 'close':\n"
        "                _code = int(_d.get('code') or 1000)\n"
        "                _reason = str(_d.get('reason') or '')[:120].encode('utf-8')\n"
        "                try:\n"
        "                    _send_frame(_sock, _wlock, 0x8, struct.pack('!H', _code) + _reason)\n"
        "                except Exception:\n"
        "                    pass\n"
        "                _shutdown_sock()\n"
        "        except Exception:\n"
        "            _shutdown_sock()\n"
        "    _comm.on_msg(_on_comm_msg)\n"
        "    _comm.on_close(lambda _m: _shutdown_sock())\n"
        "    def _recv_n(n):\n"
        "        while len(_leftover) < n:\n"
        "            _chunk = _sock.recv(max(4096, n - len(_leftover)))\n"
        "            if not _chunk:\n"
        "                return None\n"
        "            _leftover.extend(_chunk)\n"
        "        _out = bytes(_leftover[:n])\n"
        "        del _leftover[:n]\n"
        "        return _out\n"
        "    def _reader():\n"
        "        _fop = None\n"
        "        _fbuf = bytearray()\n"
        "        _close_code = 1000\n"
        "        _close_reason = ''\n"
        "        try:\n"
        "            while not _closed['v']:\n"
        "                _h = _recv_n(2)\n"
        "                if _h is None:\n"
        "                    break\n"
        "                _fin = bool(_h[0] & 0x80)\n"
        "                _op = _h[0] & 0x0F\n"
        "                _msk = bool(_h[1] & 0x80)\n"
        "                _ln = _h[1] & 0x7F\n"
        "                if _ln == 126:\n"
        "                    _e = _recv_n(2)\n"
        "                    if _e is None: break\n"
        "                    _ln = struct.unpack('!H', _e)[0]\n"
        "                elif _ln == 127:\n"
        "                    _e = _recv_n(8)\n"
        "                    if _e is None: break\n"
        "                    _ln = struct.unpack('!Q', _e)[0]\n"
        "                if _ln > _MAX or (len(_fbuf) + _ln) > _MAX:\n"
        "                    _close_code = 1009\n"
        "                    _close_reason = 'Frame too large'\n"
        "                    break\n"
        "                _mk = _recv_n(4) if _msk else None\n"
        "                if _msk and _mk is None: break\n"
        "                _pl = _recv_n(_ln)\n"
        "                if _pl is None: break\n"
        "                if _msk and _mk:\n"
        "                    _pl = bytes(b ^ _mk[i & 3] for i, b in enumerate(_pl))\n"
        "                if _op == 0x8:\n"
        "                    if len(_pl) >= 2:\n"
        "                        _close_code = struct.unpack('!H', _pl[:2])[0]\n"
        "                        _close_reason = _pl[2:].decode('utf-8', errors='replace')[:120]\n"
        "                    try:\n"
        "                        _send_frame(_sock, _wlock, 0x8, _pl[:2] if len(_pl) >= 2 else struct.pack('!H', 1000))\n"
        "                    except Exception:\n"
        "                        pass\n"
        "                    break\n"
        "                if _op == 0x9:\n"
        "                    try:\n"
        "                        _send_frame(_sock, _wlock, 0xA, _pl)\n"
        "                    except Exception:\n"
        "                        pass\n"
        "                    continue\n"
        "                if _op == 0xA:\n"
        "                    continue\n"
        "                if _op in (0x1, 0x2):\n"
        "                    if _fin and _fop is None:\n"
        "                        if _op == 0x1:\n"
        "                            _comm.send({'op': 'text', 'data': _pl.decode('utf-8', errors='replace')})\n"
        "                        else:\n"
        "                            _comm.send({'op': 'bin', 'b64': base64.b64encode(_pl).decode('ascii')})\n"
        "                    else:\n"
        "                        _fop = _op\n"
        "                        _fbuf = bytearray(_pl)\n"
        "                        if _fin:\n"
        "                            _full = bytes(_fbuf); _fbuf = bytearray(); _cur = _fop; _fop = None\n"
        "                            if _cur == 0x1:\n"
        "                                _comm.send({'op': 'text', 'data': _full.decode('utf-8', errors='replace')})\n"
        "                            else:\n"
        "                                _comm.send({'op': 'bin', 'b64': base64.b64encode(_full).decode('ascii')})\n"
        "                elif _op == 0x0 and _fop is not None:\n"
        "                    _fbuf.extend(_pl)\n"
        "                    if _fin:\n"
        "                        _full = bytes(_fbuf); _fbuf = bytearray(); _cur = _fop; _fop = None\n"
        "                        if _cur == 0x1:\n"
        "                            _comm.send({'op': 'text', 'data': _full.decode('utf-8', errors='replace')})\n"
        "                        else:\n"
        "                            _comm.send({'op': 'bin', 'b64': base64.b64encode(_full).decode('ascii')})\n"
        "        except Exception as _re:\n"
        "            _close_code = 1011\n"
        "            _close_reason = str(_re)[:120]\n"
        "        finally:\n"
        "            _was_closed = _closed['v']\n"
        "            _shutdown_sock()\n"
        "            if not _was_closed:\n"
        "                try:\n"
        "                    _comm.send({'op': 'close', 'code': _close_code, 'reason': _close_reason})\n"
        "                except Exception:\n"
        "                    pass\n"
        "            try:\n"
        "                _comm.close()\n"
        "            except Exception:\n"
        "                pass\n"
        "    _t = threading.Thread(target=_reader, daemon=True)\n"
        "    _reg[_cid] = (_comm, _sock, _t)\n"
        "    _t.start()\n"
        "    sys.stdout.write('COLAB_WS_OPEN ' + json.dumps({'comm_id': _cid, 'protocol': _resp_h.get('sec-websocket-protocol', '')}, ensure_ascii=False) + '\\n')\n"
        "    sys.stdout.flush()\n"
        "_colab_ws_relay_start()\n"
        "del _colab_ws_relay_start\n"
    )


class _RemoteWebSocketBridge:
    """Full-duplex WebSocket bridge over a pooled Colab Jupyter relay kernel via ipykernel Comm."""

    def __init__(
        self,
        *,
        slot: _ServiceRelaySlot | None,
        rt,
        use_pool: bool,
        comm_id: str,
        protocol: str,
        on_text,
        on_bytes,
        on_close,
    ):
        self._slot = slot
        self._rt = rt
        self._use_pool = use_pool
        self.comm_id = comm_id
        self.protocol = protocol or ""
        self._on_text = on_text
        self._on_bytes = on_bytes
        self._on_close = on_close
        self._send_lock = threading.Lock()
        self._close_lock = threading.Lock()
        self._closed = False
        self._healthy = True
        self._done = threading.Event()
        self._ws = getattr(getattr(getattr(rt, "_kernel_client", None), "_manager", None), "client", None)
        self._reader = threading.Thread(target=self._pump_iopub, name=f"colab-ws-{comm_id[:8]}", daemon=True)
        self._reader.start()

    def _send_comm(self, data: dict) -> bool:
        with self._send_lock:
            if self._closed:
                return False
            ws = self._ws
            if ws is None:
                return False
            try:
                msg = ws.session.msg("comm_msg", {"comm_id": self.comm_id, "data": data})
                ws.shell_channel.send(msg)
                return True
            except Exception:
                self._healthy = False
                return False

    def send_text(self, text: str) -> bool:
        return self._send_comm({"op": "text", "data": str(text)})

    def send_bytes(self, data: bytes) -> bool:
        return self._send_comm({"op": "bin", "b64": base64.b64encode(bytes(data)).decode("ascii")})

    def _finish_slot(self) -> None:
        slot = self._slot
        rt = self._rt
        self._slot = None
        self._rt = None
        if self._use_pool and slot is not None:
            _SERVICE_RELAY_POOL.release(slot, healthy=self._healthy)
        elif rt is not None:
            try:
                rt.stop()
            except Exception:
                pass

    def _notify_close_once(self, code: int, reason: str, *, from_remote: bool) -> None:
        with self._close_lock:
            if self._closed:
                return
            self._closed = True
        self._done.set()
        if from_remote and callable(self._on_close):
            try:
                self._on_close(code, reason)
            except Exception:
                pass

    def _pump_iopub(self) -> None:
        ws = self._ws
        close_code = 1000
        close_reason = ""
        try:
            while not self._closed:
                if ws is None:
                    close_code, close_reason = 1011, "Relay kernel socket unavailable"
                    self._healthy = False
                    break
                ready = getattr(ws, "connection_ready", None)
                if ready is not None and callable(getattr(ready, "is_set", None)) and not ready.is_set():
                    close_code, close_reason = 1011, "Colab tunnel disconnected"
                    self._healthy = False
                    break
                try:
                    msg = ws.get_iopub_msg(timeout=0.25)
                except Exception:
                    continue
                if not isinstance(msg, dict):
                    continue
                mtype = (msg.get("header") or {}).get("msg_type")
                content = msg.get("content") or {}
                if content.get("comm_id") != self.comm_id:
                    continue
                if mtype == "comm_close":
                    break
                if mtype != "comm_msg":
                    continue
                payload = content.get("data")
                if not isinstance(payload, dict):
                    continue
                op = payload.get("op")
                if op == "text":
                    if callable(self._on_text):
                        try:
                            self._on_text(str(payload.get("data") or ""))
                        except Exception:
                            break
                elif op == "bin":
                    if callable(self._on_bytes):
                        try:
                            raw = base64.b64decode(str(payload.get("b64") or ""))
                            self._on_bytes(raw)
                        except Exception:
                            break
                elif op == "close":
                    close_code = int(payload.get("code") or 1000)
                    close_reason = str(payload.get("reason") or "")[:120]
                    break
        finally:
            self._notify_close_once(close_code, close_reason, from_remote=True)
            self._finish_slot()

    def close(self, code: int = 1000, reason: str = "") -> None:
        already = False
        with self._close_lock:
            if self._closed:
                already = True
            else:
                self._closed = True
        if not already:
            ws = self._ws
            if ws is not None:
                try:
                    with self._send_lock:
                        msg = ws.session.msg(
                            "comm_msg",
                            {"comm_id": self.comm_id, "data": {"op": "close", "code": int(code), "reason": str(reason)[:120]}},
                        )
                        ws.shell_channel.send(msg)
                except Exception:
                    self._healthy = False
            self._done.set()
            if self._reader.is_alive() and threading.current_thread() is not self._reader:
                self._reader.join(timeout=1.5)
            self._finish_slot()


def open_ws_service(
    connection: dict,
    *,
    port: int,
    path: str,
    headers: dict[str, str] | None = None,
    protocols: list[str] | None = None,
    on_text,
    on_bytes,
    on_close,
    connect_timeout: float = 15.0,
    runtime_factory=None,
) -> _RemoteWebSocketBridge:
    """Open a full-duplex WebSocket relay to ws://127.0.0.1:<port><path> inside a warm Colab VM."""
    p, _m, clean_path = _validate_proxy_target(port, "GET", path)
    eff_factory = ColabRuntime if runtime_factory is None else runtime_factory
    use_pool = runtime_factory is None
    extra_secrets = tuple(s for s in (connection.get("token"),) if isinstance(s, str) and len(s) >= 8)
    max_attempts = 2 if use_pool else 1

    for attempt in range(max_attempts):
        comm_id = f"ws-{uuid4().hex[:16]}"
        script = _build_ws_relay_script(
            p,
            clean_path,
            comm_id,
            headers=headers,
            protocols=protocols,
            connect_timeout=connect_timeout,
        )
        slot: _ServiceRelaySlot | None = None
        rt = None
        try:
            if use_pool:
                slot = _SERVICE_RELAY_POOL.acquire(connection, runtime_factory=eff_factory)
                rt = slot.rt
            else:
                rt = eff_factory(connection["url"], connection["token"], kernel_id=None)
                _ensure_runtime_connected(rt)

            outputs = rt.execute_code(script, timeout=max(10.0, float(connect_timeout or 15.0) + 10.0))
            for item in outputs or []:
                if isinstance(item, dict) and item.get("output_type") == "error":
                    raise _extract_error_problem(item, "ws_proxy", code="ws_proxy_error", extra_secrets=extra_secrets)

            stdout_txt = "".join(
                item.get("text", "")
                for item in (outputs or [])
                if isinstance(item, dict) and item.get("name") == "stdout" and isinstance(item.get("text"), str)
            )
            opened_meta = None
            err_meta = None
            for line in stdout_txt.splitlines():
                if line.startswith(_WS_OPEN_PREFIX):
                    try:
                        opened_meta = json.loads(line[len(_WS_OPEN_PREFIX) :])
                    except ValueError:
                        opened_meta = {"comm_id": comm_id, "protocol": ""}
                elif line.startswith(_WS_ERR_PREFIX):
                    try:
                        err_meta = json.loads(line[len(_WS_ERR_PREFIX) :])
                    except ValueError:
                        err_meta = {"status": 502, "message": line[len(_WS_ERR_PREFIX) :]}

            if err_meta is not None:
                st = int(err_meta.get("status") or 502)
                msg = _redact(err_meta.get("message") or "WebSocket handshake failed", extra_secrets)
                if use_pool and slot is not None:
                    _SERVICE_RELAY_POOL.release(slot, healthy=True)
                elif rt is not None:
                    try:
                        rt.stop()
                    except Exception:
                        pass
                raise colab_backend.Problem(
                    st if 400 <= st < 600 else 502,
                    f"无法建立 Colab 内部 WebSocket 连接（127.0.0.1:{p}{clean_path}）：{msg}",
                    code="ws_handshake_failed",
                    detail=msg,
                )

            if opened_meta is None:
                raise colab_backend.Problem(
                    502,
                    f"Colab 内部 WebSocket（127.0.0.1:{p}{clean_path}）未返回握手就绪信号。",
                    code="ws_handshake_failed",
                )

            return _RemoteWebSocketBridge(
                slot=slot,
                rt=rt,
                use_pool=use_pool,
                comm_id=str(opened_meta.get("comm_id") or comm_id),
                protocol=str(opened_meta.get("protocol") or ""),
                on_text=on_text,
                on_bytes=on_bytes,
                on_close=on_close,
            )
        except colab_backend.Problem:
            raise
        except Exception as exc:
            if use_pool and slot is not None:
                _SERVICE_RELAY_POOL.release(slot, healthy=False)
            elif rt is not None:
                try:
                    rt.stop()
                except Exception:
                    pass
            if attempt + 1 < max_attempts:
                continue
            raise colab_backend.Problem(
                502,
                f"Colab WebSocket 代理建立失败：{type(exc).__name__}",
                code="ws_proxy_transport_error",
                detail=_redact(str(exc), extra_secrets),
            ) from exc
    raise colab_backend.Problem(502, "Colab WebSocket 代理重试失败。", code="ws_proxy_transport_error")
