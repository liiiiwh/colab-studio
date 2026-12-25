"""Colab inference workbench and OpenAI/sync/async/WebSocket HTTP API (loopback + optional LAN 0.0.0.0)."""
import argparse
import errno
import fcntl
import hashlib
import hmac
import ipaddress
import json
import logging
import os
import re
import secrets
import signal
import socket
import subprocess
import time
from datetime import datetime, timezone
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock
from urllib.parse import parse_qsl, parse_qs, quote, urlencode, urlsplit

import colab_backend
import drive_state
import hub
import kernel_step
import notebooks
import pi_agent
import runners
from colab_backend import Login, Problem, redact_secrets
from jobs import Jobs

logger = logging.getLogger(__name__)

VERSION = "0.1.37"
ROOT = Path(__file__).resolve().parent
_STUDIO_HOME = os.environ.get("COLAB_STUDIO_HOME", "").strip()
_BASE_DIR = Path(_STUDIO_HOME).expanduser().resolve() if _STUDIO_HOME else ROOT.parent
DATA = _BASE_DIR / ".colab-panel"
KEY = _BASE_DIR / ".local-inference-key"
FILES = (
    "app.py",
    "cli.py",
    "start.py",
    "start.sh",
    "打开推理台.command",
    "colab_backend.py",
    "drive_state.py",
    "hub.py",
    "notebooks.py",
    "pi_agent.py",
    "pi-runtime/pi-bridge.mjs",
    "runners.py",
    "kernel_step.py",
    "jobs.py",
    "web/index.html",
    "web/panel.js",
    "web/style.css",
    "web/preview-sandbox.html",
)
BUILD = "colab-panel-v12-" + hashlib.sha256(
    b"".join((ROOT / n).read_bytes() for n in FILES if (ROOT / n).is_file())
).hexdigest()[:12]

CSP = (
    "default-src 'none'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "connect-src 'self'; "
    "img-src 'self' data: blob:; "
    "media-src 'self' blob:; "
    "frame-src 'self'; "
    "frame-ancestors 'none'; "
    "form-action 'none'; "
    "base-uri 'none'"
)
PREVIEW_SANDBOX_CSP = (
    "default-src 'none'; "
    "script-src 'unsafe-inline' 'unsafe-eval' 'wasm-unsafe-eval' blob: data: https:; "
    "style-src 'unsafe-inline' blob: data: https:; "
    "img-src data: blob: https:; "
    "media-src data: blob: https:; "
    "font-src data: blob: https:; "
    "connect-src data: blob: https:; "
    "worker-src blob: https:; "
    "child-src blob: data:; "
    "frame-ancestors 'self'"
)
MAX_INFER_BODY = 36 * 1024 * 1024


class _RedactingFormatter(logging.Formatter):
    def format(self, record):
        return redact_secrets(super().format(record))


def configure_logging():
    root_logger = logging.getLogger()
    formatter = _RedactingFormatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not root_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
        root_logger.setLevel(logging.INFO)
    else:
        for handler in root_logger.handlers:
            handler.setFormatter(formatter)


def save_summary(data_dir, name, values):
    with NamedTemporaryFile(mode="w", dir=data_dir, delete=False) as tmp:
        json.dump(values, tmp, ensure_ascii=False)
    os.replace(tmp.name, data_dir / name)


_CGNAT_NET = ipaddress.ip_network("100.64.0.0/10")
_MDNS_HOST_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.local$", re.IGNORECASE)


def _split_host_port(raw_host: str) -> tuple[str | None, int | None]:
    raw = str(raw_host or "").strip()
    if not raw or any(ch in raw for ch in (" ", "\t", "/", "@", "\\")):
        return None, None
    if raw.startswith("["):
        end = raw.find("]")
        if end < 0:
            return None, None
        hostname = raw[1:end]
        rest = raw[end + 1 :]
        if not rest.startswith(":") or not rest[1:].isdigit():
            return None, None
        return hostname, int(rest[1:])
    if raw.count(":") != 1:
        return None, None
    hostname, port_s = raw.rsplit(":", 1)
    if not hostname or not port_s.isdigit():
        return None, None
    return hostname, int(port_s)


_VALID_HOST_RE = re.compile(
    r"^(?:\[[0-9a-fA-F:]+\]|[a-zA-Z0-9](?:[a-zA-Z0-9.-]{0,251}[a-zA-Z0-9])?)(?::(\d{1,5}))?$"
)


def _is_valid_host_header(raw_host: str) -> bool:
    """Validate syntactically safe HTTP Host header (hostname / IPv4 / [IPv6], optional :port)."""
    raw = str(raw_host or "").strip()
    if not raw or len(raw) > 260:
        return False
    m = _VALID_HOST_RE.fullmatch(raw)
    if not m:
        return False
    if m.group(1) is not None:
        port = int(m.group(1))
        if port < 1 or port > 65535:
            return False
    return True


def _is_lan_host(raw_host: str, expected_port: int) -> bool:
    """Allow RFC1918 / link-local / CGNAT(Tailscale) / mDNS .local hosts on expected_port (rejects public DNS rebinding)."""
    hostname, port = _split_host_port(raw_host)
    if not hostname or port != int(expected_port):
        return False
    low = hostname.lower()
    if low in ("localhost", "127.0.0.1", "::1"):
        return False
    if _MDNS_HOST_RE.fullmatch(low):
        return True
    try:
        ip = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    if ip.is_loopback:
        return False
    if ip.is_private or ip.is_link_local:
        return True
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT_NET:
        return True
    return False


def _is_loopback_client(client_address) -> bool:
    if not isinstance(client_address, (tuple, list)) or not client_address:
        return False
    raw = str(client_address[0] or "").strip()
    if raw.startswith("::ffff:"):
        raw = raw[len("::ffff:") :]
    try:
        return ipaddress.ip_address(raw).is_loopback
    except ValueError:
        return raw in ("127.0.0.1", "::1")


def _detect_lan_ip() -> str | None:
    """Return the host's primary physical LAN IPv4 address (prefers en0/en1 on macOS so TUN/VPN won't shadow LAN)."""
    for iface in ("en0", "en1", "en2"):
        try:
            proc = subprocess.run(
                ["/usr/sbin/ipconfig", "getifaddr", iface],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            cand = (proc.stdout or "").strip()
            if cand:
                parsed = ipaddress.ip_address(cand)
                if isinstance(parsed, ipaddress.IPv4Address) and not parsed.is_loopback and not parsed.is_link_local:
                    return cand
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            ip = sock.getsockname()[0]
        parsed = ipaddress.ip_address(ip)
        if not parsed.is_loopback and not parsed.is_link_local:
            return ip
    except OSError:
        pass
    return None


def open_desktop(url):
    try:
        return (
            subprocess.run(
                ["/usr/bin/open", url],
                timeout=10,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


def _seed_hf_token_from_drive(drive_mgr, hub_client):
    tok = drive_mgr.get_hf_token()
    if not tok:
        return
    if not hasattr(hub_client, "keyring") or not hasattr(hub_client, "HF_KEY"):
        return
    try:
        existing = hub_client.keyring.get_password(hub_client.HF_KEY, "read-token")
        if existing != tok:
            hub_client.keyring.set_password(hub_client.HF_KEY, "read-token", tok)
    except Exception as exc:
        logger.debug("Skipping local HF keychain seed: %s", redact_secrets(exc))


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(60)
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    def log_message(self, fmt, *args):
        logger.debug("HTTP %s - %s", self.address_string(), fmt % args)

    def _data_dir(self):
        return getattr(self.server, "data_dir", DATA)

    def _backend(self):
        return getattr(self.server, "backend", colab_backend)

    def _hub(self):
        return getattr(self.server, "hub", hub)

    def _notebooks(self):
        store = getattr(self.server, "notebooks", None)
        if store is None:
            store = notebooks.NotebookStore(self._data_dir() / "notebooks")
            self.server.notebooks = store
        return store

    def _drive_state(self):
        mgr = getattr(self.server, "drive_state", None)
        if mgr is None:
            data_dir = self._data_dir()
            mgr = drive_state.DriveStateManager(data_dir, data_dir / "pi-agent", data_dir / "notebooks")
            self.server.drive_state = mgr
        if getattr(mgr, "active_sessions_getter", None) is None:
            pi = getattr(self.server, "pi", None)
            if pi is not None and hasattr(pi, "active_session_ids"):
                mgr.active_sessions_getter = pi.active_session_ids
        return mgr

    def _pi(self):
        assistant = getattr(self.server, "pi", None)
        if assistant is None:
            data_dir = self._data_dir()
            hub_client = self._hub()
            fetcher = getattr(hub_client, "fetch_repo_docs", hub.fetch_repo_docs)
            assistant = pi_agent.PiAssistant(self._notebooks(), data_dir / "pi-agent", doc_fetcher=fetcher)
            self.server.pi = assistant
        return assistant

    def _sync_notebook_to_drive(self, backend, store, drive_mgr, pi, nb):
        sess_path = pi.agent_dir / "sessions" / f"{nb['id']}.jsonl"
        nb_id_str = str(nb.get("id") or "")
        active_sids = pi.active_session_ids() if hasattr(pi, "active_session_ids") else set()
        # Never upload a live session .jsonl mid-turn (e.g. when Pi calls update_notebook before test_notebook);
        # wait until the turn finishes or idle reconcile_all runs so Drive never races against active writes.
        has_sess = sess_path.is_file() and (nb_id_str not in active_sids)
        sess_size = 0
        if has_sess:
            try:
                sess_size = sess_path.stat().st_size
            except OSError:
                has_sess = False
        # Sync small session files inline; offload large (>2 MiB) session logs to a background resumable upload
        # so Pi chat replies and notebook edits never stall waiting on a multi-MB Drive upload.
        defer_large_session = bool(
            has_sess
            and sess_size > drive_state.RESUMABLE_UPLOAD_THRESHOLD
            and not drive_mgr._is_file_sig_synced(sess_path)
        )
        sync_res = drive_mgr.sync_best_effort(
            backend,
            lambda sess: drive_mgr.push_notebook(
                sess,
                nb,
                ipynb=notebooks.export_ipynb(nb),
                session_file=sess_path if (has_sess and not defer_large_session) else None,
            ),
        )
        if sync_res.get("ok"):
            nb = store.mark_synced(
                nb["id"],
                drive_file_id=sync_res.get("drive_file_id"),
                drive_ipynb_file_id=sync_res.get("drive_ipynb_file_id"),
            )
            if defer_large_session:
                nb_id_bg = str(nb["id"])
                def _bg_push_session():
                    try:
                        drive_mgr.sync_best_effort(
                            backend,
                            lambda sess: drive_mgr.push_session_file(sess, nb_id_bg, sess_path),
                        )
                    except Exception as exc:
                        logger.warning("Background session Drive sync failed for %s: %s", nb_id_bg, redact_secrets(exc))
                import threading
                threading.Thread(target=_bg_push_session, name=f"drive-sess-{nb_id_bg[:12]}", daemon=True).start()
        return nb, sync_res

    def _base_headers(self, extra_headers=None, *, csp=None):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", CSP if csp is None else csp)
        for k, v in (extra_headers or ()):
            self.send_header(k, v)

    def send(self, status, data, mime="application/json", extra_headers=None, *, csp=None):
        content = json.dumps(data, ensure_ascii=False).encode("utf-8") if mime == "application/json" else data
        self.send_response(status)
        if mime.startswith(("text/", "application/json", "application/javascript")):
            self.send_header("Content-Type", mime + "; charset=utf-8")
        else:
            self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self._base_headers(extra_headers, csp=csp)
        self.end_headers()
        self.wfile.write(content)

    def send_file(self, path: Path, mime: str):
        size = path.stat().st_size
        range_hdr = self.headers.get("Range")
        start, end = 0, size - 1
        status = 200
        extra = [
            ("Accept-Ranges", "bytes"),
            ("Content-Disposition", f'inline; filename="{path.name}"'),
        ]
        if range_hdr and size > 0:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", range_hdr.strip())
            if match:
                s_raw, e_raw = match.group(1), match.group(2)
                if s_raw == "" and e_raw != "":
                    length = int(e_raw)
                    start = max(0, size - length)
                    end = size - 1
                elif s_raw != "":
                    start = int(s_raw)
                    end = int(e_raw) if e_raw != "" else size - 1
                if start >= size or end < start:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.send_header("Content-Length", "0")
                    self._base_headers()
                    self.end_headers()
                    return
                end = min(end, size - 1)
                status = 206
                extra.append(("Content-Range", f"bytes {start}-{end}/{size}"))

        length = max(0, end - start + 1) if size > 0 else 0
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(length))
        self._base_headers(extra)
        self.end_headers()
        if length == 0:
            return
        with path.open("rb") as src:
            src.seek(start)
            remaining = length
            while remaining > 0:
                chunk = src.read(min(65536, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def body(self, limit=750000):
        if self.headers.get_content_type() != "application/json":
            raise Problem(415, "请使用 application/json。")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= limit:
                raise Problem(413, "请求大小超出限制。")
            obj = json.loads(self.rfile.read(length))
            if not isinstance(obj, dict):
                raise ValueError
            return obj
        except Problem:
            raise
        except (ValueError, UnicodeError, RecursionError):
            raise Problem(400, "JSON 对象无效。") from None

    def optional_body(self, limit=8192):
        raw_len = self.headers.get("Content-Length")
        if not raw_len or raw_len == "0":
            return {}
        return self.body(limit=limit)

    def _raw_body(self, limit=MAX_INFER_BODY) -> bytes:
        raw_len = self.headers.get("Content-Length")
        if not raw_len or raw_len == "0":
            return b""
        try:
            length = int(raw_len)
        except ValueError:
            raise Problem(400, "无效的 Content-Length。") from None
        if length < 0 or length > limit:
            raise Problem(413, "请求大小超出限制。")
        return self.rfile.read(length) if length > 0 else b""

    def _proxy_service_stream(
        self,
        jobs_mgr,
        *,
        notebook_id: str | None = None,
        model: str | None = None,
        method: str = "GET",
        subpath: str = "/health",
        raw_body: bytes = b"",
        req_headers: dict | None = None,
    ):
        headers_sent = False
        cancel_ev = Event()
        client_gone = False

        def _on_head(status_code: int, resp_headers: dict):
            nonlocal headers_sent
            if headers_sent:
                return
            headers_sent = True
            self.close_connection = True
            self.send_response(int(status_code or 200))
            ct = None
            extra = [("X-Accel-Buffering", "no"), ("Connection", "close")]
            for k, v in (resp_headers or {}).items():
                lk = str(k or "").lower()
                if lk == "content-type":
                    ct = str(v)
                elif lk in (
                    "content-disposition",
                    "content-range",
                    "accept-ranges",
                    "etag",
                    "cache-control",
                    "x-request-id",
                    "openai-model",
                    "openai-processing-ms",
                ):
                    extra.append((str(k), str(v)))
            self.send_header("Content-Type", ct or "application/octet-stream")
            self._base_headers(extra)
            self.end_headers()
            try:
                self.wfile.flush()
            except OSError:
                cancel_ev.set()

        def _on_chunk(chunk: bytes):
            nonlocal client_gone
            if not chunk or client_gone:
                return
            try:
                self.wfile.write(chunk)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                client_gone = True
                cancel_ev.set()

        try:
            jobs_mgr.stream_service_request(
                notebook_id=notebook_id,
                model=model,
                method=method,
                path=subpath,
                headers=req_headers or {},
                body=raw_body,
                on_head=_on_head,
                on_chunk=_on_chunk,
                cancel_event=cancel_ev,
            )
        except Exception as exc:
            if type(exc).__name__ == "Cancelled" or client_gone:
                return
            if headers_sent:
                logger.debug("Streaming service proxy ended after headers sent: %s", redact_secrets(exc))
                return
            raise

    def _is_ws_upgrade_request(self) -> bool:
        upg = str(self.headers.get("Upgrade") or "").strip().lower()
        conn = str(self.headers.get("Connection") or "").strip().lower()
        key = str(self.headers.get("Sec-WebSocket-Key") or "").strip()
        return upg == "websocket" and "upgrade" in conn and bool(key)

    def _proxy_service_websocket(
        self,
        jobs_mgr,
        *,
        notebook_id: str,
        subpath: str,
        req_headers: dict | None = None,
    ):
        ws_key = str(self.headers.get("Sec-WebSocket-Key") or "").strip()
        if not ws_key:
            raise Problem(400, "缺少 Sec-WebSocket-Key 请求头。", code="invalid_websocket_handshake")
        raw_protos = str(self.headers.get("Sec-WebSocket-Protocol") or "")
        protocols = [p.strip() for p in raw_protos.split(",") if p.strip()][:8]
        sock = self.connection
        write_lock = Lock()
        upgraded = Event()
        early_frames: list[tuple[int, bytes]] = []
        remote_closed = Event()

        def _send_client_frame(opcode: int, payload: bytes):
            frame = kernel_step.ws_encode_frame(opcode, payload, masked=False)
            with write_lock:
                if not upgraded.is_set():
                    early_frames.append((opcode, payload))
                    return
                try:
                    sock.sendall(frame)
                except OSError:
                    remote_closed.set()

        def _on_text(text: str):
            _send_client_frame(0x1, str(text).encode("utf-8"))

        def _on_bytes(data: bytes):
            _send_client_frame(0x2, bytes(data))

        def _on_close(code: int, reason: str):
            import struct as _struct
            c = int(code or 1000)
            if not (1000 <= c <= 4999) or c in (1005, 1006, 1015):
                c = 1000
            pl = _struct.pack("!H", c) + str(reason or "")[:120].encode("utf-8")
            _send_client_frame(0x8, pl)
            remote_closed.set()
            try:
                sock.shutdown(1)
            except OSError:
                pass

        bridge = jobs_mgr.open_service_websocket(
            notebook_id=notebook_id,
            path=subpath,
            headers=req_headers or {},
            protocols=protocols,
            on_text=_on_text,
            on_bytes=_on_bytes,
            on_close=_on_close,
        )

        accept_val = kernel_step.ws_compute_accept(ws_key)
        resp_lines = [
            "HTTP/1.1 101 Switching Protocols",
            "Upgrade: websocket",
            "Connection: Upgrade",
            f"Sec-WebSocket-Accept: {accept_val}",
        ]
        if getattr(bridge, "protocol", ""):
            resp_lines.append(f"Sec-WebSocket-Protocol: {bridge.protocol}")
        handshake_bytes = ("\r\n".join(resp_lines) + "\r\n\r\n").encode("ascii")

        self.close_connection = True
        try:
            with write_lock:
                sock.sendall(handshake_bytes)
                upgraded.set()
                for op, pl in early_frames:
                    sock.sendall(kernel_step.ws_encode_frame(op, pl, masked=False))
                early_frames.clear()
        except OSError:
            bridge.close(1006, "Client disconnected during upgrade")
            return

        try:
            sock.settimeout(1.0)
        except OSError:
            pass

        def _reply_pong(ping_payload: bytes):
            with write_lock:
                try:
                    sock.sendall(kernel_step.ws_encode_frame(0xA, ping_payload, masked=False))
                except OSError:
                    remote_closed.set()

        try:
            while not remote_closed.is_set():
                msg = kernel_step.ws_read_message(sock, expect_masked=True, on_ping=_reply_pong)
                if msg is None:
                    break
                kind, data = msg
                if kind == "text":
                    if not bridge.send_text(data):
                        break
                elif kind == "bin":
                    if not bridge.send_bytes(data):
                        break
                elif kind == "close":
                    c_code, c_reason = data
                    bridge.close(c_code, c_reason)
                    break
        finally:
            bridge.close(1000, "")

    def _cookie_session(self):
        raw = self.headers.get("Cookie")
        if not raw:
            return ""
        jar = SimpleCookie()
        try:
            jar.load(raw)
        except Exception:
            return ""
        morsel = jar.get("panel_session")
        return morsel.value if morsel else ""

    def _ui_cookie_header(self, token):
        return [("Set-Cookie", f"panel_session={token}; HttpOnly; SameSite=Strict; Path=/")]

    def route(self):
        method, s = self.command, self.server
        parsed = urlsplit(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)

        loopback_host = f"127.0.0.1:{s.server_port}"
        preview_host = f"localhost:{s.server_port}"
        bind_host = getattr(s, "bind_host", None)
        if not bind_host:
            srv_addr = getattr(s, "server_address", None)
            bind_host = srv_addr[0] if isinstance(srv_addr, tuple) and srv_addr else "127.0.0.1"
        allow_lan = str(bind_host).strip() not in ("127.0.0.1", "::1", "localhost")
        req_hosts = self.headers.get_all("Host")
        if method == "GET" and path == "/preview-sandbox" and req_hosts == [preview_host]:
            # Cross-origin isolated loopback alias strictly for /preview-sandbox:
            # has zero access to 127.0.0.1 cookies/session/API while being a real Secure Context
            # so browser media APIs (getUserMedia camera/microphone) work safely.
            origin_hdr = self.headers.get("Origin")
            if origin_hdr not in (None, "http://" + loopback_host, "http://" + preview_host):
                raise Problem(403, "只接受本机同源请求。")
            sandbox_path = ROOT / "web" / "preview-sandbox.html"
            if not sandbox_path.is_file():
                raise Problem(404, "预览沙箱页面缺失。")
            cross_csp = PREVIEW_SANDBOX_CSP.replace(
                "frame-ancestors 'self'",
                f"frame-ancestors 'self' http://{loopback_host}",
            )
            return self.send(200, sandbox_path.read_bytes(), "text/html", csp=cross_csp)

        is_external_host_req = False
        if req_hosts == [loopback_host]:
            host = loopback_host
        elif allow_lan and isinstance(req_hosts, list) and len(req_hosts) == 1 and _is_valid_host_header(req_hosts[0]):
            host = req_hosts[0].strip()
            is_external_host_req = True
        else:
            raise Problem(400, "请使用启动时显示的本机或局域网地址。")

        raw_xfh = str(self.headers.get("X-Forwarded-Host") or "").split(",")[0].strip()
        forwarded_host = raw_xfh if (allow_lan and raw_xfh and _is_valid_host_header(raw_xfh)) else ""
        effective_host = forwarded_host or host
        origin_hdr = self.headers.get("Origin")
        sfs = self.headers.get("Sec-Fetch-Site")
        allowed_origin_hosts = {host}
        if forwarded_host:
            allowed_origin_hosts.add(forwarded_host)
        allowed_origins = {None}
        for oh in allowed_origin_hosts:
            allowed_origins.add("http://" + oh)
            if allow_lan:
                allowed_origins.add("https://" + oh)
        origin_valid_http = False
        origin_host_only = ""
        if isinstance(origin_hdr, str) and origin_hdr:
            try:
                ou = urlsplit(origin_hdr)
                if ou.scheme in ("http", "https") and ou.netloc and _is_valid_host_header(ou.netloc) and not ou.path and not ou.query:
                    origin_valid_http = True
                    origin_host_only = ou.netloc
            except Exception:
                origin_valid_http = False
        # When bound to 0.0.0.0 (allow_lan), also accept valid http(s) Origin from reverse-proxy / tunnel
        # setups that rewrite Host to 127.0.0.1 without X-Forwarded-Host, as long as not cross-site.
        if origin_hdr not in allowed_origins:
            if not (allow_lan and origin_valid_http and sfs != "cross-site"):
                raise Problem(403, "只接受同源请求。")
            if origin_host_only and not forwarded_host:
                effective_host = origin_host_only
        xfp = str(self.headers.get("X-Forwarded-Proto") or "").split(",")[0].strip().lower()
        req_scheme = "https" if (allow_lan and (xfp == "https" or (origin_hdr and origin_hdr.startswith("https://")))) else "http"

        is_local_client = (not is_external_host_req) and (not forwarded_host) and (not (origin_host_only and origin_host_only != loopback_host)) and _is_loopback_client(getattr(self, "client_address", None))
        auth_enabled = bool(getattr(s, "auth_enabled", False))

        assets = {
            "/": ("index.html", "text/html"),
            "/panel.js": ("panel.js", "text/javascript"),
            "/style.css": ("style.css", "text/css"),
        }
        if method == "GET" and path in assets:
            name, mime = assets[path]
            asset_path = ROOT / "web" / name
            if not asset_path.is_file():
                raise Problem(404, "前端静态资源缺失。")
            if path == "/":
                if allow_lan:
                    page_csp = CSP.replace("connect-src 'self'", "connect-src 'self' ws: wss:")
                else:
                    page_csp = CSP.replace("connect-src 'self'", f"connect-src 'self' ws://{host}")
                if not is_external_host_req and not forwarded_host:
                    page_csp = page_csp.replace("frame-src 'self'", f"frame-src 'self' http://{preview_host}")
            else:
                page_csp = CSP
            return self.send(200, asset_path.read_bytes(), mime, csp=page_csp)

        if method == "GET" and path == "/favicon.ico":
            return self.send(204, b"", "image/x-icon")

        if method == "GET" and path == "/preview-sandbox":
            sandbox_path = ROOT / "web" / "preview-sandbox.html"
            if not sandbox_path.is_file():
                raise Problem(404, "预览沙箱页面缺失。")
            raw_html = sandbox_path.read_text(encoding="utf-8")
            extra_metas = [f'<meta name="colab-studio-host" content="{effective_host}">']
            if allow_lan:
                extra_metas.append('<meta name="colab-studio-open" content="1">')
            if "<head>" in raw_html:
                raw_html = raw_html.replace("<head>", "<head>\n  " + "\n  ".join(extra_metas), 1)
            return self.send(200, raw_html.encode("utf-8"), "text/html", csp=PREVIEW_SANDBOX_CSP)

        if method == "GET" and path == "/health":
            lan_ip = getattr(s, "lan_ip", None)
            if allow_lan and lan_ip is None:
                lan_ip = _detect_lan_ip()
            return self.send(
                200,
                {
                    "version": VERSION,
                    "build": BUILD,
                    "mode": "real",
                    "address": f"http://{loopback_host}",
                    "bind_host": bind_host,
                    "lan_address": f"http://{lan_ip}:{s.server_port}" if (allow_lan and lan_ip) else None,
                    "auth_enabled": auth_enabled,
                    "requires_key": bool(auth_enabled and not is_local_client),
                    "key_file": str(KEY),
                    "runners": list(runners.VALID_RUNNER_INPUTS),
                },
            )

        auth_hdr = self.headers.get("Authorization", "")
        bearer = auth_hdr.removeprefix("Bearer ") if auth_hdr.startswith("Bearer ") else ""
        primary = bool(bearer) and hmac.compare_digest(bearer.encode(), s.key.encode())
        cookie_tok = self._cookie_session()
        now = time.monotonic()

        with s.tokens_lock:
            s.tokens = {k: v for k, v in s.tokens.items() if v[1] > now}
            role = s.tokens.get(bearer, (None, 0))[0]
            cookie_role = s.tokens.get(cookie_tok, (None, 0))[0] if cookie_tok else None

            if path == "/api/ui-session" and method == "POST":
                if auth_enabled and not is_local_client:
                    raise Problem(403, "局域网或公网访问请输入本机 API 密钥解锁。")
                origin_ok = origin_hdr is not None and (
                    origin_hdr in allowed_origins or (allow_lan and origin_valid_http)
                )
                # Browsers omit Sec-Fetch-Site on non-HTTPS LAN/tunnel origins per W3C Fetch Metadata spec,
                # while still sending Origin on POST requests.
                sfs_ok = (sfs == "same-origin") or (allow_lan and sfs is None)
                if not origin_ok or not sfs_ok:
                    raise Problem(403, "仅允许同源推理台页面建立会话。")
                token = secrets.token_urlsafe(32)
                s.tokens[token] = ("ui", now + 8 * 3600)
                return self.send(200, {"session": token}, extra_headers=self._ui_cookie_header(token))

            if path == "/ui/open" and method == "POST":
                if not is_local_client:
                    raise Problem(403, "仅允许本机请求打开桌面浏览器。")
                if self.headers.get("Origin") != "http://" + host or self.headers.get("Sec-Fetch-Site") != "same-origin":
                    raise Problem(403, "请从本机面板点击解锁。")
                if now < s.next_open:
                    raise Problem(429, "已请求打开本机浏览器，请稍候。")
                s.next_open = now + 10
                ticket = secrets.token_urlsafe(32)
                s.tokens[ticket] = ("ticket", now + 60)
                if not open_desktop(f"http://{loopback_host}/#" + ticket):
                    s.tokens.pop(ticket, None)
                    raise Problem(503, "系统浏览器未打开，请双击项目内的打开推理台.command。")
                return self.send(200, {"opened": True})

            if path == "/api/browser-ticket" and method == "POST" and primary:
                ticket = secrets.token_urlsafe(32)
                s.tokens[ticket] = ("ticket", now + 60)
                return self.send(200, {"ticket": ticket})

            if path == "/api/browser-claim" and method == "POST" and role == "ticket":
                del s.tokens[bearer]
                token = secrets.token_urlsafe(32)
                s.tokens[token] = ("ui", now + 8 * 3600)
                return self.send(200, {"session": token}, extra_headers=self._ui_cookie_header(token))

        # Safe GET artifact & ipynb downloads allow HttpOnly SameSite=Strict session cookie in addition to Bearer.
        art_match = re.fullmatch(r"/api/jobs/([0-9a-f]{32})/artifacts/([^/]+)", path)
        if art_match and method == "GET":
            if auth_enabled and not (primary or role == "ui" or cookie_role == "ui"):
                raise Problem(401, "请先解锁推理台或提供本机 API 密钥。")
            art_path, mime = s.jobs.artifact_path(art_match.group(1), art_match.group(2))
            return self.send_file(art_path, mime)

        # Full-duplex WebSocket proxy for /api/notebooks/<id>/service/<ws_path>:
        # accepts Bearer key, HttpOnly panel_session cookie (used by Studio host bridge),
        # or ?api_key=<key> (for external WS clients that cannot set custom headers; stripped before forwarding).
        svc_ws_match = re.fullmatch(r"/api/notebooks/([a-z0-9][a-z0-9_-]{0,63})/service(/.*)?", path)
        if svc_ws_match and method == "GET" and self._is_ws_upgrade_request():
            q_pairs = parse_qsl(parsed.query, keep_blank_values=True)
            q_api_key = ""
            fwd_pairs = []
            for qk, qv in q_pairs:
                if qk == "api_key" and not q_api_key:
                    q_api_key = qv
                else:
                    fwd_pairs.append((qk, qv))
            query_key_ok = bool(q_api_key) and hmac.compare_digest(q_api_key.encode(), s.key.encode())
            if auth_enabled and not (primary or role == "ui" or cookie_role == "ui" or query_key_ok):
                raise Problem(401, "请先解锁推理台或提供本机 API 密钥。")
            nb_id = svc_ws_match.group(1)
            self._notebooks().get(nb_id)
            subpath = svc_ws_match.group(2) or "/"
            if fwd_pairs:
                subpath = f"{subpath}?{urlencode(fwd_pairs)}"
            req_h = {}
            for hk in ("Accept-Language", "X-Request-Id", "User-Agent"):
                hv = self.headers.get(hk)
                if hv:
                    req_h[hk] = hv
            return self._proxy_service_websocket(
                s.jobs,
                notebook_id=nb_id,
                subpath=subpath,
                req_headers=req_h,
            )

        ipynb_match = re.fullmatch(r"/api/notebooks/([a-z0-9][a-z0-9_-]{0,63})/export\.ipynb", path)
        if ipynb_match and method == "GET":
            if auth_enabled and not (primary or role == "ui" or cookie_role == "ui"):
                raise Problem(401, "请先解锁推理台或提供本机 API 密钥。")
            nb = self._notebooks().get(ipynb_match.group(1))
            raw_ipynb = json.dumps(
                notebooks.export_ipynb(nb, app_version=VERSION), ensure_ascii=False, indent=2
            ).encode("utf-8")
            ascii_name, utf8_name = notebooks.export_task_filename(nb, ext=".ipynb")
            disp = f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(utf8_name)}"
            return self.send(
                200,
                raw_ipynb,
                "application/x-ipynb+json",
                extra_headers=[("Content-Disposition", disp)],
            )

        task_export_match = re.fullmatch(r"/api/notebooks/([a-z0-9][a-z0-9_-]{0,63})/export\.json", path)
        if task_export_match and method == "GET":
            if auth_enabled and not (primary or role == "ui" or cookie_role == "ui"):
                raise Problem(401, "请先解锁推理台或提供本机 API 密钥。")
            nb = self._notebooks().get(task_export_match.group(1))
            bundle = notebooks.export_task_bundle(nb, app_version=VERSION)
            ascii_name, utf8_name = notebooks.export_task_filename(nb)
            raw_bundle = json.dumps(bundle, ensure_ascii=False, indent=2).encode("utf-8")
            disp = f"attachment; filename=\"{ascii_name}\"; filename*=UTF-8''{quote(utf8_name)}"
            return self.send(
                200,
                raw_bundle,
                "application/json; charset=utf-8",
                extra_headers=[("Content-Disposition", disp)],
            )

        if auth_enabled and not primary and role != "ui":
            raise Problem(401, "请解锁推理台或提供有效的本机 API 密钥（Authorization: Bearer <key>）。")

        backend = self._backend()
        hub_client = self._hub()
        data_dir = self._data_dir()
        store = self._notebooks()
        drive_mgr = self._drive_state()
        pi = self._pi()

        if path in ("/api/network", "/api/network/test") and method in ("GET", "POST"):
            force = query.get("force", ["0"])[0] in ("1", "true", "yes") or (
                path == "/api/network/test" and method == "POST"
            )
            try:
                return self.send(200, backend.check_connectivity(force=force))
            except TypeError:
                return self.send(200, backend.check_connectivity())
        if path == "/api/network/browser" and method == "POST":
            return self.send(200, {"verified": True, "reason": ""})

        if path == "/api/models/check" and method == "POST":
            body = self.body(4096)
            return self.send(
                200,
                hub_client.resolve_model_target(
                    body.get("repo"),
                    runner=body.get("runner") or "auto",
                    revision=body.get("revision"),
                ),
            )
        if path == "/api/models/search" and method == "POST":
            body = self.body(4096)
            return self.send(
                200,
                {
                    "models": hub_client.search_models(
                        body.get("query"),
                        pipeline_tag=body.get("pipeline_tag"),
                        sort=body.get("sort") or "downloads",
                        limit=body.get("limit") or 10,
                    )
                },
            )
        if path == "/api/models/docs" and method == "POST":
            body = self.body(4096)
            return self.send(
                200,
                hub_client.fetch_repo_docs(body.get("repo"), revision=body.get("revision")),
            )
        if path == "/api/models/file" and method == "POST":
            body = self.body(8192)
            return self.send(
                200,
                hub_client.inspect_repo_file(
                    body.get("repo"),
                    body.get("path"),
                    revision=body.get("revision"),
                    key_prefix=body.get("key_prefix"),
                    limit=body.get("limit") or 80,
                ),
            )
        if path == "/api/models/compare-weights" and method == "POST":
            body = self.body(32768)
            return self.send(
                200,
                hub_client.compare_weight_keys(
                    body.get("source_repo"),
                    body.get("source_path"),
                    body.get("target_repo"),
                    body.get("target_path"),
                    source_revision=body.get("source_revision"),
                    target_revision=body.get("target_revision"),
                    rename_rules=body.get("rename_rules"),
                    strip_prefixes=body.get("strip_prefixes"),
                    scale_suffixes=body.get("scale_suffixes"),
                    limit=body.get("limit") or 30,
                ),
            )
        if path == "/api/github/inspect" and method == "POST":
            body = self.body(8192)
            return self.send(
                200,
                hub_client.inspect_github_file(
                    body.get("repo"),
                    body.get("path") or "",
                    ref=body.get("ref"),
                    search=body.get("search"),
                    start_line=body.get("start_line"),
                    end_line=body.get("end_line"),
                ),
            )
        if path == "/api/models/token" and method == "POST":
            tok = self.body(2048).get("token")
            hub_client.save_token(tok)
            drive_mgr.update_settings({"hf_token": tok})
            sync_res = drive_mgr.sync_best_effort(backend, drive_mgr.push_settings)
            return self.send(200, {"saved": True, "drive_sync": sync_res})

        if path == "/api/settings":
            if method == "GET":
                return self.send(200, drive_mgr.get_settings())
            if method == "PUT":
                body = self.body(8192)
                if isinstance(body.get("hf_token"), str) and body["hf_token"].strip():
                    hub_client.save_token(body["hf_token"].strip())
                pub, _ = drive_mgr.update_settings(body)
                sync_res = drive_mgr.sync_best_effort(backend, drive_mgr.push_settings)
                return self.send(200, {"settings": drive_mgr.get_settings(), "drive_sync": sync_res})

        if path == "/api/runtime/probe" and method == "POST":
            body = self.body(16384)
            return self.send(
                200,
                s.jobs.probe_warm_runtime(
                    body.get("code"),
                    notebook_id=body.get("notebook_id"),
                    endpoint=body.get("endpoint"),
                    timeout=body.get("timeout") or 30.0,
                ),
            )
        if path == "/api/drive/pull" and method == "POST":
            session = backend.credentials()
            try:
                res = drive_mgr.reconcile_all(session, store, ipynb_builder=notebooks.export_ipynb)
            finally:
                session.close()
            _seed_hf_token_from_drive(drive_mgr, hub_client)
            return self.send(200, res)

        if path == "/api/drive/push" and method == "POST":
            session = backend.credentials()
            try:
                drive_mgr.push_settings(session)
                drive_mgr.push_pi_config(session)
                pushed_nbs = 0
                for nb in store.list():
                    sess_path = pi.agent_dir / "sessions" / f"{nb['id']}.jsonl"
                    drive_mgr.push_notebook(
                        session,
                        nb,
                        ipynb=notebooks.export_ipynb(nb),
                        session_file=sess_path if sess_path.is_file() else None,
                    )
                    pushed_nbs += 1
            finally:
                session.close()
            return self.send(200, {"ok": True, "pushed_notebooks": pushed_nbs, "drive_sync": dict(drive_mgr.last_sync)})

        studio_api = {"base_url": f"http://{loopback_host}", "token": s.key}
        if path == "/api/pi/status" and method == "GET":
            return self.send(200, pi.status())
        if path == "/api/pi/activity" and method == "GET":
            req_nb_id = (query.get("notebook_id") or [None])[0]
            return self.send(200, pi.get_activity(notebook_id=req_nb_id))
        if path == "/api/pi/steer" and method == "POST":
            body = self.body(MAX_INFER_BODY)
            studio_cfg = drive_mgr.get_settings()
            ui_locale = pi_agent.normalize_locale(body.get("locale") or studio_cfg.get("ui_locale"))
            return self.send(
                200,
                pi.steer(
                    body.get("message"),
                    mode=body.get("mode") or "steer",
                    notebook_id=body.get("notebook_id"),
                    attachments=body.get("attachments"),
                    locale=ui_locale,
                ),
            )
        if path == "/api/pi/abort" and method == "POST":
            body = self.body(4096)
            studio_cfg = drive_mgr.get_settings()
            ui_locale = pi_agent.normalize_locale(body.get("locale") or studio_cfg.get("ui_locale"))
            return self.send(
                200,
                pi.abort(
                    notebook_id=body.get("notebook_id"),
                    locale=ui_locale,
                ),
            )
        if path == "/api/pi/catalog" and method == "GET":
            return self.send(200, pi.get_catalog())
        if path == "/api/pi/config" and method == "PUT":
            catalog = pi.configure(self.body(65536))
            sync_res = drive_mgr.sync_best_effort(backend, drive_mgr.push_pi_config)
            return self.send(200, {"catalog": catalog, "drive_sync": sync_res})
        if path == "/api/pi/chat" and method == "POST":
            body = self.body(MAX_INFER_BODY)
            job_ctx = s.jobs.get(body["job_id"]) if body.get("job_id") else None
            studio_cfg = drive_mgr.get_settings()
            ui_locale = pi_agent.normalize_locale(body.get("locale") or studio_cfg.get("ui_locale"))
            allow_gpu_test = bool(
                studio_cfg.get("pi_auto_gpu_test", True)
                if body.get("auto_gpu_test") is None
                else body.get("auto_gpu_test")
            )
            nb_target = body.get("notebook_id")
            if isinstance(nb_target, str) and nb_target.strip():
                chat_res = pi.chat(
                    nb_target.strip(),
                    body.get("message"),
                    job_context=job_ctx,
                    fetch_model_docs=bool(body.get("fetch_model_docs", False)),
                    provider=body.get("provider"),
                    model=body.get("model"),
                    thinking_level=body.get("thinking_level"),
                    studio_api=studio_api,
                    locale=ui_locale,
                    attachments=body.get("attachments"),
                    auto_gpu_test=allow_gpu_test,
                )
                updated_nb = chat_res.get("notebook")
                sync_res = {"ok": True}
                if updated_nb is not None:
                    updated_nb, sync_res = self._sync_notebook_to_drive(backend, store, drive_mgr, pi, updated_nb)
                return self.send(
                    200,
                    {**chat_res, "notebook": updated_nb, "notebooks": store.list(), "drive_sync": sync_res},
                )
            chat_res = pi.chat_global(
                body.get("message"),
                job_context=job_ctx,
                provider=body.get("provider"),
                model=body.get("model"),
                thinking_level=body.get("thinking_level"),
                studio_api=studio_api,
                locale=ui_locale,
                attachments=body.get("attachments"),
                auto_gpu_test=allow_gpu_test,
            )
            global_sess = pi.agent_dir / "sessions" / "studio-global.jsonl"
            sync_res = (
                drive_mgr.sync_best_effort(
                    backend,
                    lambda sess: drive_mgr.push_session_file(sess, "studio-global", global_sess),
                )
                if global_sess.is_file()
                else dict(drive_mgr.last_sync)
            )
            return self.send(200, {**chat_res, "notebooks": store.list(), "drive_sync": sync_res})

        if path == "/api/account/status" and method == "GET":
            last_path = data_dir / "last-account.json"
            attempt_path = data_dir / "account-attempt.json"
            return self.send(
                200,
                {
                    "previous": json.loads(last_path.read_text()) if last_path.is_file() else None,
                    "attempt": json.loads(attempt_path.read_text()) if attempt_path.is_file() else None,
                },
            )

        if path == "/api/account" and method == "GET":
            try:
                session = backend.credentials()
                try:
                    data = backend.account(session)
                finally:
                    session.close()
            except Problem as error:
                save_summary(data_dir, "account-attempt.json", {"time": datetime.now(timezone.utc).isoformat(), "status": error.status})
                raise
            owner_sub = data.pop("owner", None)
            adopted_endpoints = []
            if (
                data.get("connected")
                and isinstance(data.get("active_assignments"), list)
                and not (data.get("errors") or {}).get("assignments")
            ):
                adopted_endpoints = s.jobs.reconcile_live_assignments(
                    data["active_assignments"],
                    owner=owner_sub,
                    adopt_unmanaged=True,
                    prune_missing=True,
                )
            data["adopted_endpoints"] = adopted_endpoints
            checked = datetime.now(timezone.utc).isoformat()
            blocker = data.get("blocker") or {}
            status = blocker.get("status", 200)
            save_summary(
                data_dir,
                "last-account.json",
                {
                    "time": checked,
                    "identity_verified": data["identity_verified"],
                    "email": data.get("email"),
                    "connected": data["connected"],
                    "runtime_error": blocker.get("status"),
                    "positive_balance": bool(data.get("usage") and data["usage"].get("paid_compute_units_balance", 0) > 0),
                },
            )
            save_summary(data_dir, "account-attempt.json", {"time": checked, "status": status})
            if blocker:
                data["error"] = blocker["error"]
            return self.send(status, data)

        if path == "/api/login/start" and method == "POST":
            return self.send(200, s.login.start())
        if path == "/api/login/cancel" and method == "POST":
            body = self.body(4096)
            if not isinstance(body.get("attempt"), str):
                raise Problem(400, "缺少关联请求。")
            s.login.cancel(body["attempt"])
            return self.send(200, {"cancelled": True})
        if path == "/api/login/finish" and method == "POST":
            body = self.body(8192)
            login_res = s.login.finish(body.get("code"), body.get("attempt"))
            sync_res = drive_mgr.sync_best_effort(backend, drive_mgr.pull_all)
            if sync_res.get("ok"):
                _seed_hf_token_from_drive(drive_mgr, hub_client)
            out = dict(login_res) if isinstance(login_res, dict) else {"connected": True}
            out["drive_sync"] = sync_res
            return self.send(200, out)

        if path == "/api/runtime" and method == "GET":
            live = query.get("live", ["0"])[0] in ("1", "true", "yes")
            adopt = query.get("adopt", ["1"])[0] not in ("0", "false", "no")
            rt_res = s.jobs.runtime_status(live=live, adopt=adopt)
            studio_origin = f"{req_scheme}://{effective_host}"
            rt_res["studio_origin"] = studio_origin
            rt_res["key_file"] = str(KEY)
            rt_res["openai_base_url"] = f"{studio_origin}/v1"
            for r_item in rt_res.get("runtimes") or []:
                if isinstance(r_item, dict) and r_item.get("notebook_id"):
                    r_nb = quote(str(r_item["notebook_id"]), safe="")
                    r_item["service_base_url"] = f"{studio_origin}/api/notebooks/{r_nb}/service"
                    r_item["openai_base_url"] = f"{studio_origin}/api/notebooks/{r_nb}/service/v1"
            if isinstance(rt_res.get("warm"), dict) and rt_res["warm"].get("notebook_id"):
                w_nb = quote(str(rt_res["warm"]["notebook_id"]), safe="")
                rt_res["warm"]["service_base_url"] = f"{studio_origin}/api/notebooks/{w_nb}/service"
                rt_res["warm"]["openai_base_url"] = f"{studio_origin}/api/notebooks/{w_nb}/service/v1"
            return self.send(200, rt_res)
        if path == "/api/runtime/adopt" and method == "POST":
            body = self.optional_body(4096)
            eps = body.get("endpoints")
            if eps is None and isinstance(body.get("endpoint"), str) and body["endpoint"].strip():
                eps = [body["endpoint"].strip()]
            if eps is not None and (not isinstance(eps, list) or not all(isinstance(x, str) for x in eps)):
                raise Problem(400, "endpoints 须为字符串数组。")
            ka = body.get("keep_alive_seconds")
            adopt_kwargs = {"endpoints": eps, "notebook_id": body.get("notebook_id")}
            if ka is not None:
                adopt_kwargs["keep_alive_seconds"] = ka
            return self.send(200, s.jobs.adopt_runtimes(**adopt_kwargs))
        if path == "/api/runtime/keep-alive" and method == "POST":
            body = self.body(4096)
            return self.send(
                200,
                s.jobs.update_keep_alive(
                    body.get("keep_alive_seconds"),
                    endpoint=body.get("endpoint"),
                    notebook_id=body.get("notebook_id"),
                ),
            )
        if path == "/api/runtime/release" and method == "POST":
            body = self.optional_body(4096)
            return self.send(
                200,
                s.jobs.release_active_runtime(
                    endpoint=body.get("endpoint"),
                    notebook_id=body.get("notebook_id"),
                    all_runtimes=bool(body.get("all", False)),
                ),
            )
        if path == "/api/runtime/cleanup" and method == "POST":
            body = self.optional_body(8192)
            eps = body.get("endpoints")
            if eps is not None and (not isinstance(eps, list) or not all(isinstance(x, str) for x in eps)):
                raise Problem(400, "endpoints 须为字符串数组。")
            return self.send(200, s.jobs.cleanup_orphans(endpoints=eps))

        if path == "/api/notebooks":
            if method == "GET":
                return self.send(200, {"notebooks": store.list()})
            if method == "POST":
                body = self.body(MAX_INFER_BODY)
                auto_adapt = bool(body.get("auto_adapt", False))
                force_regen = bool(body.get("force_regenerate", False))
                prompt_text = str(body.get("prompt") or "").strip()
                raw_model = str(body.get("model") or "").strip()
                raw_attachments = body.get("attachments") if isinstance(body.get("attachments"), list) else None
                ui_locale = pi_agent.normalize_locale(body.get("locale") or drive_mgr.get_settings().get("ui_locale"))

                if raw_model and auto_adapt and not force_regen and not raw_attachments:
                    cached = store.find_by_model(raw_model)
                    if cached is not None:
                        return self.send(
                            200,
                            {
                                "notebook": cached,
                                "cached": True,
                                "updated": False,
                                "assistant_message": "已复用缓存配置。" if ui_locale == "zh" else "Reused cached Notebook configuration.",
                            },
                        )

                create_fields = {
                    k: v
                    for k, v in body.items()
                    if k not in ("auto_adapt", "force_regenerate", "prompt", "locale", "attachments", "auto_gpu_test")
                }
                if prompt_text and not create_fields.get("title") and not raw_model:
                    create_fields["title"] = prompt_text[:48]
                elif raw_attachments and not create_fields.get("title") and not raw_model:
                    first_name = str((raw_attachments[0] or {}).get("name") or "").strip() if isinstance(raw_attachments[0], dict) else ""
                    create_fields["title"] = (Path(first_name).stem[:40] if first_name else "Attached Task")
                nb = store.create(create_fields)

                if auto_adapt or ((prompt_text or raw_attachments) and not str(nb.get("run_code") or "").strip()):
                    if prompt_text:
                        adapt_msg = (
                            f"{prompt_text}\n\n请直接调用 update_notebook 更新当前新建草稿 Notebook（{nb['id']}），不要重复调用 create_notebook；完成零 CU 预检（verify_notebook）即可，不要自行申请新 GPU。"
                            if ui_locale == "zh"
                            else f"{prompt_text}\n\nCall update_notebook directly on the draft Notebook ({nb['id']}) — do NOT call create_notebook to create a duplicate. Complete zero-CU preflight (verify_notebook) and wait for the user to start a GPU."
                        )
                    elif raw_model:
                        adapt_msg = (
                            f"请根据模型仓库 {raw_model} 的文档完成适配，直接调用 update_notebook 更新当前 Notebook（{nb['id']}）的依赖、加载与运行脚本、最低显存、输入表单和指标配置，完成后做 verify_notebook 预检即可（不要自行申请新 GPU）。"
                            if ui_locale == "zh"
                            else f"Adapt the model repository {raw_model} based on its documentation, and call update_notebook on Notebook ({nb['id']}) to populate dependencies, load_code, run_code, min_vram_gb, ui_schema, HUD metrics, and api_example. Finish with verify_notebook and wait for the user to start a GPU."
                        )
                    else:
                        adapt_msg = (
                            f"请根据附带的图片或文件内容完成适配，直接调用 update_notebook 更新当前 Notebook（{nb['id']}）的标题、依赖、加载与运行脚本、最低显存、输入表单和指标配置，完成后做 verify_notebook 预检即可（不要自行申请新 GPU）。"
                            if ui_locale == "zh"
                            else f"Adapt a Notebook based on the attached file(s)/image(s), and call update_notebook on Notebook ({nb['id']}) to populate title, dependencies, load_code, run_code, min_vram_gb, ui_schema, HUD metrics, and api_example. Finish with verify_notebook and wait for the user to start a GPU."
                        )
                    allow_gpu_test = bool(
                        drive_mgr.get_settings().get("pi_auto_gpu_test", True)
                        if body.get("auto_gpu_test") is None
                        else body.get("auto_gpu_test")
                    )
                    try:
                        chat_res = pi.chat(
                            nb["id"],
                            adapt_msg,
                            fetch_model_docs=bool(raw_model),
                            studio_api=studio_api,
                            locale=ui_locale,
                            attachments=raw_attachments,
                            auto_gpu_test=allow_gpu_test,
                        )
                    except Problem:
                        if not str(nb.get("run_code") or "").strip():
                            try:
                                store.delete(nb["id"])
                            except Exception:
                                pass
                        raise
                    created_ids = list(chat_res.get("created_notebook_ids") or [])
                    if created_ids:
                        try:
                            cur_draft = store.get(nb["id"])
                        except Problem:
                            cur_draft = None
                        if (
                            cur_draft is not None
                            and not str(cur_draft.get("run_code") or "").strip()
                            and not str(cur_draft.get("load_code") or "").strip()
                            and created_ids[-1] != nb["id"]
                        ):
                            orphan_id = nb["id"]
                            try:
                                store.delete(orphan_id)
                                drive_mgr.sync_best_effort(
                                    backend,
                                    lambda sess, oid=orphan_id: drive_mgr.delete_notebook(sess, oid),
                                )
                                nb = store.get(created_ids[-1])
                                chat_res["notebook"] = nb
                                chat_res["active_notebook_id"] = nb["id"]
                            except Problem:
                                pass
                    target_nb = chat_res.get("notebook")
                    if target_nb is None:
                        fallback_id = chat_res.get("active_notebook_id") or nb["id"]
                        try:
                            target_nb = store.get(fallback_id)
                        except Problem:
                            target_nb = nb
                    updated_nb, sync_res = self._sync_notebook_to_drive(
                        backend, store, drive_mgr, pi, target_nb
                    )
                    return self.send(
                        201,
                        {
                            "notebook": updated_nb,
                            "notebooks": store.list(),
                            "cached": False,
                            "updated": chat_res["updated"],
                            "assistant_message": chat_res["assistant_message"],
                            "warning": chat_res.get("warning"),
                            "drive_sync": sync_res,
                        },
                    )

                nb, sync_res = self._sync_notebook_to_drive(backend, store, drive_mgr, pi, nb)
                preflight = notebooks.static_preflight_check(nb)
                return self.send(
                    201,
                    {"notebook": nb, "cached": False, "drive_sync": sync_res, "preflight": preflight},
                )

        if path == "/api/notebooks/import" and method == "POST":
            raw_body = self.body(MAX_INFER_BODY)
            title_override = raw_body.get("title_override") if isinstance(raw_body, dict) else None
            parsed = notebooks.parse_imported_task(raw_body, title_override=title_override)
            nb = store.create(parsed)
            nb, sync_res = self._sync_notebook_to_drive(backend, store, drive_mgr, pi, nb)
            preflight = notebooks.static_preflight_check(nb)
            return self.send(
                201,
                {"notebook": nb, "imported": True, "drive_sync": sync_res, "preflight": preflight},
            )

        svc_match = re.fullmatch(r"/api/notebooks/([a-z0-9][a-z0-9_-]{0,63})/service(/.*)?", path)
        if svc_match:
            nb_id = svc_match.group(1)
            store.get(nb_id)
            subpath = svc_match.group(2) or "/"
            if parsed.query:
                subpath = f"{subpath}?{parsed.query}"
            req_h = {}
            for hk in ("Content-Type", "Accept", "Accept-Language", "Range", "If-None-Match", "If-Modified-Since", "X-Request-Id"):
                hv = self.headers.get(hk)
                if hv:
                    req_h[hk] = hv
            raw_b = self._raw_body(MAX_INFER_BODY) if method in ("POST", "PUT", "PATCH", "DELETE") else b""
            return self._proxy_service_stream(
                s.jobs,
                notebook_id=nb_id,
                method=method,
                subpath=subpath,
                raw_body=raw_b,
                req_headers=req_h,
            )

        nb_match = re.fullmatch(
            r"/api/notebooks/([a-z0-9][a-z0-9_-]{0,63})(?:/(start|run|chat|chat/reset|sync-drive|verify))?",
            path,
        )
        if nb_match:
            nb_id, sub = nb_match.group(1), nb_match.group(2)
            if sub is None:
                if method == "GET":
                    studio_origin = f"{req_scheme}://{effective_host}"
                    nb_q = quote(nb_id, safe="")
                    return self.send(
                        200,
                        {
                            "notebook": store.get(nb_id),
                            "studio_origin": studio_origin,
                            "key_file": str(KEY),
                            "service_base_url": f"{studio_origin}/api/notebooks/{nb_q}/service",
                            "openai_base_url": f"{studio_origin}/api/notebooks/{nb_q}/service/v1",
                        },
                    )
                if method == "PUT":
                    nb = store.update(nb_id, self.body(MAX_INFER_BODY))
                    nb, sync_res = self._sync_notebook_to_drive(backend, store, drive_mgr, pi, nb)
                    preflight = notebooks.static_preflight_check(nb)
                    return self.send(200, {"notebook": nb, "drive_sync": sync_res, "preflight": preflight})
                if method == "DELETE":
                    res = store.delete(nb_id)
                    s.jobs.detach_notebook_runtimes(nb_id)
                    sess_path = pi.agent_dir / "sessions" / f"{nb_id}.jsonl"
                    try:
                        sess_path.unlink(missing_ok=True)
                    except OSError:
                        pass
                    sync_res = drive_mgr.sync_best_effort(backend, lambda sess: drive_mgr.delete_notebook(sess, nb_id))
                    return self.send(200, {**res, "drive_sync": sync_res})

            if sub == "verify" and method == "POST":
                nb = store.get(nb_id)
                req_body = self.optional_body(4096)
                check_network = bool(req_body.get("check_network", True))
                report = notebooks.preflight_verify_notebook(
                    nb, hub_client=hub_client, check_network=check_network
                )
                return self.send(200, {"notebook_id": nb_id, **report})

            if sub == "sync-drive" and method == "POST":
                nb = store.get(nb_id)
                session = backend.credentials()
                try:
                    sess_path = pi.agent_dir / "sessions" / f"{nb_id}.jsonl"
                    pushed = drive_mgr.push_notebook(
                        session,
                        nb,
                        ipynb=notebooks.export_ipynb(nb),
                        session_file=sess_path if sess_path.is_file() else None,
                    )
                finally:
                    session.close()
                updated_nb = store.mark_synced(
                    nb_id,
                    drive_file_id=pushed.get("drive_file_id"),
                    drive_ipynb_file_id=pushed.get("drive_ipynb_file_id"),
                )
                return self.send(200, {"notebook": updated_nb, "synced": True, **pushed})

            if sub == "start" and method == "POST":
                nb = store.get(nb_id)
                req_body = self.optional_body(MAX_INFER_BODY)
                studio_cfg = drive_mgr.get_settings()
                merged_req = dict(req_body)
                rt_status = s.jobs.runtime_status(live=False)
                rt_list = rt_status.get("runtimes")
                if not isinstance(rt_list, list):
                    rt_list = [rt_status["warm"]] if rt_status.get("warm") else []
                reuse_ep = str(merged_req.get("reuse_endpoint") or "").strip()
                if reuse_ep:
                    target_rt = next((r for r in rt_list if isinstance(r, dict) and r.get("endpoint") == reuse_ep), None)
                    if target_rt is None:
                        raise Problem(
                            404,
                            "目标 GPU 运行时已释放或不存在，请改选其他 GPU 或重新排队申请。",
                            code="reuse_runtime_not_found",
                        )
                    if target_rt.get("state") != "idle":
                        raise Problem(
                            409,
                            "目标 GPU 运行时当前正在执行任务，请等待空闲后再复用或改选排队申请新 GPU。",
                            code="reuse_runtime_busy",
                        )
                    merged_req["reuse_endpoint"] = reuse_ep
                    merged_req["_reuse_runtime"] = dict(target_rt)
                    if isinstance(target_rt.get("spec"), dict):
                        merged_req["spec"] = dict(target_rt["spec"])
                    merged_req.pop("auto_gpu", None)
                    merged_req.pop("candidate_specs", None)
                if not merged_req.get("auto_gpu") and not merged_req.get("candidate_specs") and ("spec" not in merged_req or merged_req["spec"] is None):
                    # Inherit this Notebook's already-warm runtime first (e.g., Pi Agent or API reload
                    # when running on an A100 while recommended_gpu is G4) so we NEVER release and switch GPUs!
                    own_warm = next((r for r in rt_list if isinstance(r, dict) and r.get("notebook_id") == nb_id), None)
                    if own_warm is None and nb.get("model"):
                        own_warm = next(
                            (
                                r for r in rt_list
                                if isinstance(r, dict)
                                and not r.get("notebook_id")
                                and r.get("model")
                                and str(r.get("model")).lower() == str(nb.get("model")).lower()
                            ),
                            None,
                        )
                    if own_warm is not None and isinstance(own_warm.get("spec"), dict):
                        merged_req["spec"] = dict(own_warm["spec"])
                        if own_warm.get("endpoint") and own_warm.get("state") == "idle":
                            merged_req["reuse_endpoint"] = own_warm["endpoint"]
                            merged_req["_reuse_runtime"] = dict(own_warm)
                    else:
                        rec_gpu = nb.get("recommended_gpu") or studio_cfg["default_gpu"]
                        if str(rec_gpu).upper() == "AUTO":
                            merged_req["auto_gpu"] = True
                        else:
                            rec_shape = (
                                "SHAPE_STANDARD"
                                if str(rec_gpu).upper() in ("L4", "H100", "G4")
                                else (nb.get("recommended_shape") or studio_cfg["default_shape"])
                            )
                            merged_req["spec"] = {
                                "variant": "VARIANT_GPU",
                                "accelerator": rec_gpu,
                                "shape": rec_shape,
                            }
                merged_req.setdefault("keep_alive_seconds", studio_cfg["keep_alive_seconds"])
                merged_req.setdefault("use_drive_cache", studio_cfg["use_drive_cache"])
                merged_req.setdefault("save_outputs_to_drive", studio_cfg.get("save_outputs_to_drive", True))
                merged_req.setdefault("drive_cache_dir", studio_cfg["drive_cache_dir"])
                is_async = bool(merged_req.get("async", False))
                job_payload = store.build_start_payload(nb, merged_req)
                src = "api" if primary else "panel"
                if is_async:
                    return self.send(202, s.jobs.submit(job_payload, source=src))
                return self.send(200, s.jobs.infer_sync(job_payload, source=src))

            if sub == "run" and method == "POST":
                nb = store.get(nb_id)
                req_body = self.optional_body(MAX_INFER_BODY)
                studio_cfg = drive_mgr.get_settings()
                merged_req = dict(req_body)
                # External business API calls omit GPU/keep-alive/Drive settings:
                # inherit the already-warm runtime for this Notebook first, then Notebook/Studio defaults.
                rt_status = s.jobs.runtime_status(live=False)
                rt_list = rt_status.get("runtimes")
                if not isinstance(rt_list, list):
                    rt_list = [rt_status["warm"]] if rt_status.get("warm") else []
                reuse_ep = str(merged_req.get("reuse_endpoint") or "").strip()
                if reuse_ep:
                    target_rt = next((r for r in rt_list if isinstance(r, dict) and r.get("endpoint") == reuse_ep), None)
                    if target_rt is None:
                        raise Problem(
                            404,
                            "目标 GPU 运行时已释放或不存在，请改选其他 GPU 或重新排队申请。",
                            code="reuse_runtime_not_found",
                        )
                    if target_rt.get("state") != "idle":
                        raise Problem(
                            409,
                            "目标 GPU 运行时当前正在执行任务，请等待空闲后再复用或改选排队申请新 GPU。",
                            code="reuse_runtime_busy",
                        )
                    merged_req["reuse_endpoint"] = reuse_ep
                    merged_req["_reuse_runtime"] = dict(target_rt)
                    if isinstance(target_rt.get("spec"), dict):
                        merged_req["spec"] = dict(target_rt["spec"])
                    merged_req.pop("auto_gpu", None)
                    merged_req.pop("candidate_specs", None)
                    warm_rt = target_rt
                    warm_matches = True
                else:
                    warm_rt = next((r for r in rt_list if isinstance(r, dict) and r.get("notebook_id") == nb_id), None)
                    if warm_rt is None and nb.get("model"):
                        warm_rt = next(
                            (
                                r for r in rt_list
                                if isinstance(r, dict)
                                and not r.get("notebook_id")
                                and r.get("model")
                                and str(r.get("model")).lower() == str(nb.get("model")).lower()
                            ),
                            None,
                        )
                    warm_matches = warm_rt is not None
                if not merged_req.get("auto_gpu") and not merged_req.get("candidate_specs") and ("spec" not in merged_req or merged_req["spec"] is None):
                    if warm_matches and isinstance(warm_rt.get("spec"), dict):
                        merged_req["spec"] = dict(warm_rt["spec"])
                    elif nb.get("recommended_gpu"):
                        if str(nb["recommended_gpu"]).upper() == "AUTO":
                            merged_req["auto_gpu"] = True
                        else:
                            rec_acc = nb["recommended_gpu"]
                            rec_shape = (
                                "SHAPE_STANDARD"
                                if str(rec_acc).upper() in ("L4", "H100", "G4")
                                else (nb.get("recommended_shape") or studio_cfg["default_shape"])
                            )
                            merged_req["spec"] = {
                                "variant": "VARIANT_GPU",
                                "accelerator": rec_acc,
                                "shape": rec_shape,
                            }
                    else:
                        def_acc = studio_cfg["default_gpu"]
                        def_shape = (
                            "SHAPE_STANDARD"
                            if str(def_acc).upper() in ("L4", "H100", "G4")
                            else studio_cfg["default_shape"]
                        )
                        merged_req["spec"] = {
                            "variant": "VARIANT_GPU",
                            "accelerator": def_acc,
                            "shape": def_shape,
                        }
                if "keep_alive_seconds" not in merged_req or merged_req["keep_alive_seconds"] is None:
                    if warm_matches and warm_rt.get("keep_alive_seconds") is not None:
                        merged_req["keep_alive_seconds"] = warm_rt["keep_alive_seconds"]
                    else:
                        merged_req["keep_alive_seconds"] = studio_cfg["keep_alive_seconds"]
                if "use_drive_cache" not in merged_req or merged_req["use_drive_cache"] is None:
                    if warm_matches:
                        merged_req["use_drive_cache"] = bool(warm_rt.get("drive_mounted", False))
                    else:
                        merged_req["use_drive_cache"] = studio_cfg["use_drive_cache"]
                if "save_outputs_to_drive" not in merged_req or merged_req["save_outputs_to_drive"] is None:
                    merged_req["save_outputs_to_drive"] = studio_cfg.get("save_outputs_to_drive", True)
                if "drive_cache_dir" not in merged_req or not merged_req["drive_cache_dir"]:
                    if warm_matches and warm_rt.get("drive_cache_dir"):
                        merged_req["drive_cache_dir"] = warm_rt["drive_cache_dir"]
                    else:
                        merged_req["drive_cache_dir"] = studio_cfg["drive_cache_dir"]
                is_async = bool(merged_req.get("async", False))
                job_payload = store.build_run_payload(nb, merged_req)
                src = "api" if primary else "panel"
                if is_async:
                    return self.send(202, s.jobs.submit(job_payload, source=src))
                return self.send(200, s.jobs.infer_sync(job_payload, source=src))

            if sub == "chat" and method == "POST":
                body = self.body(MAX_INFER_BODY)
                job_ctx = s.jobs.get(body["job_id"]) if body.get("job_id") else None
                studio_cfg = drive_mgr.get_settings()
                ui_locale = pi_agent.normalize_locale(body.get("locale") or studio_cfg.get("ui_locale"))
                allow_gpu_test = bool(
                    studio_cfg.get("pi_auto_gpu_test", True)
                    if body.get("auto_gpu_test") is None
                    else body.get("auto_gpu_test")
                )
                chat_res = pi.chat(
                    nb_id,
                    body.get("message"),
                    job_context=job_ctx,
                    fetch_model_docs=bool(body.get("fetch_model_docs", False)),
                    provider=body.get("provider"),
                    model=body.get("model"),
                    thinking_level=body.get("thinking_level"),
                    studio_api=studio_api,
                    locale=ui_locale,
                    attachments=body.get("attachments"),
                    auto_gpu_test=allow_gpu_test,
                )
                updated_nb = chat_res.get("notebook")
                sync_res = {"ok": True}
                if updated_nb is not None:
                    updated_nb, sync_res = self._sync_notebook_to_drive(backend, store, drive_mgr, pi, updated_nb)
                return self.send(
                    200,
                    {**chat_res, "notebook": updated_nb, "notebooks": store.list(), "drive_sync": sync_res},
                )

            if sub == "chat/reset" and method == "POST":
                nb = pi.reset_session(nb_id)
                drive_mgr.sync_best_effort(backend, lambda sess: drive_mgr.delete_session(sess, nb_id))
                nb, sync_res = self._sync_notebook_to_drive(backend, store, drive_mgr, pi, nb)
                return self.send(200, {"notebook": nb, "reset": True, "drive_sync": sync_res})

        if path == "/api/notify/desktop" and method == "POST":
            body = self.body(4096)
            title = str(body.get("title") or "Colab Studio").strip()[:120]
            subtitle = str(body.get("subtitle") or "Service ready for testing").strip()[:160]
            message = str(body.get("message") or "").strip()[:300]
            if not message:
                raise Problem(400, "缺少通知内容。")
            sent = s.jobs.notify_desktop(title, subtitle, message)
            return self.send(200, {"ok": True, "sent": sent})

        if path == "/api/jobs":
            if method == "GET":
                if not primary:
                    s.jobs.mark_ui_active()
                return self.send(200, s.jobs.list())
            if method == "POST":
                return self.send(202, s.jobs.submit(self.body(MAX_INFER_BODY), source="api" if primary else "panel"))
            if method == "DELETE":
                body = self.optional_body(4096)
                nb_filter = query.get("notebook_id", [None])[0] or body.get("notebook_id")
                res = s.jobs.clear_history(notebook_id=nb_filter)
                deleted_ids = res.get("deleted_ids") or []
                if deleted_ids:
                    drive_res = drive_mgr.sync_best_effort(
                        backend,
                        lambda sess: drive_mgr.delete_job_outputs(sess, deleted_ids),
                    )
                else:
                    drive_res = {"ok": True, "deleted": 0, "deleted_job_ids": []}
                return self.send(200, {**res, "drive_cleanup": drive_res})

        match = re.fullmatch(r"/api/jobs/([0-9a-f]{32})(?:/(cancel|interact))?", path)
        if match and method == "DELETE" and not match.group(2):
            target_jid = match.group(1)
            res = s.jobs.delete(target_jid)
            drive_res = drive_mgr.sync_best_effort(
                backend,
                lambda sess: drive_mgr.delete_job_outputs(sess, [target_jid]),
            )
            return self.send(200, {**res, "drive_cleanup": drive_res})
        if match and method == "POST" and match.group(2) == "interact":
            target_jid = match.group(1)
            existing_job = s.jobs.get(target_jid)
            target_nb_id = existing_job.get("notebook_id")
            if not target_nb_id:
                raise Problem(400, "该任务未关联 Notebook，无法交互追加。", code="invalid_interact_target")
            nb = store.get(target_nb_id)
            req_body = self.optional_body(MAX_INFER_BODY)
            studio_cfg = drive_mgr.get_settings()
            merged_req = dict(req_body)
            mutate_job = bool(merged_req.pop("mutate_job", True))
            artifact_refs = merged_req.pop("artifact_refs", None)
            rt_status = s.jobs.runtime_status(live=False)
            rt_list = rt_status.get("runtimes")
            if not isinstance(rt_list, list):
                rt_list = [rt_status["warm"]] if rt_status.get("warm") else []
            warm_rt = next((r for r in rt_list if isinstance(r, dict) and r.get("notebook_id") == target_nb_id), None)
            if warm_rt is None and nb.get("model"):
                warm_rt = next(
                    (
                        r for r in rt_list
                        if isinstance(r, dict)
                        and not r.get("notebook_id")
                        and r.get("model")
                        and str(r.get("model")).lower() == str(nb.get("model")).lower()
                    ),
                    None,
                )
            warm_matches = warm_rt is not None
            if not merged_req.get("auto_gpu") and not merged_req.get("candidate_specs") and ("spec" not in merged_req or merged_req["spec"] is None):
                if warm_matches and isinstance(warm_rt.get("spec"), dict):
                    merged_req["spec"] = dict(warm_rt["spec"])
                elif nb.get("recommended_gpu"):
                    if str(nb["recommended_gpu"]).upper() == "AUTO":
                        merged_req["auto_gpu"] = True
                    else:
                        rec_acc = nb["recommended_gpu"]
                        rec_shape = (
                            "SHAPE_STANDARD"
                            if str(rec_acc).upper() in ("L4", "H100", "G4")
                            else (nb.get("recommended_shape") or studio_cfg["default_shape"])
                        )
                        merged_req["spec"] = {
                            "variant": "VARIANT_GPU",
                            "accelerator": rec_acc,
                            "shape": rec_shape,
                        }
                else:
                    def_acc = studio_cfg["default_gpu"]
                    def_shape = (
                        "SHAPE_STANDARD"
                        if str(def_acc).upper() in ("L4", "H100", "G4")
                        else studio_cfg["default_shape"]
                    )
                    merged_req["spec"] = {
                        "variant": "VARIANT_GPU",
                        "accelerator": def_acc,
                        "shape": def_shape,
                    }
            if "keep_alive_seconds" not in merged_req or merged_req["keep_alive_seconds"] is None:
                merged_req["keep_alive_seconds"] = (
                    warm_rt["keep_alive_seconds"]
                    if warm_matches and warm_rt.get("keep_alive_seconds") is not None
                    else studio_cfg["keep_alive_seconds"]
                )
            if "use_drive_cache" not in merged_req or merged_req["use_drive_cache"] is None:
                merged_req["use_drive_cache"] = (
                    bool(warm_rt.get("drive_mounted", False)) if warm_matches else studio_cfg["use_drive_cache"]
                )
            if "save_outputs_to_drive" not in merged_req or merged_req["save_outputs_to_drive"] is None:
                merged_req["save_outputs_to_drive"] = studio_cfg.get("save_outputs_to_drive", True)
            if "drive_cache_dir" not in merged_req or not merged_req["drive_cache_dir"]:
                merged_req["drive_cache_dir"] = (
                    warm_rt["drive_cache_dir"]
                    if warm_matches and warm_rt.get("drive_cache_dir")
                    else studio_cfg["drive_cache_dir"]
                )
            job_payload = store.build_run_payload(nb, merged_req)
            src = "api" if primary else "panel"
            res = s.jobs.interact(
                target_jid,
                job_payload,
                source=src,
                mutate_job=mutate_job,
                artifact_refs=artifact_refs,
            )
            return self.send(200, res)
        if match and (method, match.group(2)) in {("GET", None), ("POST", "cancel")}:
            if method == "GET" and not primary:
                s.jobs.mark_ui_active()
            row = s.jobs.get(match.group(1), cancel=(match.group(2) == "cancel"))
            return self.send(202 if row["status"] == "cancelling" else 200, row)

        if path == "/api/infer" and method == "POST":
            return self.send(200, s.jobs.infer_sync(self.body(MAX_INFER_BODY), source="api" if primary else "panel"))

        if path == "/v1/models" and method == "GET":
            return self.send(200, s.jobs.openai_models())
        if path == "/v1/chat/completions" and method == "POST":
            body = self.body(MAX_INFER_BODY)
            svc_rt = s.jobs.resolve_openai_service_runtime(body.get("model"))
            if svc_rt is not None and not body.get("colab"):
                fwd_body = dict(body)
                svc_model = svc_rt.get("service_model")
                if svc_model and (
                    not fwd_body.get("model")
                    or str(fwd_body.get("model")).strip().lower() == str(svc_rt.get("loaded_model") or "").strip().lower()
                ):
                    fwd_body["model"] = svc_model
                req_h = {"Content-Type": "application/json", "Accept": self.headers.get("Accept") or "*/*"}
                return self._proxy_service_stream(
                    s.jobs,
                    notebook_id=svc_rt.get("notebook_id"),
                    model=fwd_body.get("model"),
                    method="POST",
                    subpath="/v1/chat/completions",
                    raw_body=json.dumps(fwd_body, ensure_ascii=False).encode("utf-8"),
                    req_headers=req_h,
                )
            return self.send(
                200,
                s.jobs.openai_chat_completions(body, source="api" if primary else "panel"),
            )

        if path.startswith("/v1/") and method in ("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD"):
            raw_b = self._raw_body(MAX_INFER_BODY) if method in ("POST", "PUT", "PATCH", "DELETE") else b""
            req_ct = (self.headers.get("Content-Type") or "").lower()
            model_hint = None
            fwd_raw = raw_b
            parsed_json = None
            if raw_b and "application/json" in req_ct:
                try:
                    obj = json.loads(raw_b.decode("utf-8"))
                    if isinstance(obj, dict):
                        parsed_json = obj
                        model_hint = obj.get("model")
                except Exception:
                    parsed_json = None
            svc_rt = s.jobs.resolve_openai_service_runtime(model_hint)
            if svc_rt is not None:
                if parsed_json is not None:
                    svc_model = svc_rt.get("service_model")
                    if svc_model and (
                        not parsed_json.get("model")
                        or str(parsed_json.get("model")).strip().lower()
                        == str(svc_rt.get("loaded_model") or "").strip().lower()
                    ):
                        parsed_json["model"] = svc_model
                        fwd_raw = json.dumps(parsed_json, ensure_ascii=False).encode("utf-8")
                subpath = f"{path}?{parsed.query}" if parsed.query else path
                req_h = {}
                for hk in ("Content-Type", "Accept", "Accept-Language", "Range", "X-Request-Id"):
                    hv = self.headers.get(hk)
                    if hv:
                        req_h[hk] = hv
                return self._proxy_service_stream(
                    s.jobs,
                    notebook_id=svc_rt.get("notebook_id"),
                    model=svc_rt.get("service_model") or model_hint,
                    method=method,
                    subpath=subpath,
                    raw_body=fwd_raw,
                    req_headers=req_h,
                )

        raise Problem(404, "地址不存在。")

    def do_GET(self):
        try:
            self.route()
        except (Problem, hub.HubError) as e:
            payload = {"error": str(e)}
            if getattr(e, "code", None):
                payload["code"] = e.code
            if getattr(e, "detail", None) is not None:
                payload["detail"] = e.detail
            self.send(e.status, payload)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            logger.exception("Unhandled error handling %s %s", self.command, redact_secrets(self.path))
            self.send(
                500,
                {
                    "error": "本机服务处理异常，请检查网络、账号或查看服务日志。",
                    "code": "internal_error",
                    "detail": redact_secrets(f"{type(exc).__name__}: {exc}"),
                },
            )

    do_POST = do_GET
    do_PUT = do_GET
    do_DELETE = do_GET
    do_PATCH = do_GET
    do_HEAD = do_GET


def main():
    os.umask(0o077)
    configure_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default=os.environ.get("COLAB_STUDIO_HOST") or "0.0.0.0")
    parser.add_argument("--port", type=int, default=8870)
    parser.add_argument(
        "--require-key",
        action="store_true",
        default=os.environ.get("COLAB_STUDIO_REQUIRE_KEY", "").strip().lower() in ("1", "true", "yes"),
        help="Require API key authentication for API calls and non-loopback UI access (off by default)",
    )
    parser.add_argument("--generate-key", action="store_true")
    args = parser.parse_args()
    if args.generate_key:
        print(secrets.token_urlsafe(32))
        return

    bind_host = str(args.host or "0.0.0.0").strip() or "0.0.0.0"

    DATA.mkdir(parents=True, exist_ok=True)
    lock = (DATA / "service.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if not KEY.exists():
        with KEY.open("x") as out:
            out.write(secrets.token_urlsafe(32) + "\n")
    key = os.environ.get("LOCAL_INFERENCE_KEY") or KEY.read_text().strip()
    if not re.fullmatch("[A-Za-z0-9_-]{32,128}", key):
        parser.error("本机密钥格式无效")

    try:
        server = ThreadingHTTPServer((bind_host, args.port), Handler)
    except OSError as e:
        if e.errno != errno.EADDRINUSE:
            raise
        server = ThreadingHTTPServer((bind_host, 0), Handler)

    server.bind_host = bind_host
    server.lan_ip = _detect_lan_ip() if bind_host not in ("127.0.0.1", "::1", "localhost") else None
    server.auth_enabled = bool(args.require_key)
    server.key = key
    server.login = Login()
    server.pi_agent_dir = DATA / "pi-agent"
    server.notebooks = notebooks.NotebookStore(DATA / "notebooks")
    server.drive_state = drive_state.DriveStateManager(DATA, server.pi_agent_dir, DATA / "notebooks")
    colab_backend.set_persisted_quota_project(server.drive_state.get_quota_project())
    colab_backend.set_quota_project_callback(lambda pid: server.drive_state.set_quota_project(pid, persist=True))
    server.jobs = Jobs(DATA)
    server.pi = pi_agent.PiAssistant(server.notebooks, server.pi_agent_dir, doc_fetcher=hub.fetch_repo_docs)
    server.drive_state.active_sessions_getter = server.pi.active_session_ids
    server.jobs.locale_getter = lambda: server.drive_state.get_settings().get("ui_locale", "en")
    server.tokens = {}
    server.tokens_lock = Lock()
    server.next_open = 0
    server.data_dir = DATA

    import threading

    server._drive_sync_stop = threading.Event()

    def _auto_drive_sync_loop():
        while not server._drive_sync_stop.is_set():
            try:
                res = server.drive_state.sync_best_effort(
                    colab_backend,
                    lambda s: server.drive_state.reconcile_all(s, server.notebooks, ipynb_builder=notebooks.export_ipynb),
                )
            except Exception as exc:
                logger.warning("Auto Google Drive sync unexpected error (will retry): %s", redact_secrets(exc))
                res = {"ok": False, "error": redact_secrets(str(exc))}
            if res.get("ok"):
                _seed_hf_token_from_drive(server.drive_state, hub)
                logger.info("Auto Google Drive sync completed: %s", res)
                wait_sec = 180.0
            elif res.get("skipped"):
                wait_sec = 60.0
            else:
                logger.warning("Auto Google Drive sync failed (will retry): %s", res.get("error"))
                wait_sec = 30.0
            server._drive_sync_stop.wait(wait_sec)

    threading.Thread(target=_auto_drive_sync_loop, name="drive-auto-sync", daemon=True).start()

    def _handle_signal(signum, _frame):
        logger.info("Received signal %s, shutting down cleanly...", signum)
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        url = f"http://127.0.0.1:{server.server_port}"
        tmp = DATA / "address.tmp"
        tmp.write_text(url)
        tmp.replace(DATA / "address")
        print(f"{BUILD} {url}", flush=True)
        server.serve_forever()
    finally:
        server._drive_sync_stop.set()
        server.jobs.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
