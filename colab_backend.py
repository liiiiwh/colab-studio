"""Google OAuth, Colab Tunnel API control plane, optional v1beta metadata, Drive propagation, and connectivity."""
import hashlib
import json
import logging
import os
import re
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from importlib import resources
from pathlib import Path
from urllib.parse import quote, urlsplit
from uuid import uuid4

import keyring
import requests
from requests.adapters import HTTPAdapter
from colab_cli import auth
from colab_cli.client import (
    Accelerator,
    Client,
    ColabRequestError,
    HIGH_MEM_ONLY_ACCELERATORS,
    Prod,
    Shape,
    TooManyAssignmentsError,
    Variant,
    resolve_assign_shape,
)
from google.auth.exceptions import RefreshError, TransportError
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow

logger = logging.getLogger(__name__)

COLAB_DOMAIN = Prod().domain
COST = "无法预估本次 CU。分配 GPU 运行时后开始计费，用完自动释放或按保活时间自动回收。"
os.environ.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "180")
os.environ.setdefault("COLAB_CLI_ASSIGN_RETRIES", "0")
KEYRING = "local-colab-panel-" + hashlib.sha256(str(Path(__file__).resolve().parent).encode()).hexdigest()[:12]
SCOPES = list(auth.PUBLIC_SCOPES)
REQUIRED_SCOPES = (
    "openid",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/colaboratory",
)
DRIVE_SCOPE = "https://www.googleapis.com/auth/drive.file"

_SECRET_PATTERNS = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/-]+=*", re.IGNORECASE), r"\1[REDACTED]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{8,}\b"), "[REDACTED]"),
    (re.compile(r"\bya29\.[A-Za-z0-9_.\-]+\b"), "[REDACTED]"),
    (re.compile(r"\b1//[A-Za-z0-9_.\-]+\b"), "[REDACTED]"),
    (re.compile(r"(https?://[^\s?]+)\?[^\s\"'<>]+"), r"\1?[REDACTED]"),
)


def redact_secrets(text):
    if text is None:
        return ""
    cleaned = str(text)
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


class Problem(Exception):
    def __init__(self, status, message, *, code=None, detail=None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.detail = detail


_CACHE_LOCK = threading.Lock()
_CACHED_CREDS = None
_CACHED_IDENTITY = None  # tuple[refresh_token, expires_monotonic, user_dict]
_CACHED_QUOTA_PROJECT = None  # tuple[refresh_token, project_id]
_PERSISTED_QUOTA_PROJECT = None  # str | None (loaded from studio-settings.json across restarts)
_QUOTA_PROJECT_CALLBACK = None  # optional callable(project_id: str)
_IDENTITY_TTL_SECONDS = 600.0
_SAFE_QUOTA_PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{1,127}$")


def set_persisted_quota_project(project_id):
    global _PERSISTED_QUOTA_PROJECT
    clean = project_id.strip() if isinstance(project_id, str) else ""
    with _CACHE_LOCK:
        _PERSISTED_QUOTA_PROJECT = clean if (clean and _SAFE_QUOTA_PROJECT_RE.fullmatch(clean)) else None


def get_persisted_quota_project():
    with _CACHE_LOCK:
        return _PERSISTED_QUOTA_PROJECT


def set_quota_project_callback(cb):
    global _QUOTA_PROJECT_CALLBACK
    with _CACHE_LOCK:
        _QUOTA_PROJECT_CALLBACK = cb if callable(cb) else None


def clear_credential_cache():
    global _CACHED_CREDS, _CACHED_IDENTITY, _CACHED_QUOTA_PROJECT, _PERSISTED_QUOTA_PROJECT, _LIVE_GPU_CATALOG
    with _CACHE_LOCK:
        _CACHED_CREDS = None
        _CACHED_IDENTITY = None
        _CACHED_QUOTA_PROJECT = None
        _PERSISTED_QUOTA_PROJECT = None
        _LIVE_GPU_CATALOG = None


def _persist_refreshed_credentials(creds):
    try:
        payload = creds.to_json()
        if isinstance(payload, str) and payload:
            auth._run_with_timeout(keyring.set_password, KEYRING, "oauth_token", payload, timeout=15)
    except Exception as exc:
        logger.debug("Best-effort refreshed token write-back skipped: %s", redact_secrets(exc))


class _RetryingAuthRequest(Request):
    """google.auth Request wrapper with a 25s read timeout and 1 retry on transient transport timeouts."""

    def __call__(self, url, method="GET", body=None, headers=None, timeout=None, **kwargs):
        eff_timeout = (10, 25) if timeout is None or (isinstance(timeout, (int, float)) and timeout < 25) else timeout
        last_exc = None
        for attempt in range(2):
            try:
                return super().__call__(url, method=method, body=body, headers=headers, timeout=eff_timeout, **kwargs)
            except TransportError as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(0.6)
                    continue
                raise
        raise last_exc


class _CachingAuthorizedSession(AuthorizedSession):
    """AuthorizedSession that caches and persists refreshed OAuth access tokens to avoid per-request refreshes."""

    def __init__(self, credentials, *, refresh_session):
        self._refresh_session = refresh_session
        super().__init__(credentials, auth_request=_RetryingAuthRequest(refresh_session))

    def request(self, method, url, *args, **kwargs):
        # Cap non-assign tunnel/metadata requests (unassign, list_assignments, ccu-info) at 35s
        # so COLAB_CLI_REQUEST_TIMEOUT=180 never stalls release/status checks for 3-6 minutes.
        url_str = str(url or "")
        if "/tun/m/assign" not in url_str:
            cur_timeout = kwargs.get("timeout")
            if cur_timeout is None or (isinstance(cur_timeout, (int, float)) and cur_timeout > 35):
                kwargs["timeout"] = (10, 35)
        prev_token = getattr(self.credentials, "token", None)
        resp = super().request(method, url, *args, **kwargs)
        new_token = getattr(self.credentials, "token", None)
        if new_token and new_token != prev_token:
            with _CACHE_LOCK:
                global _CACHED_CREDS
                _CACHED_CREDS = self.credentials
            _persist_refreshed_credentials(self.credentials)
        return resp

    def close(self):
        try:
            super().close()
        finally:
            try:
                self._refresh_session.close()
            except Exception:
                pass


def saved_credentials():
    try:
        saved = auth._run_with_timeout(keyring.get_password, KEYRING, "oauth_token", timeout=25)
        if not saved:
            saved = auth._get_token_from_keyring()
    except Exception as exc:
        logger.warning("Keychain read failed: %s", redact_secrets(exc))
        raise Problem(
            503,
            "无法读取系统钥匙串。请解锁本机登录钥匙串后重试。",
            code="keychain_unreadable",
            detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
        ) from exc
    if not saved:
        raise Problem(428, "尚未关联 Google 账号。请点击「重新关联 Google 账号」完成授权。", code="not_authenticated")
    try:
        return Credentials.from_authorized_user_info(json.loads(saved))
    except (ValueError, TypeError) as exc:
        raise Problem(
            401,
            "钥匙串中的 Colab 授权无效，请重新关联 Google 账号。",
            code="invalid_credentials",
            detail=redact_secrets(str(exc)),
        ) from exc


def credentials():
    global _CACHED_CREDS
    with _CACHE_LOCK:
        cached = _CACHED_CREDS
    if cached is not None and getattr(cached, "valid", False) and not getattr(cached, "expired", True):
        creds = cached
    else:
        creds = saved_credentials()
        with _CACHE_LOCK:
            if (
                _CACHED_CREDS is not None
                and getattr(_CACHED_CREDS, "refresh_token", None) == getattr(creds, "refresh_token", None)
                and getattr(_CACHED_CREDS, "valid", False)
                and not getattr(_CACHED_CREDS, "expired", True)
            ):
                creds = _CACHED_CREDS
            else:
                _CACHED_CREDS = creds
    refresh_session = requests.Session()
    refresh_session.trust_env = True
    session = _CachingAuthorizedSession(creds, refresh_session=refresh_session)
    session.trust_env = True
    return session


def identity(session):
    global _CACHED_IDENTITY
    rt = getattr(getattr(session, "credentials", None), "refresh_token", None)
    cache_key = rt if isinstance(rt, str) and rt else None
    now = time.monotonic()
    if cache_key:
        with _CACHE_LOCK:
            if _CACHED_IDENTITY and _CACHED_IDENTITY[0] == cache_key and _CACHED_IDENTITY[1] > now:
                return dict(_CACHED_IDENTITY[2])

    last_exc = None
    for attempt in range(2):
        try:
            r = session.get("https://openidconnect.googleapis.com/v1/userinfo", timeout=(10, 25))
            if r.ok and r.json().get("sub"):
                user = r.json()
                if cache_key:
                    with _CACHE_LOCK:
                        _CACHED_IDENTITY = (cache_key, time.monotonic() + _IDENTITY_TTL_SECONDS, dict(user))
                return user
            raise Problem(
                r.status_code if not r.ok else 403,
                "无法确认 Google 用户身份。请授权基本账号信息后重试。",
                detail=redact_secrets(r.text[:300]) if not r.ok else None,
            )
        except RefreshError as exc:
            clear_credential_cache()
            raise Problem(401, "Google 授权已失效，请重新关联。", code="auth_expired", detail=redact_secrets(str(exc))) from exc
        except (requests.RequestException, TransportError) as exc:
            last_exc = exc
            if attempt == 0:
                time.sleep(0.5)
                continue
            raise Problem(
                503,
                "Google 身份查询未完成，请检查网络连接或代理设置后重试。",
                code="network_error",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc
    raise Problem(
        503,
        "Google 身份查询未完成，请检查网络连接或代理设置后重试。",
        code="network_error",
        detail=redact_secrets(f"{type(last_exc).__name__}: {last_exc}"),
    )


_SINGLE_SHAPE_ACCELERATORS = HIGH_MEM_ONLY_ACCELERATORS | {Accelerator.H100, Accelerator.G4}
_DUAL_SHAPE_GPU_NAMES = frozenset({"T4", "A100"})
_SAFE_GPU_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_-]{0,23}$")
_LIVE_GPU_CATALOG = None


class _DynamicAccelerator:
    """Accelerator shim for new Colab GPUs returned by /tun/m/ccu-info before google-colab-cli adds enum entries."""

    def __init__(self, name):
        clean = str(name or "").strip().upper()
        self.value = clean
        self.name = clean

    def __str__(self):
        return self.value

    def __repr__(self):
        return f"_DynamicAccelerator({self.value!r})"

    def __eq__(self, other):
        return getattr(other, "value", other) == self.value

    def __hash__(self):
        return hash(self.value)


# Colab GPU VRAM capacities (GB) by (accelerator, shape); newly launched unknown GPUs return None so they are never hidden
GPU_VRAM_GB = {
    ("T4", "SHAPE_STANDARD"): 16,
    ("T4", "SHAPE_HIGHMEM"): 16,
    ("V100", "SHAPE_STANDARD"): 16,
    ("L4", "SHAPE_STANDARD"): 24,
    ("A10G", "SHAPE_STANDARD"): 24,
    ("A100", "SHAPE_STANDARD"): 40,
    ("A100", "SHAPE_HIGHMEM"): 80,
    ("L40S", "SHAPE_STANDARD"): 48,
    ("H100", "SHAPE_STANDARD"): 80,
    ("G4", "SHAPE_STANDARD"): 96,
    ("H200", "SHAPE_STANDARD"): 141,
    ("B200", "SHAPE_STANDARD"): 180,
}


def spec_vram_gb(spec_or_acc, shape=None):
    """Return known VRAM capacity (GB) for a Colab GPU spec dict or (accelerator, shape)."""
    if isinstance(spec_or_acc, dict):
        if spec_or_acc.get("variant") not in (None, "VARIANT_GPU"):
            return None
        acc = str(spec_or_acc.get("accelerator") or "").strip().upper()
        shp = str(spec_or_acc.get("shape") or "SHAPE_STANDARD").strip().upper()
    else:
        acc = str(spec_or_acc or "").strip().upper()
        shp = str(shape or "SHAPE_STANDARD").strip().upper()
    if not acc:
        return None
    if (acc, shp) in GPU_VRAM_GB:
        return GPU_VRAM_GB[(acc, shp)]
    return GPU_VRAM_GB.get((acc, "SHAPE_STANDARD"))


def build_gpu_catalog(eligible_gpus=None):
    default_order = ("T4", "L4", "A100", "H100", "G4")
    names = []
    seen = set()
    if isinstance(eligible_gpus, (list, tuple)):
        for raw in eligible_gpus:
            acc = str(raw or "").strip().upper()
            if not acc or acc == "NONE" or not _SAFE_GPU_NAME_RE.fullmatch(acc) or acc in seen:
                continue
            seen.add(acc)
            names.append(acc)
    if not names:
        names = list(default_order)
    else:
        # Keep ascending VRAM order with unknown future GPUs placed at the high-end
        names.sort(key=lambda a: (spec_vram_gb(a) if spec_vram_gb(a) is not None else 9999, a))

    specs = []
    for acc in names:
        std_key = {"variant": "VARIANT_GPU", "accelerator": acc, "shape": "SHAPE_STANDARD"}
        specs.append({
            "key": std_key,
            "eligible": True,
            "vram_gb": spec_vram_gb(std_key),
        })
        if acc in _DUAL_SHAPE_GPU_NAMES:
            hm_key = {"variant": "VARIANT_GPU", "accelerator": acc, "shape": "SHAPE_HIGHMEM"}
            specs.append({
                "key": hm_key,
                "eligible": True,
                "vram_gb": spec_vram_gb(hm_key),
            })
    return specs


def standard_gpu_catalog():
    return build_gpu_catalog(None)


def live_gpu_catalog():
    with _CACHE_LOCK:
        if _LIVE_GPU_CATALOG:
            return [
                {"key": dict(item["key"]), "eligible": bool(item.get("eligible", True)), "vram_gb": item.get("vram_gb")}
                for item in _LIVE_GPU_CATALOG
            ]
    return standard_gpu_catalog()


def valid_gpu_accelerators(*, include_auto=False):
    seen = []
    if include_auto:
        seen.append("AUTO")
    for item in standard_gpu_catalog() + live_gpu_catalog():
        acc = (item.get("key") or {}).get("accelerator")
        if acc and acc not in seen:
            seen.append(acc)
    return tuple(seen)


def is_valid_gpu_accelerator(acc, *, allow_auto=False):
    if not isinstance(acc, str):
        return False
    norm = acc.strip().upper()
    if not norm:
        return False
    if allow_auto and norm == "AUTO":
        return True
    return norm in valid_gpu_accelerators(include_auto=False)


def _make_client(session, client_factory=None):
    return client_factory(session) if client_factory else Client(Prod(), session)


_HTML_STYLE_RE = re.compile(r"<(?:style|script)[^>]*>.*?</(?:style|script)>", re.IGNORECASE | re.DOTALL)
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _summarize_error_body(raw):
    text = redact_secrets((raw or "").strip())
    if not text:
        return None
    if "<html" in text.lower() or "<!doctype html" in text.lower():
        cleaned = _HTML_STYLE_RE.sub(" ", text)
        cleaned = _HTML_TAG_RE.sub(" ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned[:300] or None
    return text[:400]


def _colab_error_info(exc):
    if isinstance(exc, Problem):
        return exc.status, str(exc), exc.detail
    if isinstance(exc, ColabRequestError):
        status = getattr(exc.response, "status_code", None) or 502
        raw_body = exc.response_body or getattr(exc.response, "text", "") or ""
        body = _summarize_error_body(raw_body)
        if status == 503:
            msg = "Google Colab 当前所选 GPU 算力池繁忙或服务暂时不可用（HTTP 503），请稍后重试或切换其他 GPU 规格。"
        else:
            msg = redact_secrets(f"Colab HTTP {status} · {getattr(exc.response, 'reason', '') or str(exc)}".strip())
        return status, msg, body
    if isinstance(exc, RefreshError):
        return 401, "Google 授权已失效，请重新关联 Google 账号。", redact_secrets(str(exc))
    if isinstance(exc, requests.Timeout):
        return 504, "Colab 分配或响应超时（GPU 冷启动或排队耗时较长），请稍后重试或切换其他 GPU 规格。", redact_secrets(f"{type(exc).__name__}: {exc}")
    if isinstance(exc, (requests.RequestException, TransportError)):
        return 503, "无法连接 Google Colab，请检查网络或代理设置后重试。", redact_secrets(f"{type(exc).__name__}: {exc}")
    return 502, redact_secrets(f"Colab 请求失败：{type(exc).__name__}: {exc}"), None


def _assignment_summary(item):
    variant_name = getattr(item.variant, "name", str(item.variant))
    shape_name = getattr(item.machine_shape, "name", str(item.machine_shape))
    acc_name = getattr(item.accelerator, "value", str(item.accelerator))
    expires_at = None
    proxy = getattr(item, "runtime_proxy_info", None)
    if proxy is not None and hasattr(proxy, "expires_at"):
        expires_at = proxy.expires_at().isoformat()
    return {
        "endpoint": item.endpoint,
        "accelerator": acc_name,
        "variant": "VARIANT_GPU" if variant_name == "GPU" else ("VARIANT_TPU" if variant_name == "TPU" else "VARIANT_CPU"),
        "shape": "SHAPE_HIGHMEM" if shape_name == "HIGH_RAM" else "SHAPE_STANDARD",
        "expires_at": expires_at,
    }


_COLAB_RESTRICTED_COUNTRIES = frozenset({"CN", "HK", "MO", "RU", "BY", "IR", "KP", "CU", "SY"})
_GOOGLE_UTM_COUNTRY_RE = re.compile(r"utm_source=google-([A-Z]{2})\b")
_GOOGLE_HTML_LANG_COUNTRY_RE = re.compile(r'<html\b[^>]*\blang="[a-z]{2,3}-([A-Z]{2})"', re.IGNORECASE)
_GOOGLE_FOOTER_COUNTRY_RE = re.compile(
    r"<div[^>]*>([^<]{2,48})</div>\s*<div[^>]*>(?:<div[^>]*>)?<a[^>]+(?:about\.google|intl/en/ads|policies/privacy)",
    re.IGNORECASE,
)

# Rate-limit-safe caches for 1-minute live top-bar polling (multi-tab deduplicated)
_CONNECTIVITY_CACHE_TTL = 55.0
_CONNECTIVITY_FORCE_MIN_INTERVAL = 5.0
_GOOGLE_REGION_CACHE_TTL = 300.0
_GEO_IP_CACHE_TTL = 21600.0
_NET_CACHE_LOCK = threading.Lock()
_NET_PROBE_INFLIGHT_LOCK = threading.Lock()
_CONNECTIVITY_CACHE: tuple[float, dict] | None = None
_GOOGLE_REGION_CACHE: tuple[float, str, dict] | None = None
_GEO_IP_CACHE: dict[str, tuple[float, dict]] = {}


def clear_connectivity_cache():
    global _CONNECTIVITY_CACHE, _GOOGLE_REGION_CACHE
    with _NET_CACHE_LOCK:
        _CONNECTIVITY_CACHE = None
        _GOOGLE_REGION_CACHE = None
        _GEO_IP_CACHE.clear()


class _SourceAddrAdapter(HTTPAdapter):
    def __init__(self, source_address, **kwargs):
        self._source_address = source_address
        super().__init__(**kwargs)

    def init_poolmanager(self, connections, maxsize, block=False, **pool_kwargs):
        pool_kwargs["source_address"] = self._source_address
        return super().init_poolmanager(connections, maxsize, block=block, **pool_kwargs)


def _has_explicit_proxy_env() -> bool:
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        if str(os.environ.get(key) or "").strip():
            return True
    return False


def _make_probe_session(session_factory=None, *, source_address=None):
    if session_factory is not None:
        return session_factory()
    sess = requests.Session()
    sess.trust_env = True
    if source_address is not None and not _has_explicit_proxy_env():
        adapter = _SourceAddrAdapter(source_address)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
    return sess


def _probe_google_stun_ip(timeout: float = 2.5) -> str | None:
    """Discover the IPv4 egress address seen by *.google.com via Google's public STUN server (TUN/direct only)."""
    if _has_explicit_proxy_env():
        return None
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(timeout)
    try:
        txid = os.urandom(12)
        req = struct.pack("!HHI12s", 0x0001, 0, 0x2112A442, txid)
        sock.sendto(req, ("stun.l.google.com", 19302))
        data, _ = sock.recvfrom(1024)
        if len(data) < 20 or data[8:20] != txid:
            return None
        pos = 20
        while pos + 4 <= len(data):
            atype, alen = struct.unpack("!HH", data[pos : pos + 4])
            aval = data[pos + 4 : pos + 4 + alen]
            pos += 4 + ((alen + 3) & ~3)
            if atype == 0x0020 and alen >= 8 and aval[1] == 1:
                ip_int = struct.unpack("!I", aval[4:8])[0] ^ 0x2112A442
                return socket.inet_ntoa(struct.pack("!I", ip_int))
            if atype == 0x0001 and alen >= 8 and aval[1] == 1:
                return socket.inet_ntoa(aval[4:8])
        return None
    except OSError:
        return None
    finally:
        sock.close()


def _parse_google_region_html(html: str) -> tuple[str | None, str | None]:
    text = str(html or "")
    code = None
    name = None
    m_utm = _GOOGLE_UTM_COUNTRY_RE.search(text)
    if m_utm:
        code = m_utm.group(1).upper()
    if not code:
        m_lang = _GOOGLE_HTML_LANG_COUNTRY_RE.search(text[:4096])
        if m_lang:
            code = m_lang.group(1).upper()
    m_footer = _GOOGLE_FOOTER_COUNTRY_RE.search(text)
    if m_footer:
        cand = m_footer.group(1).strip()
        if cand and "<" not in cand and ">" not in cand:
            name = cand
    return code, name


def _probe_google_region(
    session_factory=None,
    *,
    stun_probe=None,
    force_html: bool = False,
    known_ip_key: str = "",
) -> dict:
    global _GOOGLE_REGION_CACHE
    google_ip = None
    try:
        fn = stun_probe if callable(stun_probe) else _probe_google_stun_ip
        google_ip = fn()
    except Exception:
        google_ip = None

    cache_key = f"{google_ip or ''}|{known_ip_key or ''}"
    now = time.monotonic()
    if not force_html and session_factory is None:
        with _NET_CACHE_LOCK:
            cached = _GOOGLE_REGION_CACHE
        if cached and cached[1] == cache_key and (now - cached[0]) < _GOOGLE_REGION_CACHE_TTL:
            out = dict(cached[2])
            if google_ip:
                out["ip"] = google_ip
            return out

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept-Language": "en-US,en;q=0.9",
    }
    country_code = None
    country_name = None
    ipv4_fallback = False
    err_msg = None

    attempts = [None]
    if session_factory is None and not _has_explicit_proxy_env():
        attempts.append(("0.0.0.0", 0))

    for idx, src_addr in enumerate(attempts):
        try:
            with _make_probe_session(session_factory, source_address=src_addr) as sess:
                resp = sess.get(
                    "https://www.google.com/?hl=en",
                    headers=headers,
                    timeout=(4, 6),
                    allow_redirects=True,
                )
                code, name = _parse_google_region_html(resp.text)
                if code or name:
                    country_code = code
                    country_name = name
                    ipv4_fallback = idx > 0
                    err_msg = None
                    break
                if resp.status_code < 400:
                    err_msg = None
                    break
                err_msg = f"HTTP {resp.status_code}"
        except requests.RequestException as exc:
            err_msg = redact_secrets(f"{type(exc).__name__}: {exc}")
            continue

    restricted = bool(country_code and country_code in _COLAB_RESTRICTED_COUNTRIES)
    ok = bool(country_code or country_name or google_ip)
    result = {
        "ok": ok,
        "ip": google_ip,
        "country_code": country_code,
        "country_name": country_name,
        "colab_restricted": restricted,
        "ipv4_fallback": ipv4_fallback,
        "source": "google.com",
        "error": None if ok else err_msg,
    }
    if session_factory is None and (country_code or country_name):
        with _NET_CACHE_LOCK:
            _GOOGLE_REGION_CACHE = (time.monotonic(), cache_key, dict(result))
    return result


def _probe_cloudflare_trace(session_factory=None, *, source_address=None) -> dict | None:
    try:
        with _make_probe_session(session_factory, source_address=source_address) as sess:
            resp = sess.get(
                "https://www.cloudflare.com/cdn-cgi/trace",
                timeout=(3.5, 5),
                allow_redirects=False,
            )
            if resp.status_code != 200:
                return None
            fields = {}
            for line in resp.text.splitlines():
                if "=" in line:
                    k, v = line.split("=", 1)
                    fields[k.strip()] = v.strip()
            ip = fields.get("ip") or None
            loc = (fields.get("loc") or "").upper() or None
            colo = (fields.get("colo") or "").upper() or None
            if not ip:
                return None
            return {
                "ip": ip,
                "country_code": loc,
                "colo": colo,
                "is_ipv6": ":" in ip,
                "source": "cloudflare",
            }
    except requests.RequestException:
        return None


def _probe_geo_enrich(session_factory=None, *, source_address=None, known_ip: str | None = None) -> dict | None:
    if session_factory is None and known_ip:
        now = time.monotonic()
        with _NET_CACHE_LOCK:
            hit = _GEO_IP_CACHE.get(known_ip)
        if hit and (now - hit[0]) < _GEO_IP_CACHE_TTL:
            return dict(hit[1])

    for url in ("https://ipinfo.io/json", "https://ipwho.is/"):
        try:
            with _make_probe_session(session_factory, source_address=source_address) as sess:
                resp = sess.get(url, timeout=(2.5, 3.5))
                if resp.status_code != 200:
                    continue
                data = resp.json()
                if not isinstance(data, dict) or data.get("success") is False:
                    continue
                ip = str(data.get("ip") or "").strip() or None
                cc = str(data.get("country_code") or data.get("country") or "").strip().upper()
                if len(cc) != 2:
                    cc = None
                city = str(data.get("city") or "").strip()
                region = str(data.get("region") or "").strip()
                country_name = str(data.get("country") or "").strip() if len(str(data.get("country") or "")) > 2 else ""
                loc_parts = [p for p in (city, region, country_name) if p and p != cc]
                if ip:
                    res = {
                        "ip": ip,
                        "country_code": cc,
                        "location": ", ".join(loc_parts) or None,
                        "org": str(data.get("org") or (data.get("connection") or {}).get("isp") or "").strip() or None,
                        "is_ipv6": ":" in ip,
                        "source": "ipinfo" if "ipinfo" in url else "ipwho",
                    }
                    if session_factory is None:
                        with _NET_CACHE_LOCK:
                            if len(_GEO_IP_CACHE) >= 128:
                                _GEO_IP_CACHE.clear()
                            _GEO_IP_CACHE[ip] = (time.monotonic(), dict(res))
                            if known_ip and known_ip != ip:
                                _GEO_IP_CACHE[known_ip] = (time.monotonic(), dict(res))
                    return res
        except Exception:
            continue
    return None


def check_connectivity(session_factory=None, *, include_egress=None, stun_probe=None, force: bool = False):
    def _probe(url):
        t0 = time.monotonic()
        try:
            with (session_factory() if session_factory else requests.Session()) as sess:
                sess.trust_env = True
                resp = sess.get(url, timeout=(5, 8), allow_redirects=False, stream=True)
                status = resp.status_code
                resp.close()
                return {
                    "ok": 200 <= status < 400,
                    "status": status,
                    "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                    "error": None,
                }
        except requests.RequestException as exc:
            return {
                "ok": False,
                "status": None,
                "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
                "error": redact_secrets(f"{type(exc).__name__}: {exc}"),
            }

    want_egress = (session_factory is None) if include_egress is None else bool(include_egress)
    if not want_egress:
        google = _probe("https://colab.research.google.com/")
        hf = _probe("https://huggingface.co/api/models?limit=1")
        return {"ok": google["ok"] and hf["ok"], "google": google, "huggingface": hf}

    use_cache = session_factory is None
    if use_cache:
        min_age = _CONNECTIVITY_FORCE_MIN_INTERVAL if force else _CONNECTIVITY_CACHE_TTL
        with _NET_CACHE_LOCK:
            cached = _CONNECTIVITY_CACHE
        if cached and (time.monotonic() - cached[0]) < min_age:
            snap = json.loads(json.dumps(cached[1]))
            snap["cached"] = True
            return snap

    def _run_all():
        global _CONNECTIVITY_CACHE
        if use_cache:
            min_age = _CONNECTIVITY_FORCE_MIN_INTERVAL if force else _CONNECTIVITY_CACHE_TTL
            with _NET_CACHE_LOCK:
                cached_inner = _CONNECTIVITY_CACHE
            if cached_inner and (time.monotonic() - cached_inner[0]) < min_age:
                snap = json.loads(json.dumps(cached_inner[1]))
                snap["cached"] = True
                return snap

        use_split_family = session_factory is None and not _has_explicit_proxy_env()
        with ThreadPoolExecutor(max_workers=6) as pool:
            fut_google = pool.submit(_probe, "https://colab.research.google.com/")
            fut_hf = pool.submit(_probe, "https://huggingface.co/api/models?limit=1")
            fut_cf_v4 = pool.submit(
                _probe_cloudflare_trace,
                session_factory,
                source_address=("0.0.0.0", 0) if use_split_family else None,
            )
            fut_cf_v6 = (
                pool.submit(_probe_cloudflare_trace, session_factory, source_address=("::", 0))
                if use_split_family
                else None
            )

            cf_v4 = fut_cf_v4.result()
            v4_ip = (cf_v4 or {}).get("ip") if cf_v4 and not cf_v4.get("is_ipv6") else None
            fut_greg = pool.submit(
                _probe_google_region,
                session_factory,
                stun_probe=stun_probe,
                force_html=force,
                known_ip_key=v4_ip or "",
            )
            # Only enrich city/org via ipinfo/ipwho once per unique IP (cached 6h) to avoid free-tier rate limits
            fut_geo = pool.submit(
                _probe_geo_enrich,
                session_factory,
                source_address=("0.0.0.0", 0) if use_split_family else None,
                known_ip=v4_ip,
            )

            google = fut_google.result()
            hf = fut_hf.result()
            google_region = fut_greg.result()
            cf_v6 = fut_cf_v6.result() if fut_cf_v6 is not None else None
            geo_v4 = fut_geo.result()

        ipv4_info = None
        if geo_v4 and not geo_v4.get("is_ipv6"):
            ipv4_info = dict(geo_v4)
            if cf_v4 and cf_v4.get("colo") and not ipv4_info.get("colo"):
                ipv4_info["colo"] = cf_v4["colo"]
        elif cf_v4 and not cf_v4.get("is_ipv6"):
            ipv4_info = dict(cf_v4)

        ipv6_info = None
        if cf_v6 and cf_v6.get("is_ipv6"):
            ipv6_info = dict(cf_v6)
            v4_cc = (ipv4_info or {}).get("country_code")
            v6_cc = ipv6_info.get("country_code")
            ipv6_info["leak_warning"] = bool(
                v6_cc in _COLAB_RESTRICTED_COUNTRIES and (not v4_cc or v4_cc != v6_cc or not hf.get("ok"))
            )
        elif cf_v4 and cf_v4.get("is_ipv6"):
            ipv6_info = dict(cf_v4)
            ipv6_info["leak_warning"] = bool(ipv6_info.get("country_code") in _COLAB_RESTRICTED_COUNTRIES)

        out = {
            "ok": google["ok"] and hf["ok"],
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cached": False,
            "google": google,
            "huggingface": hf,
            "egress": {
                "google_region": google_region,
                "ipv4": ipv4_info,
                "ipv6": ipv6_info,
            },
        }
        if use_cache:
            with _NET_CACHE_LOCK:
                _CONNECTIVITY_CACHE = (time.monotonic(), json.loads(json.dumps(out)))
        return out

    if use_cache:
        with _NET_PROBE_INFLIGHT_LOCK:
            return _run_all()
    return _run_all()


def _is_transient_colab_error(exc):
    if isinstance(exc, (requests.RequestException, TransportError, ConnectionError, TimeoutError)):
        return True
    if isinstance(exc, ColabRequestError):
        status = getattr(exc.response, "status_code", None)
        return status in (429, 502, 503, 504)
    return False


def _retry_transient(fn, *, attempts=2, delay=0.4):
    last_exc = None
    for idx in range(max(1, attempts)):
        t0 = time.monotonic()
        try:
            return fn()
        except Exception as exc:
            last_exc = exc
            # Don't double-hang if a read timeout already waited >=20s
            if isinstance(exc, requests.Timeout) and (time.monotonic() - t0) >= 20.0:
                raise
            if idx + 1 >= attempts or not _is_transient_colab_error(exc):
                raise
            time.sleep(delay * (idx + 1))
    raise last_exc


def account(session, client_factory=None):
    user = identity(session)
    client = _make_client(session, client_factory)
    warnings = {}
    errors = {}

    usage = None
    usage_ok = False
    eligible_gpus = None
    try:
        raw_ccu = None
        if hasattr(client, "_issue_request") and isinstance(getattr(client, "colab_domain", None), str):
            try:
                from urllib.parse import urljoin as _urljoin
                ccu_url = _urljoin(client.colab_domain, "/tun/m/ccu-info")
                candidate = _retry_transient(lambda: client._issue_request(ccu_url, schema=dict))
                if isinstance(candidate, dict):
                    raw_ccu = candidate
            except Exception:
                raw_ccu = None
        if isinstance(raw_ccu, dict) and ("currentBalance" in raw_ccu or "eligibleGpus" in raw_ccu):
            usage = {
                "paid_compute_units_balance": float(raw_ccu.get("currentBalance") or 0.0),
                "consumption_rate_hourly": float(raw_ccu.get("consumptionRateHourly") or 0.0),
                "assignments_count": int(raw_ccu.get("assignmentsCount") or 0),
            }
            if isinstance(raw_ccu.get("eligibleGpus"), list) and raw_ccu["eligibleGpus"]:
                eligible_gpus = list(raw_ccu["eligibleGpus"])
            usage_ok = True
        else:
            raw_info = _retry_transient(lambda: client.get_consumption_user_info())
            usage = raw_info.model_dump() if hasattr(raw_info, "model_dump") else dict(raw_info)
            if isinstance(getattr(raw_info, "eligible_gpus", None), list):
                eligible_gpus = list(raw_info.eligible_gpus)
            usage_ok = True
    except Exception as exc:
        status, msg, detail = _colab_error_info(exc)
        logger.warning("Colab usage query failed (%s): %s", status, msg)
        warnings["usage"] = {"status": status, "error": msg, "detail": detail}

    active_assignments = []
    assignments_ok = False
    try:
        raw_assignments = _retry_transient(lambda: client.list_assignments())
        active_assignments = [_assignment_summary(item) for item in raw_assignments]
        assignments_ok = True
    except Exception as exc:
        status, msg, detail = _colab_error_info(exc)
        logger.warning("Colab assignments query failed (%s): %s", status, msg)
        warnings["assignments"] = {"status": status, "error": msg, "detail": detail}

    if eligible_gpus:
        specs = build_gpu_catalog(eligible_gpus)
        specs_source = "colab_live"
        with _CACHE_LOCK:
            global _LIVE_GPU_CATALOG
            _LIVE_GPU_CATALOG = [
                {"key": dict(item["key"]), "eligible": True, "vram_gb": item.get("vram_gb")}
                for item in specs
            ]
    else:
        specs = live_gpu_catalog()
        specs_source = "catalog"

    scopes = getattr(session.credentials, "granted_scopes", None) or getattr(session.credentials, "scopes", None)
    if scopes and "https://www.googleapis.com/auth/colaboratory" not in scopes:
        errors["permission"] = {
            "status": 403,
            "error": "Google 已确认身份，但尚未授予 Colab 运行时权限。请重新关联并在 Google 同意页勾选 Colab 权限。",
        }

    tunnel_ok = usage_ok or assignments_ok
    connected = bool(tunnel_ok and "permission" not in errors)
    blocker = None
    if "permission" in errors:
        blocker = errors["permission"]
    elif not connected:
        blocker = warnings.get("assignments") or warnings.get("usage") or {
            "status": 503,
            "error": "无法读取 Colab 账号状态，请检查授权或网络后重试。",
        }

    return {
        "connected": connected,
        "identity_verified": True,
        "owner": user["sub"],
        "email": user.get("email"),
        "tier": None,
        "specs": specs,
        "specs_source": specs_source,
        "usage": usage,
        "active_assignments": active_assignments,
        "estimate": COST,
        "warnings": warnings,
        "errors": errors,
        "blocker": blocker,
    }


def _parse_spec_to_tunnel(spec):
    if not isinstance(spec, dict):
        raise Problem(400, "GPU 规格格式无效。")
    variant_raw = spec.get("variant")
    acc_raw = spec.get("accelerator")
    shape_raw = spec.get("shape", "SHAPE_STANDARD")
    if variant_raw == "VARIANT_GPU":
        variant = Variant.GPU
        acc_clean = str(acc_raw or "").strip().upper()
        try:
            accelerator = Accelerator(acc_clean)
        except ValueError:
            if is_valid_gpu_accelerator(acc_clean, allow_auto=False):
                accelerator = _DynamicAccelerator(acc_clean)
            else:
                raise Problem(400, f"不支持的 GPU 型号：{acc_raw}。") from None
        if accelerator == Accelerator.NONE:
            raise Problem(400, "请选择有效的 GPU 型号。")
    elif variant_raw == "VARIANT_CPU":
        variant = Variant.DEFAULT
        accelerator = Accelerator.NONE
    elif variant_raw == "VARIANT_TPU":
        variant = Variant.TPU
        try:
            accelerator = Accelerator(acc_raw)
        except ValueError:
            raise Problem(400, f"不支持的 TPU 型号：{acc_raw}。") from None
    else:
        raise Problem(400, f"不支持的计算类型：{variant_raw}。")
    if isinstance(accelerator, _DynamicAccelerator):
        shape = Shape.HIGH_RAM if (accelerator.value in _DUAL_SHAPE_GPU_NAMES and shape_raw == "SHAPE_HIGHMEM") else Shape.STANDARD
    elif accelerator in _SINGLE_SHAPE_ACCELERATORS:
        shape = Shape.STANDARD
    else:
        shape = resolve_assign_shape(accelerator, high_mem=(shape_raw == "SHAPE_HIGHMEM"))
    return variant, accelerator, shape


def assign_runtime(session, spec, client_factory=None, *, notebook_hash=None):
    variant, accelerator, shape = _parse_spec_to_tunnel(spec)
    client = _make_client(session, client_factory)
    nbh = notebook_hash if notebook_hash is not None else uuid4()
    assigned = None
    try:
        assigned = client.assign(nbh, variant=variant, accelerator=accelerator, shape=shape)
    except TooManyAssignmentsError as exc:
        raise Problem(
            409,
            "当前 Colab 账号的并发运行时数量已达上限。请先清理已有运行时后再试。",
            code="too_many_assignments",
            detail=redact_secrets(str(exc)),
        ) from exc
    except Exception as exc:
        status, msg, detail = _colab_error_info(exc)
        # Reconcile uncertain timeout/5xx once (read-only GET) so Colab-provisioned VMs never leak as orphans
        if (
            isinstance(exc, (requests.Timeout, ConnectionError)) or status in (502, 503, 504)
        ) and callable(getattr(client, "_get_assignment", None)):
            try:
                reconciled = client._get_assignment(nbh, variant, accelerator, shape)
                rec_ep = getattr(reconciled, "endpoint", None)
                rec_proxy = getattr(reconciled, "runtime_proxy_info", None)
                if (
                    isinstance(rec_ep, str)
                    and rec_ep
                    and rec_proxy is not None
                    and isinstance(getattr(rec_proxy, "url", None), str)
                    and isinstance(getattr(rec_proxy, "token", None), str)
                ):
                    logger.info("Reconciled Colab assignment %s after uncertain %s", rec_ep, status)
                    assigned = reconciled
            except Exception:
                pass
        if assigned is None:
            raise Problem(
                status,
                f"Colab GPU 运行时分配失败：{msg}",
                code="assign_failed",
                detail=detail,
            ) from exc
    proxy = assigned.runtime_proxy_info
    return {
        "endpoint": assigned.endpoint,
        "url": proxy.url,
        "token": proxy.token,
        "expires_at": proxy.expires_at().isoformat(),
        "spec": dict(spec),
    }


def list_runtimes(session, client_factory=None):
    client = _make_client(session, client_factory)
    try:
        items = _retry_transient(lambda: client.list_assignments())
    except Exception as exc:
        status, msg, detail = _colab_error_info(exc)
        raise Problem(status, f"读取 Colab 活跃运行时失败：{msg}", code="list_runtimes_failed", detail=detail) from exc
    result = []
    for item in items:
        summary = _assignment_summary(item)
        summary["url"] = item.runtime_proxy_info.url
        summary["token"] = item.runtime_proxy_info.token
        result.append(summary)
    return result


def refresh_runtime_connection(session, endpoint, client_factory=None):
    runtimes = list_runtimes(session, client_factory=client_factory)
    for item in runtimes:
        if item["endpoint"] == endpoint:
            return {
                "endpoint": item["endpoint"],
                "url": item["url"],
                "token": item["token"],
                "expires_at": item["expires_at"],
            }
    raise Problem(404, f"Colab 运行时 {endpoint} 已不存在或已被回收。", code="runtime_not_found")


def keep_alive_runtime(session, endpoint, *, timeout=(5.0, 10.0)):
    """Ping Google Colab's Tunnel Frontend keep-alive route to refresh idle LastActiveTime.

    Returns True if accepted (or on read timeout after TFE received the ping),
    False if the runtime no longer exists (HTTP 404), or None on transient network errors.
    """
    ep = str(endpoint or "").strip()
    if not ep:
        return None
    url = f"{Prod.domain.rstrip('/')}/tun/m/{quote(ep, safe='')}/keep-alive/"
    headers = {
        "X-Colab-Tunnel": "Google",
        "X-Colab-Client-Agent": "colab-cli",
        "Accept": "application/json",
    }
    try:
        resp = session.get(url, params={"authuser": "0"}, headers=headers, timeout=timeout)
    except requests.ReadTimeout:
        # Colab TFE updates LastActiveTime upon receipt even if response body stalls.
        return True
    except Exception as exc:
        logger.debug("Colab TFE keep-alive failed for %s: %s", ep, redact_secrets(exc))
        return None
    status = getattr(resp, "status_code", 0)
    if status in (200, 204):
        return True
    if status == 404:
        return False
    logger.debug("Colab TFE keep-alive for %s returned HTTP %s", ep, status)
    return None


def release_runtime(session, endpoint, client_factory=None):
    client = _make_client(session, client_factory)
    try:
        _retry_transient(lambda: client.unassign(endpoint))
    except ColabRequestError as exc:
        status = getattr(exc.response, "status_code", None)
        if status != 404:
            err_status, msg, detail = _colab_error_info(exc)
            raise Problem(
                err_status if err_status >= 400 else 503,
                f"释放 Colab 运行时 {endpoint} 失败：{msg}",
                code="unassign_failed",
                detail=detail,
            ) from exc
    except Exception as exc:
        err_status, msg, detail = _colab_error_info(exc)
        raise Problem(
            err_status if err_status >= 400 else 503,
            f"释放 Colab 运行时 {endpoint} 失败：{msg}",
            code="unassign_failed",
            detail=detail,
        ) from exc

    try:
        remaining = _retry_transient(lambda: client.list_assignments())
    except Exception as exc:
        err_status, msg, detail = _colab_error_info(exc)
        raise Problem(
            503,
            f"已请求释放运行时 {endpoint}，但核实列表失败：{msg}",
            code="release_verify_failed",
            detail=detail,
        ) from exc

    if any(item.endpoint == endpoint for item in remaining):
        raise Problem(
            503,
            f"Colab 仍列出运行时 {endpoint}，释放尚未完成。",
            code="release_unverified",
        )


def _parse_propagation_json(resp):
    text = getattr(resp, "text", "") or ""
    for candidate in (text, text.split("\n", 1)[-1], text.rsplit("\n", 1)[-1]):
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(data, dict):
            return data
    return {}


def _is_google_auth_url(url):
    try:
        parsed = urlsplit(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower()
    return parsed.scheme == "https" and (host == "google.com" or host.endswith(".google.com"))


def propagate_drive_credentials(session, endpoint, *, fetch_auth_url=True):
    url = f"{COLAB_DOMAIN}/tun/m/credentials-propagation/{endpoint}"
    base_params = {
        "authuser": "0",
        "authtype": "dfs_ephemeral",
        "version": "2",
        "dryrun": "true",
        "propagate": "true",
        "record": "false",
    }

    def _fetch_xsrf_token():
        try:
            r = _retry_transient(
                lambda: session.request("GET", url, params=dict(base_params), timeout=(8, 25))
            )
        except (requests.RequestException, TransportError, RefreshError) as exc:
            status, msg, detail = _colab_error_info(exc)
            raise Problem(status, f"请求 Google Drive 凭据传播失败：{msg}", code="drive_propagation_failed", detail=detail) from exc
        d = _parse_propagation_json(r)
        tok = d.get("token") if r.status_code == 200 else None
        if not tok:
            status = r.status_code if r.status_code >= 400 else 502
            raise Problem(
                status,
                f"无法获取 Google Drive 挂载令牌（HTTP {r.status_code}）。请确认已使用同一 Google 账号授权。",
                code="drive_propagation_failed",
                detail=redact_secrets(d.get("error") or d.get("message") or _summarize_error_body(r.text) or ""),
            )
        return tok

    token = _fetch_xsrf_token()
    headers = {"x-goog-colab-token": token}
    # Google Colab's dfs_ephemeral dryrun=true always returns success=False even after consent,
    # whereas dryrun=false returns 200 {success: true} immediately once authorized and 400/403
    # before consent. Try dryrun=false first; if not yet authorized, fetch the consent URL via
    # dryrun=true (only on the initial challenge, never during polling so we don't churn state tokens).
    live_params = dict(base_params, dryrun="false")
    try:
        resp = session.request(
            "POST",
            url,
            params=live_params,
            headers=headers,
            files={"file_id": (None, "empty.ipynb")},
            timeout=(8, 25),
        )
    except (requests.RequestException, TransportError, RefreshError) as exc:
        status, msg, detail = _colab_error_info(exc)
        raise Problem(status, f"向 Colab VM 传递 Google Drive 凭据失败：{msg}", code="drive_propagation_failed", detail=detail) from exc

    data = _parse_propagation_json(resp)
    if resp.status_code == 200 and data.get("success") is True:
        return {"authorized": True}

    uri = data.get("unauthorized_redirect_uri")
    if isinstance(uri, str) and _is_google_auth_url(uri):
        return {"authorized": False, "auth_url": uri}

    if resp.status_code in (200, 400, 401, 403):
        if not fetch_auth_url:
            return {"authorized": False, "auth_url": None}
        try:
            dry_token = _fetch_xsrf_token()
            dry_resp = session.request(
                "POST",
                url,
                params=dict(base_params),
                headers={"x-goog-colab-token": dry_token},
                files={"file_id": (None, "empty.ipynb")},
                timeout=(8, 25),
            )
            dry_data = _parse_propagation_json(dry_resp)
            dry_uri = dry_data.get("unauthorized_redirect_uri")
            if isinstance(dry_uri, str) and _is_google_auth_url(dry_uri):
                return {"authorized": False, "auth_url": dry_uri}
        except Problem:
            raise
        except (requests.RequestException, TransportError, RefreshError):
            pass

    status = resp.status_code if resp.status_code >= 400 else 502
    raise Problem(
        status,
        f"Google Drive 凭据传递失败（HTTP {resp.status_code}）。请确认浏览器中授权的是同一 Google 账号。",
        code="drive_propagation_failed",
        detail=redact_secrets(data.get("error") or data.get("message") or _summarize_error_body(resp.text) or ""),
    )


def drive_api_credentials(session):
    """Return a fresh short-lived OAuth access_token and GCP quota project for direct Drive API v3 access.

    Never exposes the long-lived refresh_token. Used so Colab VMs can stream cached model files
    directly to/from Google Drive via Drive API v3 without per-VM browser OAuth (dfs_ephemeral).
    """
    global _CACHED_QUOTA_PROJECT, _PERSISTED_QUOTA_PROJECT
    creds = getattr(session, "credentials", None)
    if creds is None:
        raise Problem(401, "尚未关联 Google 账号，无法访问 Google Drive。", code="auth_required")
    scopes = getattr(creds, "granted_scopes", None) or getattr(creds, "scopes", None)
    if scopes and DRIVE_SCOPE not in scopes:
        raise Problem(
            403,
            "当前 Google 账号尚未授予 Google Drive 权限，请在顶部重新关联并勾选 Drive 权限。",
            code="drive_scope_required",
        )

    need_refresh = not getattr(creds, "token", None) or bool(getattr(creds, "expired", False))
    expiry = getattr(creds, "expiry", None)
    if not need_refresh and expiry is not None:
        try:
            exp_utc = expiry if expiry.tzinfo is not None else expiry.replace(tzinfo=timezone.utc)
            if (exp_utc - datetime.now(timezone.utc)).total_seconds() < 2700:
                need_refresh = True
        except Exception:
            pass
    if need_refresh:
        refresh_sess = getattr(session, "_refresh_session", None)
        auth_req = _RetryingAuthRequest(refresh_sess) if refresh_sess is not None else _RetryingAuthRequest()
        try:
            creds.refresh(auth_req)
            _persist_refreshed_credentials(creds)
            with _CACHE_LOCK:
                global _CACHED_CREDS
                _CACHED_CREDS = creds
        except RefreshError as exc:
            clear_credential_cache()
            raise Problem(401, "Google 授权已失效，请重新关联 Google 账号。", code="auth_expired", detail=redact_secrets(str(exc))) from exc
        except (requests.RequestException, TransportError) as exc:
            raise Problem(
                503,
                "刷新 Google Drive 访问令牌失败，请检查网络连接或代理设置后重试。",
                code="network_error",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc

    access_token = getattr(creds, "token", None)
    if not isinstance(access_token, str) or not access_token:
        raise Problem(401, "未能获取有效的 Google Drive 访问令牌，请重新关联 Google 账号。", code="auth_required")

    cache_key = getattr(creds, "refresh_token", None) or ""
    quota_project = None
    with _CACHE_LOCK:
        if cache_key and _CACHED_QUOTA_PROJECT and _CACHED_QUOTA_PROJECT[0] == cache_key:
            quota_project = _CACHED_QUOTA_PROJECT[1]
        elif _PERSISTED_QUOTA_PROJECT:
            quota_project = _PERSISTED_QUOTA_PROJECT

    drive_files_url = "https://www.googleapis.com/drive/v3/files"
    if not quota_project:
        try:
            probe = _retry_transient(
                lambda: session.get(drive_files_url, params={"pageSize": 1, "fields": "files(id)"}, timeout=(8, 25))
            )
        except (requests.RequestException, TransportError, RefreshError) as exc:
            status, msg, detail = _colab_error_info(exc)
            raise Problem(status, f"检查 Google Drive API 访问失败：{msg}", code="drive_network_error", detail=detail) from exc

        if probe.status_code == 403:
            body_l = (getattr(probe, "text", "") or "").lower()
            if "quota project" in body_l or "has not been used in project" in body_l or "service_disabled" in body_l:
                try:
                    proj_resp = _retry_transient(
                        lambda: session.get(
                            "https://cloudresourcemanager.googleapis.com/v1/projects",
                            params={"pageSize": 20},
                            timeout=(8, 25),
                        )
                    )
                except (requests.RequestException, TransportError, RefreshError) as exc:
                    status, msg, detail = _colab_error_info(exc)
                    raise Problem(status, f"查询 Google Cloud 配额项目失败：{msg}", code="drive_network_error", detail=detail) from exc
                projects = []
                if getattr(proj_resp, "ok", False):
                    try:
                        projects = proj_resp.json().get("projects") or []
                    except Exception:
                        projects = []
                active_pids = [
                    str(p["projectId"])
                    for p in projects
                    if isinstance(p, dict) and p.get("lifecycleState") == "ACTIVE" and p.get("projectId")
                ]
                for pid in active_pids:
                    try:
                        p2 = session.get(
                            drive_files_url,
                            params={"pageSize": 1, "fields": "files(id)"},
                            headers={"X-Goog-User-Project": pid},
                            timeout=(8, 25),
                        )
                    except (requests.RequestException, TransportError):
                        continue
                    if getattr(p2, "ok", False):
                        quota_project = pid
                        cb = None
                        with _CACHE_LOCK:
                            if cache_key:
                                _CACHED_QUOTA_PROJECT = (cache_key, pid)
                            _PERSISTED_QUOTA_PROJECT = pid
                            cb = _QUOTA_PROJECT_CALLBACK
                        if cb is not None:
                            try:
                                cb(pid)
                            except Exception:
                                pass
                        break
                if not quota_project and active_pids:
                    first_pid = active_pids[0]
                    enable_url = f"https://console.developers.google.com/apis/api/drive.googleapis.com/overview?project={first_pid}"
                    raise Problem(
                        403,
                        f"请在 Google Cloud 项目 {first_pid} 中启用免费的 Google Drive API，启用后即可免弹窗直连 Drive 缓存。",
                        code="drive_api_not_enabled",
                        detail={"project_id": first_pid, "projects": active_pids, "enable_url": enable_url},
                    )
        elif not getattr(probe, "ok", False):
            raise Problem(
                probe.status_code if probe.status_code >= 400 else 502,
                f"无法访问 Google Drive API（HTTP {probe.status_code}）。",
                code="drive_scope_required" if probe.status_code in (401, 403) else "drive_api_error",
                detail=redact_secrets((getattr(probe, "text", "") or "")[:400]),
            )

    return {
        "access_token": access_token,
        "quota_project": quota_project,
    }


class Login:
    def __init__(self):
        self.lock = threading.Lock()
        self.pending = None

    def discard(self):
        if self.pending:
            _, flow, timer = self.pending
            self.pending = None
            timer.cancel()
            flow.oauth2session.close()

    def cancel(self, attempt=None):
        with self.lock:
            if self.pending and (attempt is None or self.pending[0] == attempt):
                self.discard()

    def start(self):
        config = json.loads(resources.files("colab_cli").joinpath("oauth_config.json").read_text())
        flow = InstalledAppFlow.from_client_config(config, SCOPES, autogenerate_code_verifier=True)
        flow.oauth2session.trust_env = True
        flow.redirect_uri = auth.REMOTE_REDIRECT_URI
        url, state = flow.authorization_url(
            prompt="select_account consent",
            token_usage="remote",
            access_type="offline",
        )
        parsed = urlsplit(url)
        if parsed.hostname != "accounts.google.com" or parsed.scheme != "https":
            flow.oauth2session.close()
            raise Problem(503, "无法取得 Google 官方授权地址。")
        with self.lock:
            self.discard()
            timer = threading.Timer(600, self.cancel, args=(state,))
            timer.daemon = True
            self.pending = (state, flow, timer)
            timer.start()
        return {"url": url, "attempt": state}

    def finish(self, code, attempt=None):
        if not isinstance(code, str) or not 1 <= len(code.strip()) <= 2048 or any(c.isspace() for c in code.strip()):
            raise Problem(400, "请填写 Google 显示的一次性授权码。")
        with self.lock:
            if not self.pending or self.pending[0] != attempt:
                raise Problem(410, "本次关联已结束，请重新关联。")
            _, flow, _ = self.pending
            try:
                flow.oauth2session.scope = None
                token = flow.fetch_token(code=code.strip(), timeout=25)
                scopes = token.get("scope", [])
                granted = scopes.split() if isinstance(scopes, str) else list(scopes or [])
                if not set(REQUIRED_SCOPES).issubset(granted):
                    raise Problem(403, "尚缺 Colab 运行时权限。请重新关联并勾选该权限。", code="missing_colab_scope")
                flow.oauth2session.scope = granted
                fresh = flow.credentials
                if not fresh.refresh_token:
                    raise Problem(401, "Google 没有返回可保存的长期授权，请重新关联并确认授权。", code="missing_refresh_token")
                try:
                    auth._run_with_timeout(keyring.set_password, KEYRING, "oauth_token", fresh.to_json(), timeout=25)
                except Exception as exc:
                    raise Problem(
                        503,
                        "钥匙串保存失败，请解锁后重试。",
                        code="keychain_write_failed",
                        detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                    ) from exc
                clear_credential_cache()
                return {"saved": True, "has_drive_scope": DRIVE_SCOPE in granted}
            except Problem:
                raise
            except Exception as exc:
                raise Problem(
                    401,
                    "本次授权未完成或授权码已过期，请重新关联。",
                    code="oauth_exchange_failed",
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            finally:
                self.discard()
