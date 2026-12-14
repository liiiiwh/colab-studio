"""Inspect Hugging Face Hub metadata and resolve model targets without executing repository code."""
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

import keyring
import requests

from colab_backend import redact_secrets

try:
    from packaging.specifiers import InvalidSpecifier, SpecifierSet
    from packaging.version import InvalidVersion, Version
except ImportError:  # pragma: no cover - optional fallback
    InvalidSpecifier = ValueError  # type: ignore[assignment]
    SpecifierSet = None  # type: ignore[assignment]
    InvalidVersion = ValueError  # type: ignore[assignment]
    Version = None  # type: ignore[assignment]

ROOT = Path(__file__).resolve().parent
HF_KEY = "local-colab-hf-" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]

DIFFUSERS_TAGS = frozenset({
    "text-to-image",
    "image-to-image",
    "text-to-video",
    "image-to-video",
    "unconditional-image-generation",
})
DIRECT_WEIGHT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.pt$")
CUSTOM_LABEL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$")
GITHUB_REPO_RE = re.compile(r"https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")
_GITHUB_SKIP_OWNERS = frozenset({"sponsors", "features", "topics", "marketplace", "orgs", "settings"})


class HubError(Exception):
    def __init__(self, message, status=422, *, detail=None):
        super().__init__(message)
        self.status = status
        self.detail = detail


def repo_ref(value):
    if not isinstance(value, str) or len(value) > 768:
        raise HubError("请输入 Hugging Face 模型仓库地址。", 400)
    value = value.strip()
    revision = None
    if "://" in value:
        try:
            p = urlsplit(value)
        except ValueError:
            raise HubError("模型仓库地址无效。", 400) from None
        if p.scheme != "https" or p.netloc not in ("huggingface.co", "www.huggingface.co", "hf.co"):
            raise HubError("请输入 https://huggingface.co 的模型仓库首页。", 400)
        value = unquote(p.path.strip("/"))
        if "/tree/" in value:
            value, revision = value.split("/tree/", 1)
            if not revision or len(revision) > 256:
                raise HubError("仓库版本无效。", 400)
        value = value.removesuffix(".git")
    parts = value.split("/")
    if (
        not 1 <= len(parts) <= 2
        or parts[0] in {"spaces", "datasets", "collections", "api", "models"}
        or not all(
            re.fullmatch(r"[\w-][\w.-]{0,95}", p, re.ASCII)
            and ".." not in p
            and "--" not in p
            and not p.endswith((".", "-", ".git"))
            for p in parts
        )
    ):
        raise HubError("需要模型仓库首页，例如 https://huggingface.co/组织/模型 或 组织/模型。", 400)
    return value, revision


def repo_id(value):
    return repo_ref(value)[0]


def hf_token():
    try:
        return keyring.get_password(HF_KEY, "read-token")
    except Exception as exc:
        raise HubError(
            "本机钥匙串不可读，请解锁后重试。",
            503,
            detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
        ) from exc


def get(url, token=None, stream=False, extra_headers=None):
    with requests.Session() as session:
        session.trust_env = True
        for _ in range(6):
            p = urlsplit(url)
            if (
                p.scheme != "https"
                or not (p.hostname == "huggingface.co" or (p.hostname or "").endswith(".hf.co"))
                or p.username
                or p.password
            ):
                raise HubError("Hub 返回了未受支持的下载站点，已停止。")
            headers = dict(extra_headers) if isinstance(extra_headers, dict) else {}
            if token and p.hostname == "huggingface.co":
                headers["Authorization"] = "Bearer " + token
            try:
                r = session.get(url, headers=headers, allow_redirects=False, timeout=(8, 35), stream=stream)
            except requests.RequestException as exc:
                raise HubError(
                    "无法连接 Hugging Face，请检查本机网络或代理设置后重试。",
                    503,
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            if r.is_redirect:
                url = urljoin(url, r.headers["Location"])
                r.close()
                continue
            if r.status_code in (401, 403):
                status = r.status_code
                r.close()
                if url.endswith("/auth-check"):
                    raise HubError(
                        f"Hugging Face 拒绝读取该仓库（HTTP {status}）。请取得访问权并保存只读令牌。",
                        status,
                    )
                if status == 401 and "/api/models/" in url:
                    raise HubError(
                        "仓库地址有误或当前身份无权查看私有仓库。请核对仓库名，受限仓库需在本机保存读取授权。",
                        403,
                    )
                raise HubError(
                    "仓库要求访问权限。请在 Hugging Face 取得该仓库读取权限，然后在面板保存只读令牌。",
                    403,
                )
            if r.status_code == 404:
                r.close()
                raise HubError("该仓库或文件不存在，或当前身份无权查看私有仓库。", 404)
            if not r.ok:
                status = r.status_code
                r.close()
                raise HubError(f"Hugging Face 返回 HTTP {status}，请稍后重新解析。", 502)
            return r
    raise HubError("Hugging Face 下载跳转过多。")


def info_json(url, token):
    with get(url, token, True) as r:
        raw = bytearray()
        for chunk in r.iter_content(65536):
            raw.extend(chunk)
            if len(raw) > 8 * 1024 * 1024:
                raise HubError("仓库元数据超过本机解析上限。")
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise HubError("Hugging Face 返回了无效 JSON 元数据。", 502, detail=str(exc)) from exc


def save_token(value):
    if not isinstance(value, str) or not re.fullmatch("hf_[A-Za-z0-9]{12,256}", value):
        raise HubError("请输入 Hugging Face 的只读或细粒度读取令牌。", 400)
    data = info_json("https://huggingface.co/api/whoami-v2", value)
    access = (data.get("auth") or {}).get("accessToken") or {}
    role = access.get("role")
    fine = access.get("fineGrained") or {}
    perms = list(fine.get("global") or [])
    for item in fine.get("scoped") or []:
        perms.extend(item.get("permissions") or [])
    if role != "read" and not (
        role == "fineGrained"
        and fine
        and (perms or fine.get("canReadGatedRepos"))
        and all(p == "repo.content.read" for p in perms)
    ):
        raise HubError("请改用只读或仅授予所需仓库读取权限的细粒度令牌。")
    try:
        keyring.set_password(HF_KEY, "read-token", value)
    except Exception as exc:
        raise HubError(
            "保存 HF 令牌到钥匙串失败，请解锁钥匙串后重试。",
            503,
            detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
        ) from exc


def _suggest_runner_and_warning(metadata):
    library = str(metadata.get("library_name") or "").lower()
    tag = str(metadata.get("pipeline_tag") or "").lower()
    siblings = [str(item.get("rfilename") or "") for item in (metadata.get("siblings") or []) if isinstance(item, dict)]
    tags = [str(t).lower() for t in (metadata.get("tags") or [])]
    repo_lower = str(metadata.get("id") or "").lower()

    if library == "diffusers" or "model_index.json" in siblings or tag in DIFFUSERS_TAGS:
        return "diffusers", None
    has_pt = any(name.endswith(".pt") for name in siblings)
    if library == "ultralytics" or (
        has_pt and ("yolo" in repo_lower or any("yolo" in t or "ultralytics" in t for t in tags))
    ):
        return "ultralytics", None
    is_non_standard_weight = (
        library in ("diffusion-single-file", "peft", "gguf", "mlx")
        or (
            "config.json" not in siblings
            and not tag
            and any(
                t in ("lora", "comfyui", "diffusion-single-file", "gguf")
                or t.startswith("base_model:adapter:")
                for t in tags
            )
        )
    )
    if is_non_standard_weight:
        return (
            "custom",
            "该仓库为适配器/单文件权重（非标准 transformers/diffusers 完整模型），已切换为 custom 引擎，需在高级设置提供对应加载与推理脚本或改选完整基础模型仓库。",
        )
    return "transformers", None


def inspect_model(value, revision=None):
    repo, ref = repo_ref(value)
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise HubError("固定版本须为 40 位仓库提交哈希。", 400)
    ref = revision or ref
    endpoint = "https://huggingface.co/api/models/" + repo
    if ref:
        endpoint += "/revision/" + quote(ref, safe="")
    token = None
    try:
        metadata = info_json(endpoint, None)
    except HubError as error:
        if error.status not in (403, 404) or not (token := hf_token()):
            raise
        metadata = info_json(endpoint, token)
    repo = repo_id(metadata["id"])
    sha = metadata.get("sha", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise HubError("仓库尚未提供可加载的固定版本。")
    restricted = bool(metadata.get("private") or metadata.get("gated"))
    if restricted:
        with get("https://huggingface.co/api/models/" + repo + "/auth-check", token or hf_token(), True):
            pass
    siblings = [str(item.get("rfilename") or "") for item in (metadata.get("siblings") or []) if isinstance(item, dict)]
    pt_files = [name for name in siblings if name.endswith(".pt")]
    suggested_runner, warning = _suggest_runner_and_warning(metadata)
    return {
        "repo": repo,
        "revision": sha,
        "kind": metadata.get("pipeline_tag") or None,
        "architecture": ", ".join((metadata.get("config") or {}).get("architectures") or []),
        "restricted": restricted,
        "suggested_runner": suggested_runner,
        "warning": warning,
        "source": "huggingface",
        "pt_files": pt_files[:20],
    }


def resolve_model_target(value, runner="auto", revision=None):
    if not isinstance(value, str) or not value.strip() or len(value) > 768:
        raise HubError("请输入 Hugging Face 模型仓库地址或模型权重名。", 400)
    cleaned = value.strip()
    if DIRECT_WEIGHT_RE.fullmatch(cleaned) and runner in ("auto", "ultralytics", "custom"):
        return {
            "repo": cleaned,
            "revision": None,
            "kind": "object-detection",
            "architecture": "YOLO",
            "restricted": False,
            "suggested_runner": "ultralytics" if runner == "auto" else runner,
            "source": "direct",
            "pt_files": [cleaned],
        }
    if runner == "custom" and "://" not in cleaned and "/" not in cleaned and CUSTOM_LABEL_RE.fullmatch(cleaned):
        return {
            "repo": cleaned,
            "revision": None,
            "kind": "custom",
            "architecture": "",
            "restricted": False,
            "suggested_runner": "custom",
            "source": "direct",
            "pt_files": [],
        }
    return inspect_model(cleaned, revision=revision)


def validate_selection(model, body):
    if body.get("revision") and model.get("revision") and body["revision"] != model["revision"]:
        raise HubError("仓库已更新，请刷新后重新提交。", 409)


def _read_bounded_text(url, token, max_bytes):
    with get(url, token, True) as r:
        raw = bytearray()
        for chunk in r.iter_content(16384):
            if not chunk:
                continue
            remaining = max_bytes - len(raw)
            if remaining <= 0:
                break
            raw.extend(chunk[:remaining])
            if len(raw) >= max_bytes:
                break
        return raw.decode("utf-8", errors="replace")


def _extract_github_repo(text):
    if not isinstance(text, str) or not text:
        return None
    for match in GITHUB_REPO_RE.finditer(text):
        owner = match.group(1)
        repo = match.group(2).rstrip(").,;:]'\"")
        if repo.endswith(".git"):
            repo = repo[:-4]
        if not owner or not repo or owner.lower() in _GITHUB_SKIP_OWNERS:
            continue
        return f"{owner}/{repo}"
    return None


def _fetch_github_readme(github_repo, max_bytes=16384):
    url = f"https://raw.githubusercontent.com/{github_repo}/HEAD/README.md"
    with requests.Session() as session:
        session.trust_env = True
        try:
            resp = session.get(url, timeout=(6, 15), stream=True)
        except requests.RequestException as exc:
            return "", f"读取 GitHub 文档失败（{github_repo}）：{redact_secrets(f'{type(exc).__name__}: {exc}')}"
        with resp:
            if not resp.ok:
                return "", f"读取 GitHub 文档失败（{github_repo}）：HTTP {resp.status_code}"
            raw = bytearray()
            for chunk in resp.iter_content(16384):
                if not chunk:
                    continue
                remaining = max_bytes - len(raw)
                if remaining <= 0:
                    break
                raw.extend(chunk[:remaining])
                if len(raw) >= max_bytes:
                    break
            return raw.decode("utf-8", errors="replace"), None


def fetch_repo_docs(value, revision=None, *, max_readme_bytes=32768):
    """Fetch Hugging Face metadata, README, config excerpt, and linked GitHub README for Pi Agent."""
    repo, ref = repo_ref(value)
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision)):
        raise HubError("固定版本须为 40 位仓库提交哈希。", 400)
    ref = revision or ref
    endpoint = "https://huggingface.co/api/models/" + repo
    if ref:
        endpoint += "/revision/" + quote(ref, safe="")
    token = None
    try:
        metadata = info_json(endpoint, None)
    except HubError as error:
        if error.status not in (403, 404) or not (token := hf_token()):
            raise
        metadata = info_json(endpoint, token)

    repo = repo_id(metadata["id"])
    sha = metadata.get("sha") or ref or "main"
    siblings = [str(item.get("rfilename") or "") for item in (metadata.get("siblings") or []) if isinstance(item, dict)]
    # Prioritize configs, weights, and scripts over media samples so important files aren't truncated.
    prioritized_siblings = sorted(
        siblings,
        key=lambda n: (
            1 if n.lower().startswith(("samples/", "assets/", "images/", "examples/")) else 0,
            n,
        ),
    )
    suggested_runner, runner_warning = _suggest_runner_and_warning(metadata)
    warnings = []

    readme = ""
    readme_name = next((name for name in siblings if name.lower() == "readme.md"), "README.md")
    try:
        readme = _read_bounded_text(
            f"https://huggingface.co/{repo}/raw/{quote(sha, safe='')}/{quote(readme_name, safe='/')}",
            token,
            max_readme_bytes,
        )
    except HubError as exc:
        if exc.status != 404:
            warnings.append(f"读取 HF README 失败：{redact_secrets(str(exc))}")

    config_excerpt = None
    cfg_name = next((name for name in ("model_index.json", "config.json") if name in siblings), None)
    if cfg_name:
        try:
            config_excerpt = _read_bounded_text(
                f"https://huggingface.co/{repo}/raw/{quote(sha, safe='')}/{quote(cfg_name, safe='/')}",
                token,
                8192,
            )
        except HubError as exc:
            warnings.append(f"读取 {cfg_name} 失败：{redact_secrets(str(exc))}")

    github_repo = _extract_github_repo(readme)
    github_readme = ""
    if github_repo:
        github_readme, gh_warn = _fetch_github_readme(github_repo)
        if gh_warn:
            warnings.append(gh_warn)

    return {
        "repo": repo,
        "revision": sha if re.fullmatch(r"[0-9a-f]{40}", str(sha)) else None,
        "gated": bool(metadata.get("gated")),
        "private": bool(metadata.get("private")),
        "kind": metadata.get("pipeline_tag") or None,
        "architecture": ", ".join((metadata.get("config") or {}).get("architectures") or []),
        "library_name": metadata.get("library_name") or None,
        "tags": [str(t) for t in (metadata.get("tags") or [])[:40]],
        "siblings": prioritized_siblings[:120],
        "total_siblings": len(siblings),
        "suggested_runner": suggested_runner,
        "warning": runner_warning,
        "readme": readme,
        "config_excerpt": config_excerpt,
        "github_repo": github_repo,
        "github_readme": github_readme,
        "warnings": warnings,
    }


def search_models(query, *, pipeline_tag=None, sort="downloads", limit=10):
    """Search Hugging Face Hub models ranked by downloads/likes/trendingScore."""
    if not isinstance(query, str) or not query.strip():
        raise HubError("请输入模型搜索关键词。", 400)
    allowed_sorts = ("downloads", "likes", "trendingScore", "lastModified")
    sort_key = sort if sort in allowed_sorts else "downloads"
    capped = max(1, min(int(limit or 10), 20))
    params = [
        f"search={quote(query.strip(), safe='')}",
        f"sort={quote(sort_key, safe='')}",
        "direction=-1",
        f"limit={capped}",
    ]
    if isinstance(pipeline_tag, str) and pipeline_tag.strip():
        params.append(f"pipeline_tag={quote(pipeline_tag.strip(), safe='')}")
    url = "https://huggingface.co/api/models?" + "&".join(params)
    token = None
    try:
        raw = info_json(url, None)
    except HubError as exc:
        if exc.status not in (401, 403) or not (token := hf_token()):
            raise
        raw = info_json(url, token)
    if not isinstance(raw, list):
        return []
    results = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        results.append({
            "repo": str(item["id"]),
            "downloads": int(item.get("downloads") or 0),
            "likes": int(item.get("likes") or 0),
            "pipeline_tag": item.get("pipeline_tag"),
            "library_name": item.get("library_name"),
            "tags": [str(t) for t in (item.get("tags") or [])[:12]],
            "gated": bool(item.get("gated")),
            "private": bool(item.get("private")),
            "last_modified": item.get("lastModified"),
        })
    return results


_DEFAULT_SCALE_SUFFIXES: tuple[str, ...] = (
    ".weight_scale",
    ".scaled_fp8_weight_scale",
    ".scale_weight",
    ".weight_scale_2",
    ".input_scale",
    ".scale",
)
_DEFAULT_STRIP_PREFIXES: tuple[str, ...] = (
    "model.diffusion_model.",
    "diffusion_model.",
    "model.",
    "module.",
)
_BLOCK_INDEX_RE = re.compile(r"\.([1-9][0-9]*)\.")
_BLOCK0_RE = re.compile(r"(?:^|\.)0\.")
_PIP_SPEC_PARSE_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]{0,127})(?:\[[^\]]+\])?\s*(.*)$")
_PYPI_CACHE: dict[str, tuple[float, dict]] = {}
_PYPI_CACHE_TTL = 600.0


def _validate_repo_file_path(file_path: str) -> str:
    if not isinstance(file_path, str) or not file_path.strip() or len(file_path) > 512:
        raise HubError("请提供有效的仓库内文件路径。", 400)
    cleaned = file_path.strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if (
        not cleaned
        or cleaned.startswith("/")
        or "\\" in cleaned
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in cleaned)
    ):
        raise HubError("仓库内文件路径无效。", 400)
    parts = cleaned.split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise HubError("仓库内文件路径不能包含相对跳转段。", 400)
    return cleaned


def _range_read(url: str, start: int, count: int, token: str | None = None) -> bytes:
    end = start + count - 1
    with get(url, token=token, stream=True, extra_headers={"Range": f"bytes={start}-{end}"}) as r:
        buf = bytearray()
        for chunk in r.iter_content(65536):
            if not chunk:
                continue
            remaining = count - len(buf)
            if remaining <= 0:
                break
            buf.extend(chunk[:remaining])
            if len(buf) >= count:
                break
        return bytes(buf)


def _read_safetensors_header(
    repo: str,
    file_path: str,
    ref: str = "main",
    *,
    max_header_bytes: int = 32 * 1024 * 1024,
) -> tuple[dict, int]:
    url = f"https://huggingface.co/{repo}/resolve/{quote(ref, safe='')}/{quote(file_path, safe='/')}"
    token = None
    try:
        head = _range_read(url, 0, 8, token=None)
    except HubError as exc:
        if exc.status not in (401, 403) or not (token := hf_token()):
            raise
        head = _range_read(url, 0, 8, token=token)
    if len(head) < 8:
        raise HubError(f"无法读取 safetensors 文件头：{file_path}", 502)
    header_len = int.from_bytes(head, "little")
    if header_len <= 1 or header_len > max_header_bytes:
        raise HubError(f"safetensors 文件头长度异常（{header_len} 字节）：{file_path}", 502)
    raw = _range_read(url, 8, header_len, token=token)
    if len(raw) < header_len:
        raise HubError(f"safetensors 文件头读取不完整：{file_path}", 502)
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise HubError(f"safetensors 文件头 JSON 解析失败：{file_path}", 502, detail=str(exc)) from exc
    if not isinstance(parsed, dict):
        raise HubError(f"safetensors 文件头格式无效：{file_path}", 502)
    return parsed, header_len


def _read_bounded_bytes(url: str, max_bytes: int) -> tuple[bytes, bool]:
    token = None
    for attempt in range(2):
        try:
            with get(url, token=token, stream=True) as r:
                buf = bytearray()
                truncated = False
                for chunk in r.iter_content(16384):
                    if not chunk:
                        continue
                    if len(buf) + len(chunk) > max_bytes:
                        buf.extend(chunk[: max_bytes - len(buf)])
                        truncated = True
                        break
                    buf.extend(chunk)
                return bytes(buf), truncated
        except HubError as exc:
            if attempt == 0 and exc.status in (401, 403) and (token := hf_token()):
                continue
            raise
    raise HubError("无法读取仓库文件。", 502)


def _summarize_tensor_map(
    tensor_map: dict,
    *,
    key_prefix: str | None = None,
    limit: int = 80,
    has_shapes: bool = False,
) -> dict:
    capped = max(1, min(int(limit or 80), 200))
    keys = sorted(k for k in tensor_map if k != "__metadata__")
    dtypes: dict[str, int] = {}
    top_prefixes: dict[str, int] = {}
    found_scale_suffixes: set[str] = set()
    non_block_keys: list[str] = []
    block0_keys: list[str] = []

    for k in keys:
        if has_shapes and isinstance(tensor_map.get(k), dict):
            dt = str(tensor_map[k].get("dtype") or "unknown")
            dtypes[dt] = dtypes.get(dt, 0) + 1
        top = k.split(".", 1)[0]
        top_prefixes[top] = top_prefixes.get(top, 0) + 1
        for suf in _DEFAULT_SCALE_SUFFIXES:
            if k.endswith(suf):
                found_scale_suffixes.add(suf)
                break
        if _BLOCK0_RE.search(k):
            block0_keys.append(k)
        elif not _BLOCK_INDEX_RE.search(k):
            non_block_keys.append(k)

    top_sorted = dict(sorted(top_prefixes.items())[:50])
    out: dict = {
        "total_tensors": len(keys),
        "top_prefixes": top_sorted,
        "scale_suffixes": sorted(found_scale_suffixes),
        "sample_non_block_keys": non_block_keys[:capped],
        "sample_block0_keys": block0_keys[:capped],
    }
    if has_shapes:
        out["dtypes"] = dtypes
    if isinstance(key_prefix, str) and key_prefix.strip():
        pref = key_prefix.strip()
        matched = [k for k in keys if k.startswith(pref) or pref in k]
        if has_shapes:
            out["prefix_matches"] = [
                {
                    "key": k,
                    "dtype": tensor_map[k].get("dtype") if isinstance(tensor_map.get(k), dict) else None,
                    "shape": tensor_map[k].get("shape") if isinstance(tensor_map.get(k), dict) else None,
                }
                for k in matched[:capped]
            ]
        else:
            out["prefix_matches"] = matched[:capped]
        out["prefix_match_count"] = len(matched)
    return out


def inspect_repo_file(
    value: str,
    file_path: str,
    revision: str | None = None,
    *,
    key_prefix: str | None = None,
    limit: int = 80,
) -> dict:
    """Inspect a file inside a Hugging Face repo (safetensors header, weight index JSON, or bounded text)."""
    repo, ref = repo_ref(value)
    if revision is not None and (not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}|[A-Za-z0-9._/-]{1,128}", revision)):
        raise HubError("仓库版本无效。", 400)
    resolved_ref = revision or ref or "main"
    clean_path = _validate_repo_file_path(file_path)
    lower = clean_path.lower()

    if lower.endswith(".safetensors"):
        header, header_bytes = _read_safetensors_header(repo, clean_path, resolved_ref)
        meta = header.get("__metadata__") if isinstance(header.get("__metadata__"), dict) else {}
        meta_excerpt = {}
        for mk, mv in list(meta.items())[:20]:
            sv = str(mv)
            meta_excerpt[str(mk)] = sv[:300] + ("...[truncated]" if len(sv) > 300 else "")
        summary = _summarize_tensor_map(header, key_prefix=key_prefix, limit=limit, has_shapes=True)
        return {
            "kind": "safetensors_header",
            "repo": repo,
            "revision": resolved_ref,
            "path": clean_path,
            "header_bytes": header_bytes,
            "metadata_keys": sorted(str(k) for k in meta.keys()),
            "metadata_excerpt": meta_excerpt,
            **summary,
        }

    if lower.endswith(".safetensors.index.json"):
        url = f"https://huggingface.co/{repo}/raw/{quote(resolved_ref, safe='')}/{quote(clean_path, safe='/')}"
        raw, truncated = _read_bounded_bytes(url, 16 * 1024 * 1024)
        if truncated:
            raise HubError(f"权重索引文件超过 16 MiB 上限：{clean_path}", 502)
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise HubError(f"权重索引 JSON 解析失败：{clean_path}", 502, detail=str(exc)) from exc
        weight_map = parsed.get("weight_map") if isinstance(parsed, dict) and isinstance(parsed.get("weight_map"), dict) else {}
        shards = sorted({str(v) for v in weight_map.values()})
        summary = _summarize_tensor_map(weight_map, key_prefix=key_prefix, limit=limit, has_shapes=False)
        return {
            "kind": "weight_index",
            "repo": repo,
            "revision": resolved_ref,
            "path": clean_path,
            "shard_count": len(shards),
            "shards_sample": shards[:20],
            **summary,
        }

    url = f"https://huggingface.co/{repo}/raw/{quote(resolved_ref, safe='')}/{quote(clean_path, safe='/')}"
    raw, truncated = _read_bounded_bytes(url, 48 * 1024)
    if b"\x00" in raw[:4096]:
        raise HubError(
            f"文件 {clean_path} 为二进制文件；目前仅支持文本/JSON/代码文件与 .safetensors 权重头检查。",
            400,
        )
    content = redact_secrets(raw.decode("utf-8", errors="replace"))
    return {
        "kind": "text",
        "repo": repo,
        "revision": resolved_ref,
        "path": clean_path,
        "content": content,
        "truncated": truncated,
    }


def _load_weight_map_for_compare(repo: str, file_path: str, revision: str | None) -> tuple[dict[str, dict | None], str]:
    resolved_repo, ref = repo_ref(repo)
    resolved_ref = revision or ref or "main"
    clean_path = _validate_repo_file_path(file_path)
    lower = clean_path.lower()
    if lower.endswith(".safetensors"):
        header, _ = _read_safetensors_header(resolved_repo, clean_path, resolved_ref)
        out = {
            k: (v if isinstance(v, dict) else None)
            for k, v in header.items()
            if k != "__metadata__"
        }
        return out, f"{resolved_repo}/{clean_path}"
    if lower.endswith(".safetensors.index.json"):
        url = f"https://huggingface.co/{resolved_repo}/raw/{quote(resolved_ref, safe='')}/{quote(clean_path, safe='/')}"
        raw, truncated = _read_bounded_bytes(url, 16 * 1024 * 1024)
        if truncated:
            raise HubError(f"权重索引文件超过 16 MiB 上限：{clean_path}", 502)
        parsed = json.loads(raw.decode("utf-8"))
        wm = parsed.get("weight_map") if isinstance(parsed, dict) and isinstance(parsed.get("weight_map"), dict) else {}
        return {str(k): None for k in wm.keys()}, f"{resolved_repo}/{clean_path}"
    raise HubError("compare_weight_keys 仅支持 .safetensors 或 .safetensors.index.json 文件。", 400)


def _apply_rename_rules(key: str, strip_prefixes: tuple[str, ...], rename_rules: list[dict]) -> str:
    cur = key
    for pref in strip_prefixes:
        if pref and cur.startswith(pref):
            cur = cur[len(pref):]
            break
    for rule in rename_rules:
        if not isinstance(rule, dict):
            continue
        src = str(rule.get("from") or "")
        dst = str(rule.get("to") if rule.get("to") is not None else "")
        if not src:
            continue
        mode = str(rule.get("mode") or "replace").lower()
        if mode == "prefix":
            if cur.startswith(src):
                cur = dst + cur[len(src):]
        elif mode == "suffix":
            if cur.endswith(src):
                cur = cur[: -len(src)] + dst
        elif mode == "regex":
            try:
                cur = re.sub(src, dst, cur)
            except re.error as exc:
                raise HubError(f"重命名正则无效（{src}）：{exc}", 400) from exc
        else:
            cur = cur.replace(src, dst)
    return cur


def compare_weight_keys(
    source_repo: str,
    source_path: str,
    target_repo: str,
    target_path: str,
    *,
    source_revision: str | None = None,
    target_revision: str | None = None,
    rename_rules: list[dict] | None = None,
    strip_prefixes: list[str] | None = None,
    scale_suffixes: list[str] | None = None,
    limit: int = 30,
) -> dict:
    """Compare source checkpoint tensor keys against target Diffusers/Transformers keys with rename rules."""
    capped = max(1, min(int(limit or 30), 100))
    src_raw, src_label = _load_weight_map_for_compare(source_repo, source_path, source_revision)
    tgt_raw, tgt_label = _load_weight_map_for_compare(target_repo, target_path, target_revision)

    prefixes = tuple(strip_prefixes) if isinstance(strip_prefixes, list) else _DEFAULT_STRIP_PREFIXES
    scales_sufs = tuple(scale_suffixes) if isinstance(scale_suffixes, list) else _DEFAULT_SCALE_SUFFIXES
    rules = list(rename_rules) if isinstance(rename_rules, list) else []

    def _split_weights_and_scales(raw_map: dict[str, dict | None], apply_rules: bool):
        weights: dict[str, tuple[str, dict | None]] = {}
        scales: dict[str, str] = {}
        for orig_key, meta in raw_map.items():
            matched_suf = None
            for suf in scales_sufs:
                if suf and orig_key.endswith(suf) and len(orig_key) > len(suf):
                    matched_suf = suf
                    break
            if matched_suf is not None:
                base_key = orig_key[: -len(matched_suf)] + ".weight"
                norm_base = _apply_rename_rules(base_key, prefixes, rules) if apply_rules else base_key
                scales[norm_base] = orig_key
            else:
                norm_key = _apply_rename_rules(orig_key, prefixes, rules) if apply_rules else orig_key
                weights[norm_key] = (orig_key, meta)
        return weights, scales

    src_weights, src_scales = _split_weights_and_scales(src_raw, apply_rules=True)
    tgt_weights, _ = _split_weights_and_scales(tgt_raw, apply_rules=False)

    matched = 0
    with_scale = 0
    missing: list[str] = []
    shape_mismatches: list[dict] = []
    used_src: set[str] = set()

    for expected_key in sorted(tgt_weights.keys()):
        _, tgt_meta = tgt_weights[expected_key]
        hit = src_weights.get(expected_key)
        if hit is None:
            missing.append(expected_key)
            continue
        orig_src_key, src_meta = hit
        matched += 1
        used_src.add(orig_src_key)
        if expected_key in src_scales:
            with_scale += 1
        if (
            isinstance(src_meta, dict)
            and isinstance(tgt_meta, dict)
            and src_meta.get("shape") is not None
            and tgt_meta.get("shape") is not None
            and list(src_meta["shape"]) != list(tgt_meta["shape"])
        ):
            shape_mismatches.append({
                "target_key": expected_key,
                "source_key": orig_src_key,
                "source_shape": src_meta["shape"],
                "target_shape": tgt_meta["shape"],
            })

    unused = sorted(orig for orig, _ in src_weights.values() if orig not in used_src)
    miss_prefixes: dict[str, int] = {}
    for k in missing:
        p = k.split(".", 1)[0]
        miss_prefixes[p] = miss_prefixes.get(p, 0) + 1
    unused_prefixes: dict[str, int] = {}
    for k in unused:
        norm_u = _apply_rename_rules(k, prefixes, [])
        p = norm_u.split(".", 1)[0]
        unused_prefixes[p] = unused_prefixes.get(p, 0) + 1

    return {
        "ok": len(missing) == 0 and len(shape_mismatches) == 0,
        "source": src_label,
        "target": tgt_label,
        "expected_count": len(tgt_weights),
        "matched_count": matched,
        "with_scale_count": with_scale,
        "missing_count": len(missing),
        "unused_count": len(unused),
        "shape_mismatch_count": len(shape_mismatches),
        "missing_top_prefixes": dict(sorted(miss_prefixes.items())[:30]),
        "unused_top_prefixes": dict(sorted(unused_prefixes.items())[:30]),
        "missing_sample": missing[:capped],
        "unused_sample": unused[:capped],
        "shape_mismatches": shape_mismatches[:capped],
    }


def check_pypi_package(spec_str: str) -> dict:
    """Verify a pip requirement string against PyPI metadata (cached in-process)."""
    cleaned = str(spec_str or "").strip()
    if not cleaned:
        return {"spec": cleaned, "name": "", "exists": False, "error": "Empty package spec."}
    if "://" in cleaned or cleaned.startswith(("git+", "hg+", "svn+", "bzr+")):
        return {
            "spec": cleaned,
            "name": cleaned,
            "exists": True,
            "vcs": True,
            "latest_version": None,
            "satisfiable": True,
            "error": None,
        }
    match = _PIP_SPEC_PARSE_RE.match(cleaned)
    if not match:
        return {"spec": cleaned, "name": cleaned, "exists": False, "error": f"Invalid pip spec: {cleaned}"}
    name = match.group(1)
    specifier_str = (match.group(2) or "").strip()
    cache_key = name.lower()

    now = time.time()
    cached = _PYPI_CACHE.get(cache_key)
    data = None
    if cached and (now - cached[0]) < _PYPI_CACHE_TTL:
        data = cached[1]
    else:
        url = f"https://pypi.org/pypi/{quote(name, safe='')}/json"
        try:
            with requests.Session() as session:
                session.trust_env = True
                resp = session.get(url, timeout=(5, 10))
                if resp.status_code == 404:
                    return {
                        "spec": cleaned,
                        "name": name,
                        "exists": False,
                        "latest_version": None,
                        "specifier": specifier_str,
                        "satisfiable": False,
                        "error": f"Package '{name}' not found on PyPI.",
                    }
                if not resp.ok:
                    return {
                        "spec": cleaned,
                        "name": name,
                        "exists": None,
                        "latest_version": None,
                        "specifier": specifier_str,
                        "satisfiable": None,
                        "error": f"PyPI returned HTTP {resp.status_code} for '{name}'.",
                    }
                raw = resp.json()
        except Exception as exc:
            return {
                "spec": cleaned,
                "name": name,
                "exists": None,
                "latest_version": None,
                "specifier": specifier_str,
                "satisfiable": None,
                "error": redact_secrets(f"PyPI lookup failed for '{name}': {type(exc).__name__}: {exc}"),
            }
        info = raw.get("info") if isinstance(raw, dict) else {}
        releases = raw.get("releases") if isinstance(raw, dict) and isinstance(raw.get("releases"), dict) else {}
        active_versions = [
            ver
            for ver, files in releases.items()
            if isinstance(files, list) and files and not all(bool(f.get("yanked")) for f in files if isinstance(f, dict))
        ]
        data = {
            "latest_version": info.get("version") if isinstance(info, dict) else None,
            "versions": active_versions,
        }
        _PYPI_CACHE[cache_key] = (now, data)

    latest = data.get("latest_version")
    satisfiable: bool | None = True
    err = None
    if specifier_str and SpecifierSet is not None and Version is not None:
        try:
            sset = SpecifierSet(specifier_str)
            parsed_vers = []
            for v in data.get("versions") or []:
                try:
                    parsed_vers.append(Version(v))
                except InvalidVersion:
                    continue
            if parsed_vers:
                satisfiable = any(sset.contains(v, prereleases=True) for v in parsed_vers)
                if not satisfiable:
                    err = f"No PyPI release of '{name}' satisfies '{specifier_str}' (latest: {latest})."
        except InvalidSpecifier as exc:
            satisfiable = False
            err = f"Invalid version specifier '{specifier_str}' for '{name}': {exc}"

    return {
        "spec": cleaned,
        "name": name,
        "exists": True,
        "latest_version": latest,
        "specifier": specifier_str,
        "satisfiable": satisfiable,
        "error": err,
    }


def check_repo_access(value: str, revision: str | None = None) -> dict:
    """Lightweight HF repo reachability, gated/auth check, siblings list, and model_index.json lookup."""
    repo, ref = repo_ref(value)
    resolved_ref = revision or ref
    endpoint = "https://huggingface.co/api/models/" + repo
    if resolved_ref:
        endpoint += "/revision/" + quote(resolved_ref, safe="")
    token = None
    try:
        metadata = info_json(endpoint, None)
    except HubError as exc:
        if exc.status in (401, 403, 404) and (token := hf_token()):
            try:
                metadata = info_json(endpoint, token)
            except HubError as exc2:
                return {
                    "repo": repo,
                    "reachable": False,
                    "status": exc2.status,
                    "gated": exc2.status in (401, 403),
                    "private": exc2.status in (401, 403),
                    "auth_ok": False,
                    "siblings": [],
                    "model_index": None,
                    "error": str(exc2),
                }
        else:
            return {
                "repo": repo,
                "reachable": False,
                "status": exc.status,
                "gated": exc.status in (401, 403),
                "private": exc.status in (401, 403),
                "auth_ok": False,
                "siblings": [],
                "model_index": None,
                "error": str(exc),
            }

    resolved_repo = repo_id(metadata["id"])
    sha = metadata.get("sha") or resolved_ref or "main"
    gated = bool(metadata.get("gated"))
    private = bool(metadata.get("private"))
    siblings = [str(item.get("rfilename") or "") for item in (metadata.get("siblings") or []) if isinstance(item, dict)]

    auth_ok = True
    auth_error = None
    if gated or private:
        try:
            with get("https://huggingface.co/api/models/" + resolved_repo + "/auth-check", token or hf_token(), True):
                pass
        except HubError as exc:
            auth_ok = False
            auth_error = str(exc)

    model_index = None
    if "model_index.json" in siblings and auth_ok:
        try:
            raw_idx = _read_bounded_text(
                f"https://huggingface.co/{resolved_repo}/raw/{quote(sha, safe='')}/model_index.json",
                token or (hf_token() if (gated or private) else None),
                16384,
            )
            parsed = json.loads(raw_idx)
            if isinstance(parsed, dict):
                model_index = parsed
        except HubError as exc:
            if exc.status in (401, 403):
                # Some HF repos omit metadata.gated yet return 401/403 on raw file fetches.
                tok = token or hf_token()
                if tok:
                    try:
                        raw_idx = _read_bounded_text(
                            f"https://huggingface.co/{resolved_repo}/raw/{quote(sha, safe='')}/model_index.json",
                            tok,
                            16384,
                        )
                        parsed = json.loads(raw_idx)
                        if isinstance(parsed, dict):
                            model_index = parsed
                    except HubError as exc2:
                        gated = True
                        auth_ok = False
                        auth_error = str(exc2)
                else:
                    gated = True
                    auth_ok = False
                    auth_error = str(exc)
        except Exception:
            model_index = None

    return {
        "repo": resolved_repo,
        "revision": sha,
        "reachable": True,
        "status": 200,
        "gated": gated,
        "private": private,
        "auth_ok": auth_ok,
        "siblings": siblings,
        "model_index": model_index,
        "error": auth_error,
    }


_GH_REPO_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}/[A-Za-z0-9_.-]{1,100}$")
_GH_REF_RE = re.compile(r"^[A-Za-z0-9._/-]{1,128}$")


def _parse_github_repo(value: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 512:
        raise HubError("请提供有效的 GitHub 仓库（如 huggingface/diffusers）。", 400)
    raw = value.strip()
    if "://" in raw:
        extracted = _extract_github_repo(raw)
        if not extracted:
            raise HubError("请提供有效的 https://github.com/owner/repo 地址。", 400)
        raw = extracted
    raw = raw.strip("/")
    if raw.endswith(".git"):
        raw = raw[:-4]
    if not _GH_REPO_ID_RE.fullmatch(raw) or ".." in raw:
        raise HubError("GitHub 仓库名格式无效，应为 owner/repo。", 400)
    return raw


def inspect_github_file(
    repo: str,
    file_path: str = "",
    ref: str | None = None,
    *,
    search: str | None = None,
    start_line: int | None = None,
    end_line: int | None = None,
) -> dict:
    """Inspect a public GitHub directory or source file (supports search and line slicing)."""
    gh_repo = _parse_github_repo(repo)
    resolved_ref = str(ref or "HEAD").strip() or "HEAD"
    if not _GH_REF_RE.fullmatch(resolved_ref) or ".." in resolved_ref:
        raise HubError("GitHub 分支/标签/提交 ref 无效。", 400)

    raw_path = str(file_path or "").strip()
    is_dir_hint = (not raw_path) or raw_path.endswith("/")
    clean_path = ""
    if raw_path.strip("/"):
        clean_path = _validate_repo_file_path(raw_path.strip("/"))

    def _list_dir() -> dict:
        api_url = f"https://api.github.com/repos/{gh_repo}/contents"
        if clean_path:
            api_url += "/" + quote(clean_path, safe="/")
        params = {} if resolved_ref == "HEAD" else {"ref": resolved_ref}
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "colab-studio"}
        with requests.Session() as session:
            session.trust_env = True
            try:
                resp = session.get(api_url, params=params, headers=headers, timeout=(8, 20))
            except requests.RequestException as exc:
                raise HubError(
                    f"无法连接 GitHub（{gh_repo}）：请检查本机网络或代理设置。",
                    503,
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            if resp.status_code == 404:
                raise HubError(f"GitHub 路径不存在：{gh_repo}/{clean_path}", 404)
            if not resp.ok:
                raise HubError(f"GitHub API 返回 HTTP {resp.status_code}（{gh_repo}）。", 502)
            payload = resp.json()
        if isinstance(payload, dict) and payload.get("type") == "file":
            return _read_raw_file()
        if not isinstance(payload, list):
            raise HubError(f"GitHub 返回了意外目录结构：{gh_repo}/{clean_path}", 502)
        entries = []
        q = str(search or "").strip().lower()
        for item in payload:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name") or "")
            if q and q not in name.lower():
                continue
            entries.append({
                "name": name,
                "path": str(item.get("path") or name),
                "type": str(item.get("type") or "file"),
                "size": int(item.get("size") or 0),
            })
        entries.sort(key=lambda e: (0 if e["type"] == "dir" else 1, e["name"]))
        return {
            "kind": "directory",
            "repo": gh_repo,
            "ref": resolved_ref,
            "path": clean_path,
            "total_entries": len(entries),
            "entries": entries[:150],
        }

    def _read_raw_file() -> dict:
        raw_url = f"https://raw.githubusercontent.com/{gh_repo}/{quote(resolved_ref, safe='/')}/{quote(clean_path, safe='/')}"
        with requests.Session() as session:
            session.trust_env = True
            try:
                resp = session.get(raw_url, timeout=(8, 25), stream=True)
            except requests.RequestException as exc:
                raise HubError(
                    f"无法读取 GitHub 文件（{gh_repo}/{clean_path}）：请检查网络或代理。",
                    503,
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            with resp:
                if resp.status_code == 404:
                    return _list_dir()
                if not resp.ok:
                    raise HubError(f"GitHub 返回 HTTP {resp.status_code}（{gh_repo}/{clean_path}）。", 502)
                buf = bytearray()
                max_read = 512 * 1024
                file_truncated = False
                for chunk in resp.iter_content(16384):
                    if not chunk:
                        continue
                    if len(buf) + len(chunk) > max_read:
                        buf.extend(chunk[: max_read - len(buf)])
                        file_truncated = True
                        break
                    buf.extend(chunk)
        raw_bytes = bytes(buf)
        if b"\x00" in raw_bytes[:4096]:
            raise HubError(f"GitHub 文件为二进制格式，无法作为文本检查：{clean_path}", 400)
        text = redact_secrets(raw_bytes.decode("utf-8", errors="replace"))
        lines = text.splitlines()
        total_lines = len(lines)
        max_out_chars = 32768

        if isinstance(search, str) and search.strip():
            needle = search.strip().lower()
            matched_indices = [i for i, ln in enumerate(lines) if needle in ln.lower()]
            blocks = []
            seen_lines: set[int] = set()
            for idx in matched_indices[:30]:
                lo = max(0, idx - 3)
                hi = min(total_lines, idx + 4)
                chunk_lines = []
                for j in range(lo, hi):
                    if j in seen_lines:
                        continue
                    seen_lines.add(j)
                    chunk_lines.append(f"L{j + 1}: {lines[j]}")
                if chunk_lines:
                    blocks.append("\n".join(chunk_lines))
            out_text = "\n---\n".join(blocks)
            truncated = len(out_text) > max_out_chars or len(matched_indices) > 30 or file_truncated
            return {
                "kind": "file_search",
                "repo": gh_repo,
                "ref": resolved_ref,
                "path": clean_path,
                "search": search.strip(),
                "total_lines": total_lines,
                "match_count": len(matched_indices),
                "content": out_text[:max_out_chars],
                "truncated": truncated,
            }

        if start_line is not None or end_line is not None:
            s_ln = max(1, int(start_line or 1))
            e_ln = min(total_lines, int(end_line or (s_ln + 199)))
            if e_ln < s_ln:
                e_ln = s_ln
            numbered = [f"L{i}: {lines[i - 1]}" for i in range(s_ln, e_ln + 1)]
            out_text = "\n".join(numbered)
            truncated = len(out_text) > max_out_chars or file_truncated
            return {
                "kind": "file",
                "repo": gh_repo,
                "ref": resolved_ref,
                "path": clean_path,
                "start_line": s_ln,
                "end_line": e_ln,
                "total_lines": total_lines,
                "content": out_text[:max_out_chars],
                "truncated": truncated,
            }

        truncated = len(text) > max_out_chars or file_truncated
        return {
            "kind": "file",
            "repo": gh_repo,
            "ref": resolved_ref,
            "path": clean_path,
            "total_lines": total_lines,
            "content": text[:max_out_chars],
            "truncated": truncated,
        }

    if is_dir_hint:
        return _list_dir()
    return _read_raw_file()
