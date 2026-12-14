"""Inspect Hugging Face Hub metadata and resolve model targets without executing repository code."""
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

import keyring
import requests

from colab_backend import redact_secrets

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


def get(url, token=None, stream=False):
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
            headers = {"Authorization": "Bearer " + token} if token and p.hostname == "huggingface.co" else {}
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
        "kind": metadata.get("pipeline_tag") or None,
        "architecture": ", ".join((metadata.get("config") or {}).get("architectures") or []),
        "library_name": metadata.get("library_name") or None,
        "tags": [str(t) for t in (metadata.get("tags") or [])[:40]],
        "siblings": siblings[:80],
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
