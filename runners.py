"""Pluggable remote runner definitions and bounded Colab kernel script builders.

Pure Python standard library only; no imports from sibling local-inference modules.
"""

from __future__ import annotations

import hashlib
import json
import posixpath
import re
import textwrap

SUPPORTED_RUNNERS: tuple[str, ...] = (
    "transformers",
    "sglang",
    "ultralytics",
    "diffusers",
    "custom",
)
VALID_RUNNER_INPUTS: tuple[str, ...] = ("auto",) + SUPPORTED_RUNNERS
DEFAULT_DRIVE_CACHE_DIR: str = "/content/drive/MyDrive/colab-inference-cache"

_DRIVE_ROOT = "/content/drive/MyDrive"
_FORBIDDEN_PATH_CHARS = frozenset("'\"`\\;&|$<>")
_MAX_EXTRA_PACKAGES = 20
_MAX_CUSTOM_CODE_BYTES = 128 * 1024
_FLAG_KEY_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{0,127}$")
_RESERVED_SGLANG_FLAGS = frozenset({"--host", "--port", "--model-path"})
_PIP_SPEC_RE = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9._-]{0,127})"
    r"(?:\[[A-Za-z0-9._-]+(?:,[A-Za-z0-9._-]+)*\])?"
    r"(?:(?:===|==|!=|<=|>=|~=|<(?!<)|>(?!>))[0-9][A-Za-z0-9._*+-]*"
    r"(?:,(?:===|==|!=|<=|>=|~=|<(?!<)|>(?!>))[0-9][A-Za-z0-9._*+-]*)*)?$"
)
_GUESS_KIND_SNIPPET = """\
    def _guess_kind(mime):
        if not isinstance(mime, str):
            return "file"
        if mime.startswith("image/"):
            return "image"
        if mime.startswith("video/"):
            return "video"
        if mime.startswith("audio/"):
            return "audio"
        return "file\""""


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def resolve_runner(
    requested: str,
    selection: dict,
    has_custom_code: bool = False,
) -> str:
    """Resolve the concrete runner name from user input and model selection metadata."""
    if not isinstance(requested, str) or requested not in VALID_RUNNER_INPUTS:
        allowed = ", ".join(VALID_RUNNER_INPUTS)
        raise ValueError(f"Unsupported runner {requested!r}; expected one of: {allowed}.")
    if requested != "auto":
        return requested
    if has_custom_code:
        return "custom"
    suggested = selection.get("suggested_runner") if isinstance(selection, dict) else None
    if isinstance(suggested, str) and suggested in SUPPORTED_RUNNERS:
        return suggested
    return "transformers"


def validate_drive_cache_dir(path: str | None) -> str:
    """Validate and normalize a Google Drive cache directory under /content/drive/MyDrive."""
    if path is None:
        return DEFAULT_DRIVE_CACHE_DIR
    if not isinstance(path, str):
        raise ValueError("drive_cache_dir must be a string path under /content/drive/MyDrive.")
    if _has_control_chars(path):
        raise ValueError("drive_cache_dir must not contain control characters or newlines.")
    stripped = path.strip()
    if not stripped:
        return DEFAULT_DRIVE_CACHE_DIR
    if len(stripped) > 512:
        raise ValueError("drive_cache_dir exceeds maximum length of 512 characters.")
    if any(ch in _FORBIDDEN_PATH_CHARS for ch in stripped):
        raise ValueError("drive_cache_dir contains disallowed quotes, backslashes, or shell characters.")
    if not stripped.startswith("/") or stripped.startswith("//"):
        raise ValueError("drive_cache_dir must be an absolute path under /content/drive/MyDrive.")
    normalized = posixpath.normpath(stripped)
    if normalized != _DRIVE_ROOT and not normalized.startswith(_DRIVE_ROOT + "/"):
        raise ValueError(f"drive_cache_dir must reside inside {_DRIVE_ROOT}.")
    return normalized


def drive_cache_subdirs(drive_cache_dir: str) -> dict[str, str]:
    """Return the unified Drive cache directory layout for a validated root."""
    root = validate_drive_cache_dir(drive_cache_dir)
    return {
        "root": root,
        "hf": f"{root}/hf",
        "wheels": f"{root}/wheels",
        "ultralytics": f"{root}/ultralytics",
        "torch": f"{root}/torch",
        "notebooks": f"{root}/notebooks",
        "outputs": f"{root}/outputs",
        "datasets": f"{root}/datasets",
    }


def drive_folder_segments(drive_cache_dir: str) -> list[str]:
    """Return the relative Google Drive folder segments for a validated drive_cache_dir."""
    root = validate_drive_cache_dir(drive_cache_dir)
    rel = root.removeprefix(_DRIVE_ROOT).strip("/")
    if not rel:
        return ["colab-inference-cache"]
    return [seg for seg in rel.split("/") if seg]


def local_drive_cache_subdirs(drive_cache_dir: str) -> dict[str, str]:
    """Return the fast local NVMe cache layout on Colab for direct Drive API v3 syncing."""
    root = validate_drive_cache_dir(drive_cache_dir)
    slug = hashlib.sha256(root.encode("utf-8")).hexdigest()[:10]
    local_root = f"/tmp/colab-drive-cache-{slug}"
    return {
        "root": local_root,
        "hf": f"{local_root}/hf",
        "wheels": f"{local_root}/wheels",
        "ultralytics": f"{local_root}/ultralytics",
        "torch": f"{local_root}/torch",
        "notebooks": f"{local_root}/notebooks",
        "outputs": f"{local_root}/outputs",
        "datasets": f"{local_root}/datasets",
    }


def validate_extra_packages(packages: list[str] | None) -> list[str]:
    """Validate optional extra pip requirement specs against injection and size bounds."""
    if packages is None:
        return []
    if not isinstance(packages, (list, tuple)):
        raise ValueError("extra_packages must be a list of pip requirement strings.")
    if len(packages) > 100:
        raise ValueError("extra_packages list is too large.")
    cleaned: list[str] = []
    for raw in packages:
        if not isinstance(raw, str):
            raise ValueError("Each entry in extra_packages must be a string.")
        if _has_control_chars(raw):
            raise ValueError(f"Invalid control character in package spec {raw!r}.")
        spec = raw.strip()
        if not spec:
            continue
        if len(spec) > 200 or spec.startswith("-") or not _PIP_SPEC_RE.fullmatch(spec):
            raise ValueError(f"Invalid or unsafe pip requirement spec: {spec!r}.")
        cleaned.append(spec)
    if len(cleaned) > _MAX_EXTRA_PACKAGES:
        raise ValueError(f"extra_packages supports at most {_MAX_EXTRA_PACKAGES} entries.")
    return cleaned


def _validate_concrete_runner(runner: str) -> str:
    if not isinstance(runner, str) or runner not in SUPPORTED_RUNNERS:
        allowed = ", ".join(SUPPORTED_RUNNERS)
        raise ValueError(f"Runner must be a concrete runner ({allowed}), got {runner!r}.")
    return runner


def _validate_custom_code(code: str | None, field_name: str) -> str:
    if code is None:
        return ""
    if not isinstance(code, str):
        raise ValueError(f"{field_name} must be a string.")
    if len(code.encode("utf-8")) > _MAX_CUSTOM_CODE_BYTES:
        raise ValueError(f"{field_name} exceeds maximum size of {_MAX_CUSTOM_CODE_BYTES} bytes.")
    return code


def _sanitize_load_parameters(load_parameters: dict | None) -> dict:
    if load_parameters is None:
        return {}
    if not isinstance(load_parameters, dict):
        raise ValueError("load_parameters must be a dict or None.")
    cleaned: dict = {}
    for key, val in load_parameters.items():
        if not isinstance(key, str):
            raise ValueError("load_parameters keys must be strings.")
        if key == "token":
            continue
        if key == "model_kwargs" and isinstance(val, dict):
            cleaned[key] = {mk: mv for mk, mv in val.items() if mk != "token"}
        else:
            cleaned[key] = val
    try:
        json.dumps(cleaned, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"load_parameters must be JSON-serializable: {exc}") from None
    return cleaned


def _sglang_cli_args(load_opts: dict) -> list[str]:
    args: list[str] = []
    for key, val in load_opts.items():
        if key == "extra_args":
            if val is None:
                continue
            if not isinstance(val, list) or not all(isinstance(item, str) for item in val):
                raise ValueError("sglang load_parameters['extra_args'] must be a list of strings.")
            if val and not val[0].startswith("-"):
                raise ValueError("sglang extra_args must start with a CLI flag (e.g. '--quantization').")
            for item in val:
                if not item or _has_control_chars(item):
                    raise ValueError(f"Unsafe sglang extra_args entry: {item!r}.")
                flag_head = item.split("=", 1)[0]
                if flag_head in _RESERVED_SGLANG_FLAGS:
                    raise ValueError(f"Reserved sglang flag cannot be overridden: {flag_head!r}.")
                args.append(item)
            continue
        if not _FLAG_KEY_RE.fullmatch(key):
            raise ValueError(f"Invalid sglang load_parameters flag name: {key!r}.")
        flag = "--" + key.replace("_", "-")
        if flag in _RESERVED_SGLANG_FLAGS:
            raise ValueError(f"Reserved sglang flag cannot be overridden: {flag!r}.")
        if val is None or val is False:
            continue
        if val is True:
            args.append(flag)
        elif isinstance(val, list):
            for item in val:
                item_str = json.dumps(item, ensure_ascii=False) if isinstance(item, (dict, list)) else str(item)
                if _has_control_chars(item_str):
                    raise ValueError(f"Unsafe control character in sglang flag {flag} value.")
                args.extend([flag, item_str])
        elif isinstance(val, dict):
            val_str = json.dumps(val, ensure_ascii=False)
            if _has_control_chars(val_str):
                raise ValueError(f"Unsafe control character in sglang flag {flag} value.")
            args.extend([flag, val_str])
        else:
            val_str = str(val)
            if _has_control_chars(val_str):
                raise ValueError(f"Unsafe control character in sglang flag {flag} value.")
            args.extend([flag, val_str])
    return args


def _required_runner_packages(runner: str, selection: dict) -> list[tuple[str, str]]:
    if runner == "transformers":
        return [
            ("transformers", "transformers"),
            ("accelerate", "accelerate"),
            ("sentencepiece", "sentencepiece"),
        ]
    if runner == "sglang":
        return [("sglang", "sglang[all]")]
    if runner == "ultralytics":
        pkgs = [("ultralytics", "ultralytics")]
        if selection.get("source") == "huggingface":
            pkgs.append(("huggingface_hub", "huggingface-hub"))
        return pkgs
    if runner == "diffusers":
        pkgs = [
            ("diffusers", "diffusers"),
            ("accelerate", "accelerate"),
            ("safetensors", "safetensors"),
        ]
        kind = str(selection.get("kind") or "").lower()
        if "video" in kind:
            pkgs.extend([("imageio", "imageio"), ("imageio_ffmpeg", "imageio-ffmpeg")])
        return pkgs
    return []


def _uses_hf_download(runner: str, selection: dict) -> bool:
    if runner in ("transformers", "sglang", "diffusers"):
        return True
    return runner == "ultralytics" and selection.get("source") == "huggingface"


def _transformers_load_body() -> str:
    return textwrap.dedent(
        """\
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Allocated runtime has no available GPU")
        gpu_name = torch.cuda.get_device_name(0)

        import transformers
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from transformers.pipelines import SUPPORTED_TASKS

        task = selection_kind or None
        token_arg = hf_token if hf_token else False
        cache_kw = {"cache_dir": cache_dirs["hf"]} if cache_dirs else {}
        rev_kw = {"revision": revision} if revision else {}

        if not task:
            config = AutoConfig.from_pretrained(
                model_name,
                token=token_arg,
                trust_remote_code=trust_remote_code,
                **rev_kw,
                **cache_kw,
            )
            architectures = set(getattr(config, "architectures", None) or [])
            matches = set()
            for tag, desc in SUPPORTED_TASKS.items():
                for factory in desc.get("pt", ()):
                    mapping = getattr(getattr(factory, "_model_mapping", None), "_model_mapping", {}) or {}
                    names = mapping.get(getattr(config, "model_type", None), ())
                    if isinstance(names, str):
                        names = (names,)
                    if architectures.intersection(names or ()):
                        matches.add(tag)
            if len(matches) == 1:
                task = matches.pop()

        pipe_kw = {
            "model": model_name,
            "trust_remote_code": trust_remote_code,
            "device_map": "auto",
            "torch_dtype": "auto",
        }
        if task:
            pipe_kw["task"] = task
        if revision:
            pipe_kw["revision"] = revision
        default_model_kwargs = {"cache_dir": cache_dirs["hf"]} if cache_dirs else {}
        if default_model_kwargs:
            pipe_kw["model_kwargs"] = dict(default_model_kwargs)
        for lk, lv in load_parameters.items():
            if lk == "token":
                continue
            if lk == "model_kwargs" and isinstance(lv, dict):
                merged_mk = dict(default_model_kwargs)
                merged_mk.update({mk: mv for mk, mv in lv.items() if mk != "token"})
                pipe_kw["model_kwargs"] = merged_mk
            else:
                pipe_kw[lk] = lv
        pipe_kw["token"] = token_arg

        try:
            pipe = transformers.pipeline(**pipe_kw)
            resolved_task = getattr(pipe, "task", None) or task or "text-generation"
            new_state = {
                "key": cache_key,
                "runner": "transformers",
                "mode": "pipeline",
                "pipeline": pipe,
                "task": resolved_task,
                "gpu": gpu_name,
                "model_name": model_name,
            }
        except (KeyError, ValueError) as pipe_err:
            print(f"[warn] transformers.pipeline failed ({pipe_err}); falling back to AutoModelForCausalLM")
            try:
                tok = AutoTokenizer.from_pretrained(
                    model_name,
                    token=token_arg,
                    trust_remote_code=trust_remote_code,
                    **rev_kw,
                    **cache_kw,
                )
                mdl_kw = {
                    "trust_remote_code": trust_remote_code,
                    "device_map": "auto",
                    "torch_dtype": "auto",
                    **rev_kw,
                    **cache_kw,
                }
                for lk, lv in load_parameters.items():
                    if lk in ("token", "task", "model"):
                        continue
                    if lk == "model_kwargs" and isinstance(lv, dict):
                        mdl_kw.update({mk: mv for mk, mv in lv.items() if mk != "token"})
                    else:
                        mdl_kw[lk] = lv
                mdl_kw["token"] = token_arg
                mdl = AutoModelForCausalLM.from_pretrained(model_name, **mdl_kw)
            except Exception as fallback_err:
                raise RuntimeError(
                    f"Failed to load model via pipeline ({pipe_err}) and AutoModelForCausalLM ({fallback_err})"
                ) from fallback_err
            resolved_task = task or "text-generation"
            new_state = {
                "key": cache_key,
                "runner": "transformers",
                "mode": "causal_lm",
                "model": mdl,
                "tokenizer": tok,
                "task": resolved_task,
                "gpu": gpu_name,
                "model_name": model_name,
            }
        """
    )


def _sglang_load_body() -> str:
    return textwrap.dedent(
        """\
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Allocated runtime has no available GPU")
        gpu_name = torch.cuda.get_device_name(0)

        cmd = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model_name,
            "--host",
            "127.0.0.1",
            "--port",
            "30000",
        ]
        if trust_remote_code and "--trust-remote-code" not in sglang_extra_cli_args:
            cmd.append("--trust-remote-code")
        if revision and re.fullmatch(r"[0-9a-f]{40}", revision) and "--revision" not in sglang_extra_cli_args:
            cmd.extend(["--revision", revision])
        cmd.extend(sglang_extra_cli_args)

        child_env = os.environ.copy()
        if has_hf_token and hf_token:
            child_env["HF_TOKEN"] = hf_token
        else:
            child_env.pop("HF_TOKEN", None)

        log_fd, log_path = tempfile.mkstemp(prefix="sglang-", suffix=".log")
        log_file = os.fdopen(log_fd, "w+b")

        def _read_log_tail():
            try:
                log_file.flush()
                with open(log_path, "rb") as rf:
                    rf.seek(0, os.SEEK_END)
                    size = rf.tell()
                    rf.seek(max(0, size - 4000))
                    return rf.read().decode("utf-8", errors="replace").strip()
            except Exception:
                return ""

        proc = subprocess.Popen(cmd, env=child_env, stdout=log_file, stderr=log_file)
        globals()["_PANEL_SGLANG_PROC"] = proc

        deadline = time.monotonic() + 480.0
        ready = False
        try:
            while True:
                if proc.poll() is not None:
                    tail = _read_log_tail()
                    raise RuntimeError(
                        f"SGLang server exited unexpectedly (code {proc.returncode}): {tail}"
                    )
                try:
                    with urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=3) as resp:
                        if getattr(resp, "status", 0) == 200:
                            ready = True
                            break
                except Exception:
                    pass
                if time.monotonic() >= deadline:
                    tail = _read_log_tail()
                    raise TimeoutError(f"SGLang server did not become healthy within 480s: {tail}")
                time.sleep(1.0)
        except Exception:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()
                        proc.wait(timeout=5)
            finally:
                globals()["_PANEL_SGLANG_PROC"] = None
                try:
                    log_file.close()
                except Exception:
                    pass
                try:
                    os.remove(log_path)
                except OSError:
                    pass
            raise
        finally:
            if ready:
                try:
                    log_file.close()
                except Exception:
                    pass

        new_state = {
            "key": cache_key,
            "runner": "sglang",
            "url": "http://127.0.0.1:30000",
            "task": selection_kind or "chat",
            "gpu": gpu_name,
            "model_name": model_name,
            "log_path": log_path,
        }
        """
    )


def _ultralytics_load_body() -> str:
    return textwrap.dedent(
        """\
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Allocated runtime has no available GPU")
        gpu_name = torch.cuda.get_device_name(0)

        from ultralytics import YOLO

        token_arg = hf_token if hf_token else False
        if selection_source == "huggingface":
            from huggingface_hub import HfApi, hf_hub_download

            api = HfApi()
            repo_files = api.list_repo_files(
                repo_id=model_name,
                revision=revision or None,
                token=token_arg,
            )
            pt_files = [f for f in repo_files if isinstance(f, str) and f.lower().endswith(".pt")]
            if not pt_files:
                raise RuntimeError(f"No .pt weight file found in Hugging Face repository {model_name!r}")
            chosen = next(
                (f for f in pt_files if os.path.basename(f).lower() == "best.pt"),
                pt_files[0],
            )
            dl_kw = {
                "repo_id": model_name,
                "filename": chosen,
                "token": token_arg,
            }
            if revision:
                dl_kw["revision"] = revision
            if cache_dirs:
                dl_kw["cache_dir"] = cache_dirs["hf"]
            weight_ref = hf_hub_download(**dl_kw)
        else:
            if cache_dirs:
                weight_ref = os.path.join(cache_dirs["ultralytics"], os.path.basename(model_name))
            else:
                weight_ref = model_name

        yolo_kw = {k: v for k, v in load_parameters.items() if k != "token"}
        mdl = YOLO(weight_ref, **yolo_kw)
        if cache_dirs and selection_source != "huggingface":
            local_fallback = os.path.basename(model_name)
            if not os.path.exists(weight_ref) and os.path.isfile(local_fallback):
                shutil.copy2(local_fallback, weight_ref)

        resolved_task = getattr(mdl, "task", None) or selection_kind or "detect"
        new_state = {
            "key": cache_key,
            "runner": "ultralytics",
            "model": mdl,
            "task": resolved_task,
            "gpu": gpu_name,
            "model_name": model_name,
        }
        """
    )


def _diffusers_load_body() -> str:
    return textwrap.dedent(
        """\
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("Allocated runtime has no available GPU")
        gpu_name = torch.cuda.get_device_name(0)

        from diffusers import DiffusionPipeline

        token_arg = hf_token if hf_token else False
        bf16_ok = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        default_dtype = torch.bfloat16 if bf16_ok else torch.float16

        from_pretrained_kw = {
            "torch_dtype": default_dtype,
            "trust_remote_code": trust_remote_code,
        }
        if revision:
            from_pretrained_kw["revision"] = revision
        if cache_dirs:
            from_pretrained_kw["cache_dir"] = cache_dirs["hf"]
        for lk, lv in load_parameters.items():
            if lk != "token":
                from_pretrained_kw[lk] = lv
        from_pretrained_kw["token"] = token_arg

        pipe = DiffusionPipeline.from_pretrained(model_name, **from_pretrained_kw)
        if hasattr(pipe, "to"):
            pipe = pipe.to("cuda")

        new_state = {
            "key": cache_key,
            "runner": "diffusers",
            "pipeline": pipe,
            "task": selection_kind or "text-to-image",
            "gpu": gpu_name,
            "model_name": model_name,
        }
        """
    )


def _custom_load_body() -> str:
    return textwrap.dedent(
        """\
        gpu_name = _detect_gpu_name()
        if gpu_name == "unknown":
            try:
                import torch
                if torch.cuda.is_available():
                    gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                pass

        state = {}
        custom_ns = {
            "MODEL_NAME": model_name,
            "REVISION": revision,
            "HF_TOKEN": hf_token,
            "CACHE_DIR": cache_dirs["hf"] if cache_dirs else None,
            "DRIVE_CACHE_ROOT": cache_dirs["root"] if cache_dirs else None,
            "DRIVE_OUTPUT_DIR": cache_dirs["outputs"] if cache_dirs else None,
            "DRIVE_OUTPUTS_DIR": cache_dirs["outputs"] if cache_dirs else None,
            "DRIVE_NOTEBOOKS_DIR": cache_dirs["notebooks"] if cache_dirs else None,
            "DRIVE_DATASETS_DIR": cache_dirs["datasets"] if cache_dirs else None,
            "PARAMETERS": dict(parameters),
            "LOAD_PARAMETERS": dict(load_parameters),
            "STATE": state,
            "emit_hud": emit_hud,
        }
        try:
            if custom_load_code.strip():
                exec(compile(custom_load_code, "<custom_load>", "exec"), custom_ns)
        finally:
            custom_ns.pop("HF_TOKEN", None)

        new_state = {
            "key": cache_key,
            "runner": "custom",
            "state": state,
            "task": selection_kind or "custom",
            "gpu": gpu_name,
            "model_name": model_name,
            "revision": revision,
        }
        """
    )


def build_load_script(
    runner: str,
    *,
    selection: dict,
    use_drive_cache: bool = False,
    drive_cache_dir: str = DEFAULT_DRIVE_CACHE_DIR,
    trust_remote_code: bool = False,
    extra_packages: list[str] | None = None,
    has_hf_token: bool = False,
    custom_load_code: str = "",
    parameters: dict | None = None,
    load_parameters: dict | None = None,
    locale: str = "en",
) -> str:
    """Build a self-contained remote Colab kernel script for loading a model."""
    runner = _validate_concrete_runner(runner)
    if not isinstance(selection, dict):
        raise ValueError("selection must be a dict.")
    model_name = selection.get("repo") or selection.get("model") or ""
    if runner != "custom" and (not isinstance(model_name, str) or not model_name.strip()):
        raise ValueError("selection must include a non-empty 'repo' string.")
    if not isinstance(model_name, str):
        raise ValueError("selection['repo'] must be a string.")
    model_name = model_name.strip()

    revision = selection.get("revision")
    if revision is not None and not isinstance(revision, str):
        raise ValueError("selection['revision'] must be a string or None.")
    revision = revision.strip() or None if isinstance(revision, str) else None
    selection_kind = selection.get("kind")
    if selection_kind is not None and not isinstance(selection_kind, str):
        raise ValueError("selection['kind'] must be a string or None.")
    selection_source = selection.get("source") or "huggingface"
    if not isinstance(selection_source, str):
        raise ValueError("selection['source'] must be a string.")

    use_drive = bool(use_drive_cache)
    cache_dirs = drive_cache_subdirs(drive_cache_dir) if use_drive else None
    local_cache_dirs = local_drive_cache_subdirs(drive_cache_dir) if use_drive else None
    drive_segments = drive_folder_segments(drive_cache_dir) if use_drive else None
    cache_root = cache_dirs["root"] if cache_dirs else ""
    validated_extras = validate_extra_packages(extra_packages)
    custom_code = _validate_custom_code(custom_load_code, "custom_load_code")
    if parameters is None:
        params: dict = {}
    elif isinstance(parameters, dict):
        params = dict(parameters)
    else:
        raise ValueError("parameters must be a dict or None.")

    load_opts = _sanitize_load_parameters(load_parameters)
    sglang_extra_cli_args = _sglang_cli_args(load_opts) if runner == "sglang" else []

    trust_rc = bool(trust_remote_code)
    use_token = bool(has_hf_token)
    custom_hash = hashlib.sha256(custom_code.encode("utf-8")).hexdigest() if custom_code else ""
    hash_source = {"load_parameters": load_opts, "parameters": params} if (runner == "custom" and params) else load_opts
    load_params_hash = (
        hashlib.sha256(json.dumps(hash_source, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()
        if hash_source
        else ""
    )
    required_pkgs = _required_runner_packages(runner, selection)
    enable_hf_transfer = _uses_hf_download(runner, selection)

    body_builders = {
        "transformers": _transformers_load_body,
        "sglang": _sglang_load_body,
        "ultralytics": _ultralytics_load_body,
        "diffusers": _diffusers_load_body,
        "custom": _custom_load_body,
    }
    runner_body = body_builders[runner]()

    indented_body = textwrap.indent(runner_body.rstrip(), "        ")
    is_zh = str(locale or "en").strip().lower().startswith("zh")
    script = f"""\
def _panel_run_load():
    import gc
    import hashlib
    import importlib
    import importlib.metadata
    import importlib.util
    import json
    import os
    import re
    import shutil
    import subprocess
    import sys
    import tempfile
    import time
    import urllib.request

    _is_zh = {is_zh!r}
    def _l(en, zh):
        return zh if _is_zh else en

    runner = {runner!r}
    model_name = {model_name!r}
    revision = {revision!r}
    selection_kind = {selection_kind!r}
    selection_source = {selection_source!r}
    cache_dirs = {cache_dirs!r}
    local_cache_dirs = {local_cache_dirs!r}
    drive_segments = {drive_segments!r}
    cache_root = {cache_root!r}
    drive_display_root = cache_root
    _raw_drive_auth = globals().pop("_drive_api_auth_json", "")
    _drive_auth_info = None
    if cache_dirs and isinstance(_raw_drive_auth, str) and _raw_drive_auth.strip():
        try:
            _parsed_da = json.loads(_raw_drive_auth)
            if isinstance(_parsed_da, dict) and _parsed_da.get("access_token"):
                _drive_auth_info = _parsed_da
        except Exception:
            _drive_auth_info = None
    _drive_api_mode = bool(cache_dirs and _drive_auth_info and local_cache_dirs)
    if _drive_api_mode:
        cache_dirs = dict(local_cache_dirs)
    trust_remote_code = {trust_rc!r}
    has_hf_token = {use_token!r}
    required_pkgs = {required_pkgs!r}
    extra_packages = {validated_extras!r}
    enable_hf_transfer = {enable_hf_transfer!r}
    custom_load_code = {custom_code!r}
    custom_load_hash = {custom_hash!r}
    parameters = {params!r}
    load_parameters = {load_opts!r}
    load_params_hash = {load_params_hash!r}
    sglang_extra_cli_args = {sglang_extra_cli_args!r}

    cache_key = (
        runner,
        model_name,
        revision,
        cache_root,
        trust_remote_code,
        custom_load_hash,
        load_params_hash,
    )
    hf_token = globals().get("hf_read") if has_hf_token else None

    def _detect_gpu_name():
        t = sys.modules.get("torch")
        if t is not None and getattr(t, "cuda", None) is not None and t.cuda.is_available():
            return t.cuda.get_device_name(0)
        return "unknown"

    def emit_hud(metrics=None, **kwargs):
        merged = {{}}
        if isinstance(metrics, dict):
            merged.update(metrics)
        if kwargs:
            merged.update(kwargs)
        if merged:
            print("COLAB_HUD " + json.dumps(merged, ensure_ascii=False, default=str), flush=True)

    def _sglang_healthy():
        proc = globals().get("_PANEL_SGLANG_PROC")
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen("http://127.0.0.1:30000/health", timeout=3) as resp:
                return getattr(resp, "status", 0) == 200
        except Exception:
            return False

    def _cleanup_previous():
        prev_proc = globals().get("_PANEL_SGLANG_PROC")
        if prev_proc is not None:
            try:
                if prev_proc.poll() is None:
                    prev_proc.terminate()
                    try:
                        prev_proc.wait(timeout=10)
                    except Exception:
                        prev_proc.kill()
                        prev_proc.wait(timeout=5)
            finally:
                globals()["_PANEL_SGLANG_PROC"] = None
        prev_state = globals().pop("_PANEL_STATE", None)
        if isinstance(prev_state, dict):
            prev_log = prev_state.get("log_path")
            if isinstance(prev_log, str) and os.path.isfile(prev_log):
                try:
                    os.remove(prev_log)
                except OSError:
                    pass
            prev_state.clear()
        gc.collect()
        t = sys.modules.get("torch")
        if t is not None and getattr(t, "cuda", None) is not None:
            try:
                if t.cuda.is_available():
                    t.cuda.empty_cache()
            except Exception:
                pass

    def _install_packages(specs, *, best_effort=False):
        if not specs:
            return []
        wheels_args = ["--cache-dir", cache_dirs["wheels"]] if cache_dirs else []
        uv_bin = shutil.which("uv")
        if uv_bin:
            uv_cmd = [uv_bin, "pip", "install", "--system", "--link-mode=copy", "-q", *wheels_args, *specs]
            try:
                proc = subprocess.run(uv_cmd, check=True, capture_output=True, text=True)
                importlib.invalidate_caches()
                return list(specs)
            except Exception as uv_err:
                stderr_text = str(getattr(uv_err, "stderr", "") or "")
                if cache_dirs and ("Operation not permitted" in stderr_text or "os error 1" in stderr_text):
                    try:
                        local_uv_cmd = [uv_bin, "pip", "install", "--system", "-q", "--cache-dir", "/tmp/uv-cache", *specs]
                        subprocess.run(local_uv_cmd, check=True, capture_output=True, text=True)
                        importlib.invalidate_caches()
                        return list(specs)
                    except Exception:
                        pass
                stderr_tail = ""
                if stderr_text.strip():
                    stderr_tail = " | " + stderr_text.strip().splitlines()[-1][:200]
                print(f"[warn] uv pip install failed ({{uv_err}}{{stderr_tail}}); falling back to pip")
        pip_cmd = [sys.executable, "-m", "pip", "install", "-q", *wheels_args, *specs]
        try:
            subprocess.run(pip_cmd, check=True)
            importlib.invalidate_caches()
            return list(specs)
        except Exception as pip_err:
            if best_effort:
                print(f"[warn] optional package install failed for {{specs}} ({{pip_err}})")
                return []
            raise

    def _stage_drive_file(file_path):
        try:
            raw_path = os.fspath(file_path)
        except TypeError:
            return file_path
        if not isinstance(raw_path, str):
            return file_path
        real = os.path.realpath(raw_path)
        if not (raw_path.startswith("/content/drive/") or real.startswith("/content/drive/")):
            return file_path
        if not os.path.isfile(real):
            return file_path
        try:
            st = os.stat(real)
        except OSError:
            return file_path
        if st.st_size <= 0:
            return file_path
        stage_root = "/tmp/colab-drive-stage"
        os.makedirs(stage_root, exist_ok=True)
        digest = hashlib.sha256(f"{{real}}|{{st.st_size}}|{{st.st_mtime_ns}}".encode("utf-8")).hexdigest()[:24]
        ext = os.path.splitext(real)[1] or os.path.splitext(raw_path)[1] or ".bin"
        local_path = os.path.join(stage_root, digest + ext)
        if os.path.isfile(local_path):
            try:
                if os.path.getsize(local_path) == st.st_size:
                    return local_path
            except OSError:
                pass
        try:
            free_bytes = shutil.disk_usage(stage_root).free
        except OSError:
            free_bytes = 0
        if free_bytes > st.st_size + 2 * 1024 * 1024 * 1024:
            tmp_path = local_path + ".part"
            try:
                large_file = st.st_size >= 50 * 1024 * 1024
                if large_file:
                    print(
                        _l(
                            f"[drive-cache] Staging weights from Google Drive to local SSD: {{os.path.basename(raw_path)}} ({{st.st_size / (1024 ** 3):.2f}} GB)…",
                            f"[drive-cache] 正在从 Google Drive 读取权重到本机高速盘：{{os.path.basename(raw_path)}} ({{st.st_size / (1024 ** 3):.2f}} GB)…",
                        ),
                        flush=True,
                    )
                t0 = time.monotonic()
                with open(real, "rb") as src, open(tmp_path, "wb") as dst:
                    shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
                os.replace(tmp_path, local_path)
                if large_file:
                    dt = max(0.01, time.monotonic() - t0)
                    mbps = (st.st_size / (1024 * 1024)) / dt
                    print(
                        _l(
                            f"[drive-cache] Drive read complete: {{os.path.basename(raw_path)}} ({{dt:.1f}}s, {{mbps:.0f}} MB/s)",
                            f"[drive-cache] Drive 读取完成：{{os.path.basename(raw_path)}}（{{dt:.1f}}s，{{mbps:.0f}} MB/s）",
                        ),
                        flush=True,
                    )
                return local_path
            except OSError as copy_err:
                print(f"[warn] staging Drive file to local SSD failed ({{copy_err}}); reading directly", flush=True)
                try:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)
                except OSError:
                    pass
        return file_path

    def _cleanup_corrupt_drive_file(file_path):
        try:
            raw_path = os.fspath(file_path)
        except TypeError:
            return
        if not isinstance(raw_path, str):
            return
        real = os.path.realpath(raw_path)
        if not (raw_path.startswith("/content/drive/") or real.startswith("/content/drive/")):
            return
        for target in (raw_path, real):
            if target and target.startswith("/content/drive/") and os.path.lexists(target):
                try:
                    os.remove(target)
                except OSError:
                    pass
        # Also invalidate any snapshot completion marker so next load verifies & re-downloads the missing file
        for candidate in (raw_path, real):
            if not candidate or "/snapshots/" not in candidate:
                continue
            prefix, rest = candidate.split("/snapshots/", 1)
            snap_rev = rest.split("/", 1)[0]
            snap_dir = os.path.join(prefix, "snapshots", snap_rev)
            if os.path.isdir(snap_dir):
                try:
                    for fname in os.listdir(snap_dir):
                        if fname.startswith(".colab_panel_complete"):
                            os.remove(os.path.join(snap_dir, fname))
                except OSError:
                    pass
        print(f"[warn] removed corrupted Drive cache file so next load re-downloads cleanly: {{raw_path}}", flush=True)

    def _install_drive_first_hf_shim():
        if not cache_dirs:
            return
        try:
            import huggingface_hub as _hf
            import huggingface_hub.file_download as _hfd
        except Exception:
            return
        if getattr(_hf, "_colab_panel_drive_first_shim", False):
            return
        _orig_hf_dl = _hf.hf_hub_download
        _orig_snap_dl = getattr(_hf, "snapshot_download", None)
        _seen_hits = set()
        _hf_cache_root = os.path.normpath(cache_dirs["hf"])

        def _is_valid_cached_file(path):
            try:
                if not path or not os.path.isfile(path):
                    return False
                sz = os.path.getsize(path)
                if sz <= 0:
                    return False
                if 20 <= sz <= 256:
                    with open(path, "rb") as _f:
                        if _f.read(32).strip().startswith(b"../../blobs/"):
                            return False
                return True
            except OSError:
                return False

        def _fmt_size(nbytes):
            if nbytes >= 1024 ** 3:
                return f"{{nbytes / (1024 ** 3):.2f}} GB"
            if nbytes >= 1024 ** 2:
                return f"{{nbytes / (1024 ** 2):.1f}} MB"
            return f"{{max(1, nbytes // 1024)}} KB"

        def _drive_first_hf_hub_download(*args, **kwargs):
            if kwargs.get("local_files_only") or kwargs.get("force_download"):
                return _orig_hf_dl(*args, **kwargs)
            repo_id = args[0] if len(args) > 0 else kwargs.get("repo_id")
            filename = args[1] if len(args) > 1 else kwargs.get("filename")
            local_kw = dict(kwargs)
            local_kw["local_files_only"] = True
            try:
                cached = _orig_hf_dl(*args, **local_kw)
                if _is_valid_cached_file(cached):
                    sz = os.path.getsize(cached)
                    hit_key = (str(repo_id), str(filename))
                    if hit_key not in _seen_hits and (sz >= 1024 * 1024 or str(filename).endswith((".gguf", ".safetensors", ".bin", ".pt"))):
                        _seen_hits.add(hit_key)
                        print(
                            _l(
                                f"[drive-cache] Cache hit in Google Drive: {{repo_id}}/{{filename}} ({{_fmt_size(sz)}}, loading locally)",
                                f"[drive-cache] 命中 Google Drive 缓存：{{repo_id}}/{{filename}}（{{_fmt_size(sz)}}，直接加载免下载）",
                            ),
                            flush=True,
                        )
                    return cached
            except Exception:
                pass
            if repo_id and filename and str(filename).endswith((".gguf", ".safetensors", ".bin", ".pt", ".onnx")):
                print(
                    _l(
                        f"[drive-cache] {{repo_id}}/{{filename}} not cached in Google Drive; downloading and saving to Drive…",
                        f"[drive-cache] Google Drive 未缓存 {{repo_id}}/{{filename}}，正在从远端下载并保存到 Google Drive…",
                    ),
                    flush=True,
                )
            return _orig_hf_dl(*args, **kwargs)

        _hf.hf_hub_download = _drive_first_hf_hub_download
        _hfd.hf_hub_download = _drive_first_hf_hub_download

        if callable(_orig_snap_dl):
            _snap_mod = sys.modules.get("huggingface_hub._snapshot_download")

            def _snapshot_marker_name(kwargs):
                sig_payload = json.dumps(
                    {{
                        "allow": kwargs.get("allow_patterns"),
                        "ignore": kwargs.get("ignore_patterns"),
                        "rev": kwargs.get("revision"),
                    }},
                    sort_keys=True,
                    default=str,
                )
                return ".colab_panel_complete_" + hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:12]

            def _drive_first_snapshot_download(*args, **kwargs):
                if kwargs.get("local_files_only") or kwargs.get("force_download"):
                    return _orig_snap_dl(*args, **kwargs)
                repo_id = args[0] if len(args) > 0 else kwargs.get("repo_id")
                marker_name = _snapshot_marker_name(kwargs)
                local_kw = dict(kwargs)
                local_kw["local_files_only"] = True
                try:
                    local_dir = _orig_snap_dl(*args, **local_kw)
                    if isinstance(local_dir, str) and os.path.isfile(os.path.join(local_dir, marker_name)):
                        print(
                            _l(
                                f"[drive-cache] Complete model cache hit in Google Drive: {{repo_id}} (loading locally)",
                                f"[drive-cache] 命中 Google Drive 完整模型缓存：{{repo_id}}（直接从 Drive 加载，跳过远端检查）",
                            ),
                            flush=True,
                        )
                        return local_dir
                except Exception:
                    pass
                print(
                    _l(
                        f"[drive-cache] Checking/completing Google Drive model cache: {{repo_id}} (reusing cached files)…",
                        f"[drive-cache] 检查/补齐 Google Drive 模型缓存：{{repo_id}}（已有文件自动复用，仅下载缺失文件）…",
                    ),
                    flush=True,
                )
                result_dir = _orig_snap_dl(*args, **kwargs)
                if isinstance(result_dir, str) and os.path.normpath(result_dir).startswith(_hf_cache_root):
                    try:
                        with open(os.path.join(result_dir, marker_name), "w", encoding="utf-8") as _mf:
                            _mf.write("ok")
                    except OSError:
                        pass
                return result_dir

            _hf.snapshot_download = _drive_first_snapshot_download
            if _snap_mod is not None and hasattr(_snap_mod, "snapshot_download"):
                _snap_mod.snapshot_download = _drive_first_snapshot_download

        _hf._colab_panel_drive_first_shim = True

    def _log_drive_cache_summary(hf_dir):
        if not hf_dir or not os.path.isdir(hf_dir):
            return
        found = []
        try:
            entries = sorted(os.listdir(hf_dir))
        except OSError:
            return
        for entry in entries:
            if not entry.startswith("models--"):
                continue
            repo_dir = os.path.join(hf_dir, entry)
            if not os.path.isdir(repo_dir):
                continue
            total_bytes = 0
            try:
                blobs_dir = os.path.join(repo_dir, "blobs")
                scan_root = blobs_dir if os.path.isdir(blobs_dir) else repo_dir
                for root_p, _dirs, files_p in os.walk(scan_root):
                    for fn in files_p:
                        fp = os.path.join(root_p, fn)
                        try:
                            if not os.path.islink(fp):
                                total_bytes += os.path.getsize(fp)
                        except OSError:
                            pass
            except OSError:
                pass
            if total_bytes > 0:
                pretty = entry[len("models--"):].replace("--", "/")
                if total_bytes >= 1024 ** 3:
                    sz_str = f"{{total_bytes / (1024 ** 3):.2f}} GB"
                else:
                    sz_str = f"{{total_bytes / (1024 ** 2):.1f}} MB"
                found.append(f"{{pretty}} ({{sz_str}})")
        if found:
            print(
                _l(
                    f"[drive-cache] Google Drive cache mounted ({{hf_dir}}), cached models: {{', '.join(found[:6])}}",
                    f"[drive-cache] 已挂载 Google Drive 缓存（{{hf_dir}}），检测到已有模型：{{'、'.join(found[:6])}}；将优先从 Drive 加载",
                ),
                flush=True,
            )
        else:
            print(
                _l(
                    f"[drive-cache] Google Drive cache mounted ({{hf_dir}}), no cached models yet; will download and cache to Drive",
                    f"[drive-cache] 已挂载 Google Drive 缓存（{{hf_dir}}），尚无已有模型，将首次从远端下载并保存到 Drive",
                ),
                flush=True,
            )

    def _install_drive_safetensors_shim():
        if not cache_dirs:
            return
        try:
            import safetensors as _st
            import safetensors.torch as _st_torch
        except Exception:
            return
        if getattr(_st, "_colab_panel_drive_shim", False):
            return
        _orig_safe_open = _st.safe_open
        _orig_load_file = _st_torch.load_file

        def _is_drive_target(p):
            try:
                s = os.fspath(p)
            except TypeError:
                return False
            if not isinstance(s, str):
                return False
            return s.startswith("/content/drive/") or os.path.realpath(s).startswith("/content/drive/")

        def _drive_safe_open(filename, framework, device="cpu"):
            staged = _stage_drive_file(filename)
            try:
                return _orig_safe_open(staged, framework=framework, device=device)
            except Exception as err:
                if _is_drive_target(filename):
                    print(f"[warn] safetensors safe_open failed for {{filename}}: {{type(err).__name__}}: {{err}}", flush=True)
                if _is_drive_target(filename) and type(err).__name__ == "SafetensorError":
                    if staged != filename:
                        try:
                            os.remove(staged)
                        except OSError:
                            pass
                    _cleanup_corrupt_drive_file(filename)
                raise

        def _drive_load_file(filename, device="cpu"):
            staged = _stage_drive_file(filename)
            try:
                return _orig_load_file(staged, device=device)
            except OSError as os_err:
                print(f"[warn] safetensors load_file OSError on {{filename}} ({{os_err}}); falling back to non-mmap read", flush=True)
                with open(staged, "rb") as fh:
                    raw_bytes = fh.read()
                tensors = _st_torch.load(raw_bytes)
                if device != "cpu":
                    tensors = {{k: v.to(device) for k, v in tensors.items()}}
                return tensors
            except Exception as err:
                if _is_drive_target(filename):
                    print(f"[warn] safetensors load_file failed for {{filename}}: {{type(err).__name__}}: {{err}}", flush=True)
                if _is_drive_target(filename) and type(err).__name__ == "SafetensorError":
                    if staged != filename:
                        try:
                            os.remove(staged)
                        except OSError:
                            pass
                    _cleanup_corrupt_drive_file(filename)
                raise

        _st.safe_open = _drive_safe_open
        _st_torch.safe_open = _drive_safe_open
        _st_torch.load_file = _drive_load_file
        _st._colab_panel_drive_shim = True

    def _repair_drive_hf_shared_blobs(hf_dir):
        if not hf_dir or not os.path.isdir(hf_dir):
            return
        repaired = 0
        try:
            entries = os.listdir(hf_dir)
        except OSError:
            return
        for entry in entries:
            if not entry.startswith("models--"):
                continue
            blobs_dir = os.path.join(hf_dir, entry, "blobs")
            if not os.path.isdir(blobs_dir):
                continue
            try:
                blob_names = os.listdir(blobs_dir)
            except OSError:
                continue
            for bname in blob_names:
                bpath = os.path.join(blobs_dir, bname)
                try:
                    if os.path.islink(bpath) or not os.path.isfile(bpath):
                        continue
                    bsize = os.path.getsize(bpath)
                    if not (20 <= bsize <= 256):
                        continue
                    with open(bpath, "rb") as bf:
                        raw = bf.read(256).strip()
                    if not raw.startswith(b"../../blobs/"):
                        continue
                    rel_target = raw.decode("utf-8", errors="ignore")
                    resolved = os.path.normpath(os.path.join(blobs_dir, rel_target))
                    if resolved.startswith(os.path.normpath(hf_dir) + os.sep) and os.path.isfile(resolved):
                        os.replace(resolved, bpath)
                        repaired += 1
                    else:
                        # Remove dangling 79-byte pointer stub so HF re-downloads cleanly
                        os.remove(bpath)
                except OSError:
                    continue
        if repaired:
            print(f"[info] repaired {{repaired}} Google Drive HF shared-blob pointer(s) in-place", flush=True)

    def _has_preexisting_drive_cache():
        if not cache_dirs:
            return False
        if runner == "ultralytics" and selection_source != "huggingface":
            return os.path.isfile(os.path.join(cache_dirs["ultralytics"], os.path.basename(model_name)))
        if model_name and "/" in model_name:
            repo_dir = os.path.join(cache_dirs["hf"], "models--" + model_name.replace("/", "--"))
            snaps = os.path.join(repo_dir, "snapshots")
            if os.path.isdir(snaps):
                try:
                    return bool(os.listdir(snaps))
                except OSError:
                    return False
        return False

    class _DriveApiCacheClient:
        def __init__(self, access_token, quota_project, segments, local_dirs):
            import threading as _th
            self._token = access_token
            self._quota_project = quota_project or ""
            self._segments = list(segments or ["colab-inference-cache"])
            self._local_dirs = dict(local_dirs)
            self._files_url = "https://www.googleapis.com/drive/v3/files"
            self._upload_url = "https://www.googleapis.com/upload/drive/v3/files"
            self._folder_mime = "application/vnd.google-apps.folder"
            self._tls = _th.local()
            self._lock = _th.Lock()
            self._meta = {{}}
            self._repo_folders = {{}}
            self._manifests = {{}}
            self._manifest_file_ids = {{}}
            self._touched = {{}}
            self.hit_any = False
            self._load_meta()

        def _session(self):
            s = getattr(self._tls, "session", None)
            if s is None:
                import requests as _req
                s = _req.Session()
                hdrs = {{"Authorization": "Bearer " + self._token}}
                if self._quota_project:
                    hdrs["X-Goog-User-Project"] = self._quota_project
                s.headers.update(hdrs)
                self._tls.session = s
            return s

        @staticmethod
        def _esc(val):
            return str(val).replace("\\\\", "\\\\\\\\").replace("'", "\\\\'")

        @staticmethod
        def _fmt_sz(nbytes):
            if nbytes >= 1024 ** 3:
                return f"{{nbytes / (1024 ** 3):.2f}} GB"
            if nbytes >= 1024 ** 2:
                return f"{{nbytes / (1024 ** 2):.1f}} MB"
            return f"{{max(1, nbytes // 1024)}} KB"

        def _req(self, method, url, *, timeout=(10, 60), **kw):
            import requests as _req
            sess = self._session()
            last = None
            for attempt in range(4):
                try:
                    resp = sess.request(method, url, timeout=timeout, **kw)
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                        time.sleep(0.6 * (2 ** attempt))
                        continue
                    return resp
                except _req.RequestException as exc:
                    last = exc
                    if attempt < 3:
                        time.sleep(0.6 * (2 ** attempt))
                        continue
                    raise
            raise last

        def _ensure_folder(self, parent_id, name):
            q = (
                f"'{{self._esc(parent_id)}}' in parents and trashed = false "
                f"and name = '{{self._esc(name)}}' and mimeType = '{{self._folder_mime}}'"
            )
            r = self._req("GET", self._files_url, params={{"q": q, "spaces": "drive", "fields": "files(id,name)", "pageSize": 10}})
            if not r.ok:
                raise RuntimeError(f"Drive API list folder failed (HTTP {{r.status_code}})")
            items = r.json().get("files") or []
            if items:
                return items[0]["id"]
            cr = self._req(
                "POST",
                self._files_url,
                params={{"fields": "id,name"}},
                json={{"name": name, "mimeType": self._folder_mime, "parents": [parent_id]}},
            )
            if not cr.ok:
                raise RuntimeError(f"Drive API create folder failed (HTTP {{cr.status_code}})")
            return cr.json()["id"]

        def _load_meta(self):
            meta_path = os.path.join(self._local_dirs["root"], ".drive_api_meta.json")
            if os.path.isfile(meta_path):
                try:
                    with open(meta_path, "r", encoding="utf-8") as mf:
                        data = json.load(mf)
                    if isinstance(data, dict) and data.get("hf_cache_folder_id"):
                        self._meta = data
                        return
                except Exception:
                    pass
            cur = "root"
            for seg in self._segments:
                cur = self._ensure_folder(cur, seg)
            hf_id = self._ensure_folder(cur, "hf-cache")
            ul_id = self._ensure_folder(cur, "ultralytics")
            out_id = self._ensure_folder(cur, "outputs")
            self._meta = {{
                "mode": "drive_api",
                "drive_root_id": cur,
                "hf_cache_folder_id": hf_id,
                "ultralytics_folder_id": ul_id,
                "outputs_folder_id": out_id,
                "local_subdirs": dict(self._local_dirs),
            }}
            try:
                with open(meta_path, "w", encoding="utf-8") as mf:
                    json.dump(self._meta, mf, ensure_ascii=False)
            except OSError:
                pass

        def _find_child(self, parent_id, name, *, mime_type=None):
            clauses = [f"'{{self._esc(parent_id)}}' in parents", "trashed = false", f"name = '{{self._esc(name)}}'"]
            if mime_type:
                clauses.append(f"mimeType = '{{self._esc(mime_type)}}'")
            r = self._req(
                "GET",
                self._files_url,
                params={{"q": " and ".join(clauses), "spaces": "drive", "fields": "files(id,name,size)", "pageSize": 10}},
            )
            if not r.ok:
                return None
            items = r.json().get("files") or []
            return items[0] if items else None

        def _list_folder_files(self, parent_id):
            out = {{}}
            page_token = None
            q = f"'{{self._esc(parent_id)}}' in parents and trashed = false"
            while True:
                params = {{
                    "q": q,
                    "spaces": "drive",
                    "fields": "nextPageToken,files(id,name,size)",
                    "pageSize": 1000,
                }}
                if page_token:
                    params["pageToken"] = page_token
                r = self._req("GET", self._files_url, params=params)
                if not r.ok:
                    break
                payload_j = r.json() or {{}}
                for item in payload_j.get("files") or []:
                    name = item.get("name")
                    fid = item.get("id")
                    if not name or not fid:
                        continue
                    raw_sz = item.get("size")
                    try:
                        sz = int(raw_sz) if raw_sz is not None else None
                    except (TypeError, ValueError):
                        sz = None
                    if name not in out or (out[name].get("size") is None and sz is not None):
                        out[name] = {{"id": fid, "size": sz}}
                page_token = payload_j.get("nextPageToken")
                if not page_token:
                    break
            return out

        def _get_repo_folder_id(self, repo_id, *, create=False):
            folder_name = "models--" + str(repo_id).replace("/", "--")
            with self._lock:
                if folder_name in self._repo_folders:
                    return self._repo_folders[folder_name]
            hf_id = self._meta.get("hf_cache_folder_id")
            if not hf_id:
                return None
            if create:
                fid = self._ensure_folder(hf_id, folder_name)
            else:
                found = self._find_child(hf_id, folder_name, mime_type=self._folder_mime)
                fid = found["id"] if found else None
            if fid:
                with self._lock:
                    self._repo_folders[folder_name] = fid
            return fid

        def get_manifest(self, repo_id):
            key = str(repo_id)
            with self._lock:
                if key in self._manifests:
                    return self._manifests[key]
            fid = self._get_repo_folder_id(key, create=False)
            if not fid:
                with self._lock:
                    self._manifests[key] = None
                return None
            mf_item = self._find_child(fid, "_manifest.json")
            if not mf_item:
                with self._lock:
                    self._manifests[key] = None
                return None
            r = self._req("GET", f"{{self._files_url}}/{{mf_item['id']}}", params={{"alt": "media"}})
            if not r.ok:
                return None
            try:
                data = r.json()
                if not isinstance(data, dict):
                    data = None
            except Exception:
                data = None
            with self._lock:
                self._manifests[key] = data
                self._manifest_file_ids[key] = mf_item["id"]
            return data

        def _download_file(self, file_id, dst_path, expected_size=None, label=None):
            os.makedirs(os.path.dirname(dst_path), exist_ok=True)
            if os.path.isfile(dst_path):
                try:
                    cur_sz = os.path.getsize(dst_path)
                    if expected_size is None and cur_sz > 0:
                        return 0
                    if expected_size is not None and cur_sz == int(expected_size):
                        return 0
                except OSError:
                    pass
            tmp_path = dst_path + ".part"
            large = expected_size is not None and int(expected_size) >= 50 * 1024 * 1024
            t0 = time.monotonic()
            for attempt in range(4):
                try:
                    resp = self._req("GET", f"{{self._files_url}}/{{file_id}}", params={{"alt": "media"}}, stream=True, timeout=(10, 120))
                    if not resp.ok:
                        raise RuntimeError(f"HTTP {{resp.status_code}}")
                    written = 0
                    with open(tmp_path, "wb") as wf:
                        for chunk in resp.iter_content(chunk_size=8 * 1024 * 1024):
                            if chunk:
                                wf.write(chunk)
                                written += len(chunk)
                    if expected_size is not None and written != int(expected_size):
                        raise RuntimeError(f"size mismatch {{written}} != {{expected_size}}")
                    os.replace(tmp_path, dst_path)
                    if large and label:
                        dt = max(0.01, time.monotonic() - t0)
                        mbps = (written / (1024 * 1024)) / dt
                        print(
                            _l(
                                f"[drive-api] Pulled {{label}} ({{self._fmt_sz(written)}} · {{dt:.1f}}s · {{mbps:.0f}} MB/s)",
                                f"[drive-api] 已拉取 {{label}}（{{self._fmt_sz(written)}} · {{dt:.1f}}s · {{mbps:.0f}} MB/s）",
                            ),
                            flush=True,
                        )
                    return written
                except Exception as exc:
                    try:
                        if os.path.exists(tmp_path):
                            os.remove(tmp_path)
                    except OSError:
                        pass
                    if attempt < 3:
                        time.sleep(0.8 * (2 ** attempt))
                        continue
                    raise RuntimeError(f"Drive API 下载失败（{{label or file_id}}）：{{exc}}") from exc
            return 0

        def _upload_file_resumable(self, parent_id, drive_name, local_path, existing_file_id=None):
            file_size = os.path.getsize(local_path)
            chunk_size = 32 * 1024 * 1024
            if existing_file_id:
                init_url = f"{{self._upload_url}}/{{existing_file_id}}"
                init_method = "PATCH"
                meta_body = {{"name": drive_name}}
            else:
                init_url = self._upload_url
                init_method = "POST"
                meta_body = {{"name": drive_name, "parents": [parent_id]}}
            init_headers = {{
                "Content-Type": "application/json; charset=UTF-8",
                "X-Upload-Content-Type": "application/octet-stream",
                "X-Upload-Content-Length": str(file_size),
            }}
            r_init = self._req(
                init_method,
                init_url,
                params={{"uploadType": "resumable", "fields": "id,size"}},
                headers=init_headers,
                data=json.dumps(meta_body).encode("utf-8"),
                timeout=(10, 60),
            )
            if not r_init.ok:
                raise RuntimeError(f"Drive resumable init failed HTTP {{r_init.status_code}}: {{r_init.text[:200]}}")
            session_uri = r_init.headers.get("Location")
            if not session_uri:
                raise RuntimeError("Drive resumable upload missing Location header")
            if file_size == 0:
                r_empty = self._req("PUT", session_uri, data=b"", headers={{"Content-Length": "0"}}, timeout=(10, 60))
                if not r_empty.ok:
                    raise RuntimeError(f"Drive empty upload failed HTTP {{r_empty.status_code}}")
                return r_empty.json()["id"]
            with open(local_path, "rb") as rf:
                offset = 0
                while offset < file_size:
                    buf = rf.read(chunk_size)
                    if not buf:
                        break
                    end_byte = offset + len(buf) - 1
                    hdrs = {{
                        "Content-Length": str(len(buf)),
                        "Content-Range": f"bytes {{offset}}-{{end_byte}}/{{file_size}}",
                    }}
                    resp = self._req("PUT", session_uri, data=buf, headers=hdrs, timeout=(15, 180))
                    if resp.status_code in (200, 201):
                        return resp.json()["id"]
                    if resp.status_code == 308:
                        offset += len(buf)
                        continue
                    raise RuntimeError(f"Drive chunk upload failed HTTP {{resp.status_code}}: {{resp.text[:200]}}")
            raise RuntimeError("Drive resumable upload finished without file ID")

        def _upload_json(self, parent_id, drive_name, data_obj, existing_file_id=None):
            raw = json.dumps(data_obj, ensure_ascii=False).encode("utf-8")
            tmp_p = os.path.join(self._local_dirs["root"], f".tmp_{{os.getpid()}}_{{time.time_ns()}}.json")
            try:
                with open(tmp_p, "wb") as wf:
                    wf.write(raw)
                return self._upload_file_resumable(parent_id, drive_name, tmp_p, existing_file_id=existing_file_id)
            finally:
                try:
                    os.remove(tmp_p)
                except OSError:
                    pass

        def pull_single_file(self, repo_id, filename, subfolder=None, revision=None):
            manifest = self.get_manifest(repo_id)
            if not isinstance(manifest, dict):
                return None
            files_map = manifest.get("files") or {{}}
            if not files_map:
                return None
            rel_target = f"{{subfolder.strip('/')}}/{{filename}}" if subfolder else str(filename)
            rev_filter = str(revision).strip() if revision else ""
            strict_commit = len(rev_filter) == 40 and all(c in "0123456789abcdefABCDEF" for c in rev_filter)
            ref_items = []
            snap_matches = []
            for rel, info in files_map.items():
                if not isinstance(info, dict) or not info.get("file_id"):
                    continue
                if rel.startswith("refs/"):
                    ref_items.append((rel, info))
                elif rel.startswith("snapshots/"):
                    parts = rel.split("/", 2)
                    if len(parts) == 3 and parts[2] == rel_target:
                        snap_matches.append((parts[1], rel, info))
            if not snap_matches:
                return None
            chosen = None
            if rev_filter and rev_filter != "main":
                for snap_rev, rel, info in snap_matches:
                    if snap_rev == rev_filter:
                        chosen = (rel, info)
                        break
                if chosen is None and strict_commit:
                    return None
            if chosen is None:
                chosen = (snap_matches[0][1], snap_matches[0][2])
            to_fetch = list(ref_items) + [chosen]
            repo_dir = os.path.join(self._local_dirs["hf"], "models--" + str(repo_id).replace("/", "--"))
            target_dst = os.path.join(repo_dir, chosen[0])
            target_exp_sz = chosen[1].get("size")
            total_need = 0
            pending = []
            for rel, info in to_fetch:
                dst = os.path.join(repo_dir, rel)
                exp_sz = info.get("size")
                if os.path.isfile(dst) and exp_sz is not None:
                    try:
                        if os.path.getsize(dst) == int(exp_sz):
                            continue
                    except OSError:
                        pass
                pending.append((rel, info, dst))
                total_need += int(exp_sz or 0)
            if pending:
                if total_need >= 1024 * 1024:
                    print(
                        _l(
                            f"[drive-api] Cache hit in Google Drive: {{repo_id}}/{{rel_target}} ({{self._fmt_sz(total_need)}}), pulling to Colab SSD…",
                            f"[drive-api] 命中 Google Drive 缓存：{{repo_id}}/{{rel_target}}（{{self._fmt_sz(total_need)}}），正在拉取到 Colab 高速盘…",
                        ),
                        flush=True,
                    )
                for rel, info, dst in pending:
                    self._download_file(info["file_id"], dst, expected_size=info.get("size"), label=os.path.basename(rel))
            if not os.path.isfile(target_dst):
                return None
            if target_exp_sz is not None:
                try:
                    if os.path.getsize(target_dst) != int(target_exp_sz):
                        return None
                except OSError:
                    return None
            self.hit_any = True
            return target_dst

        def pull_snapshot(self, repo_id, marker_name):
            import concurrent.futures as _cf
            manifest = self.get_manifest(repo_id)
            if not isinstance(manifest, dict):
                return False
            files_map = manifest.get("files") or {{}}
            if not files_map:
                return False
            markers = manifest.get("complete_markers") or []
            is_complete = marker_name in markers
            if not is_complete:
                # Partial Drive cache: do NOT pre-populate snapshots/<rev> without blobs/
                # (huggingface_hub's online snapshot_download expects blobs/ if snapshots exist).
                # Let per-file _api_hf_hub_download pull each already-cached file directly instead.
                return False
            repo_dir = os.path.join(self._local_dirs["hf"], "models--" + str(repo_id).replace("/", "--"))
            pending = []
            total_bytes = 0
            for rel, info in files_map.items():
                if not isinstance(info, dict) or not info.get("file_id"):
                    continue
                dst = os.path.join(repo_dir, rel)
                exp_sz = info.get("size")
                if os.path.isfile(dst) and exp_sz is not None:
                    try:
                        if os.path.getsize(dst) == int(exp_sz):
                            continue
                    except OSError:
                        pass
                pending.append((rel, info, dst))
                total_bytes += int(exp_sz or 0)
            if pending:
                t0 = time.monotonic()
                print(
                    _l(
                        f"[drive-api] Cache hit in Google Drive: {{repo_id}} ({{len(pending)}} files, {{self._fmt_sz(total_bytes)}}), pulling in parallel to Colab SSD…",
                        f"[drive-api] 命中 Google Drive 缓存：{{repo_id}}（待拉取 {{len(pending)}} 个文件，{{self._fmt_sz(total_bytes)}}），正在多线程拉取到 Colab 高速盘…",
                    ),
                    flush=True,
                )
                with _cf.ThreadPoolExecutor(max_workers=6) as pool:
                    futs = [
                        pool.submit(self._download_file, info["file_id"], dst, info.get("size"), os.path.basename(rel))
                        for rel, info, dst in pending
                    ]
                    for fut in futs:
                        fut.result()
                dt = max(0.01, time.monotonic() - t0)
                mbps = (total_bytes / (1024 * 1024)) / dt
                print(
                    _l(
                        f"[drive-api] Pulled cache from Google Drive: {{repo_id}} ({{self._fmt_sz(total_bytes)}} in {{dt:.1f}}s, {{mbps:.0f}} MB/s)",
                        f"[drive-api] Google Drive 缓存拉取完成：{{repo_id}}（{{self._fmt_sz(total_bytes)}}，总耗时 {{dt:.1f}}s，{{mbps:.0f}} MB/s）",
                    ),
                    flush=True,
                )
            if files_map:
                self.hit_any = True
            return True

        def mark_touched(self, repo_id, *, marker_name=None):
            key = str(repo_id)
            with self._lock:
                entry = self._touched.setdefault(key, set())
                if marker_name:
                    entry.add(marker_name)

        def _bg_log(self, msg):
            log_path = os.path.join(self._local_dirs["root"], "bg_sync.log")
            try:
                ts = time.strftime("%Y-%m-%d %H:%M:%S")
                with open(log_path, "a", encoding="utf-8") as lf:
                    lf.write(f"[{{ts}}] {{msg}}\\n")
            except OSError:
                pass

        def _execute_repo_sync(self, plan, *, background=False):
            import concurrent.futures as _cf
            repo_id = plan["repo_id"]
            folder_id = plan["folder_id"]
            files_map = plan["files_map"]
            markers = plan["markers"]
            new_markers = plan["new_markers"]
            to_upload = plan["to_upload"]
            total_up_bytes = plan["total_up_bytes"]
            adopted_count = plan["adopted_count"]

            def _emit(line):
                if background:
                    self._bg_log(line)
                else:
                    print(line, flush=True)

            def _flush_manifest(*, include_markers=False):
                out_markers = set(markers)
                if include_markers:
                    out_markers.update(new_markers)
                new_manifest = {{
                    "version": 1,
                    "repo_id": repo_id,
                    "complete_markers": sorted(out_markers),
                    "files": dict(files_map),
                }}
                with self._lock:
                    mf_fid = self._manifest_file_ids.get(repo_id)
                new_mf_fid = self._upload_json(folder_id, "_manifest.json", new_manifest, existing_file_id=mf_fid)
                with self._lock:
                    self._manifests[repo_id] = new_manifest
                    self._manifest_file_ids[repo_id] = new_mf_fid

            if not to_upload:
                _flush_manifest(include_markers=True)
                return

            t0 = time.monotonic()
            _emit(
                _l(
                    f"[drive-api] Backing up newly downloaded weights to Google Drive: {{repo_id}} ({{len(to_upload)}} files, {{self._fmt_sz(total_up_bytes)}})…",
                    f"[drive-api] 正在将新下载的模型文件备份到 Google Drive：{{repo_id}}（{{len(to_upload)}} 个文件，{{self._fmt_sz(total_up_bytes)}}）…",
                )
            )

            def _up_one(item):
                rel, dname, lpath, sz, ex_id = item
                t_f = time.monotonic()
                fid = self._upload_file_resumable(folder_id, dname, lpath, existing_file_id=ex_id)
                if sz >= 50 * 1024 * 1024:
                    dt_f = max(0.01, time.monotonic() - t_f)
                    _emit(
                        _l(
                            f"[drive-api] Backed up {{os.path.basename(rel)}} to Drive ({{self._fmt_sz(sz)}} · {{dt_f:.1f}}s · {{(sz / (1024*1024)) / dt_f:.0f}} MB/s)",
                            f"[drive-api] 已备份 {{os.path.basename(rel)}} 到 Drive（{{self._fmt_sz(sz)}} · {{dt_f:.1f}}s · {{(sz / (1024*1024)) / dt_f:.0f}} MB/s）",
                        )
                    )
                return rel, fid, sz

            uploaded_since_flush = 0
            bytes_since_flush = 0
            manifest_dirty = adopted_count > 0
            all_ok = False
            first_exc = None
            try:
                with _cf.ThreadPoolExecutor(max_workers=4) as pool:
                    fut_map = {{pool.submit(_up_one, item): item for item in to_upload}}
                    for fut in _cf.as_completed(fut_map):
                        try:
                            rel, fid, sz = fut.result()
                        except Exception as up_exc:
                            first_exc = up_exc
                            for pending_f in fut_map:
                                pending_f.cancel()
                            break
                        files_map[rel] = {{"file_id": fid, "size": sz}}
                        manifest_dirty = True
                        uploaded_since_flush += 1
                        bytes_since_flush += sz
                        if uploaded_since_flush >= 4 or bytes_since_flush >= 2 * 1024 ** 3:
                            try:
                                _flush_manifest(include_markers=False)
                                manifest_dirty = False
                                uploaded_since_flush = 0
                                bytes_since_flush = 0
                            except Exception as mf_exc:
                                _emit(
                                    _l(
                                        f"[warn] Failed to flush checkpoint manifest ({{repo_id}}): {{mf_exc}}",
                                        f"[warn] 写入断点 manifest 失败（{{repo_id}}）：{{mf_exc}}",
                                    )
                                )
                if first_exc is not None:
                    raise first_exc
                all_ok = True
                dt = max(0.01, time.monotonic() - t0)
                _emit(
                    _l(
                        f"[drive-api] Google Drive backup complete: {{repo_id}} ({{self._fmt_sz(total_up_bytes)}} in {{dt:.1f}}s)",
                        f"[drive-api] Google Drive 备份完成：{{repo_id}}（{{self._fmt_sz(total_up_bytes)}}，总耗时 {{dt:.1f}}s）",
                    )
                )
            finally:
                if all_ok:
                    _flush_manifest(include_markers=True)
                elif manifest_dirty:
                    try:
                        _flush_manifest(include_markers=False)
                    except Exception:
                        pass

        def sync_touched_repos(self):
            import threading as _th
            with self._lock:
                repo_markers = {{k: set(v) for k, v in self._touched.items()}}
            # Also discover any models--* directory downloaded on local NVMe (e.g. by subprocesses like sglang)
            hf_dir = self._local_dirs["hf"]
            if os.path.isdir(hf_dir):
                try:
                    for entry in os.listdir(hf_dir):
                        if entry.startswith("models--") and os.path.isdir(os.path.join(hf_dir, entry)):
                            discovered = entry[len("models--"):].replace("--", "/")
                            repo_markers.setdefault(discovered, set())
                except OSError:
                    pass
            try:
                bg_threshold = int(os.environ.get("COLAB_DRIVE_BG_SYNC_MIN_BYTES", str(2 * 1024 ** 3)))
            except (TypeError, ValueError):
                bg_threshold = 2 * 1024 ** 3
            inflight_repos = globals().setdefault("_PANEL_BG_SYNC_REPOS", set())
            sync_plans = []
            bg_plans = []
            for repo_id, new_markers in list(repo_markers.items()):
                if repo_id in inflight_repos:
                    continue
                repo_dir = os.path.join(self._local_dirs["hf"], "models--" + repo_id.replace("/", "--"))
                if not os.path.isdir(repo_dir):
                    continue
                try:
                    folder_id = self._get_repo_folder_id(repo_id, create=True)
                    manifest = self.get_manifest(repo_id) or {{"version": 1, "repo_id": repo_id, "complete_markers": [], "files": {{}}}}
                    files_map = dict(manifest.get("files") or {{}})
                    markers = set(manifest.get("complete_markers") or [])
                    remote_files = self._list_folder_files(folder_id)
                    if "_manifest.json" in remote_files:
                        with self._lock:
                            self._manifest_file_ids.setdefault(repo_id, remote_files["_manifest.json"]["id"])
                    to_upload = []
                    total_up_bytes = 0
                    adopted_count = 0
                    adopted_bytes = 0
                    for sub in ("refs", "snapshots"):
                        sub_dir = os.path.join(repo_dir, sub)
                        if not os.path.isdir(sub_dir):
                            continue
                        for root_p, _dirs, fnames in os.walk(sub_dir):
                            for fn in fnames:
                                if fn.startswith(".colab_panel_complete") or fn.endswith(".part") or fn.endswith(".lock"):
                                    continue
                                full_p = os.path.join(root_p, fn)
                                real_p = os.path.realpath(full_p)
                                if not os.path.isfile(real_p):
                                    continue
                                rel = os.path.relpath(full_p, repo_dir).replace(os.sep, "/")
                                sz = os.path.getsize(real_p)
                                existing = files_map.get(rel)
                                if isinstance(existing, dict) and existing.get("file_id") and int(existing.get("size", -1)) == sz:
                                    continue
                                drive_name = rel.replace("/", "__")
                                remote = remote_files.get(drive_name)
                                if remote and remote.get("id") and remote.get("size") == sz:
                                    files_map[rel] = {{"file_id": remote["id"], "size": sz}}
                                    adopted_count += 1
                                    adopted_bytes += sz
                                    continue
                                existing_id = (
                                    (existing.get("file_id") if isinstance(existing, dict) else None)
                                    or (remote.get("id") if isinstance(remote, dict) else None)
                                )
                                to_upload.append((rel, drive_name, real_p, sz, existing_id))
                                total_up_bytes += sz
                    markers_changed = bool(new_markers - markers)
                    if adopted_count > 0:
                        print(
                            _l(
                                f"[drive-api] Resumed existing files on Drive: {{repo_id}} ({{adopted_count}} files, {{self._fmt_sz(adopted_bytes)}}, skipped re-upload)",
                                f"[drive-api] 复用 Drive 已有断点文件：{{repo_id}}（{{adopted_count}} 个文件，{{self._fmt_sz(adopted_bytes)}}，跳过重复上传）",
                            ),
                            flush=True,
                        )
                    if not to_upload and not markers_changed and adopted_count == 0:
                        continue
                    plan = {{
                        "repo_id": repo_id,
                        "folder_id": folder_id,
                        "files_map": files_map,
                        "markers": markers,
                        "new_markers": new_markers,
                        "to_upload": to_upload,
                        "total_up_bytes": total_up_bytes,
                        "adopted_count": adopted_count,
                    }}
                    if to_upload and total_up_bytes > bg_threshold:
                        bg_plans.append(plan)
                    else:
                        sync_plans.append(plan)
                except Exception as plan_exc:
                    print(
                        _l(
                            f"[warn] Failed to prepare Drive backup for {{repo_id}} (non-fatal): {{plan_exc}}",
                            f"[warn] 准备备份 {{repo_id}} 到 Google Drive 失败（不影响本次推理）：{{plan_exc}}",
                        ),
                        flush=True,
                    )

            for plan in sync_plans:
                try:
                    self._execute_repo_sync(plan, background=False)
                except Exception as sync_exc:
                    print(
                        _l(
                            f"[warn] Failed to back up {{plan['repo_id']}} to Google Drive (non-fatal): {{sync_exc}}",
                            f"[warn] 备份 {{plan['repo_id']}} 到 Google Drive 失败（不影响本次推理）：{{sync_exc}}",
                        ),
                        flush=True,
                    )

            if not bg_plans:
                return None

            bg_repo_ids = [p["repo_id"] for p in bg_plans]
            for rid in bg_repo_ids:
                inflight_repos.add(rid)
            summary = (", " if not _is_zh else "、").join(
                (
                    f"{{p['repo_id']}} ({{len(p['to_upload'])}} files, {{self._fmt_sz(p['total_up_bytes'])}})"
                    if not _is_zh
                    else f"{{p['repo_id']}}（{{len(p['to_upload'])}} 个文件，{{self._fmt_sz(p['total_up_bytes'])}}）"
                )
                for p in bg_plans
            )
            print(
                _l(
                    f"[drive-api] Large model backup ({{summary}}) moved to background thread; service is ready now (resumable on next run).",
                    f"[drive-api] 模型体量较大（{{summary}}），已转入后台异步备份到 Google Drive，推理服务立即就绪（中途中断下次会自动断点续传）。",
                ),
                flush=True,
            )

            def _bg_worker():
                try:
                    for plan in bg_plans:
                        try:
                            self._execute_repo_sync(plan, background=True)
                        except Exception as bg_exc:
                            self._bg_log(
                                _l(
                                    f"[warn] Background backup failed for {{plan['repo_id']}}: {{bg_exc}}",
                                    f"[warn] 后台备份 {{plan['repo_id']}} 失败：{{bg_exc}}",
                                )
                            )
                finally:
                    for rid in bg_repo_ids:
                        inflight_repos.discard(rid)
                    self._token = ""
                    sess = getattr(self._tls, "session", None)
                    if sess is not None and hasattr(sess, "close"):
                        try:
                            sess.close()
                        except Exception:
                            pass

            bg_thread = _th.Thread(target=_bg_worker, name="colab-drive-bg-sync", daemon=True)
            bg_thread.start()
            return bg_thread

        def pull_ultralytics_weight(self, filename):
            ul_id = self._meta.get("ultralytics_folder_id")
            if not ul_id:
                return False
            found = self._find_child(ul_id, filename)
            if not found:
                return False
            dst = os.path.join(self._local_dirs["ultralytics"], filename)
            self._download_file(found["id"], dst, expected_size=int(found["size"]) if found.get("size") else None, label=filename)
            self.hit_any = True
            return True

        def push_ultralytics_weight(self, local_path):
            if not os.path.isfile(local_path):
                return
            ul_id = self._meta.get("ultralytics_folder_id")
            if not ul_id:
                return
            fname = os.path.basename(local_path)
            sz = os.path.getsize(local_path)
            found = self._find_child(ul_id, fname)
            if found and found.get("size") and int(found["size"]) == sz:
                return
            try:
                print(
                    _l(
                        f"[drive-api] Backing up weight {{fname}} ({{self._fmt_sz(sz)}}) to Google Drive…",
                        f"[drive-api] 正在备份权重 {{fname}}（{{self._fmt_sz(sz)}}）到 Google Drive…",
                    ),
                    flush=True,
                )
                self._upload_file_resumable(ul_id, fname, local_path, existing_file_id=found["id"] if found else None)
            except Exception as exc:
                print(
                    _l(
                        f"[warn] Failed to back up {{fname}} to Google Drive: {{exc}}",
                        f"[warn] 备份 {{fname}} 到 Google Drive 失败：{{exc}}",
                    ),
                    flush=True,
                )

    def _install_drive_api_hf_shim(client):
        try:
            import huggingface_hub as _hf
            import huggingface_hub.file_download as _hfd
        except Exception:
            return
        _hf._colab_panel_active_drive_client = client
        if getattr(_hf, "_colab_panel_drive_api_shim", False):
            return
        _orig_hf_dl = _hf.hf_hub_download
        _orig_snap_dl = getattr(_hf, "snapshot_download", None)

        def _snap_marker(kw):
            sig_payload = json.dumps(
                {{
                    "allow": kw.get("allow_patterns"),
                    "ignore": kw.get("ignore_patterns"),
                    "rev": kw.get("revision"),
                }},
                sort_keys=True,
                default=str,
            )
            return "snap_" + hashlib.sha256(sig_payload.encode("utf-8")).hexdigest()[:12]

        def _api_hf_hub_download(*args, **kwargs):
            active = getattr(_hf, "_colab_panel_active_drive_client", None)
            if active is None or kwargs.get("local_files_only") or kwargs.get("force_download"):
                return _orig_hf_dl(*args, **kwargs)
            repo_id = args[0] if len(args) > 0 else kwargs.get("repo_id")
            filename = args[1] if len(args) > 1 else kwargs.get("filename")
            subfolder = kwargs.get("subfolder")
            local_kw = dict(kwargs)
            local_kw["local_files_only"] = True
            try:
                hit_local = _orig_hf_dl(*args, **local_kw)
                if hit_local and os.path.isfile(hit_local) and os.path.getsize(hit_local) > 0:
                    return hit_local
            except Exception:
                pass
            if repo_id and filename:
                try:
                    pulled = active.pull_single_file(
                        repo_id,
                        filename,
                        subfolder=subfolder,
                        revision=kwargs.get("revision"),
                    )
                    if isinstance(pulled, str) and os.path.isfile(pulled):
                        if not kwargs.get("local_dir"):
                            return pulled
                        hit_drive = _orig_hf_dl(*args, **local_kw)
                        if hit_drive and os.path.isfile(hit_drive) and os.path.getsize(hit_drive) > 0:
                            return hit_drive
                except Exception as pull_exc:
                    print(
                        _l(
                            f"[warn] Failed to pull {{repo_id}}/{{filename}} from Google Drive; falling back to remote download: {{pull_exc}}",
                            f"[warn] 从 Google Drive 拉取 {{repo_id}}/{{filename}} 失败，回退远端下载：{{pull_exc}}",
                        ),
                        flush=True,
                    )
                if str(filename).endswith((".gguf", ".safetensors", ".bin", ".pt", ".onnx")):
                    print(
                        _l(
                            f"[drive-api] {{repo_id}}/{{filename}} not cached in Google Drive; downloading and syncing to Drive…",
                            f"[drive-api] Google Drive 未缓存 {{repo_id}}/{{filename}}，正在从远端下载并同步到 Drive…",
                        ),
                        flush=True,
                    )
                active.mark_touched(repo_id)
            return _orig_hf_dl(*args, **kwargs)

        _hf.hf_hub_download = _api_hf_hub_download
        _hfd.hf_hub_download = _api_hf_hub_download

        try:
            import huggingface_hub._snapshot_download as _snap_mod
        except Exception:
            _snap_mod = sys.modules.get("huggingface_hub._snapshot_download")
        if _snap_mod is not None and hasattr(_snap_mod, "hf_hub_download"):
            _snap_mod.hf_hub_download = _api_hf_hub_download

        if callable(_orig_snap_dl):

            def _api_snapshot_download(*args, **kwargs):
                active = getattr(_hf, "_colab_panel_active_drive_client", None)
                if active is None or kwargs.get("local_files_only") or kwargs.get("force_download"):
                    return _orig_snap_dl(*args, **kwargs)
                repo_id = args[0] if len(args) > 0 else kwargs.get("repo_id")
                marker = _snap_marker(kwargs)
                local_kw = dict(kwargs)
                local_kw["local_files_only"] = True
                if repo_id:
                    try:
                        is_complete = active.pull_snapshot(repo_id, marker)
                        if is_complete:
                            return _orig_snap_dl(*args, **local_kw)
                    except Exception as pull_exc:
                        print(
                            _l(
                                f"[warn] Failed to pull {{repo_id}} from Google Drive; falling back to remote download: {{pull_exc}}",
                                f"[warn] 从 Google Drive 拉取 {{repo_id}} 失败，回退远端下载：{{pull_exc}}",
                            ),
                            flush=True,
                        )
                    print(
                        _l(
                            f"[drive-api] {{repo_id}} not fully cached in Google Drive; downloading missing files and syncing to Drive…",
                            f"[drive-api] Google Drive 尚未完整缓存 {{repo_id}}，正在从远端补齐并同步到 Drive…",
                        ),
                        flush=True,
                    )
                    active.mark_touched(repo_id, marker_name=marker)
                return _orig_snap_dl(*args, **kwargs)

            _hf.snapshot_download = _api_snapshot_download
            if _snap_mod is not None and hasattr(_snap_mod, "snapshot_download"):
                _snap_mod.snapshot_download = _api_snapshot_download

        # Patch already-imported direct references inside diffusers/transformers if present
        for _mod_name in (
            "diffusers.utils.hub_utils",
            "diffusers.pipelines.pipeline_utils",
            "diffusers.models.modeling_utils",
            "diffusers.modular_pipelines.modular_pipeline",
            "transformers.utils.hub",
        ):
            _m = sys.modules.get(_mod_name)
            if _m is None:
                continue
            if getattr(_m, "hf_hub_download", None) is _orig_hf_dl:
                setattr(_m, "hf_hub_download", _api_hf_hub_download)
            if callable(_orig_snap_dl) and getattr(_m, "snapshot_download", None) is _orig_snap_dl:
                setattr(_m, "snapshot_download", _hf.snapshot_download)

        _hf._colab_panel_drive_api_shim = True

    import threading as _hb_threading
    _hb_stop = _hb_threading.Event()
    print("COLAB_HEARTBEAT", flush=True)

    def _hb_loop():
        while not _hb_stop.wait(15.0):
            try:
                print("COLAB_HEARTBEAT", flush=True)
            except Exception:
                break

    _hb_thread = _hb_threading.Thread(target=_hb_loop, daemon=True)
    _hb_thread.start()
    _drive_client = None
    _bg_sync_thread = None

    try:
        os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
        os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
        if hf_token:
            os.environ.pop("HF_HUB_DISABLE_IMPLICIT_TOKEN", None)
        else:
            os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
        if cache_dirs:
            for d in cache_dirs.values():
                os.makedirs(d, exist_ok=True)
            os.environ["COLAB_DRIVE_CACHE"] = cache_dirs["root"]
            os.environ["HF_HOME"] = cache_dirs["hf"]
            os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dirs["hf"]
            os.environ["HF_HUB_DISABLE_SYMLINKS"] = "1"
            os.environ["HF_HUB_DISABLE_SHARED_BLOBS"] = "1"
            os.environ["UV_CACHE_DIR"] = cache_dirs["wheels"]
            os.environ["PIP_CACHE_DIR"] = cache_dirs["wheels"]
            os.environ["YOLO_CONFIG_DIR"] = cache_dirs["ultralytics"]
            os.environ["TORCH_HOME"] = cache_dirs["torch"]
            os.environ["COLAB_DRIVE_NOTEBOOKS"] = cache_dirs["notebooks"]
            os.environ["COLAB_DRIVE_OUTPUTS"] = cache_dirs["outputs"]
            os.environ["COLAB_DRIVE_DATASETS"] = cache_dirs["datasets"]
            _repair_drive_hf_shared_blobs(cache_dirs["hf"])
            _hhc = sys.modules.get("huggingface_hub.constants")
            if _hhc is not None:
                setattr(_hhc, "HF_HUB_DISABLE_SYMLINKS", True)
                setattr(_hhc, "HF_HUB_DISABLE_SHARED_BLOBS", True)
            _hfd = sys.modules.get("huggingface_hub.file_download")
            if _hfd is not None:
                setattr(_hfd, "are_symlinks_supported", lambda *a, **kw: False)
                _sym_cache = getattr(_hfd, "_are_symlinks_supported_in_dir", None)
                if isinstance(_sym_cache, dict):
                    _sym_cache.clear()

        prev_state = globals().get("_PANEL_STATE")
        if isinstance(prev_state, dict) and prev_state.get("key") == cache_key:
            warm_ok = True if runner != "sglang" else _sglang_healthy()
            if warm_ok:
                print(
                    "COLAB_RESULT "
                    + json.dumps(
                        {{
                            "gpu": prev_state.get("gpu") or _detect_gpu_name(),
                            "task": prev_state.get("task"),
                            "runner": runner,
                            "cache_source": "memory",
                            "installed_packages": [],
                        }},
                        ensure_ascii=False,
                    )
                )
                return

        _cleanup_previous()

        missing = []
        for mod_name, pkg_spec in required_pkgs:
            if importlib.util.find_spec(mod_name) is None:
                missing.append(pkg_spec)
        for spec in extra_packages:
            if spec in missing:
                continue
            has_constraint = any(ch in spec for ch in "[]=<>!~")
            if has_constraint:
                missing.append(spec)
                continue
            mod_probe = spec.replace("-", "_")
            if importlib.util.find_spec(mod_probe) is not None:
                continue
            try:
                importlib.metadata.distribution(spec)
                continue
            except Exception:
                pass
            missing.append(spec)

        installed_packages = _install_packages(missing, best_effort=False)

        if enable_hf_transfer and importlib.util.find_spec("hf_transfer") is None:
            hf_installed = _install_packages(["hf_transfer"], best_effort=True)
            if hf_installed:
                installed_packages.extend(hf_installed)
            else:
                os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
                print("[warn] hf_transfer unavailable; continuing with standard Hugging Face download")

        if _drive_api_mode:
            _drive_client = _DriveApiCacheClient(
                _drive_auth_info["access_token"],
                _drive_auth_info.get("quota_project"),
                drive_segments,
                cache_dirs,
            )
            _install_drive_api_hf_shim(_drive_client)
            if runner == "ultralytics" and selection_source != "huggingface" and model_name:
                _drive_client.pull_ultralytics_weight(os.path.basename(model_name))
            elif runner == "sglang" and model_name and "/" in model_name:
                try:
                    _drive_client.pull_snapshot(model_name, "sglang")
                except Exception as _sg_exc:
                    print(
                        _l(
                            f"[warn] sglang Google Drive cache prefetch failed: {{_sg_exc}}",
                            f"[warn] sglang 预拉取 Google Drive 缓存失败：{{_sg_exc}}",
                        ),
                        flush=True,
                    )
            cache_source = "drive" if (_drive_client.hit_any or _has_preexisting_drive_cache()) else "hub"
        else:
            cache_source = "drive" if _has_preexisting_drive_cache() else "hub"
            if cache_dirs:
                _log_drive_cache_summary(cache_dirs["hf"])
            _install_drive_first_hf_shim()
            _install_drive_safetensors_shim()

{indented_body}

        if _drive_client is not None:
            if runner == "ultralytics" and selection_source != "huggingface" and model_name:
                _drive_client.push_ultralytics_weight(os.path.join(cache_dirs["ultralytics"], os.path.basename(model_name)))
            _bg_sync_thread = _drive_client.sync_touched_repos()
            if _drive_client.hit_any:
                cache_source = "drive"

        def _detect_local_service(_ps):
            _port = None
            _model = None
            if not isinstance(_ps, dict):
                return None, None
            _inner = _ps.get("state") if isinstance(_ps.get("state"), dict) else {{}}
            _eng = _inner.get("engine") if isinstance(_inner.get("engine"), dict) else {{}}
            for _cand_url in (
                _inner.get("service_url"),
                _inner.get("service_root"),
                _eng.get("root"),
                _eng.get("base_url"),
                _eng.get("url"),
                _inner.get("base_url"),
                _inner.get("url"),
                _ps.get("url"),
            ):
                if isinstance(_cand_url, str) and _cand_url.strip():
                    try:
                        from urllib.parse import urlsplit as _us
                        _sp = _us(_cand_url.strip())
                        if _sp.scheme in ("http", "https") and (_sp.hostname in ("127.0.0.1", "localhost")) and _sp.port and 1024 <= int(_sp.port) <= 65535:
                            _port = int(_sp.port)
                            break
                    except Exception:
                        pass
            if _port is None:
                for _cand_port in (_inner.get("service_port"), _eng.get("port"), _inner.get("port")):
                    try:
                        _p = int(_cand_port)
                        if 1024 <= _p <= 65535:
                            _port = _p
                            break
                    except Exception:
                        pass
            for _cand_m in (
                _inner.get("service_model"),
                _eng.get("served_name"),
                _eng.get("model"),
                _inner.get("served_name"),
                _ps.get("model_name"),
            ):
                if isinstance(_cand_m, str) and _cand_m.strip():
                    _model = _cand_m.strip()
                    break
            return _port, _model

        new_state["cache_dirs"] = dict(cache_dirs) if cache_dirs else None
        new_state["drive_mode"] = "drive_api" if _drive_api_mode else ("fuse" if cache_dirs else None)
        new_state["drive_display_root"] = drive_display_root if cache_dirs else None
        new_state["drive_meta"] = dict(_drive_client._meta) if _drive_client is not None else None
        _svc_port, _svc_model = _detect_local_service(new_state)
        globals()["_PANEL_STATE"] = new_state
        _load_out = {{
            "gpu": new_state.get("gpu") or _detect_gpu_name(),
            "task": new_state.get("task"),
            "runner": runner,
            "cache_source": cache_source,
            "installed_packages": installed_packages,
        }}
        if _svc_port is not None:
            _load_out["service_port"] = _svc_port
            _load_out["service_url"] = f"http://127.0.0.1:{{_svc_port}}"
            if _svc_model:
                _load_out["service_model"] = _svc_model
        print(
            "COLAB_RESULT "
            + json.dumps(
                _load_out,
                ensure_ascii=False,
            )
        )
    finally:
        _hb_stop.set()
        _hb_thread.join(timeout=0.5)
        hf_token = None
        _raw_drive_auth = None
        _drive_auth_info = None
        _hf_mod = sys.modules.get("huggingface_hub")
        if _hf_mod is not None and hasattr(_hf_mod, "_colab_panel_active_drive_client"):
            _hf_mod._colab_panel_active_drive_client = None
        if _drive_client is not None and _bg_sync_thread is None:
            _drive_client._token = ""
        globals().pop("_drive_api_auth_json", None)
        globals().pop("hf_read", None)
        globals().pop("HF_TOKEN", None)
        os.environ.pop("HF_TOKEN", None)


_panel_run_load()
del _panel_run_load
"""
    return script


def _transformers_infer_body() -> str:
    return textwrap.dedent(
        """\
        import torch

        options = dict(payload.get("parameters") or {})
        raw_input = payload.get("inputs", payload.get("prompt"))
        messages = payload.get("messages")
        mode = state.get("mode", "pipeline")
        artifacts = []

        def _load_pil_images():
            from PIL import Image

            imgs = []
            if payload.get("image_base64"):
                raw_bytes = base64.b64decode(payload["image_base64"])
                imgs.append(Image.open(io.BytesIO(raw_bytes)).convert("RGB"))
            for item in staged_files:
                mime = str(item.get("mime") or "")
                if mime.startswith("image/") and item.get("path"):
                    imgs.append(Image.open(item["path"]).convert("RGB"))
            return imgs

        def _normalize_messages(raw_msgs, extra_images):
            from PIL import Image

            norm = []
            for msg in raw_msgs:
                if not isinstance(msg, dict):
                    norm.append(msg)
                    continue
                content = msg.get("content")
                if isinstance(content, list):
                    blocks = []
                    for blk in content:
                        if isinstance(blk, dict) and blk.get("type") == "image_url":
                            url = (blk.get("image_url") or {}).get("url", "")
                            if isinstance(url, str) and url.startswith("data:") and ";base64," in url:
                                b64_part = url.split(";base64,", 1)[1]
                                img = Image.open(io.BytesIO(base64.b64decode(b64_part))).convert("RGB")
                                blocks.append({"type": "image", "image": img})
                                continue
                        blocks.append(blk)
                    norm.append({**msg, "content": blocks})
                else:
                    norm.append(dict(msg))
            if extra_images:
                target_idx = None
                for idx in range(len(norm) - 1, -1, -1):
                    if isinstance(norm[idx], dict) and norm[idx].get("role") == "user":
                        target_idx = idx
                        break
                img_blocks = [{"type": "image", "image": img} for img in extra_images]
                if target_idx is None:
                    norm.append({"role": "user", "content": img_blocks})
                else:
                    existing = norm[target_idx].get("content")
                    if isinstance(existing, list):
                        norm[target_idx]["content"] = list(existing) + img_blocks
                    else:
                        text_blk = [{"type": "text", "text": str(existing or "")}] if existing else []
                        norm[target_idx]["content"] = img_blocks + text_blk
            return norm

        def _extract_text(ans):
            if isinstance(ans, str):
                return ans
            if isinstance(ans, list) and ans:
                first = ans[0]
                if isinstance(first, dict):
                    if "generated_text" in first:
                        gen = first["generated_text"]
                        if isinstance(gen, list) and gen:
                            last_msg = gen[-1]
                            if isinstance(last_msg, dict) and "content" in last_msg:
                                content = last_msg["content"]
                                if isinstance(content, list):
                                    return "\\n".join(
                                        str(b.get("text", "")) for b in content if isinstance(b, dict) and "text" in b
                                    )
                                return str(content)
                        return str(gen)
                    for key in ("summary_text", "translation_text", "text", "answer"):
                        if key in first and isinstance(first[key], str):
                            return first[key]
            if isinstance(ans, dict):
                for key in ("text", "answer", "generated_text"):
                    if key in ans and isinstance(ans[key], str):
                        return ans[key]
            return json.dumps(ans, ensure_ascii=False, default=str)

        if mode == "causal_lm":
            mdl = state["model"]
            tok = state["tokenizer"]
            if messages:
                if hasattr(tok, "apply_chat_template"):
                    prompt_text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                else:
                    prompt_text = "\\n".join(
                        f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages if isinstance(m, dict)
                    )
            else:
                prompt_text = str(raw_input if raw_input is not None else "")
            enc = tok(prompt_text, return_tensors="pt")
            dev = getattr(mdl, "device", None)
            if dev is not None:
                if hasattr(enc, "to"):
                    enc = enc.to(dev)
                elif isinstance(enc, dict):
                    enc = {k: (v.to(dev) if hasattr(v, "to") else v) for k, v in enc.items()}
            with torch.inference_mode():
                out_ids = mdl.generate(**enc, **options)
            input_len = enc["input_ids"].shape[-1] if hasattr(enc["input_ids"], "shape") else len(enc["input_ids"][0])
            gen_ids = out_ids[0][input_len:]
            text = tok.decode(gen_ids, skip_special_tokens=True)
            tokens = int(gen_ids.shape[-1]) if hasattr(gen_ids, "shape") else len(gen_ids)
            value = {"generated_text": text}
        else:
            pipe = state["pipeline"]
            task = getattr(pipe, "task", None) or state.get("task") or ""
            has_images = bool(payload.get("image_base64")) or any(
                str(f.get("mime") or "").startswith("image/") for f in staged_files
            )
            images = _load_pil_images() if has_images else []
            audio_paths = [
                f["path"] for f in staged_files if str(f.get("mime") or "").startswith("audio/") and f.get("path")
            ]
            other_paths = [
                f["path"]
                for f in staged_files
                if f.get("path")
                and not str(f.get("mime") or "").startswith("image/")
                and not str(f.get("mime") or "").startswith("audio/")
            ]

            if messages:
                value_in = _normalize_messages(messages, images)
            elif images:
                if task == "image-text-to-text":
                    content_blocks = [{"type": "image", "image": img} for img in images]
                    content_blocks.append({"type": "text", "text": str(raw_input or "")})
                    value_in = [{"role": "user", "content": content_blocks}]
                else:
                    value_in = images[0] if len(images) == 1 else images
            elif audio_paths:
                value_in = audio_paths[0] if len(audio_paths) == 1 else audio_paths
            elif other_paths and raw_input is None:
                value_in = other_paths[0] if len(other_paths) == 1 else other_paths
            else:
                value_in = raw_input

            with torch.inference_mode():
                answer = pipe(value_in, **options)

            pil_img_cls = None
            try:
                from PIL import Image as _PILImgMod
                pil_img_cls = _PILImgMod.Image
            except Exception:
                pass

            if pil_img_cls is not None and isinstance(answer, pil_img_cls):
                out_path = os.path.join(artifact_dir, "output.png")
                answer.save(out_path, format="PNG")
                artifacts.append({"path": out_path, "name": "output.png", "mime": "image/png", "kind": "image"})
                text = "Generated image: output.png"
                value = {"type": "image", "artifact": "output.png"}
                tokens = None
            else:
                text = _extract_text(answer)
                value = answer
                tok = getattr(pipe, "tokenizer", None)
                if text and tok is not None and hasattr(tok, "encode"):
                    try:
                        tokens = len(tok.encode(text, add_special_tokens=False))
                    except Exception:
                        tokens = None
                else:
                    tokens = None

        panel_output = {"text": text, "value": value, "tokens": tokens, "artifacts": artifacts}
        """
    )


def _sglang_infer_body() -> str:
    return textwrap.dedent(
        """\
        import urllib.error
        import urllib.request

        base_url = str(state.get("url") or "http://127.0.0.1:30000").rstrip("/")
        options = dict(payload.get("parameters") or {})
        raw_input = payload.get("inputs", payload.get("prompt"))
        messages = payload.get("messages")

        def _detect_img_mime(raw_bytes):
            if raw_bytes.startswith(b"\\xff\\xd8\\xff"):
                return "image/jpeg"
            if raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
                return "image/webp"
            return "image/png"

        image_uris = []
        if payload.get("image_base64"):
            raw_b64 = payload["image_base64"]
            img_mime = _detect_img_mime(base64.b64decode(raw_b64))
            image_uris.append(f"data:{img_mime};base64,{raw_b64}")
        for item in staged_files:
            mime = str(item.get("mime") or "")
            if mime.startswith("image/") and item.get("path"):
                with open(item["path"], "rb") as rf:
                    encoded = base64.b64encode(rf.read()).decode("ascii")
                image_uris.append(f"data:{mime};base64,{encoded}")

        use_completions = (
            messages is None
            and not image_uris
            and (
                payload.get("endpoint") == "completions"
                or any(k in options for k in ("suffix", "echo", "best_of"))
            )
        )

        req_body = dict(options)
        req_body.setdefault("model", state.get("model_name"))
        req_body["stream"] = False

        if use_completions:
            endpoint_url = base_url + "/v1/completions"
            req_body["prompt"] = str(raw_input if raw_input is not None else "")
        else:
            endpoint_url = base_url + "/v1/chat/completions"
            if messages is not None:
                req_messages = [dict(m) if isinstance(m, dict) else m for m in messages]
            else:
                req_messages = [{"role": "user", "content": str(raw_input if raw_input is not None else "")}]
            if image_uris:
                img_blocks = [{"type": "image_url", "image_url": {"url": uri}} for uri in image_uris]
                target_idx = None
                for idx in range(len(req_messages) - 1, -1, -1):
                    if isinstance(req_messages[idx], dict) and req_messages[idx].get("role") == "user":
                        target_idx = idx
                        break
                if target_idx is None:
                    req_messages.append({"role": "user", "content": img_blocks})
                else:
                    existing = req_messages[target_idx].get("content")
                    if isinstance(existing, list):
                        req_messages[target_idx]["content"] = list(existing) + img_blocks
                    else:
                        blocks = []
                        if existing is not None and existing != "":
                            blocks.append({"type": "text", "text": str(existing)})
                        blocks.extend(img_blocks)
                        req_messages[target_idx]["content"] = blocks
            req_body["messages"] = req_messages

        req = urllib.request.Request(
            endpoint_url,
            data=json.dumps(req_body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                status = getattr(resp, "status", 200)
                raw_resp = resp.read().decode("utf-8", errors="replace")
                if status != 200:
                    raise RuntimeError(f"SGLang returned HTTP {status}: {raw_resp[:1000]}")
        except urllib.error.HTTPError as http_err:
            err_body = ""
            try:
                err_body = http_err.read().decode("utf-8", errors="replace")[:1000]
            except Exception:
                pass
            finally:
                try:
                    http_err.close()
                except Exception:
                    pass
            raise RuntimeError(f"SGLang HTTP {http_err.code}: {err_body}") from None

        data = json.loads(raw_resp)
        choices = data.get("choices") or []
        text = ""
        if choices and isinstance(choices[0], dict):
            first = choices[0]
            msg = first.get("message")
            if isinstance(msg, dict) and msg.get("content") is not None:
                content = msg["content"]
                if isinstance(content, list):
                    text = "\\n".join(
                        str(b.get("text", "")) for b in content if isinstance(b, dict) and "text" in b
                    )
                else:
                    text = str(content)
            elif first.get("text") is not None:
                text = str(first["text"])
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        tokens = usage.get("completion_tokens")
        panel_output = {"text": text, "value": data, "tokens": tokens, "artifacts": []}
        """
    )


def _ultralytics_infer_body() -> str:
    return textwrap.dedent(
        """\
        from PIL import Image

        options = dict(payload.get("parameters") or {})
        input_path = None
        is_video = False
        temp_input_path = None

        for item in staged_files:
            mime = str(item.get("mime") or "")
            if item.get("path") and (mime.startswith("image/") or mime.startswith("video/")):
                input_path = item["path"]
                is_video = mime.startswith("video/")
                break
        if input_path is None and staged_files and staged_files[0].get("path"):
            input_path = staged_files[0]["path"]
            is_video = str(staged_files[0].get("mime") or "").startswith("video/")
        if input_path is None and payload.get("image_base64"):
            fd, temp_input_path = tempfile.mkstemp(prefix="yolo-in-", suffix=".png")
            with os.fdopen(fd, "wb") as wf:
                wf.write(base64.b64decode(payload["image_base64"]))
            input_path = temp_input_path
        if input_path is None and isinstance(payload.get("inputs"), str) and os.path.isfile(payload["inputs"]):
            input_path = payload["inputs"]
        if input_path is None:
            raise ValueError("ultralytics runner requires a staged image or video file (or image_base64).")

        def _plot_to_rgb_image(plotted):
            if isinstance(plotted, Image.Image):
                return plotted
            if getattr(plotted, "ndim", 0) == 3 and plotted.shape[2] == 3:
                return Image.fromarray(plotted[:, :, ::-1])
            return Image.fromarray(plotted)

        try:
            results = state["model"].predict(input_path, **options)
        finally:
            if temp_input_path and os.path.isfile(temp_input_path):
                try:
                    os.remove(temp_input_path)
                except OSError:
                    pass

        boxes = []
        for res in results or []:
            names = getattr(res, "names", None) or getattr(state["model"], "names", None) or {}
            res_boxes = getattr(res, "boxes", None)
            if res_boxes is None:
                continue
            for box in res_boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                raw_xyxy = box.xyxy[0]
                xyxy = [float(x) for x in (raw_xyxy.tolist() if hasattr(raw_xyxy, "tolist") else raw_xyxy)]
                label = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(cls_id)
                boxes.append(
                    {
                        "class_id": cls_id,
                        "label": label,
                        "confidence": round(conf, 6),
                        "xyxy": xyxy,
                    }
                )

        artifacts = []
        if results:
            if is_video and len(results) > 1:
                frames_rgb = []
                for res in results:
                    if hasattr(res, "plot"):
                        plotted = res.plot()
                        frames_rgb.append(plotted[:, :, ::-1] if getattr(plotted, "ndim", 0) == 3 else plotted)
                out_video = os.path.join(artifact_dir, "annotated.mp4")
                video_written = False
                if frames_rgb:
                    try:
                        import imageio
                        imageio.mimsave(out_video, frames_rgb, fps=24)
                        video_written = True
                    except Exception:
                        try:
                            import cv2
                            h, w = frames_rgb[0].shape[:2]
                            writer = cv2.VideoWriter(out_video, cv2.VideoWriter_fourcc(*"mp4v"), 24.0, (w, h))
                            for fr in frames_rgb:
                                writer.write(fr[:, :, ::-1])
                            writer.release()
                            video_written = True
                        except Exception as vid_err:
                            print(f"[warn] Failed to encode annotated video ({vid_err}); saving first frame PNG")
                if video_written:
                    artifacts.append({"path": out_video, "name": "annotated.mp4", "mime": "video/mp4", "kind": "video"})
                elif hasattr(results[0], "plot"):
                    out_png = os.path.join(artifact_dir, "annotated.png")
                    _plot_to_rgb_image(results[0].plot()).save(out_png, format="PNG")
                    artifacts.append({"path": out_png, "name": "annotated.png", "mime": "image/png", "kind": "image"})
            elif hasattr(results[0], "plot"):
                out_png = os.path.join(artifact_dir, "annotated.png")
                _plot_to_rgb_image(results[0].plot()).save(out_png, format="PNG")
                artifacts.append({"path": out_png, "name": "annotated.png", "mime": "image/png", "kind": "image"})

        if boxes:
            summary_items = ", ".join(f"{b['label']} ({b['confidence']:.2f})" for b in boxes[:12])
            text = f"Detected {len(boxes)} object(s): {summary_items}"
        else:
            text = "No objects detected."

        panel_output = {
            "text": text,
            "value": {"boxes": boxes, "count": len(boxes)},
            "tokens": None,
            "artifacts": artifacts,
        }
        """
    )


def _diffusers_infer_body() -> str:
    return textwrap.dedent(
        """\
        import torch
        from PIL import Image

        options = dict(payload.get("parameters") or {})
        call_kwargs = dict(options)
        prompt = payload.get("prompt")
        if prompt is None and isinstance(payload.get("inputs"), str):
            prompt = payload["inputs"]
        if prompt is not None and "prompt" not in call_kwargs:
            call_kwargs["prompt"] = prompt

        if "image" not in call_kwargs:
            if payload.get("image_base64"):
                call_kwargs["image"] = Image.open(
                    io.BytesIO(base64.b64decode(payload["image_base64"]))
                ).convert("RGB")
            else:
                for item in staged_files:
                    if str(item.get("mime") or "").startswith("image/") and item.get("path"):
                        call_kwargs["image"] = Image.open(item["path"]).convert("RGB")
                        break

        with torch.inference_mode():
            out = state["pipeline"](**call_kwargs)

        artifacts = []
        frames_attr = getattr(out, "frames", None)
        images_attr = getattr(out, "images", None)

        if frames_attr:
            frames = frames_attr[0] if isinstance(frames_attr, (list, tuple)) and frames_attr and isinstance(frames_attr[0], (list, tuple)) else frames_attr
            out_path = os.path.join(artifact_dir, "output.mp4")
            fps = int(options.get("fps") or 8)
            try:
                from diffusers.utils import export_to_video
                export_to_video(frames, out_path, fps=fps)
            except Exception:
                import imageio
                imageio.mimsave(out_path, list(frames), fps=fps)
            artifacts.append({"path": out_path, "name": "output.mp4", "mime": "video/mp4", "kind": "video"})
            text = f"Generated video ({len(frames)} frames): output.mp4"
            value = {"type": "video", "frames": len(frames), "artifact": "output.mp4"}
        elif images_attr:
            for idx, img in enumerate(images_attr):
                name = "output.png" if idx == 0 else f"output_{idx + 1}.png"
                out_path = os.path.join(artifact_dir, name)
                img.save(out_path, format="PNG")
                artifacts.append({"path": out_path, "name": name, "mime": "image/png", "kind": "image"})
            names = [a["name"] for a in artifacts]
            text = f"Generated {len(names)} image(s): " + ", ".join(names)
            value = {"type": "image", "count": len(names), "artifacts": names}
        elif isinstance(out, Image.Image):
            out_path = os.path.join(artifact_dir, "output.png")
            out.save(out_path, format="PNG")
            artifacts.append({"path": out_path, "name": "output.png", "mime": "image/png", "kind": "image"})
            text = "Generated 1 image(s): output.png"
            value = {"type": "image", "count": 1, "artifacts": ["output.png"]}
        else:
            raise RuntimeError("Diffusers pipeline returned neither images nor video frames.")

        panel_output = {"text": text, "value": value, "tokens": None, "artifacts": artifacts}
        """
    )


def _custom_infer_body() -> str:
    return textwrap.dedent(
        """\
        artifacts = []

        def add_artifact(path, mime=None, name=None):
            if not isinstance(path, str) or not os.path.isfile(path):
                raise FileNotFoundError(f"Artifact path does not exist: {path!r}")
            safe_name = os.path.basename(name or path)
            if not safe_name:
                raise ValueError("Artifact filename must be non-empty.")
            resolved_mime = mime or mimetypes.guess_type(safe_name)[0] or "application/octet-stream"
            artifacts.append(
                {
                    "path": os.path.abspath(path),
                    "name": safe_name,
                    "mime": resolved_mime,
                    "kind": _guess_kind(resolved_mime),
                }
            )

        custom_ns = {
            "MODEL_NAME": state.get("model_name"),
            "REVISION": state.get("revision"),
            "JOB_ID": payload.get("_job_id"),
            "CACHE_DIR": cache_dirs["hf"] if cache_dirs else None,
            "PAYLOAD": payload,
            "INPUT_FILES": staged_files,
            "PARAMETERS": dict(payload.get("parameters") or {}),
            "LOAD_PARAMETERS": dict(payload.get("load_parameters") or {}),
            "STATE": state["state"],
            "ARTIFACT_DIR": artifact_dir,
            "DRIVE_CACHE_ROOT": cache_dirs["root"] if cache_dirs else None,
            "DRIVE_OUTPUT_DIR": drive_output_dir,
            "DRIVE_OUTPUTS_DIR": cache_dirs["outputs"] if cache_dirs else None,
            "DRIVE_NOTEBOOKS_DIR": cache_dirs["notebooks"] if cache_dirs else None,
            "DRIVE_DATASETS_DIR": cache_dirs["datasets"] if cache_dirs else None,
            "add_artifact": add_artifact,
            "emit_hud": emit_hud,
            "RESULT": None,
        }
        exec(compile(custom_infer_code, "<custom_infer>", "exec"), custom_ns)

        res = custom_ns.get("RESULT")
        tokens = custom_ns.get("TOKENS") if isinstance(custom_ns.get("TOKENS"), int) else None
        if res is None:
            text = ""
            value = None
        elif isinstance(res, str):
            text = res
            value = res
        else:
            value = res
            text = json.dumps(res, ensure_ascii=False, default=str)

        panel_output = {"text": text, "value": value, "tokens": tokens, "artifacts": artifacts}
        """
    )


def build_infer_script(
    runner: str,
    *,
    payload: dict,
    staged_files: list[dict] | None = None,
    custom_infer_code: str = "",
) -> str:
    """Build a self-contained remote Colab kernel script for running inference."""
    runner = _validate_concrete_runner(runner)
    if not isinstance(payload, dict):
        raise ValueError("payload must be a dict.")
    if staged_files is None:
        files: list[dict] = []
    elif isinstance(staged_files, list) and all(isinstance(item, dict) for item in staged_files):
        files = [dict(item) for item in staged_files]
    else:
        raise ValueError("staged_files must be a list of dicts or None.")
    custom_code = _validate_custom_code(custom_infer_code, "custom_infer_code")
    if runner == "custom" and not custom_code.strip():
        raise ValueError("custom runner requires non-empty custom_infer_code.")

    body_builders = {
        "transformers": _transformers_infer_body,
        "sglang": _sglang_infer_body,
        "ultralytics": _ultralytics_infer_body,
        "diffusers": _diffusers_infer_body,
        "custom": _custom_infer_body,
    }
    indented_body = textwrap.indent(body_builders[runner]().rstrip(), "        ")

    script = f"""\
def _panel_run_infer():
    import base64
    import io
    import json
    import mimetypes
    import os
    import shutil
    import tempfile
    import threading as _hb_threading

    runner = {runner!r}
    payload = {payload!r}
    staged_files = {files!r}
    custom_infer_code = {custom_code!r}

    state = globals().get("_PANEL_STATE")
    if not isinstance(state, dict) or state.get("runner") != runner:
        raise RuntimeError(f"Runner {{runner!r}} is not loaded in kernel state.")

    prev_artifact_dir = globals().get("_PANEL_ARTIFACT_DIR")
    if isinstance(prev_artifact_dir, str) and os.path.isdir(prev_artifact_dir):
        shutil.rmtree(prev_artifact_dir, ignore_errors=True)
    artifact_dir = tempfile.mkdtemp(prefix="panel-artifacts-")
    globals()["_PANEL_ARTIFACT_DIR"] = artifact_dir

    cache_dirs = state.get("cache_dirs") if isinstance(state.get("cache_dirs"), dict) else None
    job_id_hint = payload.get("_job_id")
    _save_outputs_opt = payload.get("_save_outputs_to_drive")
    save_outputs_to_drive = bool(cache_dirs) if _save_outputs_opt is None else bool(_save_outputs_opt)
    drive_output_dir = None
    if save_outputs_to_drive and isinstance(job_id_hint, str) and job_id_hint and all(c in "0123456789abcdefABCDEF-_" for c in job_id_hint):
        _out_base = None
        if cache_dirs and isinstance(cache_dirs.get("outputs"), str):
            _out_base = cache_dirs["outputs"]
        else:
            _out_base = (
                "/content/.panel-drive-cache/outputs"
                if os.path.isdir("/content") and os.access("/content", os.W_OK)
                else os.path.join(tempfile.gettempdir(), "panel-drive-outputs")
            )
        if _out_base:
            drive_output_dir = os.path.join(_out_base, job_id_hint)
            os.makedirs(drive_output_dir, exist_ok=True)

    def emit_hud(metrics=None, **kwargs):
        merged = {{}}
        if isinstance(metrics, dict):
            merged.update(metrics)
        if kwargs:
            merged.update(kwargs)
        if merged:
            print("COLAB_HUD " + json.dumps(merged, ensure_ascii=False, default=str), flush=True)

{_GUESS_KIND_SNIPPET}

    _hb_stop = _hb_threading.Event()
    print("COLAB_HEARTBEAT", flush=True)

    def _hb_loop():
        while not _hb_stop.wait(15.0):
            try:
                print("COLAB_HEARTBEAT", flush=True)
            except Exception:
                break

    _hb_thread = _hb_threading.Thread(target=_hb_loop, daemon=True)
    _hb_thread.start()
    try:
{indented_body}
    finally:
        _hb_stop.set()
        _hb_thread.join(timeout=0.5)

    if drive_output_dir and isinstance(panel_output, dict):
        panel_output["drive_output_dir"] = drive_output_dir
        for _art in panel_output.get("artifacts") or []:
            if isinstance(_art, dict) and isinstance(_art.get("path"), str) and os.path.isfile(_art["path"]):
                _dst = os.path.join(drive_output_dir, os.path.basename(_art.get("name") or _art["path"]))
                if os.path.abspath(_art["path"]) != os.path.abspath(_dst):
                    try:
                        shutil.copy2(_art["path"], _dst)
                    except Exception as _copy_err:
                        print(f"[warn] Failed to mirror artifact to Drive: {{_copy_err}}")

    globals()["_PANEL_OUTPUT"] = panel_output
    print(
        "COLAB_RESULT "
        + json.dumps({{"done": True, "tokens": panel_output.get("tokens")}}, ensure_ascii=False)
    )


_panel_run_infer()
del _panel_run_infer
"""
    return script


def build_return_script(
    max_json_bytes: int = 8 * 1024 * 1024,
    max_artifact_bytes: int = 64 * 1024 * 1024,
    chunk_bytes: int = 65536,
    locale: str = "en",
    save_outputs_to_drive: bool | None = None,
    drive_cache_dir: str = DEFAULT_DRIVE_CACHE_DIR,
    inline_artifacts: bool = True,
    inline_threshold_bytes: int = 16384,
) -> str:
    """Build a self-contained remote script to serialize _PANEL_OUTPUT and artifacts."""
    if isinstance(max_json_bytes, bool) or not isinstance(max_json_bytes, int) or max_json_bytes <= 0:
        raise ValueError("max_json_bytes must be a positive integer.")
    if isinstance(max_artifact_bytes, bool) or not isinstance(max_artifact_bytes, int) or max_artifact_bytes <= 0:
        raise ValueError("max_artifact_bytes must be a positive integer.")
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be a positive integer.")
    guess_kind_indented = textwrap.indent(_GUESS_KIND_SNIPPET, "    ")
    is_zh = str(locale or "en").strip().lower().startswith("zh")
    _save_outputs_flag = None if save_outputs_to_drive is None else bool(save_outputs_to_drive)
    _drive_display_root_fallback = validate_drive_cache_dir(drive_cache_dir) if drive_cache_dir else DEFAULT_DRIVE_CACHE_DIR
    _drive_segments_fallback = drive_folder_segments(_drive_display_root_fallback)
    _inline_artifacts = bool(inline_artifacts)
    _inline_threshold = max(0, int(inline_threshold_bytes))

    return f"""\
def _panel_run_return():
    import base64
    import io
    import json
    import mimetypes
    import os
    import threading
    import time
    import uuid

    _is_zh = {is_zh!r}
    max_json_bytes = {max_json_bytes!r}
    max_artifact_bytes = {max_artifact_bytes!r}
    chunk_bytes = {chunk_bytes!r}

    out = globals().get("_PANEL_OUTPUT")
    if not isinstance(out, dict):
        raise RuntimeError("No inference output (_PANEL_OUTPUT) available to return.")

    _hb_stop = threading.Event()
    def _hb_loop():
        while not _hb_stop.wait(15.0):
            try:
                print("COLAB_HEARTBEAT", flush=True)
            except Exception:
                break
    _hb_thread = threading.Thread(target=_hb_loop, daemon=True)
    _hb_thread.start()

    try:
        pil_img_cls = None
        try:
            from PIL import Image as _PILImgMod
            pil_img_cls = _PILImgMod.Image
        except Exception:
            pass

{guess_kind_indented}

        def _serialize(obj):
            if pil_img_cls is not None and isinstance(obj, pil_img_cls):
                buf = io.BytesIO()
                obj.save(buf, format="PNG")
                return {{"mime": "image/png", "base64": base64.b64encode(buf.getvalue()).decode("ascii")}}
            if isinstance(obj, (bytes, bytearray)):
                return {{"base64": base64.b64encode(bytes(obj)).decode("ascii")}}
            if hasattr(obj, "tolist"):
                target = obj
                if hasattr(target, "detach"):
                    target = target.detach()
                if hasattr(target, "cpu"):
                    target = target.cpu()
                return target.tolist()
            raise TypeError("Cannot return " + type(obj).__name__ + " as JSON")

        raw_value = out.get("value")
        value_json = json.dumps(raw_value, ensure_ascii=False, default=_serialize, allow_nan=False)
        if len(value_json.encode("utf-8")) > max_json_bytes:
            raise ValueError(f"Result JSON exceeds {{max_json_bytes}} byte limit.")
        safe_value = json.loads(value_json)

        raw_text = out.get("text")
        if raw_text is None:
            text = ""
        elif isinstance(raw_text, str):
            text = raw_text
        else:
            text = value_json
        if len(text.encode("utf-8")) > max_json_bytes:
            raise ValueError(f"Result text exceeds {{max_json_bytes}} byte limit.")

        tokens = out.get("tokens")
        _inline_artifacts = {_inline_artifacts!r}
        _inline_threshold = {_inline_threshold!r}
        encoded_artifacts = []
        for item in out.get("artifacts") or []:
            if not isinstance(item, dict) or not item.get("path"):
                raise ValueError("Invalid artifact entry in _PANEL_OUTPUT.")
            art_path = item["path"]
            if not os.path.isfile(art_path):
                raise FileNotFoundError(f"Artifact file missing: {{art_path!r}}")
            name = os.path.basename(item.get("name") or art_path)
            file_size = os.path.getsize(art_path)
            if file_size > max_artifact_bytes:
                raise ValueError(
                    f"Artifact {{name!r}} ({{file_size}} bytes) exceeds {{max_artifact_bytes}} byte limit."
                )
            mime = item.get("mime") or mimetypes.guess_type(name)[0] or "application/octet-stream"
            kind = item.get("kind") or _guess_kind(mime)
            if _inline_artifacts or file_size <= _inline_threshold:
                with open(art_path, "rb") as rf:
                    data = rf.read(max_artifact_bytes + 1)
                if len(data) > max_artifact_bytes:
                    raise ValueError(f"Artifact {{name!r}} exceeds {{max_artifact_bytes}} byte limit.")
                encoded_artifacts.append(
                    {{
                        "name": name,
                        "mime": mime,
                        "kind": kind,
                        "base64": base64.b64encode(data).decode("ascii"),
                    }}
                )
            else:
                encoded_artifacts.append(
                    {{
                        "name": name,
                        "mime": mime,
                        "kind": kind,
                        "remote_path": os.path.realpath(art_path),
                        "size": file_size,
                    }}
                )

        payload_result = {{
            "text": text,
            "value": safe_value,
            "tokens": tokens,
            "artifacts": encoded_artifacts,
        }}
        _raw_da = globals().get("_drive_api_auth_json", "")
        _state = globals().get("_PANEL_STATE") if isinstance(globals().get("_PANEL_STATE"), dict) else {{}}
        _out_dir = out.get("_drive_synced_dir") or out.get("drive_output_dir")
        _already_synced = bool(out.get("_drive_synced_dir"))
        _save_outputs_flag = {_save_outputs_flag!r}
        _drive_segments_fallback = {_drive_segments_fallback!r}
        _drive_display_root_fallback = {_drive_display_root_fallback!r}
        try:
            _should_sync_outputs = (
                (_state.get("drive_mode") == "drive_api")
                if _save_outputs_flag is None
                else bool(_save_outputs_flag)
            )
            if not _already_synced and _out_dir and isinstance(_out_dir, str) and os.path.isdir(_out_dir) and _should_sync_outputs and _raw_da:
                try:
                    _da = json.loads(_raw_da)
                    _tok = _da.get("access_token") if isinstance(_da, dict) else None
                    _qp = _da.get("quota_project") if isinstance(_da, dict) else None
                    _meta = _state.get("drive_meta") if isinstance(_state.get("drive_meta"), dict) else {{}}
                    _outputs_fid = _meta.get("outputs_folder_id")
                    _job_folder_name = os.path.basename(_out_dir.rstrip("/"))
                    _local_files = []
                    for _walk_root, _walk_dirs, _walk_names in os.walk(_out_dir):
                        _walk_dirs[:] = sorted(d for d in _walk_dirs if d and not d.startswith(".") and d != "__pycache__")
                        for _fn in sorted(_walk_names):
                            if not _fn or _fn.startswith(".") or _fn.endswith(".tmp"):
                                continue
                            _full = os.path.join(_walk_root, _fn)
                            if os.path.isfile(_full):
                                _rel = os.path.relpath(_full, _out_dir).replace(os.sep, "/")
                                _local_files.append((_rel, _full))
                    if _tok and _job_folder_name and _local_files:
                        import requests as _req
                        _s = _req.Session()
                        _s.headers["Authorization"] = "Bearer " + _tok
                        if _qp:
                            _s.headers["X-Goog-User-Project"] = _qp
                        _f_url = "https://www.googleapis.com/drive/v3/files"
                        _u_url = "https://www.googleapis.com/upload/drive/v3/files"
                        _fmime = "application/vnd.google-apps.folder"
                        _esc = lambda v: str(v).replace("\\\\", "\\\\\\\\").replace("'", "\\\\'")
                        _folder_cache = {{}}

                        def _ensure_drive_dir(_parent_id, _name):
                            _ck = (_parent_id, _name)
                            if _ck in _folder_cache:
                                return _folder_cache[_ck]
                            _q = f"'{{_esc(_parent_id)}}' in parents and trashed = false and name = '{{_esc(_name)}}' and mimeType = '{{_fmime}}'"
                            _r = _s.get(_f_url, params={{"q": _q, "fields": "files(id)"}}, timeout=(10, 30))
                            _items = _r.json().get("files") if _r.ok else []
                            if _items:
                                _fid = _items[0]["id"]
                            else:
                                _cr = _s.post(_f_url, params={{"fields": "id"}}, json={{"name": _name, "mimeType": _fmime, "parents": [_parent_id]}}, timeout=(10, 30))
                                _fid = _cr.json()["id"] if _cr.ok else None
                            if _fid:
                                _folder_cache[_ck] = _fid
                            return _fid

                        if not _outputs_fid:
                            _cur_fid = "root"
                            for _seg in list(_drive_segments_fallback) + ["outputs"]:
                                _cur_fid = _ensure_drive_dir(_cur_fid, _seg)
                                if not _cur_fid:
                                    break
                            _outputs_fid = _cur_fid
                            if _outputs_fid and isinstance(_state, dict):
                                if not isinstance(_state.get("drive_meta"), dict):
                                    _state["drive_meta"] = {{}}
                                _state["drive_meta"]["outputs_folder_id"] = _outputs_fid
                        _j_fid = _ensure_drive_dir(_outputs_fid, _job_folder_name) if _outputs_fid else None
                        if _j_fid:
                            _uploaded_cnt = 0
                            _chunk_sz = 16 * 1024 * 1024
                            for _rel, _fp in _local_files:
                                _parts = _rel.split("/")
                                _parent_fid = _j_fid
                                for _seg in _parts[:-1]:
                                    _parent_fid = _ensure_drive_dir(_parent_fid, _seg)
                                    if not _parent_fid:
                                        break
                                if not _parent_fid:
                                    continue
                                _fname = _parts[-1]
                                _sz = os.path.getsize(_fp)
                                _mime = mimetypes.guess_type(_fp)[0] or "application/octet-stream"
                                _ih = {{
                                    "Content-Type": "application/json; charset=UTF-8",
                                    "X-Upload-Content-Type": _mime,
                                    "X-Upload-Content-Length": str(_sz),
                                }}
                                _ri = _s.post(_u_url, params={{"uploadType": "resumable", "fields": "id"}}, headers=_ih, data=json.dumps({{"name": _fname, "parents": [_parent_fid]}}).encode("utf-8"), timeout=(10, 30))
                                _loc = _ri.headers.get("Location") if _ri.ok else None
                                if not _loc:
                                    continue
                                if _sz == 0:
                                    _ur = _s.put(_loc, headers={{"Content-Length": "0"}}, data=b"", timeout=(15, 60))
                                    if _ur.ok:
                                        _uploaded_cnt += 1
                                else:
                                    _ok_file = False
                                    with open(_fp, "rb") as _rf:
                                        _off = 0
                                        while _off < _sz:
                                            _chunk = _rf.read(_chunk_sz)
                                            if not _chunk:
                                                break
                                            _end = _off + len(_chunk) - 1
                                            _ur = _s.put(
                                                _loc,
                                                headers={{
                                                    "Content-Length": str(len(_chunk)),
                                                    "Content-Range": f"bytes {{_off}}-{{_end}}/{{_sz}}",
                                                    "Content-Type": _mime,
                                                }},
                                                data=_chunk,
                                                timeout=(15, 180),
                                            )
                                            if _ur.status_code in (200, 201):
                                                _ok_file = True
                                                break
                                            if _ur.status_code != 308:
                                                break
                                            _off += len(_chunk)
                                    if _ok_file:
                                        _uploaded_cnt += 1
                            _disp_root = _state.get("drive_display_root") or _drive_display_root_fallback
                            if _disp_root:
                                _out_dir = f"{{_disp_root}}/outputs/{{_job_folder_name}}"
                            if _uploaded_cnt:
                                out["_drive_synced_dir"] = _out_dir
                                print(
                                    (
                                        f"[drive-api] 已同步 {{_uploaded_cnt}} 个输出文件到 Google Drive：{{_out_dir}}"
                                        if _is_zh
                                        else f"[drive-api] Synced {{_uploaded_cnt}} output file(s) to Google Drive: {{_out_dir}}"
                                    ),
                                    flush=True,
                                )
                except Exception as _up_err:
                    print(
                        (
                            f"[warn] 同步输出产物到 Google Drive 失败：{{_up_err}}"
                            if _is_zh
                            else f"[warn] Failed to sync output artifacts to Google Drive: {{_up_err}}"
                        ),
                        flush=True,
                    )
        finally:
            _raw_da = None
            globals().pop("_drive_api_auth_json", None)
        if _out_dir:
            payload_result["drive_output_dir"] = _out_dir
        try:
            _ret_ps = globals().get("_PANEL_STATE")
            if isinstance(_ret_ps, dict):
                _ret_in = _ret_ps.get("state") if isinstance(_ret_ps.get("state"), dict) else {{}}
                _ret_eng = _ret_in.get("engine") if isinstance(_ret_in.get("engine"), dict) else {{}}
                _ret_port = None
                for _cu in (_ret_in.get("service_url"), _ret_in.get("service_root"), _ret_eng.get("root"), _ret_eng.get("base_url"), _ret_eng.get("url"), _ret_in.get("base_url"), _ret_in.get("url"), _ret_ps.get("url")):
                    if isinstance(_cu, str) and _cu.strip():
                        from urllib.parse import urlsplit as _rus
                        _rsp = _rus(_cu.strip())
                        if _rsp.scheme in ("http", "https") and _rsp.hostname in ("127.0.0.1", "localhost") and _rsp.port and 1024 <= int(_rsp.port) <= 65535:
                            _ret_port = int(_rsp.port)
                            break
                if _ret_port is None:
                    for _cp in (_ret_in.get("service_port"), _ret_eng.get("port"), _ret_in.get("port")):
                        try:
                            _pi = int(_cp)
                            if 1024 <= _pi <= 65535:
                                _ret_port = _pi
                                break
                        except Exception:
                            pass
                if _ret_port is not None:
                    payload_result["service_port"] = _ret_port
                    payload_result["service_url"] = f"http://127.0.0.1:{{_ret_port}}"
                    for _cm in (_ret_in.get("service_model"), _ret_eng.get("served_name"), _ret_eng.get("model"), _ret_in.get("served_name"), _ret_ps.get("model_name")):
                        if isinstance(_cm, str) and _cm.strip():
                            payload_result["service_model"] = _cm.strip()
                            break
        except Exception:
            pass
        _raw_json = json.dumps(payload_result, ensure_ascii=False, allow_nan=False)
        if len(_raw_json) <= chunk_bytes:
            print("COLAB_RESULT " + _raw_json, flush=True)
        else:
            _cid = uuid.uuid4().hex[:12]
            _total = (len(_raw_json) + chunk_bytes - 1) // chunk_bytes
            print(f"COLAB_RESULT_BEGIN {{_cid}} {{_total}}", flush=True)
            for _ci in range(_total):
                print(
                    f"COLAB_RESULT_CHUNK {{_cid}} {{_ci}} " + _raw_json[_ci * chunk_bytes : (_ci + 1) * chunk_bytes],
                    flush=True,
                )
                if (_ci + 1) % 8 == 0:
                    time.sleep(0.01)
            print(f"COLAB_RESULT_END {{_cid}}", flush=True)
    finally:
        _hb_stop.set()


_panel_run_return()
del _panel_run_return
"""
