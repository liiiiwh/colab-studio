"""Notebook App persistence, validation, run-payload mapping, ipynb export, and Google Drive sync."""
from __future__ import annotations

import ast
import builtins
import copy
import json
from concurrent.futures import ThreadPoolExecutor
import logging
import math
import os
import random
import re
import shlex
import threading
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import uuid4

import requests

from colab_backend import (
    Problem,
    is_valid_gpu_accelerator,
    live_gpu_catalog,
    redact_secrets,
    spec_vram_gb,
    standard_gpu_catalog,
)
from runners import DEFAULT_DRIVE_CACHE_DIR, SUPPORTED_RUNNERS, validate_extra_packages

logger = logging.getLogger(__name__)

NOTEBOOK_KINDS: tuple[str, ...] = ("inference", "training", "finetune", "custom")
UI_FIELD_TYPES: tuple[str, ...] = (
    "textarea",
    "text",
    "number",
    "seed",
    "slider",
    "select",
    "checkbox",
    "image",
    "video",
    "audio",
    "file",
)
UI_FIELD_TARGETS: tuple[str, ...] = ("prompt", "parameters", "load_parameters", "files")
UI_OUTPUT_TYPES: tuple[str, ...] = ("text", "image", "video", "audio", "boxes", "json", "file", "html", "3d", "mixed")
VALID_GPUS: tuple[str, ...] = ("AUTO", "T4", "L4", "G4", "A100", "H100")
VALID_SHAPES: tuple[str, ...] = ("SHAPE_STANDARD", "SHAPE_HIGHMEM")
MAX_CHAT_HISTORY: int = 100
_MAX_PREVIEW_HTML_BYTES: int = 65536

_VALID_RUNNERS: tuple[str, ...] = ("auto",) + tuple(SUPPORTED_RUNNERS)
_NB_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_FIELD_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")
_MAX_CODE_BYTES = 128 * 1024
_MAX_PARAMS_BYTES = 65536
_FORBIDDEN_PARAM_KEYS = frozenset({"token", "hf_token"})
_SINGLE_SHAPE_GPUS = frozenset({"L4", "H100", "G4"})
_PLATFORM_UI_INPUT_NAMES = frozenset({
    "spec",
    "gpu",
    "accelerator",
    "shape",
    "candidate_specs",
    "auto_gpu",
    "keep_alive_seconds",
    "keep_alive",
    "use_drive_cache",
    "drive_cache_dir",
    "hf_token",
    "token",
    "confirm_cu",
    "confirmed_positive_balance",
    "allow_hf_runtime",
    "backend",
})
_SECRET_LITERAL_RE = re.compile(
    r"(?:\bhf_[A-Za-z0-9]{10,}\b|\bya29\.[A-Za-z0-9._-]{16,}\b|(?<![A-Za-z0-9])1//[A-Za-z0-9._-]{16,}\b|\bsk-[A-Za-z0-9._-]{16,}\b)"
)
_API_EXAMPLE_PLATFORM_KEY_RE = re.compile(
    r"""["'](?:spec|use_drive_cache|drive_cache_dir|keep_alive_seconds|candidate_specs|auto_gpu|hf_token|confirm_cu|confirmed_positive_balance)["']\s*:"""
)
_PATCHABLE_FIELDS = frozenset({
    "title",
    "description",
    "kind",
    "model",
    "revision",
    "runner",
    "recommended_gpu",
    "recommended_shape",
    "min_vram_gb",
    "extra_packages",
    "trust_remote_code",
    "load_parameters",
    "default_parameters",
    "load_code",
    "run_code",
    "ui_schema",
    "api_example",
})


_VRAM_HINT_RE = re.compile(
    r"(?:需(?:要)?|至少|最低|>=|≥|min(?:imum)?\s*vram|vram)[^\d\n]{0,12}(\d{1,3})\s*g(?:b)?",
    re.IGNORECASE,
)


def estimate_min_vram_gb(nb: dict) -> int:
    """Return hard minimum VRAM requirement (GB) from min_vram_gb or explicit notes, or 0 if unconstrained."""
    if not isinstance(nb, dict):
        return 0
    explicit = nb.get("min_vram_gb")
    if isinstance(explicit, (int, float)) and not isinstance(explicit, bool) and explicit > 0:
        return int(explicit)
    texts = [
        str(((nb.get("ui_schema") or {}).get("notes")) or ""),
        str(nb.get("description") or ""),
    ]
    found = 0
    for txt in texts:
        for m in _VRAM_HINT_RE.finditer(txt):
            val = int(m.group(1))
            if 4 <= val <= 1024 and val > found:
                found = val
    return found


def qualifying_gpu_specs(nb: dict, preferred_spec: dict | None = None) -> list[dict]:
    """Return ordered Colab GPU specs that satisfy this Notebook's VRAM requirement."""
    min_vram = estimate_min_vram_gb(nb)
    catalog = [dict(s["key"]) for s in live_gpu_catalog() if s.get("eligible") and isinstance(s.get("key"), dict)]
    if min_vram > 0:
        # Keep GPUs whose VRAM >= min_vram AND newly launched GPUs whose VRAM is not yet hardcoded (None)
        matching = [s for s in catalog if (spec_vram_gb(s) is None or spec_vram_gb(s) >= min_vram)]
        if matching:
            catalog = matching
        elif catalog:
            max_vram = max((spec_vram_gb(s) or 0) for s in catalog)
            catalog = [s for s in catalog if (spec_vram_gb(s) or 0) >= max_vram]
    if min_vram >= 40:
        # Prefer larger VRAM cards first (unknown new GPUs sort first, then G4 96GB -> H100 80GB -> A100 Highmem 80GB)
        catalog.sort(key=lambda s: (-(spec_vram_gb(s) if spec_vram_gb(s) is not None else 9999), 0 if s.get("accelerator") == "G4" else 1 if s.get("accelerator") == "H100" else 2))
    if isinstance(preferred_spec, dict) and preferred_spec.get("accelerator") not in (None, "", "AUTO"):
        for idx, item in enumerate(catalog):
            if item == preferred_spec:
                if idx > 0:
                    catalog.insert(0, catalog.pop(idx))
                break
    return catalog


_GPU_VRAM_NAME_RE = re.compile(r"(\d{2,3})\s*GB", re.IGNORECASE)


def _check_spec_vram(nb: dict, spec: dict, *, reuse_endpoint: str | None = None, reuse_runtime: dict | None = None) -> None:
    min_vram = estimate_min_vram_gb(nb)
    if min_vram <= 0 or not isinstance(spec, dict):
        return
    if reuse_endpoint:
        # Unassigned live Colab console GPUs or this Notebook's own already-bound GPU should never be blocked on reload
        if isinstance(reuse_runtime, dict) and (
            (reuse_runtime.get("adopted") and not reuse_runtime.get("notebook_id"))
            or (reuse_runtime.get("notebook_id") and reuse_runtime.get("notebook_id") == nb.get("id"))
        ):
            return
        # Prefer actual probed hardware VRAM (e.g. "NVIDIA A100-SXM4-80GB") over static shape table
        rt_vram = None
        if isinstance(reuse_runtime, dict):
            raw_v = reuse_runtime.get("vram_gb")
            if isinstance(raw_v, (int, float)) and not isinstance(raw_v, bool) and raw_v > 0:
                rt_vram = int(raw_v)
            else:
                m_gpu = _GPU_VRAM_NAME_RE.search(str(reuse_runtime.get("gpu") or ""))
                if m_gpu:
                    rt_vram = int(m_gpu.group(1))
        if rt_vram is not None:
            chosen_vram = rt_vram
        else:
            acc_u = str(spec.get("accelerator") or "").strip().upper()
            shp_u = str(spec.get("shape") or "SHAPE_STANDARD").strip().upper()
            # Colab console A100 runtimes report SHAPE_STANDARD even when backed by 80GB SXM4 VRAM
            if acc_u == "A100" and shp_u != "SHAPE_HIGHMEM":
                chosen_vram = 80
            else:
                chosen_vram = spec_vram_gb(spec)
    else:
        chosen_vram = spec_vram_gb(spec)
    if chosen_vram is not None and chosen_vram < min_vram:
        acc = spec.get("accelerator") or "GPU"
        shape = " Highmem" if spec.get("shape") == "SHAPE_HIGHMEM" else ""
        raise Problem(
            400,
            f"所选 GPU（{acc}{shape} · {chosen_vram}GB 显存）低于该 Notebook 最低要求（{min_vram}GB），请选择显存 >= {min_vram}GB 的 GPU。",
            code="insufficient_vram",
            detail={"min_vram_gb": min_vram, "chosen_vram_gb": chosen_vram, "spec": spec},
        )


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def normalize_model_key(value: str) -> str:
    if not isinstance(value, str):
        return ""
    text = value.strip()
    if not text:
        return ""
    if "://" in text:
        try:
            parsed = urlsplit(text)
        except ValueError:
            return text.lower()
        host = (parsed.hostname or "").lower()
        if host in ("huggingface.co", "www.huggingface.co", "hf.co", "www.hf.co"):
            path = unquote(parsed.path.strip("/"))
            if "/tree/" in path:
                path = path.split("/tree/", 1)[0]
            elif "/blob/" in path:
                path = path.split("/blob/", 1)[0]
            elif "/resolve/" in path:
                path = path.split("/resolve/", 1)[0]
            parts = [p for p in path.split("/") if p]
            if len(parts) >= 2:
                text = f"{parts[0]}/{parts[1]}"
            elif len(parts) == 1:
                text = parts[0]
            else:
                return ""
    text = text.strip().rstrip("/")
    if text.lower().endswith(".git"):
        text = text[:-4]
    return text.lower()


def _validate_code_boundaries(tree: ast.AST, field_name: str) -> None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "google.colab.drive" or alias.name.startswith("google.colab.drive."):
                    raise Problem(
                        400,
                        f"{field_name} 禁止导入 google.colab.drive；工作台已自动接管 Google Drive 缓存（免浏览器授权直连），请直接使用 CACHE_DIR / DRIVE_OUTPUT_DIR 等注入变量。",
                        code="forbidden_platform_code",
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "google.colab.drive" or mod.startswith("google.colab.drive."):
                raise Problem(
                    400,
                    f"{field_name} 禁止导入 google.colab.drive；工作台已自动接管 Google Drive 缓存，请直接使用 CACHE_DIR / DRIVE_OUTPUT_DIR 等注入变量。",
                    code="forbidden_platform_code",
                )
            if mod == "google.colab" and any(alias.name == "drive" for alias in node.names):
                raise Problem(
                    400,
                    f"{field_name} 禁止使用 google.colab.drive；工作台已自动接管 Google Drive 缓存，请直接使用 CACHE_DIR / DRIVE_OUTPUT_DIR 等注入变量。",
                    code="forbidden_platform_code",
                )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "mount":
                if isinstance(func.value, ast.Name) and func.value.id == "drive":
                    raise Problem(
                        400,
                        f"{field_name} 禁止手动调用 drive.mount()；工作台已自动接管 Google Drive 缓存，请直接使用 CACHE_DIR / DRIVE_OUTPUT_DIR 等注入变量。",
                        code="forbidden_platform_code",
                    )
                if isinstance(func.value, ast.Attribute) and func.value.attr == "drive":
                    raise Problem(
                        400,
                        f"{field_name} 禁止手动调用 drive.mount()；工作台已自动接管 Google Drive 缓存，请直接使用 CACHE_DIR / DRIVE_OUTPUT_DIR 等注入变量。",
                        code="forbidden_platform_code",
                    )
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "/content/drive" in val:
                raise Problem(
                    400,
                    f"{field_name} 禁止硬编码 /content/drive 路径；请改用工作台注入的 CACHE_DIR、DRIVE_CACHE_ROOT、DRIVE_OUTPUT_DIR 或 DRIVE_DATASETS_DIR 变量。",
                    code="forbidden_platform_code",
                )
            if _SECRET_LITERAL_RE.search(val):
                raise Problem(
                    400,
                    f"{field_name} 禁止硬编码 Token 或 API Key；受限模型请直接使用工作台注入的 HF_TOKEN 变量。",
                    code="forbidden_secret_literal",
                )
        elif field_name == "load_code" and isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in ("PAYLOAD", "INPUT_FILES"):
                raise Problem(
                    400,
                    f"load_code 仅负责加载模型到 STATE，禁止读取 {node.id}；请在 run_code 中处理单次业务输入。",
                    code="coupled_load_code",
                )


def validate_python_code(code: str, field_name: str) -> str:
    if code is None:
        return ""
    if not isinstance(code, str):
        raise Problem(400, f"{field_name} 须为字符串。", code="invalid_python_code")
    if len(code.encode("utf-8")) > _MAX_CODE_BYTES:
        raise Problem(400, f"{field_name} 长度不能超过 128 KiB。", code="code_too_large")
    if code.strip():
        try:
            tree = ast.parse(code, filename=f"<{field_name}>", mode="exec")
            compile(tree, f"<{field_name}>", "exec")
        except SyntaxError as exc:
            lineno = exc.lineno or 1
            raise Problem(
                400,
                f"{field_name} 存在 Python 语法错误：{exc.msg}（第 {lineno} 行）",
                code="invalid_python_syntax",
                detail=f"line {lineno}: {exc.msg}",
            ) from None
        _validate_code_boundaries(tree, field_name)
    return code


def _has_forbidden_param_key(obj) -> bool:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in _FORBIDDEN_PARAM_KEYS:
                return True
            if _has_forbidden_param_key(v):
                return True
    elif isinstance(obj, list):
        for item in obj:
            if _has_forbidden_param_key(item):
                return True
    return False


def _validate_param_dict(value, field_name: str) -> dict:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise Problem(400, f"{field_name} 须为 JSON 对象。", code="invalid_parameters")
    if _has_forbidden_param_key(value):
        raise Problem(400, f"{field_name} 不能包含 token 或 hf_token 字段。", code="forbidden_parameter_key")
    try:
        encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise Problem(
            400,
            f"{field_name} 须为合法 JSON 对象。",
            code="invalid_parameters",
            detail=str(exc),
        ) from None
    if len(encoded) > _MAX_PARAMS_BYTES:
        raise Problem(400, f"{field_name} 大小不能超过 64 KiB。", code="invalid_parameters")
    return copy.deepcopy(value)


def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and not (math.isnan(value) or math.isinf(value))


def _normalize_select_options(raw_options, field_name: str) -> list[dict]:
    if not isinstance(raw_options, list) or not raw_options:
        raise Problem(400, f"下拉字段 {field_name} 须提供非空 options 列表。", code="invalid_ui_schema")
    if len(raw_options) > 100:
        raise Problem(400, f"下拉字段 {field_name} 选项数量过多。", code="invalid_ui_schema")
    normalized: list[dict] = []
    for opt in raw_options:
        if isinstance(opt, str):
            val = opt.strip()
            if not val:
                raise Problem(400, f"下拉字段 {field_name} 包含空选项。", code="invalid_ui_schema")
            normalized.append({"value": val, "label": val})
        elif isinstance(opt, dict):
            raw_val = opt.get("value")
            if raw_val is None or isinstance(raw_val, (dict, list)):
                raise Problem(400, f"下拉字段 {field_name} 选项缺少有效 value。", code="invalid_ui_schema")
            val_str = str(raw_val).strip() if isinstance(raw_val, str) else raw_val
            if val_str == "":
                raise Problem(400, f"下拉字段 {field_name} 选项 value 不能为空。", code="invalid_ui_schema")
            raw_label = opt.get("label")
            if raw_label is None:
                label = str(val_str)
            elif isinstance(raw_label, str) and raw_label.strip():
                label = raw_label.strip()
            else:
                raise Problem(400, f"下拉字段 {field_name} 选项 label 无效。", code="invalid_ui_schema")
            normalized.append({"value": val_str, "label": label})
        else:
            raise Problem(400, f"下拉字段 {field_name} 选项格式无效。", code="invalid_ui_schema")
    return normalized


def normalize_ui_schema(raw: dict | None) -> dict:
    if raw is None:
        return default_ui_schema()
    if not isinstance(raw, dict):
        raise Problem(400, "ui_schema 须为 JSON 对象。", code="invalid_ui_schema")
    try:
        encoded = json.dumps(raw, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise Problem(400, "ui_schema 须为合法 JSON 对象。", code="invalid_ui_schema", detail=str(exc)) from None
    if len(encoded) > _MAX_PARAMS_BYTES:
        raise Problem(400, "ui_schema 大小不能超过 64 KiB。", code="invalid_ui_schema")

    raw_inputs = raw.get("inputs", [])
    if raw_inputs is None:
        raw_inputs = []
    if not isinstance(raw_inputs, list) or len(raw_inputs) > 50:
        raise Problem(400, "ui_schema.inputs 须为最多 50 项的数组。", code="invalid_ui_schema")

    seen_names: set[str] = set()
    norm_inputs: list[dict] = []
    for idx, item in enumerate(raw_inputs):
        if not isinstance(item, dict):
            raise Problem(400, f"ui_schema.inputs[{idx}] 须为对象。", code="invalid_ui_schema")
        name = item.get("name")
        if not isinstance(name, str) or not _FIELD_NAME_RE.fullmatch(name):
            raise Problem(400, f"无效的字段名：{name!r}。", code="invalid_ui_schema")
        if name.lower() in _PLATFORM_UI_INPUT_NAMES:
            raise Problem(
                400,
                f"字段名 {name} 属于工作台固定平台配置（GPU/保活/Drive/Token），禁止放入 ui_schema.inputs，仅保留纯业务参数。",
                code="forbidden_platform_field",
            )
        if name in seen_names:
            raise Problem(400, f"存在重复字段名：{name}。", code="invalid_ui_schema")
        seen_names.add(name)

        ftype = item.get("type")
        if not isinstance(ftype, str) or ftype not in UI_FIELD_TYPES:
            raise Problem(400, f"字段 {name} 的类型无效：{ftype!r}。", code="invalid_ui_schema")

        raw_target = item.get("target")
        if raw_target is None:
            if ftype in ("image", "video", "audio", "file"):
                target = "files"
            elif name == "prompt":
                target = "prompt"
            else:
                target = "parameters"
        elif isinstance(raw_target, str) and raw_target in UI_FIELD_TARGETS:
            target = raw_target
        else:
            raise Problem(400, f"字段 {name} 的目标位置无效：{raw_target!r}。", code="invalid_ui_schema")

        raw_label = item.get("label")
        if raw_label is None or (isinstance(raw_label, str) and not raw_label.strip()):
            label = name
        elif isinstance(raw_label, str) and len(raw_label.strip()) <= 128:
            label = raw_label.strip()
        else:
            raise Problem(400, f"字段 {name} 的 label 无效。", code="invalid_ui_schema")

        required = item.get("required", False)
        if not isinstance(required, bool):
            raise Problem(400, f"字段 {name} 的 required 须为布尔值。", code="invalid_ui_schema")

        min_val = item.get("min")
        max_val = item.get("max")
        step_val = item.get("step")
        if min_val is not None and not _is_number(min_val):
            raise Problem(400, f"字段 {name} 的 min 须为数字。", code="invalid_ui_schema")
        if max_val is not None and not _is_number(max_val):
            raise Problem(400, f"字段 {name} 的 max 须为数字。", code="invalid_ui_schema")
        if step_val is not None and (not _is_number(step_val) or step_val <= 0):
            raise Problem(400, f"字段 {name} 的 step 须为正数。", code="invalid_ui_schema")
        if min_val is not None and max_val is not None and min_val > max_val:
            raise Problem(400, f"字段 {name} 的 min 不能大于 max。", code="invalid_ui_schema")

        if ftype == "select":
            options = _normalize_select_options(item.get("options"), name)
        else:
            raw_opts = item.get("options")
            if raw_opts not in (None, []):
                raise Problem(400, f"仅 select 类型字段允许设置 options：{name}。", code="invalid_ui_schema")
            options = []

        default_val = item.get("default")
        if default_val is not None:
            if ftype == "checkbox" and not isinstance(default_val, bool):
                raise Problem(400, f"字段 {name} 的默认值须为布尔值。", code="invalid_ui_schema")
            if ftype in ("number", "slider", "seed") and not _is_number(default_val):
                raise Problem(400, f"字段 {name} 的默认值须为数字。", code="invalid_ui_schema")
            if ftype == "select":
                allowed_vals = [opt["value"] for opt in options]
                if default_val not in allowed_vals and not any(str(v) == str(default_val) for v in allowed_vals):
                    raise Problem(400, f"字段 {name} 的默认值不在 options 中。", code="invalid_ui_schema")

        raw_randomize = item.get("randomize")
        if raw_randomize is not None and not isinstance(raw_randomize, bool):
            raise Problem(400, f"字段 {name} 的 randomize 须为布尔值。", code="invalid_ui_schema")

        placeholder = item.get("placeholder", "")
        if placeholder is None:
            placeholder = ""
        if not isinstance(placeholder, str) or len(placeholder) > 256:
            raise Problem(400, f"字段 {name} 的 placeholder 无效。", code="invalid_ui_schema")

        help_text = item.get("help", "")
        if help_text is None:
            help_text = ""
        if not isinstance(help_text, str) or len(help_text) > 512:
            raise Problem(400, f"字段 {name} 的 help 无效。", code="invalid_ui_schema")

        norm_entry = {
            "name": name,
            "label": label,
            "type": ftype,
            "target": target,
            "default": copy.deepcopy(default_val),
            "required": required,
            "min": min_val,
            "max": max_val,
            "step": step_val,
            "options": options,
            "placeholder": placeholder.strip(),
            "help": help_text.strip(),
        }
        if raw_randomize is not None:
            norm_entry["randomize"] = raw_randomize
        elif ftype == "seed":
            norm_entry["randomize"] = True
        norm_inputs.append(norm_entry)

    raw_hud = raw.get("hud", [])
    if raw_hud is None:
        raw_hud = []
    if not isinstance(raw_hud, list) or len(raw_hud) > 30:
        raise Problem(400, "ui_schema.hud 须为最多 30 项的数组。", code="invalid_ui_schema")

    seen_hud: set[str] = set()
    norm_hud: list[dict] = []
    for idx, item in enumerate(raw_hud):
        if not isinstance(item, dict):
            raise Problem(400, f"ui_schema.hud[{idx}] 须为对象。", code="invalid_ui_schema")
        hkey = item.get("key")
        hlabel = item.get("label")
        hunit = item.get("unit", "")
        if not isinstance(hkey, str) or not hkey.strip() or len(hkey.strip()) > 64:
            raise Problem(400, f"ui_schema.hud[{idx}] 缺少有效 key。", code="invalid_ui_schema")
        hkey = hkey.strip()
        if hkey in seen_hud:
            raise Problem(400, f"ui_schema.hud 存在重复 key：{hkey}。", code="invalid_ui_schema")
        seen_hud.add(hkey)
        if not isinstance(hlabel, str) or not hlabel.strip() or len(hlabel.strip()) > 64:
            raise Problem(400, f"ui_schema.hud[{idx}] 缺少有效 label。", code="invalid_ui_schema")
        if hunit is None:
            hunit = ""
        if not isinstance(hunit, str) or len(hunit.strip()) > 32:
            raise Problem(400, f"ui_schema.hud[{idx}] 的 unit 无效。", code="invalid_ui_schema")
        norm_hud.append({"key": hkey, "label": hlabel.strip(), "unit": hunit.strip()})

    output_type = raw.get("output_type", "text")
    if output_type is None:
        output_type = "text"
    if not isinstance(output_type, str) or output_type not in UI_OUTPUT_TYPES:
        raise Problem(400, f"不支持的输出类型：{output_type!r}。", code="invalid_ui_schema")

    notes = raw.get("notes", "")
    if notes is None:
        notes = ""
    if not isinstance(notes, str) or len(notes) > 1000:
        raise Problem(400, "ui_schema.notes 无效。", code="invalid_ui_schema")

    preview_html = raw.get("preview_html", "")
    if preview_html is None:
        preview_html = ""
    if not isinstance(preview_html, str) or len(preview_html.encode("utf-8")) > _MAX_PREVIEW_HTML_BYTES:
        raise Problem(400, "ui_schema.preview_html 须为 64 KiB 以内的字符串。", code="invalid_ui_schema")
    if preview_html and _SECRET_LITERAL_RE.search(preview_html):
        raise Problem(400, "ui_schema.preview_html 不允许硬编码令牌或密钥。", code="invalid_ui_schema")

    hide_default_output = raw.get("hide_default_output", False)
    if hide_default_output is None:
        hide_default_output = False
    if not isinstance(hide_default_output, bool):
        raise Problem(400, "ui_schema.hide_default_output 须为布尔值。", code="invalid_ui_schema")

    hide_default_inputs = raw.get("hide_default_inputs", False)
    if hide_default_inputs is None:
        hide_default_inputs = False
    if not isinstance(hide_default_inputs, bool):
        raise Problem(400, "ui_schema.hide_default_inputs 须为布尔值。", code="invalid_ui_schema")

    result = {
        "inputs": norm_inputs,
        "hud": norm_hud,
        "output_type": output_type,
        "notes": notes.strip(),
    }
    if preview_html.strip():
        result["preview_html"] = preview_html
    if hide_default_output:
        result["hide_default_output"] = True
    if hide_default_inputs:
        result["hide_default_inputs"] = True
    return result


def default_ui_schema(kind: str = "inference", runner: str = "transformers") -> dict:
    if runner == "ultralytics":
        return {
            "inputs": [
                {
                    "name": "image",
                    "label": "输入图片",
                    "type": "image",
                    "target": "files",
                    "default": None,
                    "required": True,
                    "min": None,
                    "max": None,
                    "step": None,
                    "options": [],
                    "placeholder": "",
                    "help": "",
                }
            ],
            "hud": [],
            "output_type": "boxes",
            "notes": "",
        }
    if runner == "diffusers":
        return {
            "inputs": [
                {
                    "name": "prompt",
                    "label": "提示词",
                    "type": "textarea",
                    "target": "prompt",
                    "default": "",
                    "required": True,
                    "min": None,
                    "max": None,
                    "step": None,
                    "options": [],
                    "placeholder": "",
                    "help": "",
                }
            ],
            "hud": [],
            "output_type": "image",
            "notes": "",
        }
    if kind in ("training", "finetune"):
        return {
            "inputs": [
                {
                    "name": "epochs",
                    "label": "训练轮数",
                    "type": "number",
                    "target": "parameters",
                    "default": 3,
                    "required": False,
                    "min": 1,
                    "max": 100,
                    "step": 1,
                    "options": [],
                    "placeholder": "",
                    "help": "",
                }
            ],
            "hud": [
                {"key": "epoch", "label": "轮次", "unit": ""},
                {"key": "step", "label": "步数", "unit": ""},
                {"key": "loss", "label": "Loss", "unit": ""},
            ],
            "output_type": "json",
            "notes": "",
        }
    return {
        "inputs": [
            {
                "name": "prompt",
                "label": "提示词",
                "type": "textarea",
                "target": "prompt",
                "default": "",
                "required": runner != "custom",
                "min": None,
                "max": None,
                "step": None,
                "options": [],
                "placeholder": "",
                "help": "",
            }
        ],
        "hud": [],
        "output_type": "text",
        "notes": "",
    }


def _source_lines(text: str) -> list[str]:
    if not text:
        return []
    return text.splitlines(keepends=True)


def export_ipynb(nb: dict, *, app_version: str = "") -> dict:
    title = str(nb.get("title") or "未命名 Notebook")
    description = str(nb.get("description") or "").strip()
    model = str(nb.get("model") or "").strip()
    kind = str(nb.get("kind") or "inference")
    runner = str(nb.get("runner") or "transformers")
    gpu = str(nb.get("recommended_gpu") or "T4")
    shape = str(nb.get("recommended_shape") or "SHAPE_STANDARD")
    notes = str(((nb.get("ui_schema") or {}).get("notes")) or "").strip()

    md_lines = [f"# {title}\n"]
    if description:
        md_lines.append(f"\n{description}\n")
    meta_rows = [
        f"- 类型：`{kind}`",
        f"- 引擎：`{runner}`",
        f"- 推荐 GPU：`{gpu}`（`{shape}`）",
    ]
    if model:
        meta_rows.insert(0, f"- 模型：`{model}`")
    md_lines.append("\n" + "\n".join(meta_rows) + "\n")
    if notes:
        md_lines.append(f"\n{notes}\n")

    cells: list[dict] = [
        {
            "cell_type": "markdown",
            "id": "cell-meta",
            "metadata": {},
            "source": _source_lines("".join(md_lines)),
        }
    ]

    extra_packages = list(nb.get("extra_packages") or [])
    if extra_packages:
        quoted = " ".join(shlex.quote(pkg) for pkg in extra_packages)
        cells.append({
            "cell_type": "code",
            "id": "cell-install",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": _source_lines(f"%pip install -q {quoted}\n"),
        })

    load_code = str(nb.get("load_code") or "")
    if load_code.strip():
        cells.append({
            "cell_type": "code",
            "id": "cell-load",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": _source_lines(load_code),
        })

    run_code = str(nb.get("run_code") or "")
    if run_code.strip():
        run_source = run_code
    else:
        summary = {
            "runner": runner,
            "model": model or "custom-task",
            "revision": nb.get("revision"),
            "trust_remote_code": bool(nb.get("trust_remote_code", False)),
            "load_parameters": nb.get("load_parameters") or {},
            "default_parameters": nb.get("default_parameters") or {},
        }
        run_source = (
            f"# Built-in runner: {runner}\n"
            f"NOTEBOOK_CONFIG = {json.dumps(summary, ensure_ascii=False, indent=2)}\n"
            "print(NOTEBOOK_CONFIG)\n"
        )
    cells.append({
        "cell_type": "code",
        "id": "cell-run",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": _source_lines(run_source),
    })

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "colab_studio": export_task_bundle(nb, app_version=app_version),
        },
        "cells": cells,
    }


TASK_BUNDLE_FORMAT = "colab-studio-task"
TASK_BUNDLE_SCHEMA_VERSION = 1
_UNSAFE_FILENAME_RE = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_PIP_LINE_RE = re.compile(r"^\s*(?:%pip|!pip|!python\s+-m\s+pip)\s+install\b(.*)$", re.IGNORECASE)


def export_task_bundle(nb: dict, *, app_version: str = "") -> dict:
    """Export a clean, portable Colab Studio task bundle stripped of private/account metadata."""
    if not isinstance(nb, dict):
        raise Problem(400, "无效的 Notebook 对象。", code="invalid_notebook")
    portable: dict = {}
    for key in sorted(_PATCHABLE_FIELDS):
        if key in nb:
            portable[key] = copy.deepcopy(nb[key])
    bundle = {
        "format": TASK_BUNDLE_FORMAT,
        "schema_version": TASK_BUNDLE_SCHEMA_VERSION,
        "exported_at": _utc_now(),
        "notebook": portable,
    }
    if app_version:
        bundle["app_version"] = str(app_version)
    return bundle


def export_task_filename(nb: dict, *, ext: str = ".colab-studio.json") -> tuple[str, str]:
    """Return (ascii_fallback_filename, utf8_filename) for Content-Disposition downloads."""
    nb_id = str(nb.get("id") or "task").strip() or "task"
    raw_title = str(nb.get("title") or "").strip()
    cleaned = _UNSAFE_FILENAME_RE.sub("-", raw_title)
    cleaned = re.sub(r"\s+", "-", cleaned).strip(" .-")[:80]
    utf8_base = cleaned or nb_id
    ascii_clean = re.sub(r"[^A-Za-z0-9._-]+", "-", utf8_base).strip(" .-")[:64]
    ascii_base = ascii_clean or re.sub(r"[^A-Za-z0-9._-]+", "-", nb_id).strip(" .-") or "task"
    return f"{ascii_base}{ext}", f"{utf8_base}{ext}"


def _extract_ipynb_fallback(doc: dict) -> dict:
    """Convert a generic Jupyter .ipynb document into a portable Colab Studio Notebook patch."""
    cells = doc.get("cells")
    if not isinstance(cells, list) or not cells:
        raise Problem(400, "无效的 .ipynb 文件：缺少 cells 内容。", code="invalid_import_file")
    title = ""
    desc_parts: list[str] = []
    extra_packages: list[str] = []
    code_blocks: list[str] = []

    for cell in cells:
        if not isinstance(cell, dict):
            continue
        ctype = cell.get("cell_type")
        raw_src = cell.get("source")
        if isinstance(raw_src, list):
            src = "".join(str(x) for x in raw_src)
        elif isinstance(raw_src, str):
            src = raw_src
        else:
            src = ""
        if ctype == "markdown":
            for line in src.splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                if not title and stripped.startswith("#"):
                    title = stripped.lstrip("#").strip()[:200]
                elif len(desc_parts) < 3 and not stripped.startswith("- "):
                    desc_parts.append(stripped)
        elif ctype == "code":
            kept_lines: list[str] = []
            for line in src.splitlines():
                m = _PIP_LINE_RE.match(line)
                if m:
                    try:
                        tokens = shlex.split(m.group(1))
                    except ValueError:
                        tokens = m.group(1).split()
                    skip_next = False
                    for tok in tokens:
                        if skip_next:
                            skip_next = False
                            continue
                        if tok in ("-r", "--requirement", "-c", "--constraint", "-i", "--index-url", "--extra-index-url", "-f", "--find-links"):
                            skip_next = True
                            continue
                        if tok.startswith("-"):
                            continue
                        if tok not in extra_packages and len(extra_packages) < 24:
                            extra_packages.append(tok)
                    continue
                kept_lines.append(line)
            block = "\n".join(kept_lines).strip()
            if block:
                code_blocks.append(block)

    if not code_blocks and not title:
        raise Problem(400, "无法从该 .ipynb 文件中解析出任务内容。", code="invalid_import_file")

    load_code = code_blocks[0] if len(code_blocks) >= 2 else ""
    run_code = "\n\n".join(code_blocks[1:]) if len(code_blocks) >= 2 else (code_blocks[0] if code_blocks else "")
    return {
        "title": title or "导入的任务",
        "description": " ".join(desc_parts)[:2000],
        "kind": "custom",
        "runner": "custom",
        "recommended_gpu": "AUTO",
        "extra_packages": extra_packages,
        "load_code": load_code,
        "run_code": run_code,
    }


def parse_imported_task(payload: dict, *, title_override: str | None = None) -> dict:
    """Parse a Colab Studio task bundle, raw Notebook JSON, or .ipynb into a validated create() patch."""
    if not isinstance(payload, dict):
        raise Problem(400, "导入文件必须是有效的 JSON 对象。", code="invalid_import_file")

    # Unwrap optional API wrapper { "bundle": ... } or { "data": ... }
    doc = payload
    if isinstance(doc.get("bundle"), dict):
        doc = doc["bundle"]
    elif isinstance(doc.get("data"), dict) and "notebook" not in doc and "cells" not in doc:
        doc = doc["data"]

    raw_nb = None
    # 1. Standard Colab Studio task bundle
    if doc.get("format") == TASK_BUNDLE_FORMAT or (
        isinstance(doc.get("notebook"), dict) and "cells" not in doc
    ):
        cand = doc.get("notebook")
        if not isinstance(cand, dict):
            raise Problem(400, "任务包格式无效：缺少 notebook 字段。", code="invalid_import_file")
        raw_nb = cand
    # 2. Jupyter .ipynb (prefer embedded lossless colab_studio metadata if present)
    elif isinstance(doc.get("cells"), list) and ("nbformat" in doc or "metadata" in doc):
        meta = doc.get("metadata") if isinstance(doc.get("metadata"), dict) else {}
        embedded = meta.get("colab_studio") if isinstance(meta.get("colab_studio"), dict) else None
        if isinstance(embedded, dict) and isinstance(embedded.get("notebook"), dict):
            raw_nb = embedded["notebook"]
        else:
            raw_nb = _extract_ipynb_fallback(doc)
    # 3. Raw Notebook JSON object (strip private/instance metadata cleanly)
    elif any(k in doc for k in ("title", "load_code", "run_code", "model", "ui_schema")):
        raw_nb = doc
    else:
        raise Problem(
            400,
            "无法识别的任务文件格式，请导入 Colab Studio 导出的 .colab-studio.json 或 .ipynb 文件。",
            code="invalid_import_file",
        )

    cleaned: dict = {}
    for key in _PATCHABLE_FIELDS:
        if key in raw_nb:
            cleaned[key] = copy.deepcopy(raw_nb[key])

    if isinstance(title_override, str) and title_override.strip():
        cleaned["title"] = title_override.strip()[:200]
    elif not isinstance(cleaned.get("title"), str) or not cleaned["title"].strip():
        cleaned["title"] = _default_title_from_model(str(cleaned.get("model") or ""))

    return cleaned


def _coerce_field_value(field: dict, raw_val):
    ftype = field["type"]
    label = field["label"]
    if ftype in ("number", "slider", "seed"):
        if isinstance(raw_val, bool):
            raise Problem(400, f"字段「{label}」须为数字。", code="invalid_field_value")
        if isinstance(raw_val, str):
            text = raw_val.strip()
            if not text:
                return None
            try:
                num = int(text) if re.fullmatch(r"[+-]?\d+", text) else float(text)
            except ValueError:
                raise Problem(400, f"字段「{label}」须为数字。", code="invalid_field_value") from None
        elif _is_number(raw_val):
            num = raw_val
        else:
            raise Problem(400, f"字段「{label}」须为数字。", code="invalid_field_value")
        if math.isnan(num) or math.isinf(num):
            raise Problem(400, f"字段「{label}」须为有效数字。", code="invalid_field_value")
        if ftype == "seed":
            num = int(num)
            if num < 0:
                return random.randint(0, 2**31 - 1)
        min_v = field.get("min")
        max_v = field.get("max")
        if min_v is not None and num < min_v:
            raise Problem(400, f"字段「{label}」不能小于 {min_v}。", code="invalid_field_value")
        if max_v is not None and num > max_v:
            raise Problem(400, f"字段「{label}」不能大于 {max_v}。", code="invalid_field_value")
        return num

    if ftype == "checkbox":
        if isinstance(raw_val, bool):
            return raw_val
        if isinstance(raw_val, str):
            lowered = raw_val.strip().lower()
            if lowered in ("true", "1", "yes", "on"):
                return True
            if lowered in ("false", "0", "no", "off"):
                return False
        if raw_val in (0, 1):
            return bool(raw_val)
        raise Problem(400, f"字段「{label}」须为布尔值。", code="invalid_field_value")

    if ftype == "select":
        allowed = [opt["value"] for opt in field.get("options") or []]
        if raw_val in allowed:
            return raw_val
        for candidate in allowed:
            if str(candidate) == str(raw_val):
                return candidate
        raise Problem(400, f"字段「{label}」的选项值无效。", code="invalid_field_value")

    if ftype in ("image", "video", "audio", "file"):
        items = raw_val if isinstance(raw_val, list) else [raw_val]
        normalized_files = []
        for entry in items:
            if not isinstance(entry, dict) or not isinstance(entry.get("base64"), str) or not entry["base64"]:
                raise Problem(400, f"字段「{label}」须提供有效的文件数据。", code="invalid_field_value")
            normalized_files.append(dict(entry))
        return normalized_files

    return str(raw_val)


_RUN_RESERVED_KEYS = frozenset({
    "values",
    "files",
    "spec",
    "auto_gpu",
    "candidate_specs",
    "reuse_endpoint",
    "_reuse_runtime",
    "keep_alive_seconds",
    "use_drive_cache",
    "drive_cache_dir",
    "timeout_seconds",
    "request_id",
    "async",
    "confirm_cu",
    "confirmed_positive_balance",
    "allow_hf_runtime",
    "parameters",
    "load_parameters",
    "inputs",
    "messages",
    "image_base64",
})


_DRIVE_FILES_URL = "https://www.googleapis.com/drive/v3/files"
_DRIVE_UPLOAD_URL = "https://www.googleapis.com/upload/drive/v3/files"
_DRIVE_FOLDER_MIME = "application/vnd.google-apps.folder"
_DRIVE_TIMEOUT = (10, 30)


def _drive_escape_q(value: str) -> str:
    return value.replace("\\", "\\\\").replace("'", "\\'")


def _drive_request(session, method: str, url: str, *, allow_404: bool = False, **kwargs):
    kwargs.setdefault("timeout", _DRIVE_TIMEOUT)
    try:
        resp = session.request(method, url, **kwargs)
    except requests.Timeout as exc:
        raise Problem(
            504,
            "同步 Google Drive 超时，请稍后重试。",
            code="drive_sync_failed",
            detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
        ) from exc
    except requests.RequestException as exc:
        raise Problem(
            503,
            "连接 Google Drive 失败，请检查网络或代理设置。",
            code="drive_sync_failed",
            detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
        ) from exc
    except Exception as exc:
        if isinstance(exc, Problem):
            raise
        raise Problem(
            503,
            "请求 Google Drive 失败。",
            code="drive_sync_failed",
            detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
        ) from exc

    status = getattr(resp, "status_code", 0)
    if allow_404 and status == 404:
        return None
    if status in (401, 403):
        raise Problem(
            403,
            "Google Drive 写入权限不足，请点击「重新关联 Google 账号」并勾选 Drive 权限后重试。",
            code="drive_scope_required",
            detail=redact_secrets((getattr(resp, "text", "") or "")[:400]),
        )
    if not getattr(resp, "ok", False):
        raise Problem(
            502,
            f"Google Drive 同步失败（HTTP {status}）。",
            code="drive_sync_failed",
            detail=redact_secrets((getattr(resp, "text", "") or "")[:400]),
        )
    try:
        data = resp.json()
    except ValueError as exc:
        raise Problem(
            502,
            "Google Drive 返回数据解析失败。",
            code="drive_sync_failed",
            detail=redact_secrets(str(exc)),
        ) from exc
    if not isinstance(data, dict):
        raise Problem(502, "Google Drive 返回格式异常。", code="drive_sync_failed")
    return data


def _drive_ensure_folder(session, name: str, parent_id: str) -> str:
    q = (
        f"name = '{_drive_escape_q(name)}' "
        f"and mimeType = '{_DRIVE_FOLDER_MIME}' "
        f"and '{_drive_escape_q(parent_id)}' in parents "
        "and trashed = false"
    )
    listed = _drive_request(
        session,
        "GET",
        _DRIVE_FILES_URL,
        params={"q": q, "fields": "files(id,name)", "pageSize": 1},
    )
    files = listed.get("files") if isinstance(listed, dict) else None
    if isinstance(files, list) and files and isinstance(files[0], dict) and files[0].get("id"):
        return str(files[0]["id"])

    created = _drive_request(
        session,
        "POST",
        _DRIVE_FILES_URL,
        params={"fields": "id"},
        json={"name": name, "mimeType": _DRIVE_FOLDER_MIME, "parents": [parent_id]},
    )
    folder_id = created.get("id") if isinstance(created, dict) else None
    if not folder_id:
        raise Problem(502, "Google Drive 创建目录失败。", code="drive_sync_failed")
    return str(folder_id)


def _drive_find_file(session, name: str, folder_id: str) -> str | None:
    q = (
        f"name = '{_drive_escape_q(name)}' "
        f"and '{_drive_escape_q(folder_id)}' in parents "
        "and trashed = false"
    )
    listed = _drive_request(
        session,
        "GET",
        _DRIVE_FILES_URL,
        params={"q": q, "fields": "files(id,name)", "pageSize": 1},
    )
    files = listed.get("files") if isinstance(listed, dict) else None
    if isinstance(files, list) and files and isinstance(files[0], dict) and files[0].get("id"):
        return str(files[0]["id"])
    return None


def _build_multipart_related(metadata: dict, mime_type: str, content_bytes: bytes) -> tuple[str, bytes]:
    boundary = f"panel-nb-{uuid4().hex}"
    meta_bytes = json.dumps(metadata, ensure_ascii=False).encode("utf-8")
    body = b"".join([
        f"--{boundary}\r\n".encode("ascii"),
        b"Content-Type: application/json; charset=UTF-8\r\n\r\n",
        meta_bytes,
        b"\r\n",
        f"--{boundary}\r\n".encode("ascii"),
        f"Content-Type: {mime_type}\r\n\r\n".encode("ascii"),
        content_bytes,
        b"\r\n",
        f"--{boundary}--\r\n".encode("ascii"),
    ])
    return f"multipart/related; boundary={boundary}", body


def _drive_upsert_file(
    session,
    folder_id: str,
    filename: str,
    mime_type: str,
    content_bytes: bytes,
    existing_id: str | None = None,
) -> str:
    file_id = existing_id or _drive_find_file(session, filename, folder_id)
    if file_id:
        content_type, body = _build_multipart_related({"name": filename}, mime_type, content_bytes)
        updated = _drive_request(
            session,
            "PATCH",
            f"{_DRIVE_UPLOAD_URL}/{file_id}",
            allow_404=True,
            params={"uploadType": "multipart", "fields": "id"},
            headers={"Content-Type": content_type},
            data=body,
        )
        if isinstance(updated, dict) and updated.get("id"):
            return str(updated["id"])

    content_type, body = _build_multipart_related(
        {"name": filename, "parents": [folder_id]},
        mime_type,
        content_bytes,
    )
    created = _drive_request(
        session,
        "POST",
        _DRIVE_UPLOAD_URL,
        params={"uploadType": "multipart", "fields": "id"},
        headers={"Content-Type": content_type},
        data=body,
    )
    new_id = created.get("id") if isinstance(created, dict) else None
    if not new_id:
        raise Problem(502, f"Google Drive 上传文件 {filename} 失败。", code="drive_sync_failed")
    return str(new_id)


def _default_title_from_model(model: str) -> str:
    cleaned = model.strip().rstrip("/")
    if not cleaned:
        return "未命名 Notebook"
    if "://" in cleaned:
        parsed = urlsplit(cleaned)
        cleaned = unquote(parsed.path.strip("/"))
        if "/tree/" in cleaned:
            cleaned = cleaned.split("/tree/", 1)[0]
    cleaned = cleaned.removesuffix(".git")
    parts = [p for p in cleaned.split("/") if p]
    return (parts[-1] if parts else cleaned)[:200]


class NotebookStore:
    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _path_for(self, nb_id: str) -> Path:
        if not isinstance(nb_id, str) or not _NB_ID_RE.fullmatch(nb_id):
            raise Problem(404, "未找到该 Notebook。", code="notebook_not_found")
        return self.folder / f"{nb_id}.json"

    def _read_unlocked(self, nb_id: str) -> dict:
        path = self._path_for(nb_id)
        if not path.is_file():
            raise Problem(404, "未找到该 Notebook。", code="notebook_not_found")
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise Problem(
                500,
                "读取 Notebook 文件失败。",
                code="corrupt_notebook",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc
        if not isinstance(data, dict) or data.get("id") != nb_id:
            raise Problem(500, "Notebook 文件格式损坏。", code="corrupt_notebook")
        return data

    def _write_unlocked(self, nb: dict) -> None:
        path = self._path_for(nb["id"])
        tmp = path.with_suffix(".json.tmp")
        payload = json.dumps(nb, ensure_ascii=False, indent=2)
        try:
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            raise Problem(
                500,
                "保存 Notebook 失败。",
                code="notebook_write_failed",
                detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
            ) from exc

    def list(self) -> list[dict]:
        with self._lock:
            items: list[dict] = []
            for path in self.folder.glob("*.json"):
                if not _NB_ID_RE.fullmatch(path.stem):
                    continue
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError) as exc:
                    logger.warning("Skipping corrupt notebook file %s: %s", path.name, exc)
                    continue
                if isinstance(data, dict) and data.get("id") == path.stem:
                    items.append(copy.deepcopy(data))
            items.sort(key=lambda item: str(item.get("updated_at") or ""), reverse=True)
            return items

    def get(self, nb_id: str) -> dict:
        with self._lock:
            return copy.deepcopy(self._read_unlocked(nb_id))

    def find_by_model(self, model: str) -> dict | None:
        target = normalize_model_key(model)
        if not target or target == "custom-task":
            return None
        for nb in self.list():
            nb_key = normalize_model_key(nb.get("model") or "")
            if nb_key and nb_key != "custom-task" and nb_key == target:
                return nb
        return None

    def validate_patch(self, base: dict, patch: dict) -> dict:
        if not isinstance(patch, dict):
            raise Problem(400, "Notebook 更新内容须为 JSON 对象。", code="invalid_notebook_patch")
        unknown = set(patch.keys()) - _PATCHABLE_FIELDS
        if unknown:
            raise Problem(
                400,
                f"包含不支持的 Notebook 字段：{', '.join(sorted(unknown))}。",
                code="invalid_notebook_patch",
            )
        merged = copy.deepcopy(base)
        for key, value in patch.items():
            if key == "title":
                if not isinstance(value, str) or not value.strip() or len(value.strip()) > 200:
                    raise Problem(400, "标题须为 1 到 200 字符的非空文本。", code="invalid_notebook_patch")
                merged["title"] = value.strip()
            elif key == "description":
                if value is None:
                    merged["description"] = ""
                elif not isinstance(value, str) or len(value) > 2000:
                    raise Problem(400, "简介长度不能超过 2000 字符。", code="invalid_notebook_patch")
                else:
                    merged["description"] = value.strip()
            elif key == "kind":
                if not isinstance(value, str) or value not in NOTEBOOK_KINDS:
                    raise Problem(400, f"不支持的任务类型：{value!r}。", code="invalid_notebook_patch")
                merged["kind"] = value
            elif key == "model":
                if value is None:
                    merged["model"] = ""
                elif not isinstance(value, str) or len(value.strip()) > 768:
                    raise Problem(400, "模型名称无效。", code="invalid_notebook_patch")
                else:
                    merged["model"] = value.strip()
            elif key == "revision":
                if value is None or (isinstance(value, str) and not value.strip()):
                    merged["revision"] = None
                elif not isinstance(value, str) or len(value.strip()) > 256:
                    raise Problem(400, "版本标识无效。", code="invalid_notebook_patch")
                else:
                    merged["revision"] = value.strip()
            elif key == "runner":
                if not isinstance(value, str) or value not in _VALID_RUNNERS:
                    raise Problem(400, f"不支持的执行引擎：{value!r}。", code="invalid_notebook_patch")
                merged["runner"] = value
            elif key == "recommended_gpu":
                if not isinstance(value, str) or not is_valid_gpu_accelerator(value, allow_auto=True):
                    raise Problem(400, f"不支持的 GPU 型号：{value!r}。", code="invalid_notebook_patch")
                merged["recommended_gpu"] = value.strip().upper()
            elif key == "recommended_shape":
                if not isinstance(value, str) or value not in VALID_SHAPES:
                    raise Problem(400, f"不支持的内存规格：{value!r}。", code="invalid_notebook_patch")
                merged["recommended_shape"] = value
            elif key == "min_vram_gb":
                if value is None or value == "":
                    merged["min_vram_gb"] = None
                elif isinstance(value, bool) or not isinstance(value, (int, float)) or not (0 <= int(value) <= 1024):
                    raise Problem(400, "min_vram_gb 须为 0~1024 之间的整数（GB）。", code="invalid_notebook_patch")
                else:
                    merged["min_vram_gb"] = int(value) if int(value) > 0 else None
            elif key == "trust_remote_code":
                if not isinstance(value, bool):
                    raise Problem(400, "trust_remote_code 须为布尔值。", code="invalid_notebook_patch")
                merged["trust_remote_code"] = value
            elif key == "extra_packages":
                try:
                    merged["extra_packages"] = validate_extra_packages(value)
                except ValueError as exc:
                    raise Problem(400, str(exc), code="invalid_extra_packages") from None
            elif key in ("load_parameters", "default_parameters"):
                merged[key] = _validate_param_dict(value, key)
            elif key in ("load_code", "run_code"):
                merged[key] = validate_python_code(value, key)
            elif key == "ui_schema":
                merged["ui_schema"] = normalize_ui_schema(value)
            elif key == "api_example":
                if value is None:
                    merged["api_example"] = ""
                elif not isinstance(value, str) or len(value) > 16384:
                    raise Problem(400, "api_example 长度不能超过 16384 字符。", code="invalid_notebook_patch")
                elif _SECRET_LITERAL_RE.search(value):
                    raise Problem(
                        400,
                        "api_example 禁止包含真实 Token 或 API Key。",
                        code="forbidden_secret_literal",
                    )
                elif _API_EXAMPLE_PLATFORM_KEY_RE.search(value):
                    raise Problem(
                        400,
                        "api_example 仅允许包含纯业务参数，禁止包含 spec/GPU/保活/Google Drive/Token 等工作台平台配置。",
                        code="forbidden_platform_field",
                    )
                else:
                    merged["api_example"] = value

        rec_gpu = str(merged.get("recommended_gpu") or "T4").upper()
        rec_shape = str(merged.get("recommended_shape") or "SHAPE_STANDARD").upper()
        if rec_gpu in _SINGLE_SHAPE_GPUS and rec_shape == "SHAPE_HIGHMEM":
            if "recommended_shape" in patch and patch.get("recommended_shape") == "SHAPE_HIGHMEM":
                raise Problem(
                    400,
                    f"{rec_gpu} 仅支持 SHAPE_STANDARD，不支持 SHAPE_HIGHMEM。",
                    code="invalid_gpu_shape",
                )
            merged["recommended_shape"] = "SHAPE_STANDARD"
            rec_shape = "SHAPE_STANDARD"
        elif rec_gpu == "AUTO" and rec_shape == "SHAPE_HIGHMEM":
            merged["recommended_shape"] = "SHAPE_STANDARD"
            rec_shape = "SHAPE_STANDARD"

        min_vram = merged.get("min_vram_gb")
        if (
            rec_gpu != "AUTO"
            and isinstance(min_vram, int)
            and min_vram > 0
            and any(k in patch for k in ("recommended_gpu", "recommended_shape", "min_vram_gb"))
        ):
            rec_vram = spec_vram_gb({"variant": "VARIANT_GPU", "accelerator": rec_gpu, "shape": rec_shape})
            if rec_vram is not None and rec_vram < min_vram:
                raise Problem(
                    400,
                    f"推荐 GPU（{rec_gpu} · {rec_vram}GB）低于 min_vram_gb（{min_vram}GB），请调整 recommended_gpu/recommended_shape 或改为 AUTO。",
                    code="insufficient_vram",
                )
        return merged

    def create(self, data: dict | None = None) -> dict:
        if data is not None and not isinstance(data, dict):
            raise Problem(400, "创建参数须为 JSON 对象。", code="invalid_notebook_patch")
        raw = {} if data is None else dict(data)
        custom_id = raw.pop("id", None)
        if custom_id is None:
            nb_id = f"nb-{uuid4().hex[:12]}"
        else:
            if not isinstance(custom_id, str) or not _NB_ID_RE.fullmatch(custom_id):
                raise Problem(400, "Notebook ID 格式无效。", code="invalid_notebook_id")
            nb_id = custom_id

        kind = raw.get("kind", "inference")
        if kind not in NOTEBOOK_KINDS:
            raise Problem(400, f"不支持的任务类型：{kind!r}。", code="invalid_notebook_patch")
        default_runner = "custom" if kind in ("training", "finetune", "custom") else "transformers"
        runner = raw.get("runner", default_runner)
        model_val = raw.get("model") if isinstance(raw.get("model"), str) else ""
        now = _utc_now()
        base = {
            "id": nb_id,
            "title": _default_title_from_model(model_val),
            "description": "",
            "kind": kind,
            "model": "",
            "revision": None,
            "runner": runner if isinstance(runner, str) and runner in _VALID_RUNNERS else default_runner,
            "recommended_gpu": "T4",
            "recommended_shape": "SHAPE_STANDARD",
            "min_vram_gb": None,
            "extra_packages": [],
            "trust_remote_code": False,
            "load_parameters": {},
            "default_parameters": {},
            "load_code": "",
            "run_code": "",
            "ui_schema": default_ui_schema(kind, runner if isinstance(runner, str) else default_runner),
            "api_example": "",
            "chat_history": [],
            "created_at": now,
            "updated_at": now,
            "synced_to_drive_at": None,
            "drive_file_id": None,
            "drive_ipynb_file_id": None,
        }
        validated = self.validate_patch(base, raw)
        with self._lock:
            path = self._path_for(nb_id)
            if path.exists():
                raise Problem(409, "该 Notebook ID 已存在。", code="notebook_exists")
            self._write_unlocked(validated)
            return copy.deepcopy(validated)

    def update(self, nb_id: str, patch: dict) -> dict:
        with self._lock:
            existing = self._read_unlocked(nb_id)
            merged = self.validate_patch(existing, patch)
            merged["updated_at"] = _utc_now()
            self._write_unlocked(merged)
            return copy.deepcopy(merged)

    def delete(self, nb_id: str) -> dict:
        with self._lock:
            path = self._path_for(nb_id)
            if not path.is_file():
                raise Problem(404, "未找到该 Notebook。", code="notebook_not_found")
            try:
                path.unlink()
            except OSError as exc:
                raise Problem(
                    500,
                    "删除 Notebook 失败。",
                    code="notebook_delete_failed",
                    detail=redact_secrets(f"{type(exc).__name__}: {exc}"),
                ) from exc
            return {"deleted": True, "id": nb_id}

    def append_chat(self, nb_id: str, role: str, content: str, *, updated_notebook: bool = False) -> dict:
        if role not in ("user", "assistant"):
            raise Problem(400, "对话角色无效。", code="invalid_chat_role")
        if not isinstance(content, str):
            raise Problem(400, "对话内容须为文本。", code="invalid_chat_content")
        with self._lock:
            nb = self._read_unlocked(nb_id)
            history = list(nb.get("chat_history") or [])
            history.append({
                "role": role,
                "content": content,
                "timestamp": _utc_now(),
                "updated_notebook": bool(updated_notebook),
            })
            nb["chat_history"] = history[-MAX_CHAT_HISTORY:]
            nb["updated_at"] = _utc_now()
            self._write_unlocked(nb)
            return copy.deepcopy(nb)

    def reset_chat(self, nb_id: str) -> dict:
        with self._lock:
            nb = self._read_unlocked(nb_id)
            nb["chat_history"] = []
            nb["updated_at"] = _utc_now()
            self._write_unlocked(nb)
            return copy.deepcopy(nb)

    def mark_synced(
        self,
        nb_id: str,
        *,
        drive_file_id: str | None = None,
        drive_ipynb_file_id: str | None = None,
    ) -> dict:
        with self._lock:
            nb = self._read_unlocked(nb_id)
            nb["synced_to_drive_at"] = _utc_now()
            if drive_file_id:
                nb["drive_file_id"] = str(drive_file_id)
            if drive_ipynb_file_id:
                nb["drive_ipynb_file_id"] = str(drive_ipynb_file_id)
            self._write_unlocked(nb)
            return copy.deepcopy(nb)

    def build_run_payload(self, nb: dict, request_body: dict | None = None) -> dict:
        if request_body is None:
            req = {}
        elif isinstance(request_body, dict):
            req = request_body
        else:
            raise Problem(400, "请求体须为 JSON 对象。", code="invalid_run_request")

        runner = nb.get("runner") or "transformers"
        run_code = str(nb.get("run_code") or "")
        if runner == "custom" and not run_code.strip():
            raise Problem(
                400,
                "该 Notebook 尚未生成可运行脚本，请先让 Pi 助手生成或手动填写运行脚本。",
                code="empty_notebook_script",
            )

        values = req.get("values")
        if values is not None and not isinstance(values, dict):
            raise Problem(400, "values 须为 JSON 对象。", code="invalid_run_request")

        req_files = req.get("files")
        if req_files is not None and not isinstance(req_files, list):
            raise Problem(400, "files 须为数组。", code="invalid_run_request")
        files: list[dict] = [dict(f) if isinstance(f, dict) else f for f in (req_files or [])]

        parameters = copy.deepcopy(nb.get("default_parameters") or {})
        load_parameters = copy.deepcopy(nb.get("load_parameters") or {})
        prompt_parts: list[str] = []

        schema_inputs = (nb.get("ui_schema") or {}).get("inputs") or []
        has_direct_alt_input = bool(req.get("messages")) or req.get("inputs") is not None

        for field in schema_inputs:
            name = field["name"]
            ftype = field["type"]
            target = field["target"]

            if values is not None and name in values:
                raw_val = values[name]
            elif name in req and (name not in _RUN_RESERVED_KEYS or (name == "prompt" and target == "prompt")):
                raw_val = req[name]
            elif field.get("default") is not None:
                raw_val = field["default"]
            else:
                raw_val = None

            is_file_field = target == "files" or ftype in ("image", "video", "audio", "file")
            is_empty = (
                raw_val is None
                or (isinstance(raw_val, str) and not raw_val.strip())
                or (isinstance(raw_val, list) and not raw_val)
            )
            is_random_seed_field = ftype == "seed" or bool(field.get("randomize"))
            if is_random_seed_field and (is_empty or (isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool) and raw_val < 0) or (isinstance(raw_val, str) and raw_val.strip() == "-1")):
                raw_val = random.randint(0, 2**31 - 1)
                is_empty = False

            if field.get("required") and is_empty:
                if is_file_field and (files or req.get("image_base64")):
                    continue
                if target == "prompt" and has_direct_alt_input:
                    continue
                raise Problem(400, f"缺少必填项：{field['label']}", code="missing_required_field")

            if raw_val is None or (isinstance(raw_val, list) and not raw_val):
                continue
            if (is_file_field or ftype in ("number", "slider", "seed")) and isinstance(raw_val, str) and not raw_val.strip():
                continue
            if is_file_field and files and (isinstance(raw_val, str) or (isinstance(raw_val, list) and all(isinstance(x, str) for x in raw_val))):
                continue

            coerced = _coerce_field_value(field, raw_val)
            if coerced is None:
                continue

            if target == "prompt":
                text_val = str(coerced)
                if text_val:
                    prompt_parts.append(text_val)
            elif target == "parameters":
                parameters[name] = coerced
            elif target == "load_parameters":
                load_parameters[name] = coerced
            elif target == "files":
                if isinstance(coerced, list):
                    files.extend(coerced)
                elif isinstance(coerced, dict):
                    files.append(coerced)

        if values is not None:
            declared_names = {field["name"] for field in schema_inputs}
            for k, v in values.items():
                if k in declared_names or k in _RUN_RESERVED_KEYS:
                    continue
                if isinstance(k, str) and k.strip() and v is not None:
                    parameters[k] = v

        if "parameters" in req and req["parameters"] is not None:
            parameters.update(_validate_param_dict(req["parameters"], "parameters"))
        if "load_parameters" in req and req["load_parameters"] is not None:
            load_parameters.update(_validate_param_dict(req["load_parameters"], "load_parameters"))

        prompt_val: str | None = "\n".join(prompt_parts) if prompt_parts else None
        if prompt_val is None and "prompt" in req and req["prompt"] is not None:
            prompt_val = str(req["prompt"])
        elif prompt_val is None and values is not None and isinstance(values.get("prompt"), str):
            prompt_val = str(values["prompt"])

        reuse_ep: str | None = None
        if req.get("reuse_endpoint") is not None:
            reuse_ep = str(req["reuse_endpoint"]).strip()
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", reuse_ep):
                raise Problem(400, "reuse_endpoint 格式无效。", code="invalid_reuse_endpoint")

        reuse_rt = req.get("_reuse_runtime") if isinstance(req.get("_reuse_runtime"), dict) else None
        raw_spec = req.get("spec")
        raw_candidates = req.get("candidate_specs")
        auto_gpu = bool(req.get("auto_gpu")) or raw_spec == "auto" or (
            isinstance(raw_spec, dict) and raw_spec.get("mode") == "auto"
        )
        candidate_specs: list[dict] = []
        if isinstance(raw_candidates, list) and raw_candidates:
            for item in raw_candidates:
                _check_spec_vram(nb, item, reuse_endpoint=reuse_ep, reuse_runtime=reuse_rt)
                candidate_specs.append(dict(item))
            spec = dict(candidate_specs[0])
        elif auto_gpu or (raw_spec is None and str(nb.get("recommended_gpu") or "").upper() == "AUTO"):
            candidate_specs = qualifying_gpu_specs(nb)
            spec = dict(candidate_specs[0])
        else:
            spec = raw_spec
            if spec is None:
                acc = nb.get("recommended_gpu") or "T4"
                shape = "SHAPE_STANDARD" if str(acc).upper() in _SINGLE_SHAPE_GPUS else (nb.get("recommended_shape") or "SHAPE_STANDARD")
                spec = {
                    "variant": "VARIANT_GPU",
                    "accelerator": acc,
                    "shape": shape,
                }
            _check_spec_vram(nb, spec, reuse_endpoint=reuse_ep, reuse_runtime=reuse_rt)

        payload: dict = {
            "notebook_id": nb["id"],
            "runner": runner,
            "model": nb.get("model") or "custom-task",
            "revision": nb.get("revision"),
            "extra_packages": list(nb.get("extra_packages") or []),
            "trust_remote_code": bool(nb.get("trust_remote_code", False)),
            "custom_load_code": str(nb.get("load_code") or ""),
            "custom_infer_code": run_code,
            "parameters": parameters,
            "load_parameters": load_parameters,
            "spec": spec,
            "keep_alive_seconds": req.get("keep_alive_seconds", -1),
            "use_drive_cache": True if "use_drive_cache" not in req else bool(req["use_drive_cache"]),
            "drive_cache_dir": req.get("drive_cache_dir") or DEFAULT_DRIVE_CACHE_DIR,
        }
        if candidate_specs:
            payload["candidate_specs"] = candidate_specs
        if prompt_val is not None:
            payload["prompt"] = prompt_val
        if "inputs" in req and req["inputs"] is not None:
            payload["inputs"] = req["inputs"]
        if "messages" in req and req["messages"] is not None:
            payload["messages"] = req["messages"]
        if files:
            payload["files"] = files
        if "image_base64" in req and req["image_base64"] is not None:
            payload["image_base64"] = req["image_base64"]
        if req.get("timeout_seconds") is not None:
            payload["timeout_seconds"] = req["timeout_seconds"]
        if req.get("request_id") is not None:
            payload["request_id"] = req["request_id"]
        if reuse_ep:
            payload["reuse_endpoint"] = reuse_ep
        for flag_key in ("confirm_cu", "confirmed_positive_balance", "allow_hf_runtime"):
            if flag_key in req:
                payload[flag_key] = req[flag_key]
        return payload

    def build_start_payload(self, nb: dict, request_body: dict | None = None) -> dict:
        if request_body is None:
            req = {}
        elif isinstance(request_body, dict):
            req = request_body
        else:
            raise Problem(400, "请求体须为 JSON 对象。", code="invalid_start_request")

        runner = nb.get("runner") or "transformers"
        load_parameters = copy.deepcopy(nb.get("load_parameters") or {})
        values = req.get("values")
        if values is not None and not isinstance(values, dict):
            raise Problem(400, "values 须为 JSON 对象。", code="invalid_start_request")
        schema_inputs = (nb.get("ui_schema") or {}).get("inputs") or []
        for field in schema_inputs:
            if field.get("target") != "load_parameters":
                continue
            name = field["name"]
            if values is not None and name in values:
                raw_val = values[name]
            elif name in req and name not in _RUN_RESERVED_KEYS:
                raw_val = req[name]
            elif field.get("default") is not None:
                raw_val = field["default"]
            else:
                raw_val = None
            if raw_val is None or (isinstance(raw_val, list) and not raw_val):
                continue
            if field.get("type") in ("number", "slider") and isinstance(raw_val, str) and not raw_val.strip():
                continue
            coerced = _coerce_field_value(field, raw_val)
            if coerced is not None:
                load_parameters[name] = coerced
        if "load_parameters" in req and req["load_parameters"] is not None:
            load_parameters.update(_validate_param_dict(req["load_parameters"], "load_parameters"))

        reuse_ep: str | None = None
        if req.get("reuse_endpoint") is not None:
            reuse_ep = str(req["reuse_endpoint"]).strip()
            if not re.fullmatch(r"[A-Za-z0-9._-]{1,128}", reuse_ep):
                raise Problem(400, "reuse_endpoint 格式无效。", code="invalid_reuse_endpoint")

        reuse_rt = req.get("_reuse_runtime") if isinstance(req.get("_reuse_runtime"), dict) else None
        raw_spec = req.get("spec")
        raw_candidates = req.get("candidate_specs")
        auto_gpu = bool(req.get("auto_gpu")) or raw_spec == "auto" or (
            isinstance(raw_spec, dict) and raw_spec.get("mode") == "auto"
        )
        candidate_specs: list[dict] = []
        if isinstance(raw_candidates, list) and raw_candidates:
            for item in raw_candidates:
                _check_spec_vram(nb, item, reuse_endpoint=reuse_ep, reuse_runtime=reuse_rt)
                candidate_specs.append(dict(item))
            spec = dict(candidate_specs[0])
        elif auto_gpu or (raw_spec is None and str(nb.get("recommended_gpu") or "").upper() == "AUTO"):
            candidate_specs = qualifying_gpu_specs(nb)
            spec = dict(candidate_specs[0])
        else:
            spec = raw_spec
            if spec is None:
                acc = nb.get("recommended_gpu") or "T4"
                shape = "SHAPE_STANDARD" if str(acc).upper() in _SINGLE_SHAPE_GPUS else (nb.get("recommended_shape") or "SHAPE_STANDARD")
                spec = {
                    "variant": "VARIANT_GPU",
                    "accelerator": acc,
                    "shape": shape,
                }
            _check_spec_vram(nb, spec, reuse_endpoint=reuse_ep, reuse_runtime=reuse_rt)
        ka = req.get("keep_alive_seconds", -1)
        if ka == 0:
            ka = -1

        payload: dict = {
            "notebook_id": nb["id"],
            "runner": runner,
            "model": nb.get("model") or "custom-task",
            "revision": nb.get("revision"),
            "extra_packages": list(nb.get("extra_packages") or []),
            "trust_remote_code": bool(nb.get("trust_remote_code", False)),
            "custom_load_code": str(nb.get("load_code") or ""),
            "custom_infer_code": str(nb.get("run_code") or ""),
            "parameters": copy.deepcopy(nb.get("default_parameters") or {}),
            "load_parameters": load_parameters,
            "spec": spec,
            "keep_alive_seconds": ka,
            "use_drive_cache": True if "use_drive_cache" not in req else bool(req["use_drive_cache"]),
            "drive_cache_dir": req.get("drive_cache_dir") or DEFAULT_DRIVE_CACHE_DIR,
            "load_only": True,
        }
        if candidate_specs:
            payload["candidate_specs"] = candidate_specs
        if req.get("timeout_seconds") is not None:
            payload["timeout_seconds"] = req["timeout_seconds"]
        if req.get("request_id") is not None:
            payload["request_id"] = req["request_id"]
        if reuse_ep:
            payload["reuse_endpoint"] = reuse_ep
        return payload

    def sync_to_drive(self, nb_id: str, session, *, drive_root_name: str = "colab-inference-cache") -> dict:
        if (
            not isinstance(drive_root_name, str)
            or not drive_root_name.strip()
            or "/" in drive_root_name
            or any(ord(ch) < 32 or ord(ch) == 127 for ch in drive_root_name)
        ):
            raise Problem(400, "Drive 根目录名无效。", code="invalid_drive_root")
        root_name = drive_root_name.strip()
        nb = self.get(nb_id)

        root_folder_id = _drive_ensure_folder(session, root_name, "root")
        notebooks_folder_id = _drive_ensure_folder(session, "notebooks", root_folder_id)

        json_bytes = json.dumps(nb, ensure_ascii=False, indent=2).encode("utf-8")
        ipynb_bytes = json.dumps(export_ipynb(nb), ensure_ascii=False, indent=2).encode("utf-8")

        json_file_id = _drive_upsert_file(
            session,
            notebooks_folder_id,
            f"{nb_id}.json",
            "application/json",
            json_bytes,
            existing_id=nb.get("drive_file_id"),
        )
        ipynb_file_id = _drive_upsert_file(
            session,
            notebooks_folder_id,
            f"{nb_id}.ipynb",
            "application/x-ipynb+json",
            ipynb_bytes,
            existing_id=nb.get("drive_ipynb_file_id"),
        )

        with self._lock:
            latest = self._read_unlocked(nb_id)
            latest["synced_to_drive_at"] = _utc_now()
            latest["drive_file_id"] = json_file_id
            latest["drive_ipynb_file_id"] = ipynb_file_id
            self._write_unlocked(latest)
            updated_nb = copy.deepcopy(latest)

        return {
            "notebook": updated_nb,
            "synced": True,
            "drive_file_id": json_file_id,
            "drive_ipynb_file_id": ipynb_file_id,
        }


_LOAD_INJECTED_GLOBALS: frozenset[str] = frozenset({
    "MODEL_NAME",
    "REVISION",
    "HF_TOKEN",
    "CACHE_DIR",
    "DRIVE_CACHE_ROOT",
    "DRIVE_OUTPUT_DIR",
    "DRIVE_OUTPUTS_DIR",
    "DRIVE_NOTEBOOKS_DIR",
    "DRIVE_DATASETS_DIR",
    "PARAMETERS",
    "LOAD_PARAMETERS",
    "STATE",
    "emit_hud",
})
_RUN_INJECTED_GLOBALS: frozenset[str] = _LOAD_INJECTED_GLOBALS | frozenset({
    "PAYLOAD",
    "JOB_ID",
    "INPUT_FILES",
    "ARTIFACT_DIR",
    "add_artifact",
    "RESULT",
    "TOKENS",
})
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset({
    "__name__",
    "__file__",
    "__doc__",
    "__builtins__",
    "__package__",
})
_NON_HF_FIRST_SEGMENTS: frozenset[str] = frozenset({
    "image", "video", "audio", "text", "application", "font", "model", "multipart",
    "content", "tmp", "usr", "etc", "var", "opt", "dev", "proc", "sys", "bin", "lib",
    "split", "samples", "assets", "images", "examples", "weights", "models", "checkpoints",
    "workflow_examples", "workflows", "vae", "unet", "transformer", "text_encoder",
    "tokenizer", "scheduler", "processor", "connectors", "vocoder", "audio_vae",
    "diffusion_models", "latent_upscale_models", "text_encoders", "loras", "lora",
    "datasets", "spaces", "collections", "api", "docs", "blog", "raw", "resolve",
    "http", "https", "fp8", "bf16", "fp16", "int8", "gguf",
})
_FILE_EXT_SUFFIXES: tuple[str, ...] = (
    ".py", ".js", ".mjs", ".ts", ".json", ".yaml", ".yml", ".toml", ".txt", ".md",
    ".sh", ".mp4", ".mov", ".webm", ".mkv", ".png", ".jpg", ".jpeg", ".webp", ".gif",
    ".wav", ".mp3", ".flac", ".ogg", ".glb", ".gltf", ".obj", ".stl", ".ply", ".html",
    ".css", ".csv", ".tsv", ".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".bin",
    ".onnx", ".zip", ".tar", ".gz", ".xz", ".jinja", ".model", ".vocab",
)
_WEIGHT_FILE_SUFFIXES: tuple[str, ...] = (".safetensors", ".gguf", ".ckpt")
_HF_REPO_LITERAL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,63}/[A-Za-z0-9][A-Za-z0-9._-]{1,95}$")
_PLATFORM_FORBIDDEN_API_FIELDS: tuple[str, ...] = (
    "keep_alive_seconds",
    "use_drive_cache",
    "drive_cache_dir",
    "hf_token",
)


def _issue(code: str, severity: str, location: str, message: str, suggestion: str = "") -> dict:
    item = {
        "code": code,
        "severity": severity,
        "location": location,
        "message": message,
    }
    if suggestion:
        item["suggestion"] = suggestion
    return item


def _collect_targets(node: ast.AST, out: set[str]) -> None:
    if isinstance(node, ast.Name):
        out.add(node.id)
    elif isinstance(node, (ast.Tuple, ast.List)):
        for elt in node.elts:
            _collect_targets(elt, out)
    elif isinstance(node, ast.Starred):
        _collect_targets(node.value, out)


def _collect_scope_bindings(stmts: list[ast.AST]) -> set[str]:
    bound: set[str] = set()

    def _walk(node: ast.AST) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
            return
        if isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                _collect_targets(t, bound)
        elif isinstance(node, ast.AnnAssign):
            _collect_targets(node.target, bound)
        elif isinstance(node, ast.AugAssign):
            _collect_targets(node.target, bound)
        elif isinstance(node, (ast.For, ast.AsyncFor)):
            _collect_targets(node.target, bound)
        elif isinstance(node, (ast.With, ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    _collect_targets(item.optional_vars, bound)
        elif isinstance(node, ast.ExceptHandler):
            if node.name:
                bound.add(node.name)
        elif isinstance(node, ast.NamedExpr):
            _collect_targets(node.target, bound)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            bound.update(node.names)
        elif hasattr(ast, "MatchAs") and isinstance(node, ast.MatchAs) and node.name:
            bound.add(node.name)
        elif hasattr(ast, "MatchStar") and isinstance(node, ast.MatchStar) and node.name:
            bound.add(node.name)
        elif hasattr(ast, "MatchMapping") and isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    for stmt in stmts:
        _walk(stmt)
    return bound


def _find_undefined_names(tree: ast.Module, injected: frozenset[str]) -> list[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            return []

    root_scope = set(_BUILTIN_NAMES) | set(injected) | _collect_scope_bindings(tree.body)
    undefined: list[str] = []
    seen_undef: set[str] = set()

    def _is_bound(name: str, scopes: list[set[str]]) -> bool:
        return any(name in sc for sc in scopes)

    def _visit(node: ast.AST, scopes: list[set[str]]) -> None:
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and not _is_bound(node.id, scopes):
                if node.id not in seen_undef:
                    seen_undef.add(node.id)
                    undefined.append(node.id)
            return

        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in node.decorator_list:
                _visit(dec, scopes)
            for d in node.args.defaults:
                _visit(d, scopes)
            for d in node.args.kw_defaults:
                if d is not None:
                    _visit(d, scopes)
            if node.returns is not None:
                _visit(node.returns, scopes)
            all_args = [
                *node.args.posonlyargs,
                *node.args.args,
                *node.args.kwonlyargs,
            ]
            if node.args.vararg is not None:
                all_args.append(node.args.vararg)
            if node.args.kwarg is not None:
                all_args.append(node.args.kwarg)
            for arg in all_args:
                if arg.annotation is not None:
                    _visit(arg.annotation, scopes)
            fn_scope = {arg.arg for arg in all_args} | _collect_scope_bindings(node.body)
            new_scopes = [*scopes, fn_scope]
            for stmt in node.body:
                _visit(stmt, new_scopes)
            return

        if isinstance(node, ast.Lambda):
            for d in node.args.defaults:
                _visit(d, scopes)
            for d in node.args.kw_defaults:
                if d is not None:
                    _visit(d, scopes)
            lam_names = {
                a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)
            }
            if node.args.vararg is not None:
                lam_names.add(node.args.vararg.arg)
            if node.args.kwarg is not None:
                lam_names.add(node.args.kwarg.arg)
            _visit(node.body, [*scopes, lam_names])
            return

        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                _visit(dec, scopes)
            for base in node.bases:
                _visit(base, scopes)
            for kw in node.keywords:
                _visit(kw.value, scopes)
            cls_scope = _collect_scope_bindings(node.body)
            new_scopes = [*scopes, cls_scope]
            for stmt in node.body:
                _visit(stmt, new_scopes)
            return

        if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            comp_scope: set[str] = set()
            comp_scopes = [*scopes, comp_scope]
            for idx, gen in enumerate(node.generators):
                _visit(gen.iter, scopes if idx == 0 else comp_scopes)
                _collect_targets(gen.target, comp_scope)
                for cond in gen.ifs:
                    _visit(cond, comp_scopes)
            if isinstance(node, ast.DictComp):
                _visit(node.key, comp_scopes)
                _visit(node.value, comp_scopes)
            else:
                _visit(node.elt, comp_scopes)
            return

        for child in ast.iter_child_nodes(node):
            _visit(child, scopes)

    for stmt in tree.body:
        _visit(stmt, [root_scope])
    return undefined


def _extract_embedded_python_blocks(tree: ast.AST, field_name: str) -> tuple[list[tuple[str, ast.Module, str]], list[dict]]:
    """Extract multi-line Python module strings written inside load_code/run_code (e.g. ENGINE = r'''...''')."""
    blocks: list[tuple[str, ast.Module, str]] = []
    errors: list[dict] = []
    py_var_names: set[str] = set()

    # Detect variable names written to a .py file via open(..., "w") / .write(VAR)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "write":
            if node.args and isinstance(node.args[0], ast.Name):
                py_var_names.add(node.args[0].id)

    for idx, node in enumerate(ast.walk(tree)):
        var_name = None
        val = None
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            var_name = node.targets[0].id
            val = node.value.value
        else:
            continue

        if "\n" not in val or len(val) < 80:
            continue
        looks_like_python = (
            var_name in py_var_names
            or bool(re.search(r"^(?:import |from \S+ import |def [A-Za-z_])", val, re.MULTILINE))
        )
        if not looks_like_python:
            continue
        loc = f"{field_name}[{var_name}]"
        try:
            sub_tree = ast.parse(val, filename=f"<{loc}>", mode="exec")
            compile(sub_tree, f"<{loc}>", "exec")
        except SyntaxError as exc:
            if var_name in py_var_names:
                errors.append(
                    _issue(
                        "embedded_python_syntax",
                        "error",
                        loc,
                        f"Embedded Python code in {loc} has a syntax error at line {exc.lineno or 1}: {exc.msg}",
                        "Fix the Python syntax error inside the embedded module string.",
                    )
                )
            continue
        blocks.append((loc, sub_tree, val))
    return blocks, errors


def _check_meta_to_empty_fp32(tree: ast.AST, source: str, location: str) -> list[dict]:
    """Detect calling .to_empty(device='cuda') on a meta model without casting dtype first (causes 2x VRAM OOM)."""
    issues: list[dict] = []
    lines = source.splitlines()
    dtype_hint_re = re.compile(
        r"\b(?:bfloat16|float16|half|set_default_dtype|float8|fp8|fp16|bf16)\b|dtype\s*="
    )

    containers: list[tuple[str, ast.AST]] = [(location, tree)]
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            containers.append((f"{location}:{node.name}", node))

    flagged_lines: set[int] = set()
    for loc, container in reversed(containers):
        start_ln = getattr(container, "lineno", 1) or 1
        for node in ast.walk(container):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to_empty"):
                continue
            call_ln = getattr(node, "lineno", 0) or 0
            if call_ln in flagged_lines:
                continue
            # Check whether this to_empty targets cuda/gpu (not cpu/meta)
            call_src = "\n".join(lines[max(0, call_ln - 1) : min(len(lines), call_ln + 1)])
            if "cpu" in call_src.lower() and "cuda" not in call_src.lower():
                continue
            preceding = "\n".join(lines[max(0, start_ln - 1) : max(0, call_ln - 1)])
            if not ("meta" in preceding or "from_config" in preceding):
                continue
            if not dtype_hint_re.search(preceding):
                flagged_lines.add(call_ln)
                issues.append(
                    _issue(
                        "meta_to_empty_fp32_oom",
                        "error",
                        f"{loc}:L{call_ln}",
                        "Calling .to_empty(device='cuda') on a meta-initialized model without casting to bfloat16/float16 first allocates float32 (2x VRAM) and will OOM on large models.",
                        "Cast on the meta device first (e.g. `model = model.to(dtype=torch.bfloat16)`) or wrap `from_config` with `torch.set_default_dtype(torch.bfloat16)` before calling `.to_empty(device='cuda')`.",
                    )
                )
    return issues


def _check_hf_cache_mutation(tree: ast.AST, source: str, location: str) -> list[dict]:
    """Detect modifying model_index.json/config.json directly inside HF snapshot_download cache directories."""
    issues: list[dict] = []
    if "snapshot_download" not in source and "CACHE_DIR" not in source:
        return issues

    lines = source.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        s_ln = (node.lineno or 1) - 1
        e_ln = getattr(node, "end_lineno", len(lines)) or len(lines)
        fn_src = "\n".join(lines[s_ln:e_ln])
        if "model_index.json" not in fn_src:
            continue
        writes_json = bool(
            re.search(r"open\([^)]*[\"']w[+b]?[\"']", fn_src)
            or ".write_text(" in fn_src
            or "json.dump(" in fn_src
        )
        stages_in_content = bool(re.search(r"[\"']/content/|tempfile\.mkdtemp|os\.symlink", fn_src))
        if writes_json and not stages_in_content:
            issues.append(
                _issue(
                    "hf_cache_mutation",
                    "error",
                    f"{location}:{node.name}",
                    "Writing or patching model_index.json directly inside the Hugging Face snapshot_download cache directory corrupts cached symlinks and Google Drive cache.",
                    "Pass custom components directly via `cls.from_pretrained(comp_dir, transformer=transformer, ...)` or stage symlinks into a separate `/content/...` directory instead of writing inside CACHE_DIR.",
                )
            )
    return issues


def _check_silent_core_input_drop(tree: ast.AST, source: str, location: str) -> list[dict]:
    """Detect dynamically stripping unsupported pipeline kwargs (which silently drops image/video/audio conditioning)."""
    issues: list[dict] = []
    if "inspect.signature" not in source and "signature(" not in source:
        return issues
    lines = source.splitlines()
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        s_ln = (node.lineno or 1) - 1
        e_ln = getattr(node, "end_lineno", len(lines)) or len(lines)
        fn_src = "\n".join(lines[s_ln:e_ln])
        has_sig = "signature(" in fn_src
        drops_kwargs = bool(re.search(r"\bkwargs\.pop\(", fn_src))
        protects_modalities = bool(
            re.search(r"[\"']image[\"']|[\"']video[\"']|[\"']audio[\"']|[\"']mask[\"']", fn_src)
            and "raise" in fn_src
        )
        if has_sig and drops_kwargs and not protects_modalities:
            issues.append(
                _issue(
                    "silent_core_input_drop",
                    "warning",
                    f"{location}:{node.name}",
                    "Dynamically popping unsupported pipeline kwargs based on inspect.signature() can silently drop core modality inputs (e.g. `image`, `video`, `audio`) instead of routing to the right pipeline class.",
                    "Inspect the real library source (`inspect_github_file`) or live runtime (`probe_warm_runtime`), route I2V/multimodal calls to the dedicated pipeline class (e.g. `*ImageToVideoPipeline.from_pipe(pipe)`), and raise an explicit error if a required input is unsupported.",
                )
            )
    return issues


def _check_unbatched_video_encode(source: str, location: str) -> list[dict]:
    """Detect passing a 5D batched (B, F, H, W, C) video ndarray into export_to_video/encode_video."""
    if not ("export_to_video" in source or "encode_video" in source):
        return []
    if 'output_type="np"' not in source and "output_type='np'" not in source:
        return []
    handles_5d = bool(
        re.search(r"ndim\s*(?:==\s*5|>\s*4|>=\s*5|!=\s*4)|\.squeeze\(", source)
    )
    if handles_5d:
        return []
    return [
        _issue(
            "unbatched_video_encode",
            "warning",
            location,
            "Video pipeline uses output_type='np' with export_to_video/encode_video without explicitly unwrapping 5D batched (B, F, H, W, C) numpy arrays to 4D (F, H, W, C).",
            "Unwrap batched arrays cleanly (e.g. `while arr.ndim > 4: arr = arr[0]`) before encoding to avoid channel/unpack errors.",
        )
    ]


def _extract_state_keys(tree: ast.AST) -> tuple[set[str], set[str], bool]:
    """Return (written_keys, read_keys, has_dynamic_write) for STATE dict accesses."""
    written: set[str] = set()
    read: set[str] = set()
    dynamic_write = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "STATE":
            key_val = node.slice.value if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str) else None
            if isinstance(node.ctx, (ast.Store, ast.Del)):
                if key_val is not None:
                    written.add(key_val)
                else:
                    dynamic_write = True
            elif isinstance(node.ctx, ast.Load) and key_val is not None:
                read.add(key_val)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "STATE":
                if node.func.attr == "get" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    read.add(node.args[0].value)
                elif node.func.attr == "setdefault" and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    written.add(node.args[0].value)
                elif node.func.attr == "update":
                    if node.args and isinstance(node.args[0], ast.Dict):
                        for k in node.args[0].keys:
                            if isinstance(k, ast.Constant) and isinstance(k.value, str):
                                written.add(k.value)
                            else:
                                dynamic_write = True
                    else:
                        dynamic_write = True
    return written, read, dynamic_write


def _extract_hf_refs_from_trees(trees: list[tuple[str, ast.AST, str]]) -> tuple[list[str], list[str], list[str]]:
    """Extract candidate HF repo IDs, weight file paths, and allow_patterns from code ASTs."""
    repos: list[str] = []
    seen_repos: set[str] = set()
    weight_files: list[str] = []
    seen_files: set[str] = set()
    allow_patterns: list[str] = []

    for _, tree, _ in trees:
        # Look for COMPONENT_PATTERNS / allow_patterns string lists
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                tname = node.targets[0].id.lower()
                if ("pattern" in tname or "component" in tname) and isinstance(node.value, (ast.List, ast.Tuple)):
                    vals = [
                        e.value for e in node.value.elts
                        if isinstance(e, ast.Constant) and isinstance(e.value, str) and ("*" in e.value or "/" in e.value)
                    ]
                    if vals and ("pattern" in tname or len(vals) >= 3):
                        allow_patterns.extend(vals)
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "allow_patterns" and isinstance(kw.value, (ast.List, ast.Tuple)):
                        vals = [
                            e.value for e in kw.value.elts
                            if isinstance(e, ast.Constant) and isinstance(e.value, str)
                        ]
                        allow_patterns.extend(vals)

            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                s = node.value.strip()
                if not s or "\n" in s or " " in s or len(s) > 256:
                    continue
                low = s.lower()
                if (
                    low.endswith(_WEIGHT_FILE_SUFFIXES)
                    and low not in _WEIGHT_FILE_SUFFIXES
                    and not s.startswith((".", "/", "http://", "https://"))
                    and "%" not in s
                    and "{" not in s
                    and s not in seen_files
                ):
                    seen_files.add(s)
                    weight_files.append(s)
                if _HF_REPO_LITERAL_RE.fullmatch(s):
                    org, name = s.split("/", 1)
                    if (
                        org.lower() not in _NON_HF_FIRST_SEGMENTS
                        and not low.endswith(_FILE_EXT_SUFFIXES)
                        and "." not in org
                        and s not in seen_repos
                    ):
                        seen_repos.add(s)
                        repos.append(s)
    return repos, weight_files, allow_patterns


def static_preflight_check(nb: dict) -> dict:
    """Fast (~5ms), zero-network static preflight verification for a Notebook."""
    errors: list[dict] = []
    warnings: list[dict] = []

    runner = str(nb.get("runner") or "transformers")
    kind = str(nb.get("kind") or "inference")
    load_code = str(nb.get("load_code") or "")
    run_code = str(nb.get("run_code") or "")

    load_tree: ast.Module | None = None
    run_tree: ast.Module | None = None
    all_load_trees: list[tuple[str, ast.AST, str]] = []
    all_run_trees: list[tuple[str, ast.AST, str]] = []

    for field_name, code_str in (("load_code", load_code), ("run_code", run_code)):
        if not code_str.strip():
            continue
        try:
            validate_python_code(code_str, field_name)
            tree = ast.parse(code_str, filename=f"<{field_name}>", mode="exec")
        except Problem as exc:
            errors.append(_issue(exc.code or "invalid_python_code", "error", field_name, str(exc)))
            continue
        if field_name == "load_code":
            load_tree = tree
            all_load_trees.append((field_name, tree, code_str))
            undef = _find_undefined_names(tree, _LOAD_INJECTED_GLOBALS)
            if undef:
                errors.append(
                    _issue(
                        "undefined_global",
                        "error",
                        field_name,
                        f"Undefined symbol(s) in load_code: {', '.join(undef[:8])}",
                        "Import missing modules or use platform-injected globals (MODEL_NAME, HF_TOKEN, CACHE_DIR, STATE, LOAD_PARAMETERS, emit_hud).",
                    )
                )
        else:
            run_tree = tree
            all_run_trees.append((field_name, tree, code_str))
            undef = _find_undefined_names(tree, _RUN_INJECTED_GLOBALS)
            if undef:
                errors.append(
                    _issue(
                        "undefined_global",
                        "error",
                        field_name,
                        f"Undefined symbol(s) in run_code: {', '.join(undef[:8])}",
                        "Import missing modules or use platform-injected globals (JOB_ID, PAYLOAD, INPUT_FILES, PARAMETERS, STATE, ARTIFACT_DIR, add_artifact, emit_hud).",
                    )
                )

        embedded, emb_errors = _extract_embedded_python_blocks(tree, field_name)
        errors.extend(emb_errors)
        for loc, sub_tree, sub_code in embedded:
            try:
                _validate_code_boundaries(sub_tree, loc)
            except Problem as exc:
                errors.append(_issue(exc.code or "forbidden_platform_code", "error", loc, str(exc)))
            sub_undef = _find_undefined_names(sub_tree, frozenset())
            if sub_undef:
                errors.append(
                    _issue(
                        "undefined_global",
                        "error",
                        loc,
                        f"Undefined symbol(s) in {loc}: {', '.join(sub_undef[:8])}",
                        "Define or import all symbols referenced inside the embedded Python module.",
                    )
                )
            if field_name == "load_code":
                all_load_trees.append((loc, sub_tree, sub_code))
            else:
                all_run_trees.append((loc, sub_tree, sub_code))

    # GPU / HF cache / pipeline anti-pattern checks across load_code + run_code + embedded modules
    for loc, tree, src in all_load_trees:
        errors.extend(_check_meta_to_empty_fp32(tree, src, loc))
        errors.extend(_check_hf_cache_mutation(tree, src, loc))
        warnings.extend(_check_silent_core_input_drop(tree, src, loc))
        warnings.extend(_check_unbatched_video_encode(src, loc))
    for loc, tree, src in all_run_trees:
        warnings.extend(_check_silent_core_input_drop(tree, src, loc))
        warnings.extend(_check_unbatched_video_encode(src, loc))

    # Custom runner STATE and RESULT contracts
    if runner == "custom":
        if not run_code.strip():
            errors.append(
                _issue(
                    "empty_run_code",
                    "error",
                    "run_code",
                    "Custom runner requires non-empty run_code.",
                    "Implement per-request execution in run_code.",
                )
            )
        if load_tree is not None and run_tree is not None:
            load_written, _, load_dyn = _extract_state_keys(load_tree)
            _, run_read, _ = _extract_state_keys(run_tree)
            if not load_dyn and load_written:
                missing_keys = sorted(run_read - load_written)
                if missing_keys:
                    errors.append(
                        _issue(
                            "missing_state_key",
                            "error",
                            "run_code",
                            f"run_code reads STATE key(s) never written by load_code: {', '.join(missing_keys)}",
                            "Ensure load_code assigns every STATE[...] key that run_code expects.",
                        )
                    )
        if run_tree is not None and kind == "inference":
            has_result = any(
                isinstance(n, ast.Name) and n.id == "RESULT" and isinstance(n.ctx, ast.Store)
                for n in ast.walk(run_tree)
            )
            has_artifact = any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "add_artifact"
                for n in ast.walk(run_tree)
            )
            if not has_result and not has_artifact:
                warnings.append(
                    _issue(
                        "missing_run_output",
                        "warning",
                        "run_code",
                        "run_code neither assigns RESULT nor calls add_artifact().",
                        "Assign output text/dict to RESULT and/or call add_artifact(path, mime=...).",
                    )
                )

    # GPU VRAM check
    rec_gpu = str(nb.get("recommended_gpu") or "AUTO").upper()
    rec_shape = str(nb.get("recommended_shape") or "SHAPE_STANDARD").upper()
    min_vram = nb.get("min_vram_gb")
    if rec_gpu != "AUTO" and isinstance(min_vram, int) and min_vram > 0:
        gpu_vram = spec_vram_gb(rec_gpu, rec_shape)
        if gpu_vram is not None and gpu_vram < min_vram:
            errors.append(
                _issue(
                    "insufficient_recommended_gpu_vram",
                    "error",
                    "recommended_gpu",
                    f"recommended_gpu {rec_gpu} ({rec_shape}) has {gpu_vram} GB VRAM, below min_vram_gb={min_vram}.",
                    "Use AUTO or pick a GPU with >= min_vram_gb VRAM.",
                )
            )

    # UI preview_html and file input consistency checks
    ui_schema = nb.get("ui_schema") if isinstance(nb.get("ui_schema"), dict) else {}
    if runner == "custom" and run_code.strip():
        schema_inputs = ui_schema.get("inputs") if isinstance(ui_schema.get("inputs"), list) else []
        file_fields = [
            f.get("name")
            for f in schema_inputs
            if isinstance(f, dict)
            and (f.get("target") == "files" or f.get("type") in ("file", "image", "video", "audio"))
        ]
        if file_fields and "INPUT_FILES" not in run_code:
            warnings.append(
                _issue(
                    "unused_file_input",
                    "warning",
                    "run_code",
                    f"ui_schema defines file/media input(s) ({', '.join(str(x) for x in file_fields)}) but run_code never reads INPUT_FILES.",
                    "Read uploaded files from INPUT_FILES in run_code or remove unused file inputs from ui_schema.",
                )
            )
    preview_html = str(ui_schema.get("preview_html") or "").strip()
    if preview_html and ("colab-studio:render" not in preview_html and "COLAB_STUDIO" not in preview_html):
        warnings.append(
            _issue(
                "preview_html_no_listener",
                "warning",
                "ui_schema.preview_html",
                "preview_html does not listen for 'colab-studio:render' or read window.COLAB_STUDIO.",
                "Add window.addEventListener('colab-studio:render', (e) => { ... }) to receive output text, value, and artifacts.",
            )
        )

    # API example check
    api_example = str(nb.get("api_example") or "")
    for bad_key in _PLATFORM_FORBIDDEN_API_FIELDS:
        if f'"{bad_key}"' in api_example or f"'{bad_key}'" in api_example:
            warnings.append(
                _issue(
                    "api_example_platform_field",
                    "warning",
                    "api_example",
                    f"api_example includes platform-managed field '{bad_key}'.",
                    "Remove GPU, Drive, keep-alive, and token fields from api_example.",
                )
            )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "error_count": len(errors),
        "warning_count": len(warnings),
    }


def preflight_verify_notebook(nb: dict, *, hub_client=None, check_network: bool = True) -> dict:
    """Full Notebook self-check: static AST/contract analysis + live PyPI & HF repo/file verification."""
    report = static_preflight_check(nb)
    errors: list[dict] = list(report["errors"])
    warnings: list[dict] = list(report["warnings"])
    checks: dict = {
        "static_ok": len(report["errors"]) == 0,
        "pypi": [],
        "hf_repos": [],
        "referenced_weight_files": [],
    }

    if not check_network or hub_client is None:
        return {
            "ok": len(errors) == 0,
            "errors": errors,
            "warnings": warnings,
            "error_count": len(errors),
            "warning_count": len(warnings),
            "checks": checks,
        }

    # 1. Live PyPI check on extra_packages (concurrent for speed)
    extra_pkgs = nb.get("extra_packages") if isinstance(nb.get("extra_packages"), list) else []
    pypi_by_name: dict[str, dict] = {}
    if hasattr(hub_client, "check_pypi_package") and extra_pkgs:
        specs = [str(s) for s in extra_pkgs[:20]]
        with ThreadPoolExecutor(max_workers=min(6, len(specs))) as pool:
            pypi_results = list(pool.map(hub_client.check_pypi_package, specs))
        for spec, res in zip(specs, pypi_results):
            checks["pypi"].append(res)
            pkg_name = str(res.get("name") or "").lower()
            if pkg_name:
                pypi_by_name[pkg_name] = res
            if res.get("exists") is False:
                errors.append(
                    _issue(
                        "pypi_package_not_found",
                        "error",
                        "extra_packages",
                        res.get("error") or f"Package '{spec}' not found on PyPI.",
                        "Fix the package name or install directly from a verified Git URL.",
                    )
                )
            elif res.get("satisfiable") is False:
                errors.append(
                    _issue(
                        "pypi_unsatisfiable_spec",
                        "error",
                        "extra_packages",
                        res.get("error") or f"Version specifier '{spec}' cannot be satisfied on PyPI.",
                        f"Adjust constraint to match available PyPI releases (latest: {res.get('latest_version')}).",
                    )
                )

    # 2. Extract HF repos, referenced weight files, and allow_patterns from load_code
    load_code = str(nb.get("load_code") or "")
    load_trees: list[tuple[str, ast.AST, str]] = []
    if load_code.strip():
        try:
            lt = ast.parse(load_code, filename="<load_code>", mode="exec")
            load_trees.append(("load_code", lt, load_code))
            embedded, _ = _extract_embedded_python_blocks(lt, "load_code")
            load_trees.extend(embedded)
        except SyntaxError:
            pass

    code_repos, weight_files, allow_patterns = _extract_hf_refs_from_trees(load_trees)
    candidate_repos: list[str] = []
    primary_model = str(nb.get("model") or "").strip()
    if primary_model and ("/" in primary_model):
        try:
            if hasattr(hub_client, "repo_ref"):
                p_repo, _ = hub_client.repo_ref(primary_model)
            else:
                p_repo = primary_model
            candidate_repos.append(p_repo)
        except Exception:
            pass
    for r in code_repos:
        if r not in candidate_repos:
            candidate_repos.append(r)

    all_siblings: set[str] = set()
    repo_results: list[dict] = []
    model_indexes: list[tuple[str, dict]] = []
    if hasattr(hub_client, "check_repo_access") and candidate_repos:
        targets = candidate_repos[:6]

        def _probe_repo(repo_name: str) -> dict:
            try:
                return hub_client.check_repo_access(repo_name)
            except Exception as exc:
                return {
                    "repo": repo_name,
                    "reachable": False,
                    "gated": False,
                    "private": False,
                    "auth_ok": False,
                    "siblings": [],
                    "model_index": None,
                    "error": redact_secrets(str(exc)),
                }

        with ThreadPoolExecutor(max_workers=min(4, len(targets))) as pool:
            probed = list(pool.map(_probe_repo, targets))

        for idx, (repo_name, info) in enumerate(zip(targets, probed)):
            repo_results.append(info)
            sibs = info.get("siblings") or []
            all_siblings.update(sibs)
            if isinstance(info.get("model_index"), dict):
                model_indexes.append((info["repo"], info["model_index"]))
            checks["hf_repos"].append({
                "repo": info.get("repo", repo_name),
                "reachable": bool(info.get("reachable")),
                "gated": bool(info.get("gated")),
                "private": bool(info.get("private")),
                "auth_ok": bool(info.get("auth_ok")),
                "siblings_count": len(sibs),
                "has_model_index": isinstance(info.get("model_index"), dict),
                "error": info.get("error"),
            })

            is_primary = idx == 0 and bool(primary_model)
            if not info.get("reachable"):
                sev = "error" if is_primary else "warning"
                target = errors if sev == "error" else warnings
                target.append(
                    _issue(
                        "hf_repo_unreachable",
                        sev,
                        "model" if is_primary else "load_code",
                        f"Hugging Face repo '{repo_name}' is not reachable: {info.get('error') or 'unknown error'}",
                        "Verify the exact Hugging Face repo ID or switch to a verified accessible mirror.",
                    )
                )
            elif (info.get("gated") or info.get("private")) and not info.get("auth_ok"):
                warnings.append(
                    _issue(
                        "hf_repo_gated_no_token",
                        "warning",
                        "model" if is_primary else "load_code",
                        f"Hugging Face repo '{repo_name}' is gated/private and inaccessible without a matching HF token.",
                        "Prefer an ungated mirror first in component sources or prompt the user to configure an HF token with access.",
                    )
                )

    # 3. Verify hardcoded weight file paths referenced in load_code exist in checked HF repos
    if weight_files and all_siblings:
        for wf in weight_files[:20]:
            exists = wf in all_siblings or any(s.endswith("/" + wf) for s in all_siblings)
            checks["referenced_weight_files"].append({"path": wf, "exists": exists})
            if not exists:
                errors.append(
                    _issue(
                        "hf_file_not_found",
                        "error",
                        "load_code",
                        f"Referenced weight file '{wf}' was not found in any checked Hugging Face repo.",
                        "Inspect repo siblings with fetch_model_docs / inspect_hf_file and use the exact file path.",
                    )
                )

    # 4. Check Diffusers model_index.json components vs allow_patterns and transformers version
    for repo_name, midx in model_indexes:
        if allow_patterns:
            missing_comps = []
            for comp_name, comp_spec in midx.items():
                if comp_name.startswith("_") or comp_name == "transformer":
                    continue
                if not isinstance(comp_spec, list) or not comp_spec or comp_spec[0] is None:
                    continue
                covered = any(
                    pat.strip("/") in (comp_name, "**", "*")
                    or pat.lstrip("./").startswith(f"{comp_name}/")
                    for pat in allow_patterns
                )
                if not covered:
                    missing_comps.append(comp_name)
            if missing_comps:
                warnings.append(
                    _issue(
                        "missing_pipeline_component_pattern",
                        "warning",
                        "load_code",
                        f"allow_patterns/COMPONENT_PATTERNS omits pipeline component(s) present in {repo_name}/model_index.json: {', '.join(missing_comps)}.",
                        "Add the missing component pattern(s) or explicitly pass `<component>=None` to `from_pretrained(...)` if unused.",
                    )
                )

        # Check if model_index references Gemma4 (requires transformers>=5.x) while extra_packages pins >=4.x
        midx_str = json.dumps(midx)
        if "Gemma4" in midx_str:
            tf_pkg = pypi_by_name.get("transformers")
            if tf_pkg and str(tf_pkg.get("latest_version") or "").startswith("5."):
                tf_spec = str(tf_pkg.get("specifier") or "")
                if tf_spec.startswith(">=") and tf_spec[2:].startswith("4."):
                    warnings.append(
                        _issue(
                            "transformers_version_too_low",
                            "warning",
                            "extra_packages",
                            f"{repo_name}/model_index.json requires Gemma4 classes, but extra_packages specifies 'transformers{tf_spec}' (which allows Colab's preinstalled 4.x). Latest PyPI is {tf_pkg['latest_version']}.",
                            "Pin `transformers>=5.0.0` (or `>=5.27.0`) so Colab upgrades to a Gemma4-capable release.",
                        )
                    )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "checks": checks,
    }
