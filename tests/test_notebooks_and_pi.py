"""Unit tests for notebooks.py and pi_agent.py."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import notebooks
import pi_agent
from colab_backend import Problem


class TestNotebookStoreCRUD(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self._tmp.name) / "notebooks"
        self.store = notebooks.NotebookStore(self.folder)

    def tearDown(self):
        self._tmp.cleanup()

    def test_create_get_list_update_delete_and_reload(self):
        nb1 = self.store.create({"title": "Qwen 聊天", "model": "Qwen/Qwen2.5-7B-Instruct"})
        self.assertTrue(nb1["id"].startswith("nb-"))
        self.assertEqual(nb1["title"], "Qwen 聊天")
        self.assertEqual(nb1["kind"], "inference")
        self.assertEqual(nb1["runner"], "transformers")
        self.assertEqual(nb1["recommended_gpu"], "T4")
        self.assertEqual(nb1["recommended_shape"], "SHAPE_STANDARD")

        time.sleep(0.01)
        nb2 = self.store.create({"id": "custom-lora", "title": "LoRA 微调", "kind": "finetune"})
        self.assertEqual(nb2["id"], "custom-lora")
        self.assertEqual(nb2["runner"], "custom")

        listed = self.store.list()
        self.assertEqual([item["id"] for item in listed], ["custom-lora", nb1["id"]])

        # Mutating returned dict must not affect persisted record
        nb1["title"] = "mutated-local"
        loaded = self.store.get(nb1["id"])
        self.assertEqual(loaded["title"], "Qwen 聊天")

        time.sleep(0.01)
        updated = self.store.update(nb1["id"], {"title": "Qwen 7B", "recommended_gpu": "A100"})
        self.assertEqual(updated["title"], "Qwen 7B")
        self.assertEqual(updated["recommended_gpu"], "A100")

        # Reload via fresh store instance (atomic persistence check)
        reloaded_store = notebooks.NotebookStore(self.folder)
        reloaded_list = reloaded_store.list()
        self.assertEqual([item["id"] for item in reloaded_list], [nb1["id"], "custom-lora"])
        self.assertFalse(list(self.folder.glob("*.tmp")))

        res = reloaded_store.delete("custom-lora")
        self.assertEqual(res, {"deleted": True, "id": "custom-lora"})
        with self.assertRaises(Problem) as ctx:
            reloaded_store.get("custom-lora")
        self.assertEqual(ctx.exception.status, 404)
        self.assertEqual(ctx.exception.code, "notebook_not_found")

    def test_get_rejects_unsafe_id(self):
        with self.assertRaises(Problem) as ctx:
            self.store.get("../escape")
        self.assertEqual(ctx.exception.status, 404)
        self.assertEqual(ctx.exception.code, "notebook_not_found")

    def test_normalize_model_key_and_find_by_model(self):
        self.assertEqual(
            notebooks.normalize_model_key(" https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/tree/main "),
            "qwen/qwen2.5-7b-instruct",
        )
        self.assertEqual(
            notebooks.normalize_model_key("https://hf.co/Qwen/Qwen2.5-7B-Instruct.git"),
            "qwen/qwen2.5-7b-instruct",
        )
        self.assertEqual(
            notebooks.normalize_model_key("Qwen/Qwen2.5-7B-Instruct"),
            "qwen/qwen2.5-7b-instruct",
        )
        self.assertEqual(notebooks.normalize_model_key(""), "")

        nb_old = self.store.create({"title": "旧版", "model": "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct"})
        time.sleep(0.01)
        nb_new = self.store.create({"title": "新版", "model": "Qwen/Qwen2.5-7B-Instruct"})
        self.store.create({"title": "自定义", "model": "custom-task"})
        self.store.create({"title": "空模型", "model": ""})

        found = self.store.find_by_model("https://hf.co/qwen/qwen2.5-7b-instruct.git")
        self.assertIsNotNone(found)
        self.assertEqual(found["id"], nb_new["id"])
        self.assertNotEqual(found["id"], nb_old["id"])

        self.assertIsNone(self.store.find_by_model("custom-task"))
        self.assertIsNone(self.store.find_by_model(""))

    def test_validate_python_code_and_patch_rejections(self):
        nb = self.store.create({"title": "校验测试", "runner": "custom"})

        # Valid syntax succeeds
        self.assertEqual(notebooks.validate_python_code("x = 1 + 2\n", "run_code"), "x = 1 + 2\n")
        self.assertEqual(notebooks.validate_python_code("", "load_code"), "")

        # Syntax error rejected with exact code & line detail, and does not mutate disk
        with self.assertRaises(Problem) as ctx:
            self.store.update(nb["id"], {"run_code": "def broken(:\n    pass\n"})
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "invalid_python_syntax")
        self.assertIn("line 1", ctx.exception.detail or "")
        self.assertEqual(self.store.get(nb["id"])["run_code"], "")

        # Code size > 128 KiB UTF-8 bytes rejected
        with self.assertRaises(Problem) as ctx:
            notebooks.validate_python_code("# " + ("a" * (128 * 1024)), "load_code")
        self.assertEqual(ctx.exception.status, 400)

        # Unsafe extra_packages rejected
        with self.assertRaises(Problem) as ctx:
            self.store.validate_patch(nb, {"extra_packages": ["--index-url=http://evil.example"]})
        self.assertEqual(ctx.exception.status, 400)

        with self.assertRaises(Problem) as ctx:
            self.store.validate_patch(nb, {"extra_packages": ["torch; rm -rf /"]})
        self.assertEqual(ctx.exception.status, 400)

        # Token keys forbidden in load_parameters and default_parameters
        for field in ("load_parameters", "default_parameters"):
            with self.assertRaises(Problem) as ctx:
                self.store.validate_patch(nb, {field: {"hf_token": "hf_secret123456"}})
            self.assertEqual(ctx.exception.status, 400)
            with self.assertRaises(Problem) as ctx:
                self.store.validate_patch(nb, {field: {"model_kwargs": {"token": "hf_secret123456"}}})
            self.assertEqual(ctx.exception.status, 400)

        # validate_patch must not mutate base or persist to disk
        preview = self.store.validate_patch(nb, {"title": "预览标题", "extra_packages": ["peft>=0.12.0"]})
        self.assertEqual(preview["title"], "预览标题")
        self.assertEqual(nb["title"], "校验测试")
        self.assertEqual(self.store.get(nb["id"])["title"], "校验测试")

    def test_normalize_ui_schema_valid_and_invalid(self):
        schema = notebooks.normalize_ui_schema({
            "inputs": [
                {"name": "prompt", "label": "提示词", "type": "textarea", "target": "prompt", "required": True},
                {"name": "steps", "label": "步数", "type": "slider", "target": "parameters", "default": 20, "min": 1, "max": 100, "step": 1},
                {"name": "sampler", "label": "采样器", "type": "select", "target": "parameters", "options": ["euler", {"value": "dpm", "label": "DPM++"}], "default": "euler"},
            ],
            "hud": [{"key": "step", "label": "步数"}, {"key": "loss", "label": "Loss", "unit": ""}],
            "output_type": "image",
            "notes": "建议使用 L4 及以上显卡",
        })
        self.assertEqual(schema["output_type"], "image")
        self.assertEqual(len(schema["inputs"]), 3)
        self.assertEqual(
            schema["inputs"][2]["options"],
            [{"value": "euler", "label": "euler"}, {"value": "dpm", "label": "DPM++"}],
        )
        self.assertEqual(schema["hud"], [{"key": "step", "label": "步数", "unit": ""}, {"key": "loss", "label": "Loss", "unit": ""}])

        # Default schema when None
        default_s = notebooks.normalize_ui_schema(None)
        self.assertEqual(default_s["output_type"], "text")
        self.assertEqual(default_s["inputs"][0]["name"], "prompt")

        # Invalid field name
        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"inputs": [{"name": "1bad", "label": "X", "type": "text", "target": "parameters"}]})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        # Invalid field type
        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"inputs": [{"name": "x", "label": "X", "type": "script", "target": "parameters"}]})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        # Invalid target
        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"inputs": [{"name": "x", "label": "X", "type": "text", "target": "env"}]})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        # Select without options
        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"inputs": [{"name": "x", "label": "X", "type": "select", "target": "parameters", "options": []}]})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        # Select with default outside options
        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"inputs": [{"name": "x", "label": "X", "type": "select", "target": "parameters", "options": ["a", "b"], "default": "c"}]})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        # min > max
        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"inputs": [{"name": "x", "label": "X", "type": "number", "target": "parameters", "min": 10, "max": 5}]})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        # Invalid hud entry
        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"hud": [{"key": "", "label": "Loss"}]})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        # Rich output types & preview_html accepted, invalid output_type / oversized / secrets rejected
        for rich_ot in ("html", "3d", "mixed"):
            rich_s = notebooks.normalize_ui_schema({
                "output_type": rich_ot,
                "preview_html": "<div id='viewer'></div><script>window.onColabRender = () => {};</script>",
            })
            self.assertEqual(rich_s["output_type"], rich_ot)
            self.assertIn("viewer", rich_s["preview_html"])

        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"preview_html": "const tok = 'hf_SECRETTOKEN123456';"})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"preview_html": "x" * 70000})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        with self.assertRaises(Problem) as ctx:
            notebooks.normalize_ui_schema({"output_type": "exe"})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

        # Patch with invalid ui_schema rejected via validate_patch
        nb = self.store.create({"title": "UI 校验"})
        with self.assertRaises(Problem) as ctx:
            self.store.update(nb["id"], {"ui_schema": {"output_type": "invalid"}})
        self.assertEqual(ctx.exception.code, "invalid_ui_schema")

    def test_default_ui_schema_variants(self):
        yolo = notebooks.default_ui_schema("inference", "ultralytics")
        self.assertEqual(yolo["output_type"], "boxes")
        self.assertEqual(yolo["inputs"][0]["type"], "image")
        self.assertEqual(yolo["inputs"][0]["target"], "files")

        diff = notebooks.default_ui_schema("inference", "diffusers")
        self.assertEqual(diff["output_type"], "image")

        train = notebooks.default_ui_schema("training", "custom")
        self.assertEqual(train["output_type"], "json")
        self.assertTrue(any(h["key"] == "loss" for h in train["hud"]))

    def test_build_run_payload_targets_defaults_and_overrides(self):
        nb = self.store.create({
            "title": "图像生成",
            "model": "black-forest-labs/FLUX.1-schnell",
            "runner": "custom",
            "recommended_gpu": "A100",
            "recommended_shape": "SHAPE_HIGHMEM",
            "extra_packages": ["diffusers>=0.30.0"],
            "trust_remote_code": True,
            "load_parameters": {"torch_dtype": "bfloat16"},
            "default_parameters": {"guidance_scale": 3.5},
            "load_code": "STATE['ok'] = True\n",
            "run_code": "RESULT = PAYLOAD.get('prompt', '')\n",
            "ui_schema": {
                "inputs": [
                    {"name": "prompt", "label": "提示词", "type": "textarea", "target": "prompt", "required": True},
                    {"name": "steps", "label": "步数", "type": "slider", "target": "parameters", "default": 4, "min": 1, "max": 50, "step": 1},
                    {"name": "enable_vae_tiling", "label": "VAE 分块", "type": "checkbox", "target": "load_parameters", "default": False},
                    {"name": "ref_image", "label": "参考图", "type": "image", "target": "files", "required": False},
                ],
                "hud": [],
                "output_type": "image",
            },
        })

        sample_file = {"name": "ref.png", "mime": "image/png", "base64": "iVBORw0KGgo="}
        payload = self.store.build_run_payload(
            nb,
            {
                "values": {
                    "prompt": "一只橘猫",
                    "steps": "12",
                    "enable_vae_tiling": "true",
                    "ref_image": sample_file,
                },
                "async": True,
                "timeout_seconds": 300,
                "request_id": "11111111-1111-4111-8111-111111111111",
            },
        )
        self.assertNotIn("async", payload)
        self.assertNotIn("values", payload)
        self.assertEqual(payload["notebook_id"], nb["id"])
        self.assertEqual(payload["runner"], "custom")
        self.assertEqual(payload["model"], "black-forest-labs/FLUX.1-schnell")
        self.assertEqual(payload["prompt"], "一只橘猫")
        self.assertEqual(payload["parameters"], {"guidance_scale": 3.5, "steps": 12})
        self.assertEqual(payload["load_parameters"], {"torch_dtype": "bfloat16", "enable_vae_tiling": True})
        self.assertEqual(payload["files"], [sample_file])
        self.assertEqual(payload["spec"], {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"})
        self.assertEqual(payload["keep_alive_seconds"], -1)
        self.assertTrue(payload["use_drive_cache"])
        self.assertEqual(payload["drive_cache_dir"], "/content/drive/MyDrive/colab-inference-cache")
        self.assertEqual(payload["extra_packages"], ["diffusers>=0.30.0"])
        self.assertTrue(payload["trust_remote_code"])
        self.assertEqual(payload["custom_load_code"], "STATE['ok'] = True\n")
        self.assertEqual(payload["custom_infer_code"], "RESULT = PAYLOAD.get('prompt', '')\n")
        self.assertEqual(payload["timeout_seconds"], 300)
        self.assertEqual(payload["request_id"], "11111111-1111-4111-8111-111111111111")

        # Flat top-level fields + defaults + empty string optional file ignored
        flat_payload = self.store.build_run_payload(
            nb,
            {"prompt": "雪山日出", "steps": 8, "ref_image": "", "use_drive_cache": False},
        )
        self.assertEqual(flat_payload["prompt"], "雪山日出")
        self.assertEqual(flat_payload["parameters"]["steps"], 8)
        self.assertFalse(flat_payload["load_parameters"]["enable_vae_tiling"])
        self.assertFalse(flat_payload["use_drive_cache"])
        self.assertNotIn("files", flat_payload)

        # Missing required prompt fails
        with self.assertRaises(Problem) as ctx:
            self.store.build_run_payload(nb, {"values": {"steps": 4}})
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "missing_required_field")

        # Empty custom run_code fails
        empty_custom = self.store.create({"title": "空脚本", "runner": "custom", "model": ""})
        with self.assertRaises(Problem) as ctx:
            self.store.build_run_payload(empty_custom, {})
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "empty_notebook_script")

    def test_export_ipynb_full_and_minimal(self):
        nb = self.store.create({
            "title": "Wan 视频生成",
            "description": "文生视频工作流",
            "model": "Wan-AI/Wan2.1-T2V-1.3B",
            "runner": "custom",
            "recommended_gpu": "A100",
            "extra_packages": ["diffusers>=0.32.0", "imageio[ffmpeg]"],
            "load_code": "STATE['loaded'] = True\n",
            "run_code": "RESULT = 'ok'\n",
            "ui_schema": {
                "inputs": [{"name": "prompt", "label": "提示词", "type": "textarea", "target": "prompt"}],
                "hud": [],
                "output_type": "video",
                "notes": "需要 A100 显存",
            },
        })
        doc = notebooks.export_ipynb(nb)
        self.assertEqual(doc["nbformat"], 4)
        self.assertEqual(doc["nbformat_minor"], 5)
        self.assertEqual(len(doc["cells"]), 4)
        self.assertEqual(doc["cells"][0]["cell_type"], "markdown")
        md = "".join(doc["cells"][0]["source"])
        self.assertIn("Wan 视频生成", md)
        self.assertIn("Wan-AI/Wan2.1-T2V-1.3B", md)
        self.assertIn("需要 A100 显存", md)
        self.assertEqual(doc["cells"][1]["cell_type"], "code")
        pip_src = "".join(doc["cells"][1]["source"])
        self.assertIn("%pip install -q", pip_src)
        self.assertIn("'diffusers>=0.32.0'", pip_src)
        self.assertIn("'imageio[ffmpeg]'", pip_src)
        self.assertIn("STATE['loaded'] = True", "".join(doc["cells"][2]["source"]))
        self.assertIn("RESULT = 'ok'", "".join(doc["cells"][3]["source"]))

        # Built-in runner without extra_packages or load_code -> 2 cells (markdown + runner summary code)
        simple = self.store.create({"title": "Qwen", "model": "Qwen/Qwen2.5-3B-Instruct", "runner": "transformers"})
        simple_doc = notebooks.export_ipynb(simple)
        self.assertEqual(len(simple_doc["cells"]), 2)
        self.assertEqual(simple_doc["cells"][1]["cell_type"], "code")
        self.assertIn("transformers", "".join(simple_doc["cells"][1]["source"]))

    def test_chat_history_append_trim_and_reset(self):
        nb = self.store.create({"title": "对话记录"})
        for i in range(notebooks.MAX_CHAT_HISTORY + 5):
            role = "user" if i % 2 == 0 else "assistant"
            self.store.append_chat(nb["id"], role, f"msg-{i}", updated_notebook=(role == "assistant"))
        loaded = self.store.get(nb["id"])
        self.assertEqual(len(loaded["chat_history"]), notebooks.MAX_CHAT_HISTORY)
        self.assertEqual(loaded["chat_history"][0]["content"], "msg-5")
        self.assertEqual(loaded["chat_history"][-1]["content"], f"msg-{notebooks.MAX_CHAT_HISTORY + 4}")

        cleared = self.store.reset_chat(nb["id"])
        self.assertEqual(cleared["chat_history"], [])
        self.assertEqual(self.store.get(nb["id"])["chat_history"], [])

    def test_export_and_import_task_roundtrip_strips_private_data_and_supports_external_ipynb(self):
        orig = self.store.create({
            "title": "H3 无审查短片台",
            "description": "完整工作流分享测试",
            "model": "org/h3-turbo",
            "runner": "custom",
            "recommended_gpu": "AUTO",
            "min_vram_gb": 80,
            "extra_packages": ["diffusers>=0.32.0"],
            "load_code": "STATE['ready'] = True\n",
            "run_code": "RESULT = {'ok': True}\n",
            "ui_schema": {
                "inputs": [{"name": "prompt", "label": "提示词", "type": "textarea", "target": "prompt"}],
                "hud": [{"key": "stage", "label": "阶段"}],
                "output_type": "video",
                "notes": "需 80GB 显存",
                "preview_html": "<!doctype html><html><body><div>Custom Preview</div></body></html>",
                "hide_default_output": True,
            },
        })
        self.store.append_chat(orig["id"], "user", "我的私密对话不能导出")
        self.store.mark_synced(orig["id"], drive_file_id="drv-secret-123", drive_ipynb_file_id="drv-ipynb-456")
        loaded_orig = self.store.get(orig["id"])

        # 1. Export .ipynb carries lossless metadata.colab_studio with ZERO private fields
        ipynb = notebooks.export_ipynb(loaded_orig, app_version="0.1.14")
        meta_bundle = ipynb["metadata"]["colab_studio"]
        self.assertEqual(meta_bundle["format"], "colab-studio-task")
        self.assertEqual(meta_bundle["app_version"], "0.1.14")
        self.assertNotIn("id", meta_bundle["notebook"])
        self.assertNotIn("chat_history", meta_bundle["notebook"])
        self.assertNotIn("drive_file_id", meta_bundle["notebook"])
        self.assertNotIn("私密对话", json.dumps(ipynb, ensure_ascii=False))

        # 2. Import exported .ipynb -> brand-new ID, 100% lossless UI/preview/scripts/GPU config
        parsed = notebooks.parse_imported_task(ipynb)
        reimported = self.store.create(parsed)
        self.assertNotEqual(reimported["id"], orig["id"])
        self.assertEqual(reimported["title"], "H3 无审查短片台")
        self.assertEqual(reimported["min_vram_gb"], 80)
        self.assertEqual(reimported["recommended_gpu"], "AUTO")
        self.assertEqual(reimported["load_code"], "STATE['ready'] = True\n")
        self.assertEqual(reimported["run_code"], "RESULT = {'ok': True}\n")
        self.assertTrue(reimported["ui_schema"]["hide_default_output"])
        self.assertIn("Custom Preview", reimported["ui_schema"]["preview_html"])
        self.assertEqual(reimported["chat_history"], [])
        self.assertIsNone(reimported["drive_file_id"])

        # 3. External generic Jupyter .ipynb (no colab_studio metadata) imports cleanly via fallback
        external_ipynb = {
            "nbformat": 4,
            "nbformat_minor": 5,
            "metadata": {},
            "cells": [
                {"cell_type": "markdown", "source": ["# External Demo\n", "A shared notebook.\n"]},
                {"cell_type": "code", "source": ["%pip install -q accelerate transformers\n", "STATE['m'] = 1\n"]},
                {"cell_type": "code", "source": ["RESULT = STATE['m'] + 1\n"]},
            ],
        }
        ext_nb = self.store.create(notebooks.parse_imported_task(external_ipynb))
        self.assertEqual(ext_nb["title"], "External Demo")
        self.assertEqual(ext_nb["extra_packages"], ["accelerate", "transformers"])
        self.assertIn("STATE['m'] = 1", ext_nb["load_code"])
        self.assertIn("RESULT = STATE['m'] + 1", ext_nb["run_code"])

        # 4. Unrecognized JSON rejected cleanly
        with self.assertRaises(Problem) as ctx:
            notebooks.parse_imported_task({"hello": "world"})
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "invalid_import_file")


class _FakeResponse:
    def __init__(self, status_code: int, payload=None, text: str = ""):
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload
        self.text = text if text else (json.dumps(payload) if payload is not None else "")

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class _FakeDriveSession:
    def __init__(self, handler):
        self.handler = handler
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return self.handler(method, url, kwargs)

    def get(self, url, **kwargs):
        return self.request("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self.request("POST", url, **kwargs)

    def patch(self, url, **kwargs):
        return self.request("PATCH", url, **kwargs)


class TestNotebookDriveSync(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = notebooks.NotebookStore(Path(self._tmp.name) / "notebooks")
        self.nb = self.store.create({
            "id": "demo-sync",
            "title": "同步测试",
            "runner": "custom",
            "run_code": "RESULT = 1\n",
        })

    def tearDown(self):
        self._tmp.cleanup()

    def test_sync_creates_folders_and_uploads_then_updates_via_patch(self):
        folders = {}
        files = {}
        seq = {"n": 0}

        def next_id(prefix):
            seq["n"] += 1
            return f"{prefix}-{seq['n']}"

        def handler(method, url, kwargs):
            if method == "GET" and url == "https://www.googleapis.com/drive/v3/files":
                q = (kwargs.get("params") or {}).get("q", "")
                for key, fid in folders.items():
                    name, parent = key
                    if f"name = '{name}'" in q and f"'{parent}' in parents" in q:
                        return _FakeResponse(200, {"files": [{"id": fid, "name": name}]})
                for key, fid in files.items():
                    name, parent = key
                    if f"name = '{name}'" in q and f"'{parent}' in parents" in q:
                        return _FakeResponse(200, {"files": [{"id": fid, "name": name}]})
                return _FakeResponse(200, {"files": []})

            if method == "POST" and url == "https://www.googleapis.com/drive/v3/files":
                body = kwargs.get("json") or {}
                fid = next_id("folder")
                folders[(body["name"], body["parents"][0])] = fid
                return _FakeResponse(200, {"id": fid})

            if method == "POST" and url == "https://www.googleapis.com/upload/drive/v3/files":
                self.assertEqual((kwargs.get("params") or {}).get("uploadType"), "multipart")
                data = kwargs.get("data", b"")
                self.assertIn(b"application/json", data)
                fid = next_id("file")
                # Record filename from metadata
                for fname in ("demo-sync.json", "demo-sync.ipynb"):
                    if fname.encode("utf-8") in data:
                        files[(fname, folders[("notebooks", folders[("colab-inference-cache", "root")])])] = fid
                return _FakeResponse(200, {"id": fid})

            if method == "PATCH" and url.startswith("https://www.googleapis.com/upload/drive/v3/files/"):
                self.assertEqual((kwargs.get("params") or {}).get("uploadType"), "multipart")
                fid = url.rsplit("/", 1)[-1]
                return _FakeResponse(200, {"id": fid})

            raise AssertionError(f"Unexpected call: {method} {url}")

        sess = _FakeDriveSession(handler)
        first = self.store.sync_to_drive(self.nb["id"], sess)
        self.assertTrue(first["synced"])
        self.assertTrue(first["drive_file_id"].startswith("file-"))
        self.assertTrue(first["drive_ipynb_file_id"].startswith("file-"))
        self.assertIsNotNone(first["notebook"]["synced_to_drive_at"])
        self.assertEqual(first["notebook"]["drive_file_id"], first["drive_file_id"])
        self.assertEqual(first["notebook"]["drive_ipynb_file_id"], first["drive_ipynb_file_id"])

        # Second sync must update existing files via PATCH without creating new folders
        sess2 = _FakeDriveSession(handler)
        second = self.store.sync_to_drive(self.nb["id"], sess2)
        methods = [c[0] for c in sess2.calls]
        self.assertEqual(methods.count("PATCH"), 2)
        self.assertEqual(methods.count("POST"), 0)
        self.assertEqual(second["drive_file_id"], first["drive_file_id"])
        self.assertEqual(second["drive_ipynb_file_id"], first["drive_ipynb_file_id"])

    def test_sync_recovers_when_existing_drive_file_id_returns_404(self):
        # Simulate stale saved Drive file IDs deleted remotely
        path = self.store._path_for(self.nb["id"])
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw["drive_file_id"] = "stale-json-id"
        raw["drive_ipynb_file_id"] = "stale-ipynb-id"
        path.write_text(json.dumps(raw), encoding="utf-8")

        created_ids = iter(["new-json-id", "new-ipynb-id"])

        def handler(method, url, kwargs):
            if method == "GET" and url == "https://www.googleapis.com/drive/v3/files":
                return _FakeResponse(200, {"files": [{"id": "folder-1", "name": "ok"}]})
            if method == "PATCH":
                return _FakeResponse(404, text="File not found")
            if method == "POST" and url == "https://www.googleapis.com/upload/drive/v3/files":
                return _FakeResponse(200, {"id": next(created_ids)})
            raise AssertionError(f"Unexpected call: {method} {url}")

        sess = _FakeDriveSession(handler)
        res = self.store.sync_to_drive(self.nb["id"], sess)
        self.assertEqual(res["drive_file_id"], "new-json-id")
        self.assertEqual(res["drive_ipynb_file_id"], "new-ipynb-id")

    def test_sync_403_raises_drive_scope_required(self):
        sess = _FakeDriveSession(lambda m, u, k: _FakeResponse(403, text="insufficientPermissions ya29.secretToken123"))
        with self.assertRaises(Problem) as ctx:
            self.store.sync_to_drive(self.nb["id"], sess)
        self.assertEqual(ctx.exception.status, 403)
        self.assertEqual(ctx.exception.code, "drive_scope_required")
        self.assertNotIn("ya29.secretToken123", ctx.exception.detail or "")

    def test_sync_500_and_network_error_propagate_explicitly(self):
        sess_500 = _FakeDriveSession(lambda m, u, k: _FakeResponse(500, text="backend error Bearer topSecretTok"))
        with self.assertRaises(Problem) as ctx:
            self.store.sync_to_drive(self.nb["id"], sess_500)
        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.code, "drive_sync_failed")
        self.assertNotIn("topSecretTok", ctx.exception.detail or "")

        import requests

        def raise_conn(m, u, k):
            raise requests.ConnectionError("failed with hf_abcdefgh1234")

        sess_err = _FakeDriveSession(raise_conn)
        with self.assertRaises(Problem) as ctx:
            self.store.sync_to_drive(self.nb["id"], sess_err)
        self.assertEqual(ctx.exception.status, 503)
        self.assertEqual(ctx.exception.code, "drive_sync_failed")
        self.assertNotIn("hf_abcdefgh1234", ctx.exception.detail or "")


def _make_executable(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\necho 1.0.0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class TestPiBinaryAndStatus(unittest.TestCase):
    def test_find_node_binary_nvm_semver_sort_and_launchd_path_injection(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_home = Path(tmp)
            _make_executable(fake_home / ".nvm/versions/node/v18.19.0/bin/node")
            _make_executable(fake_home / ".nvm/versions/node/v20.19.0/bin/node")
            newest = _make_executable(fake_home / ".nvm/versions/node/v22.22.0/bin/node")
            fake_bridge = fake_home / "pi-bridge.mjs"
            fake_bridge.write_text("// bridge\n", encoding="utf-8")

            with (
                mock.patch.dict(os.environ, {"PATH": "/usr/bin:/bin"}, clear=True),
                mock.patch("pi_agent.shutil.which", return_value=None),
                mock.patch("pi_agent.Path.home", return_value=fake_home),
                mock.patch("pi_agent._FALLBACK_NODE_PATHS", ()),
                mock.patch("pi_agent.BRIDGE_PATH", fake_bridge),
            ):
                node_path, env = pi_agent.find_node_binary()

            self.assertEqual(node_path, str(newest))
            path_parts = env["PATH"].split(os.pathsep)
            self.assertEqual(path_parts[0], str(newest.parent))
            self.assertIn("/usr/bin", path_parts)

    def test_find_node_binary_respects_panel_node_bin_and_checks_bridge_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            custom_node = _make_executable(root / "custom-bin/node")
            fake_bridge = root / "pi-bridge.mjs"
            fake_bridge.write_text("// bridge\n", encoding="utf-8")

            with (
                mock.patch.dict(os.environ, {"PANEL_NODE_BIN": str(custom_node), "PATH": "/usr/bin"}, clear=True),
                mock.patch("pi_agent.BRIDGE_PATH", fake_bridge),
            ):
                node_path, env = pi_agent.find_node_binary()
            self.assertEqual(node_path, str(custom_node))
            self.assertEqual(env["PATH"].split(os.pathsep)[0], str(custom_node.parent))

            # Missing bridge file raises 503 pi_unavailable even if node exists
            with (
                mock.patch.dict(os.environ, {"PANEL_NODE_BIN": str(custom_node)}, clear=True),
                mock.patch("pi_agent.BRIDGE_PATH", root / "missing-bridge.mjs"),
            ):
                with self.assertRaises(Problem) as ctx:
                    pi_agent.find_node_binary()
                self.assertEqual(ctx.exception.status, 503)
                self.assertEqual(ctx.exception.code, "pi_unavailable")

            # Missing node binary raises 503 pi_unavailable
            empty_home = root / "empty-home"
            empty_home.mkdir()
            with (
                mock.patch.dict(os.environ, {"PATH": ""}, clear=True),
                mock.patch("pi_agent.shutil.which", return_value=None),
                mock.patch("pi_agent.Path.home", return_value=empty_home),
                mock.patch("pi_agent._FALLBACK_NODE_PATHS", ()),
                mock.patch("pi_agent.BRIDGE_PATH", fake_bridge),
            ):
                with self.assertRaises(Problem) as ctx:
                    pi_agent.find_node_binary()
                self.assertEqual(ctx.exception.status, 503)
                self.assertEqual(ctx.exception.code, "pi_unavailable")

    def test_pi_status_available_and_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent_dir = Path(tmp) / "pi-agent"

            def fake_bridge(payload, timeout=30.0):
                self.assertEqual(payload, {"cmd": "status", "agent_dir": str(agent_dir)})
                return {
                    "ok": True,
                    "available": True,
                    "sdk_version": "1.8.0",
                    "default_provider": "openai",
                    "default_model": "gpt-4o-mini",
                    "thinking_level": "medium",
                    "configured_providers": ["openai"],
                    "providers_count": 20,
                    "models_error": None,
                }

            st = pi_agent.pi_status(agent_dir, bridge_runner=fake_bridge)
            self.assertTrue(st["available"])
            self.assertEqual(st["sdk_version"], "1.8.0")
            self.assertEqual(st["default_provider"], "openai")
            self.assertEqual(st["default_model"], "gpt-4o-mini")
            self.assertEqual(st["thinking_level"], "medium")
            self.assertEqual(st["configured_providers"], ["openai"])
            self.assertEqual(st["providers_count"], 20)
            self.assertIsNone(st["error"])

            with mock.patch(
                "pi_agent.find_node_binary",
                side_effect=Problem(503, "未找到 Node.js 运行环境或内置 Pi SDK。", code="pi_unavailable"),
            ):
                missing = pi_agent.pi_status(agent_dir)
            self.assertFalse(missing["available"])
            self.assertIsNone(missing["sdk_version"])
            self.assertIn("Node.js", missing["error"])


class TestPiParsingAndAssistant(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.store = notebooks.NotebookStore(Path(self._tmp.name) / "notebooks")
        self.agent_dir = Path(self._tmp.name) / "pi-agent"
        self.nb = self.store.create({
            "id": "nb-test-pi",
            "title": "初始任务",
            "model": "Qwen/Qwen2.5-7B-Instruct",
        })

    def tearDown(self):
        self._tmp.cleanup()

    def test_extract_notebook_json_and_hf_repo_hint(self):
        raw = '已更新脚本。\n\n```NOTEBOOK-JSON\n{"runner": "custom", "run_code": "RESULT = 1\\n"}\n```\n'
        msg, patch = pi_agent.extract_notebook_json(raw)
        self.assertEqual(msg, "已更新脚本。")
        self.assertEqual(patch, {"runner": "custom", "run_code": "RESULT = 1\n"})

        # Fallback ```json block with >= 2 notebook keys
        raw_fallback = '配置如下：\n```json\n{"runner": "diffusers", "extra_packages": ["diffusers>=0.30.0"]}\n```'
        msg2, patch2 = pi_agent.extract_notebook_json(raw_fallback)
        self.assertEqual(msg2, "配置如下：")
        self.assertEqual(patch2["runner"], "diffusers")

        # Ordinary json example with < 2 notebook keys is not treated as notebook update
        raw_plain = '示例输出：\n```json\n{"loss": 0.42}\n```'
        msg3, patch3 = pi_agent.extract_notebook_json(raw_plain)
        self.assertIsNone(patch3)
        self.assertIn('"loss"', msg3)

        # Broken notebook-json raises ValueError
        with self.assertRaises(ValueError):
            pi_agent.extract_notebook_json("```notebook-json\n{bad json\n```")

        self.assertEqual(
            pi_agent.extract_hf_repo_hint("帮我适配 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B。"),
            "https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B",
        )
        self.assertEqual(
            pi_agent.extract_hf_repo_hint("试试 https://hf.co/black-forest-labs/FLUX.1-schnell"),
            "https://hf.co/black-forest-labs/FLUX.1-schnell",
        )
        self.assertIsNone(pi_agent.extract_hf_repo_hint("不要抓取 https://huggingface.co/spaces/org/demo"))

    def test_catalog_configure_and_error_propagation(self):
        calls = []

        def fake_bridge(payload, timeout=30.0):
            calls.append(payload)
            if payload["cmd"] == "catalog":
                return {
                    "ok": True,
                    "sdk_version": "1.8.0",
                    "settings": {"defaultProvider": "openai", "defaultModel": "gpt-4o-mini", "defaultThinkingLevel": "medium"},
                    "providers": [{"id": "openai", "configured": True, "models": [{"id": "gpt-4o-mini"}]}],
                    "custom_providers": {},
                }
            if payload["cmd"] == "configure":
                if (payload.get("provider_auth") or {}).get("provider") == "bad provider!":
                    return {"ok": False, "code": "invalid_provider", "error": "无效的模型提供商 ID。"}
                return {
                    "ok": True,
                    "sdk_version": "1.8.0",
                    "settings": {
                        "defaultProvider": payload.get("default_provider"),
                        "defaultModel": payload.get("default_model"),
                        "defaultThinkingLevel": payload.get("default_thinking_level", "medium"),
                    },
                    "configured_providers": ["openai"],
                    "providers": [],
                    "custom_providers": {},
                }
            raise AssertionError(f"Unexpected cmd: {payload}")

        assistant = pi_agent.PiAssistant(self.store, self.agent_dir, bridge_runner=fake_bridge)
        cat = assistant.get_catalog()
        self.assertEqual(cat["sdk_version"], "1.8.0")
        self.assertEqual(calls[-1], {"cmd": "catalog", "agent_dir": str(self.agent_dir)})

        cfg = assistant.configure({
            "default_provider": "openai",
            "default_model": "gpt-4o-mini",
            "default_thinking_level": "low",
            "provider_auth": {"provider": "openai", "api_key": "sk-test-secret-1234"},
        })
        self.assertEqual(cfg["settings"]["defaultModel"], "gpt-4o-mini")
        self.assertEqual(calls[-1]["cmd"], "configure")

        # Bridge validation error surfaces as 400 Problem
        with self.assertRaises(Problem) as ctx:
            assistant.configure({"provider_auth": {"provider": "bad provider!", "api_key": "sk-1"}})
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "invalid_provider")

        # Unknown patch field rejected locally
        with self.assertRaises(Problem) as ctx:
            assistant.configure({"unknown_field": True})
        self.assertEqual(ctx.exception.status, 400)

    def test_chat_updates_notebook_with_docs_and_job_context(self):
        captured = {}
        fetched_targets = []

        def fake_doc_fetcher(target):
            fetched_targets.append(target)
            return {"repo": target, "readme": "Use AutoModelForCausalLM."}

        def fake_bridge(payload, timeout=180.0):
            captured["payload"] = payload
            captured["timeout"] = timeout
            patch = {
                "title": "Wan2.1 文生视频",
                "runner": "custom",
                "recommended_gpu": "A100",
                "extra_packages": ["diffusers>=0.32.0"],
                "load_code": "STATE['ready'] = True\n",
                "run_code": "RESULT = PAYLOAD.get('prompt', '')\n",
                "ui_schema": {
                    "inputs": [
                        {"name": "prompt", "label": "提示词", "type": "textarea", "target": "prompt", "required": True},
                        {"name": "frames", "label": "帧数", "type": "number", "target": "parameters", "default": 49},
                    ],
                    "hud": [{"key": "step", "label": "步数", "unit": ""}],
                    "output_type": "video",
                },
            }
            text = f"已生成 Wan2.1 脚本与界面。\n```notebook-json\n{json.dumps(patch, ensure_ascii=False)}\n```"
            return {
                "ok": True,
                "text": text,
                "provider": "anthropic",
                "model": "claude-sonnet-4",
                "session_file": str(self.agent_dir / "sessions" / f"{self.nb['id']}.jsonl"),
            }

        assistant = pi_agent.PiAssistant(
            self.store,
            self.agent_dir,
            doc_fetcher=fake_doc_fetcher,
            bridge_runner=fake_bridge,
            timeout=90.0,
        )

        res = assistant.chat(
            self.nb["id"],
            "帮我适配 https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B 并修复显存不足",
            job_context={
                "status": "failed",
                "runner": "diffusers",
                "error": "CUDA OOM",
                "error_code": "kernel_error",
                "logs": ["RuntimeError: CUDA out of memory"],
            },
        )

        self.assertTrue(res["updated"])
        self.assertEqual(res["assistant_message"], "已生成 Wan2.1 脚本与界面。")
        self.assertEqual(res["notebook"]["title"], "Wan2.1 文生视频")
        self.assertEqual(res["notebook"]["recommended_gpu"], "A100")
        self.assertEqual(res["notebook"]["ui_schema"]["output_type"], "video")
        self.assertEqual(res["provider"], "anthropic")
        self.assertEqual(res["model"], "claude-sonnet-4")
        self.assertTrue(res["session_file"].endswith(f"{self.nb['id']}.jsonl"))
        self.assertEqual(len(res["chat_history"]), 2)
        self.assertTrue(res["chat_history"][1]["updated_notebook"])

        req = captured["payload"]
        self.assertEqual(req["cmd"], "chat")
        self.assertEqual(req["agent_dir"], str(self.agent_dir))
        self.assertEqual(req["session_id"], self.nb["id"])
        self.assertIn("Use AutoModelForCausalLM.", req["message"])
        self.assertIn("CUDA OOM", req["message"])
        self.assertEqual(fetched_targets, ["https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B"])

    def test_chat_plain_qa_turn_does_not_mutate_notebook_and_surfaces_doc_warning(self):
        captured = {}

        def failing_fetcher(_target):
            raise RuntimeError("HF 404 hf_secret99999999")

        def fake_bridge(payload, timeout=180.0):
            captured["message"] = payload["message"]
            return {
                "ok": True,
                "text": "推荐先用 T4 测试。",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "session_file": str(self.agent_dir / "sessions" / f"{self.nb['id']}.jsonl"),
            }

        assistant = pi_agent.PiAssistant(
            self.store,
            self.agent_dir,
            doc_fetcher=failing_fetcher,
            bridge_runner=fake_bridge,
        )
        res = assistant.chat(self.nb["id"], "选哪个 GPU 合适？", fetch_model_docs=True)
        self.assertFalse(res["updated"])
        self.assertEqual(res["assistant_message"], "推荐先用 T4 测试。")
        self.assertEqual(res["notebook"]["title"], "初始任务")
        self.assertFalse(res["chat_history"][-1]["updated_notebook"])
        self.assertIn("Failed to fetch model docs", captured["message"])
        self.assertNotIn("hf_secret99999999", captured["message"])
        self.assertIsNotNone(res.get("warning"))
        self.assertNotIn("hf_secret99999999", res["warning"])

    def test_chat_bounded_one_shot_repair_succeeds_for_syntax_and_json_errors(self):
        calls_syntax = []

        def bridge_syntax(payload, timeout=180.0):
            calls_syntax.append(payload["message"])
            if len(calls_syntax) == 1:
                bad = {"runner": "custom", "run_code": "def oops(:\n    pass\n"}
                return {
                    "ok": True,
                    "text": f"初稿\n```notebook-json\n{json.dumps(bad)}\n```",
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "session_file": "s.jsonl",
                }
            good = {"runner": "custom", "run_code": "RESULT = 'fixed'\n"}
            return {
                "ok": True,
                "text": f"已修复语法。\n```notebook-json\n{json.dumps(good)}\n```",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "session_file": "s.jsonl",
            }

        assistant = pi_agent.PiAssistant(self.store, self.agent_dir, bridge_runner=bridge_syntax)
        res = assistant.chat(self.nb["id"], "写一个自定义脚本")
        self.assertEqual(len(calls_syntax), 2)
        self.assertIn("语法错误", calls_syntax[1])
        self.assertTrue(res["updated"])
        self.assertEqual(res["notebook"]["run_code"], "RESULT = 'fixed'\n")

        calls_json = []

        def bridge_json(payload, timeout=180.0):
            calls_json.append(payload["message"])
            if len(calls_json) == 1:
                return {
                    "ok": True,
                    "text": "```notebook-json\n{broken json\n```",
                    "provider": "openai",
                    "model": "gpt-4o-mini",
                    "session_file": "s.jsonl",
                }
            good = {"title": "修复后的标题"}
            return {
                "ok": True,
                "text": f"```notebook-json\n{json.dumps(good, ensure_ascii=False)}\n```",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "session_file": "s.jsonl",
            }

        assistant_json = pi_agent.PiAssistant(self.store, self.agent_dir, bridge_runner=bridge_json)
        res2 = assistant_json.chat(self.nb["id"], "改下标题")
        self.assertEqual(len(calls_json), 2)
        self.assertTrue(res2["updated"])
        self.assertEqual(res2["notebook"]["title"], "修复后的标题")
        self.assertEqual(res2["assistant_message"], "Updated Notebook configuration.")

    def test_chat_repair_failure_preserves_prior_notebook_intact(self):
        before = self.store.update(self.nb["id"], {"title": "稳定版本", "runner": "custom", "run_code": "RESULT = 42\n"})
        calls = []

        def always_broken(payload, timeout=180.0):
            calls.append(payload["message"])
            bad = {"title": "坏版本", "runner": "custom", "run_code": "if True\n    pass\n"}
            return {
                "ok": True,
                "text": f"```notebook-json\n{json.dumps(bad, ensure_ascii=False)}\n```",
                "provider": "openai",
                "model": "gpt-4o-mini",
                "session_file": "s.jsonl",
            }

        assistant = pi_agent.PiAssistant(self.store, self.agent_dir, bridge_runner=always_broken)
        with self.assertRaises(Problem) as ctx:
            assistant.chat(self.nb["id"], "改写脚本")

        self.assertEqual(len(calls), 2)
        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.code, "pi_invalid_recipe")

        after = self.store.get(self.nb["id"])
        self.assertEqual(after["title"], before["title"])
        self.assertEqual(after["run_code"], "RESULT = 42\n")
        self.assertEqual(after["chat_history"], before["chat_history"])

    def test_chat_bridge_error_codes_timeout_and_secret_redaction(self):
        # 1. pi_model_not_configured -> 400
        a_unconf = pi_agent.PiAssistant(
            self.store,
            self.agent_dir,
            bridge_runner=lambda p, timeout=180.0: {
                "ok": False,
                "code": "pi_model_not_configured",
                "error": "未配置可用模型，请先在设置中配置提供商与 API Key。",
            },
        )
        with self.assertRaises(Problem) as ctx:
            a_unconf.chat(self.nb["id"], "你好")
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "pi_model_not_configured")

        # 2. pi_model_not_found -> 502
        a_missing = pi_agent.PiAssistant(
            self.store,
            self.agent_dir,
            bridge_runner=lambda p, timeout=180.0: {
                "ok": False,
                "code": "pi_model_not_found",
                "error": "未找到模型 openai/nonexistent。",
            },
        )
        with self.assertRaises(Problem) as ctx:
            a_missing.chat(self.nb["id"], "你好")
        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.code, "pi_model_not_found")

        # 3. Subprocess timeout -> 504 pi_timeout
        import io

        class FakeTimeoutProc:
            def __init__(self, cmd, **kwargs):
                self.cmd = cmd
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("")
                self.stderr = io.StringIO("")
                self.killed = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def wait(self, timeout=None):
                if not self.killed:
                    raise subprocess.TimeoutExpired(self.cmd, timeout or 10)
                return -9

            def kill(self):
                self.killed = True

        with mock.patch("pi_agent.find_node_binary", return_value=("/fake/node", {"PATH": "/fake"})):
            with mock.patch("pi_agent.subprocess.Popen", side_effect=FakeTimeoutProc):
                a_timeout = pi_agent.PiAssistant(self.store, self.agent_dir, timeout=10.0)
                with self.assertRaises(Problem) as ctx:
                    a_timeout.chat(self.nb["id"], "测试超时")
                self.assertEqual(ctx.exception.status, 504)
                self.assertEqual(ctx.exception.code, "pi_timeout")

        # 4. Non-zero exit redacts Bearer, ya29, and sk- keys
        class FakeFailProc:
            def __init__(self, cmd, **kwargs):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("")
                self.stderr = io.StringIO("Auth error Bearer superSecret123 sk-liveSecretKey99999 ya29.tok456\n")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def wait(self, timeout=None):
                return 1

        with mock.patch("pi_agent.find_node_binary", return_value=("/fake/node", {"PATH": "/fake"})):
            with mock.patch("pi_agent.subprocess.Popen", side_effect=FakeFailProc):
                a_fail = pi_agent.PiAssistant(self.store, self.agent_dir)
                with self.assertRaises(Problem) as ctx:
                    a_fail.chat(self.nb["id"], "测试失败")
                self.assertEqual(ctx.exception.status, 502)
                self.assertEqual(ctx.exception.code, "pi_failed")
                self.assertNotIn("superSecret123", ctx.exception.detail or "")
                self.assertNotIn("sk-liveSecretKey99999", ctx.exception.detail or "")
                self.assertNotIn("ya29.tok456", ctx.exception.detail or "")

        # 5. Empty text -> 502 pi_empty_response
        a_empty = pi_agent.PiAssistant(
            self.store,
            self.agent_dir,
            bridge_runner=lambda p, timeout=180.0: {"ok": True, "text": "  \n", "provider": "openai", "model": "m"},
        )
        with self.assertRaises(Problem) as ctx:
            a_empty.chat(self.nb["id"], "测试空响应")
        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.code, "pi_empty_response")

    def test_reset_session_calls_bridge_and_clears_chat_history(self):
        self.store.append_chat(self.nb["id"], "user", "hi")
        self.store.append_chat(self.nb["id"], "assistant", "hello")
        calls = []

        def fake_bridge(payload, timeout=30.0):
            calls.append(payload)
            return {"ok": True, "reset": True}

        assistant = pi_agent.PiAssistant(self.store, self.agent_dir, bridge_runner=fake_bridge)
        updated = assistant.reset_session(self.nb["id"])
        self.assertEqual(updated["chat_history"], [])
        self.assertEqual(
            calls,
            [{"cmd": "reset-session", "agent_dir": str(self.agent_dir), "session_id": self.nb["id"]}],
        )

    def test_live_embedded_bridge_status_catalog_configure_and_unconfigured_chat(self):
        # End-to-end integration against the bundled pi-runtime/pi-bridge.mjs
        clean_env = {k: v for k, v in os.environ.items() if k not in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY")}
        with mock.patch.dict(os.environ, clean_env, clear=True):
            assistant = pi_agent.PiAssistant(self.store, self.agent_dir)
            st = assistant.status()
            self.assertTrue(st["available"])
            self.assertTrue(st["sdk_version"])
            self.assertGreaterEqual(st["providers_count"], 5)

            cat = assistant.get_catalog()
            self.assertTrue(cat["ok"])
            self.assertTrue(any(p["id"] == "openai" for p in cat["providers"]))

            # Unconfigured chat returns explicit 400 pi_model_not_configured
            with self.assertRaises(Problem) as ctx:
                assistant.chat(self.nb["id"], "你好")
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.code, "pi_model_not_configured")

            # Configure persists native settings/auth without leaking key
            updated_cat = assistant.configure({
                "provider_auth": {"provider": "openai", "api_key": "sk-live-secret-987654321"},
                "default_provider": "openai",
                "default_model": "gpt-4o-mini",
                "default_thinking_level": "low",
            })
            self.assertEqual(updated_cat["settings"]["defaultProvider"], "openai")
            self.assertEqual(updated_cat["settings"]["defaultModel"], "gpt-4o-mini")
            self.assertNotIn("sk-live-secret-987654321", json.dumps(updated_cat))

            # Reset session works cleanly
            reset_nb = assistant.reset_session(self.nb["id"])
            self.assertEqual(reset_nb["chat_history"], [])

    def test_pi_assistant_records_live_activity_events_during_chat(self):
        snapshots = []

        def fake_bridge(payload, timeout=180.0, on_event=None):
            if on_event:
                on_event({"type": "status", "text": "已连接模型 openai/gpt-4o"})
                on_event({"type": "tool_start", "tool": "search_huggingface_models", "detail": "Minimax H3"})
                on_event({"type": "tool_end", "tool": "search_huggingface_models", "ok": True})
                on_event({"type": "delta", "text": "已找到模型"})
            snapshots.append(assistant.get_activity())
            return {"ok": True, "text": "已找到模型并完成适配。", "provider": "openai", "model": "gpt-4o"}

        assistant = pi_agent.PiAssistant(
            self.store,
            self.agent_dir,
            doc_fetcher=lambda repo: {"repo": repo, "readme": "ok"},
            bridge_runner=fake_bridge,
        )
        assistant.chat(self.nb["id"], "请适配模型", fetch_model_docs=True)
        self.assertEqual(len(snapshots), 1)
        mid = snapshots[0]
        self.assertTrue(mid["running"])
        self.assertTrue(any("search_huggingface_models" in ev["text"] for ev in mid["events"]))
        self.assertIn("已找到模型", mid["partial_text"])

        after = assistant.get_activity()
        self.assertFalse(after["running"])
        self.assertGreaterEqual(len(after["events"]), 3)

    def test_vram_precheck_enforces_min_vram_gb_and_notes_hint(self):
        nb = self.store.create({
            "title": "H3 80G",
            "model": "lightx2v/Minimax-H3-Turbo-Fusion",
            "runner": "custom",
            "recommended_gpu": "A100",
            "recommended_shape": "SHAPE_HIGHMEM",
            "min_vram_gb": 80,
            "load_code": "STATE['ok'] = True",
            "run_code": "RESULT = {'ok': True}",
        })
        self.assertEqual(notebooks.estimate_min_vram_gb(nb), 80)

        # L4 (24GB) and A100 Standard (40GB) rejected by VRAM pre-check
        for bad_spec in (
            {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
        ):
            with self.assertRaises(Problem) as exc:
                self.store.build_start_payload(nb, {"spec": bad_spec})
            self.assertEqual(exc.exception.status, 400)
            self.assertEqual(exc.exception.code, "insufficient_vram")

        # Explicit reuse_endpoint bypasses static spec VRAM guess (e.g. Colab console A100 SHAPE_STANDARD with 80GB VRAM)
        a100_std = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
        reuse_start = self.store.build_start_payload(nb, {"spec": a100_std, "reuse_endpoint": "gpu-a100-console"})
        self.assertEqual(reuse_start["reuse_endpoint"], "gpu-a100-console")
        self.assertEqual(reuse_start["spec"], a100_std)
        reuse_run = self.store.build_run_payload(nb, {"spec": a100_std, "reuse_endpoint": "gpu-a100-console", "prompt": "hi"})
        self.assertEqual(reuse_run["reuse_endpoint"], "gpu-a100-console")

        # A100 Highmem (80GB), H100 (80GB), G4 (96GB) pass pre-check
        for ok_spec in (
            {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
            {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"},
            {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
        ):
            payload = self.store.build_start_payload(nb, {"spec": ok_spec})
            self.assertEqual(payload["spec"], ok_spec)

        # Existing notebook without min_vram_gb infers 80GB from ui_schema.notes
        inferred = self.store.create({
            "title": "Legacy Notes H3",
            "runner": "custom",
            "load_code": "STATE['ok'] = True",
            "run_code": "RESULT = {'ok': True}",
            "ui_schema": {
                "inputs": [{"name": "prompt", "label": "提示词", "type": "textarea"}],
                "hud": [],
                "output_type": "video",
                "notes": "33B 主干，需 80GB 显存并启用 offload",
            },
        })
        self.assertEqual(notebooks.estimate_min_vram_gb(inferred), 80)

    def test_auto_gpu_populates_qualifying_candidate_specs_and_pi_replacement_notebook_migrates_session(self):
        nb = self.store.create({
            "title": "H3 Auto GPU",
            "model": "lightx2v/Minimax-H3-Turbo-Fusion",
            "runner": "custom",
            "recommended_gpu": "AUTO",
            "min_vram_gb": 80,
            "load_code": "STATE['ok'] = True",
            "run_code": "RESULT = {'ok': True}",
        })
        start_payload = self.store.build_start_payload(nb, {})
        cands = start_payload.get("candidate_specs") or []
        self.assertEqual(
            [(c["accelerator"], c["shape"]) for c in cands],
            [("G4", "SHAPE_STANDARD"), ("H100", "SHAPE_STANDARD"), ("A100", "SHAPE_HIGHMEM")],
        )
        self.assertEqual(start_payload["spec"], cands[0])

        # Simulate Pi creating a replacement Notebook and deleting the initial draft Notebook
        replacement = self.store.create({
            "title": "Qwen-Image-2.1 量化版",
            "model": "chatrlabs/Qwen-Image-2.1",
            "runner": "custom",
            "recommended_gpu": "L4",
            "min_vram_gb": 24,
            "load_code": "STATE['ok'] = True",
            "run_code": "RESULT = {'ok': True}",
        })
        agent_dir = Path(self._tmp.name) / "pi-agent-migrate"
        sess_dir = agent_dir / "sessions"
        sess_dir.mkdir(parents=True, exist_ok=True)
        draft2 = self.store.create({"title": "Draft 2", "model": "chatrlabs/Qwen-Image-2.1"})
        old_sess2 = sess_dir / f"{draft2['id']}.jsonl"
        old_sess2.write_text('{"type":"session","id":"s2"}\n', encoding="utf-8")

        def fake_bridge_delete_draft(payload, timeout=180, on_event=None):
            self.store.delete(draft2["id"])
            return {
                "ok": True,
                "text": "已适配完成。",
                "created_notebook_ids": [replacement["id"]],
                "updated_notebook_ids": [],
                "deleted_notebook_ids": [draft2["id"]],
                "tool_calls": ["create_notebook", "delete_notebook"],
            }

        agent = pi_agent.PiAssistant(self.store, agent_dir=agent_dir, bridge_runner=fake_bridge_delete_draft)
        res = agent.chat(draft2["id"], "自动适配模型")
        self.assertIsNotNone(res["notebook"], "replacement notebook must be returned instead of None")
        self.assertEqual(res["notebook"]["id"], replacement["id"])
        self.assertEqual(res["active_notebook_id"], replacement["id"])
        self.assertEqual(len(res["notebook"]["chat_history"]), 2)
        self.assertFalse(old_sess2.exists(), "old draft session file must be migrated")
        self.assertTrue((sess_dir / f"{replacement['id']}.jsonl").is_file(), "new notebook must inherit session file")

    def test_platform_boundary_guards_and_start_run_load_parameter_parity(self):
        nb = self.store.create({
            "title": "边界测试",
            "model": "org/demo",
            "runner": "custom",
            "recommended_gpu": "L4",
            "min_vram_gb": 24,
            "load_code": "STATE['ok'] = True\n",
            "run_code": "RESULT = PAYLOAD.get('prompt', '')\n",
        })

        # 1. Forbidden Drive mount / hardcoded /content/drive / hardcoded secret / coupled load_code
        bad_codes = [
            ("load_code", "from google.colab import drive\ndrive.mount('/content/drive')\n", "forbidden_platform_code"),
            ("run_code", "import google.colab.drive as d\n", "forbidden_platform_code"),
            ("load_code", "drive.mount('/mnt')\n", "forbidden_platform_code"),
            ("run_code", "p = '/content/drive/MyDrive/colab-inference-cache/out.png'\n", "forbidden_platform_code"),
            ("load_code", "tok = 'hf_abcdefgh1234567890'\n", "forbidden_secret_literal"),
            ("run_code", "key = 'sk-liveSecretKey1234567890'\n", "forbidden_secret_literal"),
            ("load_code", "x = PAYLOAD.get('prompt')\n", "coupled_load_code"),
            ("load_code", "f = INPUT_FILES[0]\n", "coupled_load_code"),
        ]
        for field, snippet, expected_code in bad_codes:
            with self.subTest(field=field, expected_code=expected_code):
                with self.assertRaises(Problem) as ctx:
                    self.store.validate_patch(nb, {field: snippet})
                self.assertEqual(ctx.exception.status, 400)
                self.assertEqual(ctx.exception.code, expected_code)

        # Comments mentioning /content/drive and valid injected vars in load/run code are allowed
        valid_patch = self.store.validate_patch(
            nb,
            {
                "load_code": "# no /content/drive hardcoding\nSTATE['cache'] = CACHE_DIR\nSTATE['out'] = DRIVE_OUTPUT_DIR\n",
                "run_code": "RESULT = {'prompt': PAYLOAD.get('prompt'), 'files': len(INPUT_FILES), 'cache': CACHE_DIR}\n",
            },
        )
        self.assertIn("DRIVE_OUTPUT_DIR", valid_patch["load_code"])

        # 2. Platform-owned fields rejected in ui_schema.inputs
        for forbidden_name in ("spec", "gpu", "keep_alive_seconds", "use_drive_cache", "drive_cache_dir", "hf_token", "token"):
            with self.subTest(forbidden_name=forbidden_name):
                with self.assertRaises(Problem) as ctx:
                    notebooks.normalize_ui_schema({
                        "inputs": [{"name": forbidden_name, "label": forbidden_name, "type": "text", "target": "parameters"}]
                    })
                self.assertEqual(ctx.exception.status, 400)
                self.assertEqual(ctx.exception.code, "forbidden_platform_field")

        # 3. api_example rejects platform fields & secrets, allows pure business examples
        with self.assertRaises(Problem) as ctx:
            self.store.validate_patch(nb, {"api_example": '{"prompt": "hi", "spec": {"accelerator": "L4"}}'})
        self.assertEqual(ctx.exception.code, "forbidden_platform_field")

        with self.assertRaises(Problem) as ctx:
            self.store.validate_patch(nb, {"api_example": '{"prompt": "hi", "use_drive_cache": true}'})
        self.assertEqual(ctx.exception.code, "forbidden_platform_field")

        with self.assertRaises(Problem) as ctx:
            self.store.validate_patch(nb, {"api_example": 'Bearer hf_secret1234567890'})
        self.assertEqual(ctx.exception.code, "forbidden_secret_literal")

        ok_api = self.store.validate_patch(
            nb,
            {"api_example": 'curl -X POST http://127.0.0.1:8870/api/notebooks/nb-1/run -d \'{"prompt":"hello","steps":20}\''},
        )
        self.assertIn("/run", ok_api["api_example"])

        # 4. Single-shape GPU (L4/H100/G4) rejects explicit SHAPE_HIGHMEM, normalizes on switch, and enforces min_vram_gb
        with self.assertRaises(Problem) as ctx:
            self.store.validate_patch(nb, {"recommended_gpu": "L4", "recommended_shape": "SHAPE_HIGHMEM"})
        self.assertEqual(ctx.exception.code, "invalid_gpu_shape")

        with self.assertRaises(Problem) as ctx:
            self.store.validate_patch(nb, {"recommended_gpu": "L4", "min_vram_gb": 80})
        self.assertEqual(ctx.exception.code, "insufficient_vram")

        nb_a100 = self.store.create({
            "title": "A100 Highmem",
            "recommended_gpu": "A100",
            "recommended_shape": "SHAPE_HIGHMEM",
            "min_vram_gb": 80,
        })
        switched_auto = self.store.validate_patch(nb_a100, {"recommended_gpu": "AUTO"})
        self.assertEqual(switched_auto["recommended_shape"], "SHAPE_STANDARD")

        # 5. build_start_payload and build_run_payload produce identical load_parameters from ui_schema defaults
        nb_lp = self.store.create({
            "title": "LoadParam Parity",
            "model": "org/quant-model",
            "runner": "custom",
            "recommended_gpu": "L4",
            "min_vram_gb": 24,
            "load_code": "STATE['q'] = LOAD_PARAMETERS.get('quant')\n",
            "run_code": "RESULT = STATE['q']\n",
            "ui_schema": {
                "inputs": [
                    {"name": "prompt", "label": "提示词", "type": "textarea", "target": "prompt", "required": True},
                    {"name": "quant", "label": "量化版本", "type": "select", "target": "load_parameters", "options": ["q5", "q8"], "default": "q5"},
                ],
                "hud": [],
                "output_type": "text",
            },
        })
        start_p = self.store.build_start_payload(nb_lp, {})
        run_p = self.store.build_run_payload(nb_lp, {"prompt": "hello"})
        self.assertEqual(start_p["load_parameters"], {"quant": "q5"})
        self.assertEqual(run_p["load_parameters"], {"quant": "q5"})

        # 6. Pi system prompt is written in English, reflects zero-OAuth Drive API v3 & fixed boundaries,
        #    and switches reply/UI language according to active i18n locale (default English, switchable to Chinese).
        sys_prompt_en = pi_agent._build_system_prompt()
        self.assertIn("drive.mount()", sys_prompt_en)
        self.assertIn("/content/drive", sys_prompt_en)
        self.assertIn("DRIVE_OUTPUT_DIR", sys_prompt_en)
        self.assertIn("get_notebook", sys_prompt_en)
        self.assertIn("Drive API v3", sys_prompt_en)
        self.assertIn("<= 16 CJK chars", sys_prompt_en)
        self.assertIn("Active UI Language: English (en).", sys_prompt_en)

        sys_prompt_zh = pi_agent._build_system_prompt("zh")
        self.assertIn("Active UI Language: Simplified Chinese (zh-CN).", sys_prompt_zh)
        self.assertIn("Drive API v3", sys_prompt_zh)
        self.assertIn("preview_html", sys_prompt_en)
        self.assertIn("colab-studio:render", sys_prompt_en)

    def test_pi_chat_accepts_pasted_images_and_text_files_and_redacts_secrets(self):
        import base64

        captured = []

        def fake_bridge(payload, timeout=180.0, on_event=None):
            captured.append(payload)
            return {"ok": True, "text": "Received image and script.", "tool_calls": []}

        nb = self.store.create({"title": "Attachment Test"})
        pi = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-att", bridge_runner=fake_bridge)

        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nFAKEPNG").decode("ascii")
        txt_b64 = base64.b64encode(b"token = 'hf_SECRETTOKEN999999'\nprint('hello')").decode("ascii")

        # Empty text message is allowed when attachments are provided
        res = pi.chat(
            nb["id"],
            "",
            attachments=[
                {"name": "shot.png", "mime": "image/png", "base64": png_b64},
                {"name": "demo.py", "mime": "text/x-python", "base64": txt_b64},
            ],
        )
        self.assertEqual(res["assistant_message"], "Received image and script.")
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(captured[0]["images"]), 1)
        self.assertEqual(captured[0]["images"][0]["mimeType"], "image/png")
        self.assertEqual(captured[0]["images"][0]["data"], png_b64)
        self.assertIn("demo.py", captured[0]["message"])
        self.assertIn("print('hello')", captured[0]["message"])
        self.assertNotIn("hf_SECRETTOKEN999999", captured[0]["message"])
        self.assertIn("[Attachments: shot.png, demo.py]", res["chat_history"][-2]["content"])

    def test_pi_activity_events_follow_active_locale_en_and_zh(self):
        def fake_bridge(payload, timeout=180.0, on_event=None):
            if on_event:
                on_event({"type": "status", "code": "model_connected", "model": "deepseek/deepseek-flash", "text": "Connected"})
                on_event({"type": "tool_start", "tool": "list_jobs", "detail": ""})
                on_event({"type": "tool_end", "tool": "list_jobs", "ok": True})
                on_event({"type": "tool_start", "tool": "update_notebook", "detail": "nb-1"})
                on_event({"type": "tool_end", "tool": "update_notebook", "ok": False, "error": "boom"})
            return {"ok": True, "text": "Done.", "tool_calls": []}

        nb = self.store.create({"title": "Locale Activity"})
        pi = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-loc", bridge_runner=fake_bridge)

        pi.chat(nb["id"], "Optimize preview", locale="en")
        en_texts = [e["text"] for e in pi.get_activity()["events"]]
        self.assertIn("Connected to deepseek/deepseek-flash", en_texts)
        self.assertIn("Calling list_jobs", en_texts)
        self.assertIn("list_jobs done", en_texts)
        self.assertIn("Calling update_notebook: nb-1", en_texts)
        self.assertIn("update_notebook failed: boom", en_texts)
        self.assertIn("Done", en_texts)

        pi.chat(nb["id"], "优化预览", locale="zh")
        zh_texts = [e["text"] for e in pi.get_activity()["events"]]
        self.assertIn("已连接模型 deepseek/deepseek-flash", zh_texts)
        self.assertIn("调用 list_jobs", zh_texts)
        self.assertIn("list_jobs 完成", zh_texts)
        self.assertIn("调用 update_notebook：nb-1", zh_texts)
        self.assertIn("update_notebook 失败：boom", zh_texts)
        self.assertIn("完成", zh_texts)

    def test_chat_timeout_defaults_env_disable_and_localized_errors(self):
        import io

        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COLAB_STUDIO_PI_TIMEOUT", None)
            default_dir = Path(self._tmp.name) / "pi-to-default"
            default_pi = pi_agent.PiAssistant(self.store, default_dir)
            self.assertIsNone(default_pi.timeout)
            self.assertIsNone(default_pi._effective_chat_timeout())

            # Stored chatTimeoutSeconds in settings.json overrides default dynamically
            (default_dir / "settings.json").write_text(json.dumps({"chatTimeoutSeconds": 450}), encoding="utf-8")
            self.assertEqual(default_pi._effective_chat_timeout(), 450.0)
            (default_dir / "settings.json").write_text(json.dumps({"chatTimeoutSeconds": 0}), encoding="utf-8")
            self.assertIsNone(default_pi._effective_chat_timeout())

        with mock.patch.dict(os.environ, {"COLAB_STUDIO_PI_TIMEOUT": "1500"}):
            env_pi = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-to-env")
            self.assertEqual(env_pi.timeout, 1500.0)

        with mock.patch.dict(os.environ, {"COLAB_STUDIO_PI_TIMEOUT": "0"}):
            env_off = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-to-off")
            self.assertIsNone(env_off.timeout)

        with mock.patch.dict(os.environ, {"COLAB_STUDIO_PI_TIMEOUT": "not-a-number"}):
            env_bad = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-to-bad")
            self.assertEqual(env_bad.timeout, pi_agent.DEFAULT_CHAT_TIMEOUT)

        # Disabled chat timeout (None / 0) passes timeout=None to chat while control ops still use _CONTROL_TIMEOUT.
        seen: list[tuple[str, float | None]] = []

        def recording_bridge(payload, timeout=None, on_event=None):
            seen.append((str(payload.get("cmd")), timeout))
            if payload.get("cmd") == "chat":
                return {"ok": True, "text": "ok", "tool_calls": []}
            return {"ok": True, "available": True, "providers": [], "configured_providers": []}

        nb = self.store.create({"title": "Unlimited Timeout"})
        pi_none = pi_agent.PiAssistant(
            self.store,
            Path(self._tmp.name) / "pi-to-none",
            bridge_runner=recording_bridge,
            timeout=None,
        )
        self.assertIsNone(pi_none.timeout)
        pi_none.status()
        pi_none.get_catalog()
        pi_none.configure({"default_thinking_level": "medium"})
        pi_none.chat(nb["id"], "Long running task")
        pi_none.reset_session(nb["id"])
        self.assertEqual(
            seen,
            [
                ("status", pi_agent._CONTROL_TIMEOUT),
                ("catalog", pi_agent._CONTROL_TIMEOUT),
                ("configure", pi_agent._CONTROL_TIMEOUT),
                ("chat", None),
                ("reset-session", pi_agent._CONTROL_TIMEOUT),
            ],
        )

        # Verify subprocess Popen receives timeout=None when disabled and localized messages on TimeoutExpired.
        waits: list[float | None] = []

        class FakeOkProc:
            def __init__(self, cmd, **kwargs):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO(json.dumps({"ok": True, "text": "done"}))
                self.stderr = io.StringIO("")

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def wait(self, timeout=None):
                waits.append(timeout)
                return 0

        with mock.patch("pi_agent.find_node_binary", return_value=("/fake/node", {"PATH": "/fake"})):
            with mock.patch("pi_agent.subprocess.Popen", side_effect=FakeOkProc):
                pi_zero = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-to-zero", timeout=0)
                pi_zero.chat(nb["id"], "No timeout")
        self.assertEqual(waits, [None])

        class FakeTimeoutProc:
            def __init__(self, cmd, **kwargs):
                self.cmd = cmd
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("")
                self.stderr = io.StringIO("")
                self.killed = False

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def wait(self, timeout=None):
                if not self.killed:
                    raise subprocess.TimeoutExpired(self.cmd, timeout or 10)
                return -9

            def kill(self):
                self.killed = True

        with mock.patch("pi_agent.find_node_binary", return_value=("/fake/node", {"PATH": "/fake"})):
            with mock.patch("pi_agent.subprocess.Popen", side_effect=FakeTimeoutProc):
                pi_en = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-to-en", timeout=1200.0)
                with self.assertRaises(Problem) as ctx_en:
                    pi_en.chat(nb["id"], "Complex task", locale="en")
                self.assertEqual(ctx_en.exception.code, "pi_timeout")
                self.assertIn("20 min", str(ctx_en.exception))

                pi_zh = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-to-zh", timeout=1200.0)
                with self.assertRaises(Problem) as ctx_zh:
                    pi_zh.chat(nb["id"], "复杂任务", locale="zh")
                self.assertEqual(ctx_zh.exception.code, "pi_timeout")
                self.assertIn("20 分钟", str(ctx_zh.exception))

        # Validation of chat_timeout_seconds in configure()
        cfg_seen = []
        pi_cfg = pi_agent.PiAssistant(
            self.store,
            Path(self._tmp.name) / "pi-to-cfg",
            bridge_runner=lambda p, timeout=None, on_event=None: (cfg_seen.append(p), {"ok": True, "settings": {}})[1],
        )
        pi_cfg.configure({"chat_timeout_seconds": 300})
        self.assertEqual(cfg_seen[-1]["chat_timeout_seconds"], 300)
        pi_cfg.configure({"chat_timeout_seconds": 0})
        self.assertEqual(cfg_seen[-1]["chat_timeout_seconds"], 0)
        with self.assertRaises(Problem) as ctx_bad_to:
            pi_cfg.configure({"chat_timeout_seconds": -5})
        self.assertEqual(ctx_bad_to.exception.code, "invalid_pi_config")

    def test_auto_gpu_test_flag_and_random_seed_schema(self):
        captured = []

        def fake_bridge(payload, timeout=None, on_event=None):
            captured.append(payload)
            return {"ok": True, "text": "Checked without running GPU.", "tool_calls": []}

        nb = self.store.create({
            "title": "Seed Demo",
            "model": "org/gen",
            "runner": "custom",
            "load_code": "STATE['m'] = 1\n",
            "run_code": "RESULT = PARAMETERS.get('seed')\n",
            "ui_schema": {
                "inputs": [
                    {"name": "prompt", "label": "Prompt", "type": "textarea", "required": False},
                    {"name": "seed", "label": "Seed", "type": "seed", "default": -1, "randomize": True},
                ],
                "hud": [{"key": "seed", "label": "Seed"}],
                "output_type": "image",
            },
        })
        pi = pi_agent.PiAssistant(self.store, Path(self._tmp.name) / "pi-auto-gpu", bridge_runner=fake_bridge)
        pi.chat(nb["id"], "Fix bug", auto_gpu_test=False)
        self.assertEqual(captured[-1]["allow_gpu_test"], False)
        self.assertIn("Auto GPU Test is DISABLED", captured[-1]["system_prompt"])

        pi.chat(nb["id"], "Fix and verify", auto_gpu_test=True)
        self.assertEqual(captured[-1]["allow_gpu_test"], True)
        self.assertIn("Auto GPU Test is ENABLED", captured[-1]["system_prompt"])

        # Seed input with -1 or omitted auto-generates positive random int; explicit positive seed is locked
        run1 = self.store.build_run_payload(nb, {"values": {"prompt": "cat", "seed": -1}})
        run2 = self.store.build_run_payload(nb, {"values": {"prompt": "cat"}})
        s1 = run1["parameters"]["seed"]
        s2 = run2["parameters"]["seed"]
        self.assertIsInstance(s1, int)
        self.assertGreaterEqual(s1, 0)
        self.assertIsInstance(s2, int)
        self.assertGreaterEqual(s2, 0)
        run_locked = self.store.build_run_payload(nb, {"values": {"prompt": "cat", "seed": 777}})
        self.assertEqual(run_locked["parameters"]["seed"], 777)

    def test_mid_run_steer_follow_up_and_abort_control_channel(self):
        import threading

        nb_a = self.store.create({"title": "Steer NB A"})
        nb_b = self.store.create({"title": "Steer NB B"})
        started = threading.Event()
        release = threading.Event()
        received_controls: list[dict] = []

        def streaming_bridge(payload, timeout=None, on_event=None, control_hook=None):
            def _send(obj):
                received_controls.append(obj)
                if obj.get("cmd") == "abort":
                    release.set()
                return True

            if control_hook is not None:
                control_hook(_send)
            started.set()
            try:
                release.wait(timeout=5.0)
                return {"ok": True, "text": "Adjusted per steered instructions.", "aborted": True, "tool_calls": []}
            finally:
                if control_hook is not None:
                    control_hook(None)

        pi = pi_agent.PiAssistant(
            self.store,
            Path(self._tmp.name) / "pi-steer",
            bridge_runner=streaming_bridge,
        )

        # Idle steer must fail cleanly with 409 pi_not_running
        with self.assertRaises(Problem) as ctx_idle:
            pi.steer("too early")
        self.assertEqual(ctx_idle.exception.code, "pi_not_running")
        self.assertEqual(pi.abort()["aborted"], False)

        chat_result: dict = {}

        def _run_chat():
            chat_result["res"] = pi.chat(nb_a["id"], "Initial long task")

        t = threading.Thread(target=_run_chat, daemon=True)
        t.start()
        self.assertTrue(started.wait(timeout=2.0))
        self.assertTrue(pi.get_activity()["can_steer"])

        # Mismatched notebook is rejected with 409 pi_session_mismatch
        with self.assertRaises(Problem) as ctx_mis:
            pi.steer("wrong nb", notebook_id=nb_b["id"])
        self.assertEqual(ctx_mis.exception.code, "pi_session_mismatch")

        # Steer & follow_up deliver over control channel
        r1 = pi.steer("Switch to 576p instead", notebook_id=nb_a["id"])
        self.assertTrue(r1["queued"])
        self.assertEqual(r1["mode"], "steer")
        r2 = pi.steer("Then export summary", mode="follow_up", notebook_id=nb_a["id"])
        self.assertEqual(r2["mode"], "follow_up")

        # Abort delivers abort command and lets chat complete cleanly
        r_ab = pi.abort(notebook_id=nb_a["id"])
        self.assertTrue(r_ab["aborted"])
        t.join(timeout=3.0)
        self.assertFalse(t.is_alive())
        self.assertFalse(pi.get_activity()["can_steer"])

        self.assertEqual([c["cmd"] for c in received_controls], ["steer", "follow_up", "abort"])
        self.assertEqual(received_controls[0]["message"], "Switch to 576p instead")
        hist = chat_result["res"]["chat_history"]
        user_msgs = [m["content"] for m in hist if m["role"] == "user"]
        self.assertEqual(user_msgs, ["Initial long task", "Switch to 576p instead", "Then export summary"])

    def test_preflight_static_and_network_self_check_catches_real_bugs(self):
        # 1. Embedded module with meta->to_empty fp32 OOM + HF cache mutation + STATE mismatch + undefined global
        buggy_load = '''
import os
ENGINE = r"""
import json, os, torch

def load_transformer(plan):
    with torch.device("meta"):
        model = object()
    model.to_empty(device="cuda")
    return model

def build_pipeline(comp_dir):
    from huggingface_hub import snapshot_download
    index_path = os.path.join(comp_dir, "model_index.json")
    with open(index_path, "w", encoding="utf-8") as fh:
        json.dump({}, fh)
    return None

DIT_FILE = "split/diffusion_models/missing_weights.safetensors"
COMPONENT_SOURCES = ["Org/GatedRepo", "Org/OpenRepo"]
COMPONENT_PATTERNS = ["vae/*", "scheduler/*"]
"""
STATE["pipe"] = None
'''
        buggy_run = '''
pipe = STATE["pipe"]
extra = STATE["never_written_key"]
RESULT = str(undefined_helper_var)
'''
        nb = self.store.create(
            {
                "title": "Buggy Model",
                "model": "Org/PrimaryModel",
                "runner": "custom",
                "recommended_gpu": "AUTO",
                "min_vram_gb": 70,
                "extra_packages": ["transformers>=4.57.0", "nonexistent-pkg-xyz"],
                "load_code": buggy_load,
                "run_code": buggy_run,
                "ui_schema": {
                    "inputs": [{"name": "prompt", "label": "Prompt", "type": "textarea", "target": "prompt"}],
                    "hud": [],
                    "output_type": "video",
                    "preview_html": "<div>static only</div>",
                },
            }
        )

        class FakeHub:
            def repo_ref(self, val):
                return val, None

            def check_pypi_package(self, spec):
                if "nonexistent" in spec:
                    return {
                        "spec": spec,
                        "name": "nonexistent-pkg-xyz",
                        "exists": False,
                        "latest_version": None,
                        "specifier": "",
                        "satisfiable": False,
                        "error": "not found",
                    }
                return {
                    "spec": spec,
                    "name": "transformers",
                    "exists": True,
                    "latest_version": "5.27.1",
                    "specifier": spec.removeprefix("transformers"),
                    "satisfiable": True,
                    "error": None,
                }

            def check_repo_access(self, repo):
                if repo == "Org/GatedRepo":
                    return {
                        "repo": repo,
                        "reachable": True,
                        "gated": True,
                        "private": False,
                        "auth_ok": False,
                        "siblings": [],
                        "model_index": None,
                        "error": "401",
                    }
                if repo == "Org/OpenRepo":
                    return {
                        "repo": repo,
                        "reachable": True,
                        "gated": False,
                        "private": False,
                        "auth_ok": True,
                        "siblings": ["model_index.json", "vae/config.json"],
                        "model_index": {
                            "_class_name": "LTX2Pipeline",
                            "vae": ["diffusers", "Autoencoder"],
                            "scheduler": ["diffusers", "FlowMatch"],
                            "prompt_enhancer": ["transformers", "Gemma4ForConditionalGeneration"],
                        },
                        "error": None,
                    }
                return {
                    "repo": repo,
                    "reachable": True,
                    "gated": False,
                    "private": False,
                    "auth_ok": True,
                    "siblings": ["split/diffusion_models/real_weights.safetensors"],
                    "model_index": None,
                    "error": None,
                }

        rep = notebooks.preflight_verify_notebook({**nb, "recommended_gpu": "T4"}, hub_client=FakeHub(), check_network=True)
        self.assertFalse(rep["ok"])
        err_codes = {e["code"] for e in rep["errors"]}
        warn_codes = {w["code"] for w in rep["warnings"]}
        self.assertIn("meta_to_empty_fp32_oom", err_codes)
        self.assertIn("hf_cache_mutation", err_codes)
        self.assertIn("missing_state_key", err_codes)
        self.assertIn("undefined_global", err_codes)
        self.assertIn("insufficient_recommended_gpu_vram", err_codes)
        self.assertIn("pypi_package_not_found", err_codes)
        self.assertIn("hf_file_not_found", err_codes)
        self.assertIn("hf_repo_gated_no_token", warn_codes)
        self.assertIn("missing_pipeline_component_pattern", warn_codes)
        self.assertIn("transformers_version_too_low", warn_codes)
        self.assertIn("preview_html_no_listener", warn_codes)

        # 2. Fixed version passes with 0 errors and 0 warnings
        fixed_load = '''
ENGINE = r"""
import torch

def load_transformer(plan):
    with torch.device("meta"):
        model = object()
    model = model.to(dtype=torch.bfloat16)
    model.to_empty(device="cuda")
    return model

def build_pipeline(comp_dir, cls, transformer):
    return cls.from_pretrained(comp_dir, transformer=transformer, torch_dtype=torch.bfloat16)

DIT_FILE = "split/diffusion_models/real_weights.safetensors"
IS_ST = DIT_FILE.endswith(".safetensors")
COMPONENT_SOURCES = ["Org/OpenRepo"]
COMPONENT_PATTERNS = ["vae/*", "scheduler/*", "prompt_enhancer/*"]
"""
STATE["pipe"] = "ready"
'''
        fixed_run = '''
RESULT = {"pipe": STATE["pipe"]}
'''
        fixed_nb = self.store.create(
            {
                "title": "Clean Model",
                "model": "Org/PrimaryModel",
                "runner": "custom",
                "recommended_gpu": "AUTO",
                "min_vram_gb": 70,
                "extra_packages": ["transformers>=5.0.0"],
                "load_code": fixed_load,
                "run_code": fixed_run,
            }
        )
        rep_clean = notebooks.preflight_verify_notebook(fixed_nb, hub_client=FakeHub(), check_network=True)
        self.assertTrue(rep_clean["ok"], rep_clean)
        self.assertEqual(rep_clean["error_count"], 0)
        self.assertEqual(rep_clean["warning_count"], 0)

    def test_hub_inspect_file_and_compare_weight_keys_offline(self):
        import hub

        src_hdr = {
            "__metadata__": {"format": "pt", "license": "x" * 600},
            "model.diffusion_model.patchify_proj.weight": {"dtype": "F8_E4M3", "shape": [16, 8]},
            "model.diffusion_model.patchify_proj.weight_scale": {"dtype": "F32", "shape": [1]},
            "model.diffusion_model.transformer_blocks.0.attn1.k_norm.weight": {"dtype": "BF16", "shape": [16]},
            "model.diffusion_model.audio_embeddings_connector.weight": {"dtype": "BF16", "shape": [8, 8]},
        }
        tgt_idx = {
            "weight_map": {
                "proj_in.weight": "model-00001.safetensors",
                "transformer_blocks.0.attn1.norm_k.weight": "model-00001.safetensors",
            }
        }

        with mock.patch.object(hub, "_read_safetensors_header", return_value=(src_hdr, 512)):
            with mock.patch.object(
                hub, "_read_bounded_bytes", return_value=(json.dumps(tgt_idx).encode("utf-8"), False)
            ):
                insp = hub.inspect_repo_file("Org/Src", "split/model.safetensors")
                self.assertEqual(insp["kind"], "safetensors_header")
                self.assertEqual(insp["total_tensors"], 4)
                self.assertIn(".weight_scale", insp["scale_suffixes"])
                self.assertTrue(insp["metadata_excerpt"]["license"].endswith("...[truncated]"))

                # Without rename rules -> 2 missing
                cmp_bad = hub.compare_weight_keys(
                    "Org/Src",
                    "split/model.safetensors",
                    "Org/Tgt",
                    "transformer/diffusion_pytorch_model.safetensors.index.json",
                )
                self.assertFalse(cmp_bad["ok"])
                self.assertEqual(cmp_bad["missing_count"], 2)

                # With rename rules -> 2/2 matched, 1 scale, 1 unused connector
                cmp_ok = hub.compare_weight_keys(
                    "Org/Src",
                    "split/model.safetensors",
                    "Org/Tgt",
                    "transformer/diffusion_pytorch_model.safetensors.index.json",
                    rename_rules=[
                        {"from": "patchify_proj.", "to": "proj_in.", "mode": "prefix"},
                        {"from": ".k_norm.", "to": ".norm_k.", "mode": "replace"},
                    ],
                )
                self.assertTrue(cmp_ok["ok"])
                self.assertEqual(cmp_ok["matched_count"], 2)
                self.assertEqual(cmp_ok["with_scale_count"], 1)
                self.assertEqual(cmp_ok["missing_count"], 0)
                self.assertEqual(cmp_ok["unused_count"], 1)

        with self.assertRaises(hub.HubError):
            hub.inspect_repo_file("Org/Src", "../etc/passwd")

    def test_universal_preflight_pipeline_antipatterns_and_github_inspector(self):
        import hub

        # 1. Detect silent_core_input_drop, unbatched_video_encode, and unused_file_input
        nb = self.store.create(
            {
                "title": "Video I2V",
                "model": "org/vid",
                "runner": "custom",
                "recommended_gpu": "AUTO",
                "min_vram_gb": 24,
                "load_code": '''
import inspect
def call_pipe(pipe, kwargs):
    params = inspect.signature(pipe.__call__).parameters
    for k in list(kwargs):
        if k not in params:
            kwargs.pop(k)
    return pipe(**kwargs)

def run_vid(pipe, prompt):
    out = pipe(prompt=prompt, output_type="np")
    from diffusers.utils import export_to_video
    export_to_video(out[0], "a.mp4")
STATE["pipe"] = None
''',
                "run_code": 'RESULT = {"ok": bool(STATE["pipe"])}\n',
                "ui_schema": {
                    "inputs": [
                        {"name": "prompt", "label": "Prompt", "type": "textarea", "target": "prompt"},
                        {"name": "first_frame", "label": "First Frame", "type": "file", "target": "files"},
                    ],
                    "hud": [],
                    "output_type": "video",
                },
            }
        )
        rep = notebooks.static_preflight_check(nb)
        warn_codes = {w["code"] for w in rep["warnings"]}
        self.assertIn("silent_core_input_drop", warn_codes)
        self.assertIn("unbatched_video_encode", warn_codes)
        self.assertIn("unused_file_input", warn_codes)

        # 2. inspect_github_file supports file search and line slicing and rejects traversal
        class FakeResp:
            def __init__(self, status_code, body_bytes):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self._body = body_bytes

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def iter_content(self, chunk_size):
                yield self._body

            def json(self):
                return json.loads(self._body.decode("utf-8"))

        sample_src = b"line1\nclass LTX2ImageToVideoPipeline:\n    def __call__(self, image=None):\n        pass\nline5\n"
        with mock.patch("requests.Session.get", return_value=FakeResp(200, sample_src)):
            found = hub.inspect_github_file(
                "huggingface/diffusers",
                "src/diffusers/pipelines/ltx2/pipeline_ltx2_image2video.py",
                ref="v0.43.0",
                search="def __call__",
            )
            self.assertEqual(found["kind"], "file_search")
            self.assertEqual(found["match_count"], 1)
            self.assertIn("image=None", found["content"])

            sliced = hub.inspect_github_file(
                "huggingface/diffusers",
                "src/diffusers/pipelines/ltx2/pipeline_ltx2_image2video.py",
                start_line=2,
                end_line=3,
            )
            self.assertEqual(sliced["kind"], "file")
            self.assertIn("L2: class LTX2ImageToVideoPipeline:", sliced["content"])

        with self.assertRaises(hub.HubError):
            hub.inspect_github_file("bad-repo-no-slash", "README.md")
        with self.assertRaises(hub.HubError):
            hub.inspect_github_file("huggingface/diffusers", "../secret")

    def test_pi_configure_validates_context_window_and_max_tokens(self):
        seen_payloads = []

        def fake_bridge(payload, **_kw):
            seen_payloads.append(payload)
            return {"ok": True, "settings": {}, "providers": []}

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            store = notebooks.NotebookStore(root / "notebooks-limits")
            assistant = pi_agent.PiAssistant(store, root / "pi-limits", bridge_runner=fake_bridge)

            assistant.configure({
                "default_provider": "deepseek",
                "default_model": "deepseek-flash",
                "context_window": 256000,
                "max_tokens": 65536,
            })
            self.assertEqual(seen_payloads[-1]["context_window"], 256000)
            self.assertEqual(seen_payloads[-1]["max_tokens"], 65536)

            assistant.configure({"context_window": "", "max_tokens": None})
            self.assertIsNone(seen_payloads[-1]["context_window"])
            self.assertIsNone(seen_payloads[-1]["max_tokens"])

            with self.assertRaises(Problem) as ctx:
                assistant.configure({"context_window": 32000, "max_tokens": 64000})
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.code, "invalid_pi_config")

            with self.assertRaises(Problem) as ctx2:
                assistant.configure({"context_window": 100})
            self.assertEqual(ctx2.exception.status, 400)
            self.assertEqual(ctx2.exception.code, "invalid_pi_config")

    def test_build_run_payload_forwards_extra_preview_values_into_parameters(self):
        with tempfile.TemporaryDirectory() as td:
            store = notebooks.NotebookStore(Path(td) / "nbs")
            nb = store.create({
                "title": "Gallery",
                "model": "org/qwen",
                "runner": "custom",
                "run_code": "RESULT = {'job': JOB_ID, 'params': PARAMETERS}",
                "ui_schema": {
                    "inputs": [{"name": "reference", "label": "Ref", "type": "image", "target": "files"}],
                    "hud": [],
                    "output_type": "mixed",
                    "preview_html": "<script>window.onColabRender=()=>{}</script>",
                    "hide_default_output": True,
                },
            })
            self.assertTrue(nb["ui_schema"].get("hide_default_output"))
            preflight = notebooks.static_preflight_check(nb)
            self.assertTrue(preflight["ok"], preflight)
            with self.assertRaises(Problem) as bad_ctx:
                store.update(nb["id"], {"ui_schema": {**nb["ui_schema"], "hide_default_output": "yes"}})
            self.assertEqual(bad_ctx.exception.status, 400)
            payload = store.build_run_payload(
                nb,
                {
                    "values": {
                        "mode": "portrait",
                        "action": "generate",
                        "prompt": "换一身泳衣",
                        "quality": "fast",
                        "spec": {"accelerator": "H100"},  # reserved key must be ignored
                    }
                },
            )
            self.assertEqual(payload["parameters"]["mode"], "portrait")
            self.assertEqual(payload["parameters"]["action"], "generate")
            self.assertEqual(payload["parameters"]["quality"], "fast")
            self.assertEqual(payload["prompt"], "换一身泳衣")
            self.assertNotIn("spec", payload["parameters"])

    def test_concurrent_pi_sessions_are_isolated_for_chat_activity_steer_and_abort(self):
        import threading

        nb_h3 = self.store.create({"title": "H3 Turbo"})
        nb_other = self.store.create({"title": "Other Task"})
        started = {nb_h3["id"]: threading.Event(), nb_other["id"]: threading.Event()}
        releases = {nb_h3["id"]: threading.Event(), nb_other["id"]: threading.Event()}
        controls = {nb_h3["id"]: [], nb_other["id"]: []}

        def concurrent_bridge(payload, timeout=None, on_event=None, control_hook=None):
            sid = payload["session_id"]

            def _send(obj):
                controls[sid].append(obj)
                if obj.get("cmd") == "abort":
                    releases[sid].set()
                return True

            if control_hook is not None:
                control_hook(_send)
            if on_event is not None:
                on_event({"type": "status", "text": f"running {sid}"})
                on_event({"type": "delta", "text": f"partial-{sid}"})
            started[sid].set()
            try:
                releases[sid].wait(timeout=5.0)
                return {"ok": True, "text": f"done-{sid}", "tool_calls": []}
            finally:
                if control_hook is not None:
                    control_hook(None)

        pi = pi_agent.PiAssistant(
            self.store,
            Path(self._tmp.name) / "pi-concurrent",
            bridge_runner=concurrent_bridge,
        )
        results = {}

        t_h3 = threading.Thread(
            target=lambda: results.__setitem__("h3", pi.chat(nb_h3["id"], "Fix H3 video")),
            daemon=True,
        )
        t_h3.start()
        self.assertTrue(started[nb_h3["id"]].wait(timeout=2.0))

        # Aborting an idle Notebook or global session must NEVER abort running H3
        self.assertEqual(pi.abort(notebook_id=nb_other["id"])["aborted"], False)
        self.assertEqual(pi.abort(notebook_id=None)["aborted"], False)
        self.assertEqual(controls[nb_h3["id"]], [], "H3 must not receive abort from another session")

        # Duplicate concurrent chat on the SAME Notebook is rejected cleanly
        with self.assertRaises(Problem) as dup_ctx:
            pi.chat(nb_h3["id"], "Duplicate on H3")
        self.assertEqual(dup_ctx.exception.status, 409)
        self.assertEqual(dup_ctx.exception.code, "pi_session_busy")

        # Another Notebook runs concurrently in parallel without blocking!
        t_other = threading.Thread(
            target=lambda: results.__setitem__("other", pi.chat(nb_other["id"], "Build Qwen panel")),
            daemon=True,
        )
        t_other.start()
        self.assertTrue(started[nb_other["id"]].wait(timeout=2.0))

        act_all = pi.get_activity()
        self.assertEqual(set(act_all["running_sessions"]), {nb_h3["id"], nb_other["id"]})
        self.assertEqual(pi.get_activity(notebook_id=nb_h3["id"])["partial_text"], f"partial-{nb_h3['id']}")
        self.assertEqual(pi.get_activity(notebook_id=nb_other["id"])["partial_text"], f"partial-{nb_other['id']}")

        # Steering nb_other only delivers to nb_other
        pi.steer("Use dark theme", notebook_id=nb_other["id"])
        self.assertEqual([c["cmd"] for c in controls[nb_other["id"]]], ["steer"])
        self.assertEqual(controls[nb_h3["id"]], [])

        # Aborting nb_other ONLY stops nb_other while H3 stays alive
        ab_other = pi.abort(notebook_id=nb_other["id"])
        self.assertTrue(ab_other["aborted"])
        t_other.join(timeout=3.0)
        self.assertFalse(t_other.is_alive())
        self.assertTrue(t_h3.is_alive(), "aborting nb_other must leave nb_h3 running")
        self.assertEqual(controls[nb_h3["id"]], [])
        self.assertEqual(pi.get_activity()["running_sessions"], [nb_h3["id"]])

        # Now let H3 finish cleanly
        releases[nb_h3["id"]].set()
        t_h3.join(timeout=3.0)
        self.assertFalse(t_h3.is_alive())
        self.assertEqual(pi.get_activity()["running_sessions"], [])
        h3_users = [m["content"] for m in results["h3"]["chat_history"] if m["role"] == "user"]
        other_users = [m["content"] for m in results["other"]["chat_history"] if m["role"] == "user"]
        self.assertEqual(h3_users, ["Fix H3 video"])
        self.assertEqual(other_users, ["Build Qwen panel", "Use dark theme"])


if __name__ == "__main__":
    unittest.main()
