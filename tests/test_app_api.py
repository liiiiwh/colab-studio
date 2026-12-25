"""End-to-end loopback HTTP integration tests for app.py."""
import base64
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app
from colab_backend import Login, Problem
import jobs
from tests.test_jobs import FakeBackend, FakeExecutor, FakeHub


class AppHttpIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spec = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
        self.fake_backend = FakeBackend(self.spec)
        self.fake_hub = FakeHub()
        self.fake_executor = FakeExecutor()
        self.job_queue = jobs.Jobs(
            Path(self.tmp.name),
            backend=self.fake_backend,
            hub_client=self.fake_hub,
            executor=self.fake_executor,
            reaper_interval=0.2,
            desktop_notifier=lambda *args: None,
        )
        self.addCleanup(self.job_queue.shutdown)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), app.Handler)
        self.server.key = "k" * 40
        self.server.login = Login()
        self.server.jobs = self.job_queue
        self.server.tokens = {}
        self.server.tokens_lock = threading.Lock()
        self.server.next_open = 0
        self.server.data_dir = Path(self.tmp.name)
        self.server.backend = self.fake_backend
        self.server.hub = self.fake_hub
        self.port = self.server.server_port
        self.base = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.addCleanup(self._stop_server)
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _stop_server(self):
        self.server.shutdown()
        self.server.server_close()

    def _req(self, path, method="GET", body=None, headers=None):
        hdrs = dict(headers or {})
        data = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(self.base + path, data=data, method=method, headers=hdrs)
        try:
            with self.opener.open(req, timeout=5) as resp:
                return resp.status, dict(resp.headers.items()), resp.read()
        except urllib.error.HTTPError as err:
            try:
                return err.code, dict(err.headers.items()), err.read()
            finally:
                err.close()

    def test_health_static_csp_and_same_origin_ui_session_unlock(self):
        status, headers, raw = self._req("/health")
        self.assertEqual(status, 200)
        health = json.loads(raw)
        self.assertIn("sglang", health["runners"])
        self.assertIn("img-src 'self' data: blob:", headers["Content-Security-Policy"])
        self.assertIn("media-src 'self' blob:", headers["Content-Security-Policy"])

        # Cross-origin / missing Sec-Fetch-Site rejected on /api/ui-session
        status, _, _ = self._req("/api/ui-session", method="POST")
        self.assertEqual(status, 403)

        # Same-origin /api/ui-session succeeds and sets HttpOnly SameSite=Strict cookie
        status, headers, raw = self._req(
            "/api/ui-session",
            method="POST",
            headers={"Origin": self.base, "Sec-Fetch-Site": "same-origin"},
        )
        self.assertEqual(status, 200)
        session_tok = json.loads(raw)["session"]
        self.assertTrue(len(session_tok) >= 32)
        self.assertIn("HttpOnly", headers.get("Set-Cookie", ""))
        self.assertIn("SameSite=Strict", headers.get("Set-Cookie", ""))

        # Session token unlocks /api/jobs and /api/runtime
        status, _, raw = self._req("/api/jobs", headers={"Authorization": f"Bearer {session_tok}"})
        self.assertEqual(status, 200)
        status, _, raw = self._req("/api/runtime?live=1", headers={"Authorization": f"Bearer {session_tok}"})
        self.assertEqual(status, 200)
        self.assertIn("live_assignments", json.loads(raw))

    def test_sync_infer_artifact_range_streaming_and_openai_endpoints(self):
        auth_hdr = {"Authorization": f"Bearer {self.server.key}"}
        video_bytes = b"0123456789abcdefMP4VIDEO"
        self.fake_executor.return_artifacts = [
            {"name": "clip.mp4", "mime": "video/mp4", "kind": "video", "base64": base64.b64encode(video_bytes).decode()}
        ]
        # 1. /api/infer synchronous execution
        status, _, raw = self._req(
            "/api/infer",
            method="POST",
            headers=auth_hdr,
            body={
                "model": "Qwen/Qwen3-8B",
                "prompt": "make clip",
                "spec": self.spec,
                "confirm_cu": True,
                "keep_alive_seconds": 300,
                "parameters": {"fps": 16},
            },
        )
        self.assertEqual(status, 200, raw.decode())
        res = json.loads(raw)
        self.assertEqual(res["status"], "succeeded")
        art_url = res["artifacts"][0]["url"]

        # 2. Artifact GET supports cookie auth + HTTP 206 Range request for video seeking
        _, ui_headers, _ = self._req(
            "/api/ui-session",
            method="POST",
            headers={"Origin": self.base, "Sec-Fetch-Site": "same-origin"},
        )
        cookie = ui_headers["Set-Cookie"].split(";", 1)[0]
        status, art_hdrs, chunk = self._req(art_url, headers={"Cookie": cookie, "Range": "bytes=4-9"})
        self.assertEqual(status, 206)
        self.assertEqual(chunk, video_bytes[4:10])
        self.assertEqual(art_hdrs["Content-Type"], "video/mp4")
        self.assertEqual(art_hdrs["Content-Range"], f"bytes 4-9/{len(video_bytes)}")

        # 3. OpenAI /v1/models & /v1/chat/completions reuse the warm runtime transparently
        status, _, raw = self._req("/v1/models", headers=auth_hdr)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(raw)["data"][0]["loaded"])

        status, _, raw = self._req(
            "/v1/chat/completions",
            method="POST",
            headers=auth_hdr,
            body={
                "model": "Qwen/Qwen3-8B",
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": 0.5,
            },
        )
        self.assertEqual(status, 200, raw.decode())
        comp = json.loads(raw)
        self.assertEqual(comp["object"], "chat.completion")
        self.assertEqual(comp["choices"][0]["message"]["content"], "hello world")

        # 4. Update keep-alive to always-on (-1) then release via POST /api/runtime/release
        status, _, raw = self._req(
            "/api/runtime/keep-alive",
            method="POST",
            headers=auth_hdr,
            body={"keep_alive_seconds": -1},
        )
        self.assertEqual(status, 200, raw.decode())
        self.assertTrue(json.loads(raw)["warm"]["always_on"])

        status, _, raw = self._req("/api/runtime/release", method="POST", headers=auth_hdr, body={})
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(raw)["released"])

    def test_unhandled_exception_returns_structured_500_without_leaking_secrets(self):
        auth_hdr = {"Authorization": f"Bearer {self.server.key}"}
        self.fake_hub.resolve_model_target = lambda *a, **kw: (_ for _ in ()).throw(
            RuntimeError("boom hf_SECRETTOKEN123456")
        )
        status, _, raw = self._req(
            "/api/models/check",
            method="POST",
            headers=auth_hdr,
            body={"repo": "Qwen/Qwen3-8B"},
        )
        self.assertEqual(status, 500)
        payload = json.loads(raw)
        self.assertEqual(payload["code"], "internal_error")
        self.assertIn("RuntimeError", payload["detail"])
        self.assertNotIn("hf_SECRETTOKEN123456", payload["detail"])

    def test_redacting_formatter_masks_secrets_in_exception_tracebacks(self):
        formatter = app._RedactingFormatter("%(levelname)s %(message)s")
        try:
            raise RuntimeError("boom hf_TRACEBACKSECRET999 ya29.abc-token")
        except RuntimeError:
            record = app.logging.LogRecord(
                "test", app.logging.ERROR, __file__, 1, "failed %s", ("Bearer topsecret",), sys.exc_info()
            )
        rendered = formatter.format(record)
        self.assertNotIn("hf_TRACEBACKSECRET999", rendered)
        self.assertNotIn("ya29.abc-token", rendered)
        self.assertNotIn("topsecret", rendered)

    def test_login_start_account_static_assets_and_ticket_compatibility(self):
        # Static assets served fresh from web/
        for path, expected_mime in [("/", "text/html"), ("/panel.js", "text/javascript"), ("/style.css", "text/css")]:
            status, hdrs, raw = self._req(path)
            self.assertEqual(status, 200)
            self.assertTrue(hdrs["Content-Type"].startswith(expected_mime))
            self.assertTrue(len(raw) > 20)

        # Backward-compatible browser-ticket -> browser-claim flow
        status, _, raw = self._req(
            "/api/browser-ticket", method="POST", headers={"Authorization": f"Bearer {self.server.key}"}
        )
        self.assertEqual(status, 200)
        ticket = json.loads(raw)["ticket"]
        status, claim_hdrs, raw = self._req(
            "/api/browser-claim", method="POST", headers={"Authorization": f"Bearer {ticket}"}
        )
        self.assertEqual(status, 200)
        ui_tok = json.loads(raw)["session"]
        self.assertIn("panel_session=", claim_hdrs.get("Set-Cookie", ""))
        auth = {"Authorization": f"Bearer {ui_tok}"}

        # Login start works with NO VPN/PF 503 block!
        status, _, raw = self._req("/api/login/start", method="POST", headers=auth)
        self.assertEqual(status, 200, raw.decode())
        login_res = json.loads(raw)
        self.assertTrue(login_res["url"].startswith("https://accounts.google.com/"))
        status, _, _ = self._req("/api/login/cancel", method="POST", headers=auth, body={"attempt": login_res["attempt"]})
        self.assertEqual(status, 200)

        # Account & cleanup endpoints work
        status, _, raw = self._req("/api/account", headers=auth)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(raw)["connected"])
        status, _, raw = self._req("/api/runtime/cleanup", method="POST", headers=auth)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["failed"], [])

    def test_full_stack_app_jobs_kernel_step_runners_with_file_input_and_artifact_output(self):
        import kernel_step
        from tests.test_kernel_step import FakeColabRuntime, _exec_in_namespace

        kernel_ns = {}

        def fake_rt_factory(url, token, kernel_id=None):
            return FakeColabRuntime(url, token, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns))

        # Wire real kernel_step + real runners into a real Jobs instance behind app.Handler!
        with patch.object(kernel_step, "ColabRuntime", side_effect=fake_rt_factory):
            self.job_queue._executor = kernel_step
            auth = {"Authorization": f"Bearer {self.server.key}"}
            input_bytes = b"hello-from-client-file"
            status, _, raw = self._req(
                "/api/infer",
                method="POST",
                headers=auth,
                body={
                    "model": "custom-e2e",
                    "runner": "custom",
                    "spec": self.spec,
                    "confirm_cu": True,
                    "load_parameters": {"alpha": 7},
                    "parameters": {"beta": 42},
                    "files": [
                        {"name": "input.txt", "mime": "text/plain", "base64": base64.b64encode(input_bytes).decode()}
                    ],
                    "custom_load_code": "STATE['alpha'] = LOAD_PARAMETERS['alpha']",
                    "custom_infer_code": (
                        "import os\n"
                        "with open(INPUT_FILES[0]['path'], 'rb') as f: data = f.read().decode()\n"
                        "out_path = os.path.join(ARTIFACT_DIR, 'echo.txt')\n"
                        "with open(out_path, 'wb') as f: f.write((data + ':' + str(STATE['alpha']) + ':' + str(PARAMETERS['beta'])).encode())\n"
                        "add_artifact(out_path, mime='text/plain', name='echo.txt')\n"
                        "RESULT = {'echo': data, 'alpha': STATE['alpha'], 'beta': PARAMETERS['beta']}\n"
                    ),
                },
            )
            self.assertEqual(status, 200, raw.decode())
            res = json.loads(raw)
            self.assertEqual(res["result"]["value"], {"echo": "hello-from-client-file", "alpha": 7, "beta": 42})
            self.assertEqual(len(res["artifacts"]), 1)
            art_url = res["artifacts"][0]["url"]

            status, hdrs, body = self._req(art_url, headers=auth)
            self.assertEqual(status, 200)
            self.assertEqual(hdrs["Content-Type"], "text/plain")
            self.assertEqual(body, b"hello-from-client-file:7:42")

    def test_studio_notebooks_pi_sdk_chat_run_export_and_drive_sync_routes(self):
        import drive_state
        import notebooks
        import pi_agent
        from tests.test_drive_state import FakeDriveSession

        fake_drive = FakeDriveSession()
        self.fake_backend.credentials = lambda: SimpleNamespace(
            get=fake_drive.get,
            post=fake_drive.post,
            patch=fake_drive.patch,
            delete=fake_drive.delete,
            request=lambda method, url, **kw: getattr(fake_drive, method.lower())(url, **kw),
            close=lambda: None,
        )
        self.fake_hub.fetch_repo_docs = lambda target, revision=None: {
            "repo": "lightx2v/Minimax-H3-Turbo-Fusion",
            "readme": "Use fusion_lora.safetensors on H100.",
            "siblings": ["fusion_lora.safetensors"],
        }

        bridge_calls = []

        def fake_bridge(payload, timeout=30.0):
            bridge_calls.append(payload)
            cmd = payload["cmd"]
            if cmd == "status":
                return {
                    "ok": True,
                    "available": True,
                    "sdk_version": "1.8.0",
                    "default_provider": "openai",
                    "default_model": "gpt-4o",
                    "thinking_level": "medium",
                    "configured_providers": ["openai"],
                    "providers_count": 43,
                }
            if cmd in ("catalog", "configure"):
                if cmd == "configure":
                    (Path(payload["agent_dir"]) / "settings.json").write_text(
                        json.dumps({"defaultProvider": payload.get("default_provider", "openai")})
                    )
                return {
                    "ok": True,
                    "sdk_version": "1.8.0",
                    "settings": {"defaultProvider": "openai", "defaultModel": "gpt-4o", "defaultThinkingLevel": "low"},
                    "thinking_levels": ["off", "low", "medium", "high"],
                    "apis": ["openai-completions"],
                    "configured_providers": ["openai"],
                    "providers": [{"id": "openai", "name": "OpenAI", "configured": True, "models": [{"id": "gpt-4o", "name": "GPT-4o"}]}],
                    "custom_providers": {},
                }
            if cmd == "chat":
                sess_path = Path(payload["agent_dir"]) / "sessions" / f"{payload['session_id']}.jsonl"
                sess_path.parent.mkdir(parents=True, exist_ok=True)
                sess_path.write_text('{"type":"session"}\n')
                recipe = {
                    "title": "Minimax H3 Fusion",
                    "kind": "inference",
                    "runner": "custom",
                    "recommended_gpu": "H100",
                    "load_code": "STATE['ready'] = True",
                    "run_code": "RESULT = 'ok:' + str(PAYLOAD.get('prompt', ''))",
                    "ui_schema": {
                        "inputs": [{"name": "prompt", "label": "提示词", "type": "textarea", "target": "prompt", "required": True}],
                        "hud": [{"key": "step", "label": "步数", "unit": ""}],
                        "output_type": "text",
                        "notes": "",
                    },
                }
                return {
                    "ok": True,
                    "text": "已适配完成。\n```notebook-json\n" + json.dumps(recipe, ensure_ascii=False) + "\n```",
                    "provider": "openai",
                    "model": "gpt-4o",
                    "session_file": str(sess_path),
                }
            if cmd == "reset-session":
                return {"ok": True, "reset": True}
            return {"ok": False, "code": "unknown", "error": "unknown"}

        nb_dir = Path(self.tmp.name) / "notebooks"
        pi_dir = Path(self.tmp.name) / "pi-agent"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(
            self.server.notebooks,
            pi_dir,
            doc_fetcher=self.fake_hub.fetch_repo_docs,
            bridge_runner=fake_bridge,
        )
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)

        auth = {"Authorization": f"Bearer {self.server.key}"}

        # 1. Settings & Pi config persist to Drive
        st, _, raw = self._req("/api/settings", method="PUT", headers=auth, body={"default_gpu": "H100", "keep_alive_seconds": -1})
        self.assertEqual(st, 200, raw.decode())
        self.assertTrue(json.loads(raw)["drive_sync"]["ok"])

        st, _, raw = self._req("/api/pi/status", headers=auth)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["sdk_version"], "1.8.0")

        st, _, raw = self._req("/api/pi/activity", headers=auth)
        self.assertEqual(st, 200)
        self.assertIn("events", json.loads(raw))

        st, _, raw = self._req("/api/pi/catalog", headers=auth)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["providers"][0]["id"], "openai")

        st, _, raw = self._req(
            "/api/pi/config",
            method="PUT",
            headers=auth,
            body={"default_provider": "openai", "default_model": "gpt-4o", "default_thinking_level": "low"},
        )
        self.assertEqual(st, 200, raw.decode())
        self.assertTrue(json.loads(raw)["drive_sync"]["ok"])

        # 2. Auto-adapt creates Notebook via Pi + pushes to Drive; 2nd request for same model hits cache!
        st, _, raw = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={"model": "https://huggingface.co/lightx2v/Minimax-H3-Turbo-Fusion", "auto_adapt": True},
        )
        self.assertEqual(st, 201, raw.decode())
        created = json.loads(raw)
        self.assertFalse(created["cached"])
        nb_id = created["notebook"]["id"]
        self.assertEqual(created["notebook"]["title"], "Minimax H3 Fusion")
        self.assertTrue(created["drive_sync"]["ok"])

        st, _, raw = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={"model": "lightx2v/Minimax-H3-Turbo-Fusion", "auto_adapt": True},
        )
        self.assertEqual(st, 200, raw.decode())
        reused = json.loads(raw)
        self.assertTrue(reused["cached"])
        self.assertEqual(reused["notebook"]["id"], nb_id)

        # 3. Direct PUT edit + .ipynb export with session cookie
        st, _, raw = self._req(f"/api/notebooks/{nb_id}", method="PUT", headers=auth, body={"title": "H3 视频推理"})
        self.assertEqual(st, 200, raw.decode())
        self.assertEqual(json.loads(raw)["notebook"]["title"], "H3 视频推理")

        _, ui_hdrs, _ = self._req(
            "/api/ui-session",
            method="POST",
            headers={"Origin": self.base, "Sec-Fetch-Site": "same-origin"},
        )
        cookie = ui_hdrs["Set-Cookie"].split(";", 1)[0]
        st, hdrs, raw = self._req(f"/api/notebooks/{nb_id}/export.ipynb", headers={"Cookie": cookie})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["nbformat"], 4)

        # 4. Start service decoupled from inputs (POST /api/notebooks/{id}/start requires zero prompt!)
        st, _, raw = self._req(
            f"/api/notebooks/{nb_id}/start",
            method="POST",
            headers=auth,
            body={"spec": self.spec, "keep_alive_seconds": 1800, "use_drive_cache": False},
        )
        self.assertEqual(st, 200, raw.decode())
        start_res = json.loads(raw)
        self.assertEqual(start_res["status"], "succeeded")
        self.assertTrue(start_res["result"]["ready"])

        # 4b. External business API call omits GPU/Drive/keep-alive and automatically reuses the warm L4 runtime!
        st, _, raw = self._req(
            f"/api/notebooks/{nb_id}/run",
            method="POST",
            headers=auth,
            body={"values": {"prompt": "一只猫"}},
        )
        self.assertEqual(st, 200, raw.decode())
        run_res = json.loads(raw)
        self.assertEqual(run_res["status"], "succeeded")
        self.assertTrue(run_res["stages"]["allocate"]["reused"])
        st, _, job_raw = self._req(f"/api/jobs/{run_res['job_id']}", headers=auth)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(job_raw)["spec"], self.spec)

        # Clean up warm runtime so subsequent assertions see clean state
        st, _, raw = self._req("/api/runtime/release", method="POST", headers=auth, body={})
        self.assertEqual(st, 200, raw.decode())

        # 5. Multi-turn chat + reset + Drive pull + delete
        st, _, raw = self._req(
            f"/api/notebooks/{nb_id}/chat",
            method="POST",
            headers=auth,
            body={"message": "再加一个随机种子控件", "job_id": run_res["job_id"]},
        )
        self.assertEqual(st, 200, raw.decode())
        self.assertTrue(json.loads(raw)["updated"])

        st, _, raw = self._req(f"/api/notebooks/{nb_id}/chat/reset", method="POST", headers=auth, body={})
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["notebook"]["chat_history"], [])

        st, _, raw = self._req("/api/drive/pull", method="POST", headers=auth, body={})
        self.assertEqual(st, 200, raw.decode())
        self.assertTrue(json.loads(raw)["ok"])

        st, _, raw = self._req(f"/api/notebooks/{nb_id}", method="DELETE", headers=auth)
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw)["deleted"])

        # 6. Model search/docs + global Pi chat (/api/pi/chat) with studio_api passed through
        self.fake_hub.search_models = lambda q, **kw: [{"repo": "MiniMaxAI/MiniMax-H3", "downloads": 99999, "likes": 500}]
        st, _, raw = self._req("/api/models/search", method="POST", headers=auth, body={"query": "Minimax H3"})
        self.assertEqual(st, 200, raw.decode())
        self.assertEqual(json.loads(raw)["models"][0]["repo"], "MiniMaxAI/MiniMax-H3")

        st, _, raw = self._req("/api/models/docs", method="POST", headers=auth, body={"repo": "lightx2v/Minimax-H3-Turbo-Fusion"})
        self.assertEqual(st, 200, raw.decode())
        self.assertIn("fusion_lora.safetensors", json.loads(raw)["siblings"])

        st, _, raw = self._req(
            "/api/pi/chat",
            method="POST",
            headers=auth,
            body={"message": "帮我找一个效率最高的开源 H3 视频模型并建一个推理 Notebook"},
        )
        self.assertEqual(st, 200, raw.decode())
        chat_call = [c for c in bridge_calls if c.get("cmd") == "chat"][-1]
        self.assertEqual(chat_call["session_id"], "studio-global")
        self.assertEqual(chat_call["studio_api"]["base_url"], self.base)
        self.assertEqual(chat_call["studio_api"]["token"], self.server.key)

    def test_pure_business_run_skips_reload_with_load_parameter_defaults_and_allows_empty_body(self):
        import drive_state
        import notebooks
        import pi_agent
        from tests.test_drive_state import FakeDriveSession

        fake_drive = FakeDriveSession()
        self.fake_backend.credentials = lambda: SimpleNamespace(
            get=fake_drive.get,
            post=fake_drive.post,
            patch=fake_drive.patch,
            delete=fake_drive.delete,
            request=lambda method, url, **kw: getattr(fake_drive, method.lower())(url, **kw),
            close=lambda: None,
        )
        nb_dir = Path(self.tmp.name) / "notebooks-biz"
        pi_dir = Path(self.tmp.name) / "pi-agent-biz"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        auth = {"Authorization": f"Bearer {self.server.key}"}

        # Create a custom training/inference notebook whose ui_schema has a target=load_parameters default
        st, _, raw = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "LoRA 微调任务",
                "kind": "finetune",
                "model": "Qwen/Qwen2.5-0.5B-Instruct",
                "runner": "custom",
                "recommended_gpu": "L4",
                "min_vram_gb": 16,
                "load_code": "STATE['ready'] = True\n",
                "run_code": "RESULT = {'ok': True, 'epochs': PARAMETERS.get('epochs')}\n",
                "ui_schema": {
                    "inputs": [
                        {"name": "quant", "label": "精度", "type": "select", "target": "load_parameters", "options": ["bf16", "4bit"], "default": "4bit"},
                        {"name": "epochs", "label": "轮数", "type": "number", "target": "parameters", "default": 2},
                    ],
                    "hud": [{"key": "loss", "label": "Loss", "unit": ""}],
                    "output_type": "json",
                },
            },
        )
        self.assertEqual(st, 201, raw.decode())
        nb_id = json.loads(raw)["notebook"]["id"]

        # 1. Start service via /start (no values needed)
        st, _, raw = self._req(
            f"/api/notebooks/{nb_id}/start",
            method="POST",
            headers=auth,
            body={"spec": self.spec, "keep_alive_seconds": -1, "use_drive_cache": False},
        )
        self.assertEqual(st, 200, raw.decode())
        self.assertEqual(json.loads(raw)["status"], "succeeded")

        # 2. External business call to /run with EMPTY body inherits warm runtime AND skips reload completely!
        load_calls_before = len([c for c in self.fake_executor.phases if c[0] == "load"])
        req = urllib.request.Request(self.base + f"/api/notebooks/{nb_id}/run", data=b"", method="POST", headers=auth)
        with self.opener.open(req, timeout=5) as resp:
            run_res = json.loads(resp.read())
        self.assertEqual(run_res["status"], "succeeded")
        self.assertTrue(run_res["stages"]["allocate"]["reused"])
        self.assertTrue(run_res["stages"]["load"]["reused"])
        load_calls_after = len([c for c in self.fake_executor.phases if c[0] == "load"])
        self.assertEqual(load_calls_after, load_calls_before, "business /run must reuse loaded service without reloading!")

    def test_multi_notebook_http_start_run_keep_alive_and_targeted_release(self):
        import drive_state
        import notebooks
        import pi_agent
        from tests.test_drive_state import FakeDriveSession

        spec_l4 = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
        spec_h100 = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}
        self.fake_backend.specs = [spec_l4, spec_h100]
        fake_drive = FakeDriveSession()
        self.fake_backend.credentials = lambda: SimpleNamespace(
            get=fake_drive.get,
            post=fake_drive.post,
            patch=fake_drive.patch,
            delete=fake_drive.delete,
            request=lambda method, url, **kw: getattr(fake_drive, method.lower())(url, **kw),
            close=lambda: None,
        )
        nb_dir = Path(self.tmp.name) / "notebooks-multi"
        pi_dir = Path(self.tmp.name) / "pi-agent-multi"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        auth = {"Authorization": f"Bearer {self.server.key}"}

        st1, _, r1 = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={"title": "模型 A", "model": "org/a", "runner": "custom", "recommended_gpu": "L4", "load_code": "STATE['a']=1", "run_code": "RESULT='a'"},
        )
        st2, _, r2 = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={"title": "模型 B", "model": "org/b", "runner": "custom", "recommended_gpu": "H100", "load_code": "STATE['b']=1", "run_code": "RESULT='b'"},
        )
        self.assertEqual(st1, 201, r1.decode())
        self.assertEqual(st2, 201, r2.decode())
        nb1 = json.loads(r1)["notebook"]["id"]
        nb2 = json.loads(r2)["notebook"]["id"]

        # Start both services on different GPUs
        s1, _, b1 = self._req(f"/api/notebooks/{nb1}/start", method="POST", headers=auth, body={"spec": spec_l4, "use_drive_cache": False})
        s2, _, b2 = self._req(f"/api/notebooks/{nb2}/start", method="POST", headers=auth, body={"spec": spec_h100, "use_drive_cache": False})
        self.assertEqual(s1, 200, b1.decode())
        self.assertEqual(s2, 200, b2.decode())

        st, _, rt_raw = self._req("/api/runtime", headers=auth)
        self.assertEqual(st, 200)
        rts = json.loads(rt_raw)["runtimes"]
        self.assertEqual(len(rts), 2)

        # Pure business /run on each Notebook reuses its own GPU with ZERO reload
        st, _, run1 = self._req(f"/api/notebooks/{nb1}/run", method="POST", headers=auth, body={"prompt": "go a"})
        self.assertEqual(st, 200, run1.decode())
        self.assertTrue(json.loads(run1)["stages"]["load"]["reused"])
        st, _, run2 = self._req(f"/api/notebooks/{nb2}/run", method="POST", headers=auth, body={"prompt": "go b"})
        self.assertEqual(st, 200, run2.decode())
        self.assertTrue(json.loads(run2)["stages"]["load"]["reused"])

        # Release ONLY nb1 via POST /api/runtime/release {notebook_id} -> nb2 stays online
        st, _, rel_raw = self._req("/api/runtime/release", method="POST", headers=auth, body={"notebook_id": nb1})
        self.assertEqual(st, 200, rel_raw.decode())
        self.assertTrue(json.loads(rel_raw)["released"])
        st, _, rt_after = self._req("/api/runtime", headers=auth)
        rts_after = json.loads(rt_after)["runtimes"]
        self.assertEqual(len(rts_after), 1)
        self.assertEqual(rts_after[0]["notebook_id"], nb2)

    def test_preview_sandbox_csp_isolation_and_pi_attachments_api(self):
        import base64
        import notebooks
        import pi_agent

        st, hdrs, raw = self._req("/preview-sandbox")
        self.assertEqual(st, 200)
        csp = hdrs.get("Content-Security-Policy", "")
        self.assertIn("frame-ancestors 'self'", csp)
        self.assertIn("connect-src data: blob: https:", csp)
        self.assertNotIn("http://", csp)
        self.assertIn(b"colab-preview:ready", raw)

        st_idx, hdrs_idx, _ = self._req("/")
        self.assertEqual(st_idx, 200)
        self.assertIn("frame-src 'self'", hdrs_idx.get("Content-Security-Policy", ""))

        # Verify POST /api/pi/chat forwards attachments
        auth = {"Authorization": f"Bearer {self.server.key}"}
        captured = []
        nb_dir = Path(self.tmp.name) / "notebooks-att"
        pi_dir = Path(self.tmp.name) / "pi-att"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(
            self.server.notebooks,
            pi_dir,
            bridge_runner=lambda payload, timeout=180.0, on_event=None: (
                captured.append(payload) or {"ok": True, "text": "Got image", "tool_calls": []}
            ),
        )
        png_b64 = base64.b64encode(b"\x89PNG\r\n\x1a\nDEMO").decode("ascii")
        st_chat, _, chat_raw = self._req(
            "/api/pi/chat",
            method="POST",
            headers=auth,
            body={"message": "", "attachments": [{"name": "ui.png", "mime": "image/png", "base64": png_b64}]},
        )
        self.assertEqual(st_chat, 200, chat_raw.decode())
        self.assertEqual(len(captured), 1)
        self.assertEqual(len(captured[0]["images"]), 1)

    def test_preflight_verify_and_model_inspect_endpoints(self):
        import drive_state
        import notebooks
        import pi_agent

        nb_dir = Path(self.tmp.name) / "notebooks-ver"
        pi_dir = Path(self.tmp.name) / "pi-ver"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        self.server.drive_state.sync_best_effort = lambda backend, fn: {"ok": True, "skipped": True}
        auth = {"Authorization": f"Bearer {self.server.key}"}
        self.fake_hub.inspect_repo_file = lambda repo, path, revision=None, key_prefix=None, limit=80: {
            "kind": "safetensors_header",
            "repo": repo,
            "path": path,
            "total_tensors": 10,
        }
        self.fake_hub.compare_weight_keys = lambda *a, **kw: {
            "ok": True,
            "expected_count": 10,
            "matched_count": 10,
            "missing_count": 0,
        }
        self.fake_hub.check_pypi_package = lambda spec: {
            "spec": spec,
            "name": spec,
            "exists": True,
            "latest_version": "1.0.0",
            "specifier": "",
            "satisfiable": True,
            "error": None,
        }
        self.fake_hub.check_repo_access = lambda repo: {
            "repo": repo,
            "reachable": True,
            "gated": False,
            "private": False,
            "auth_ok": True,
            "siblings": [],
            "model_index": None,
            "error": None,
        }

        st, _, raw = self._req(
            "/api/models/file",
            method="POST",
            headers=auth,
            body={"repo": "org/m", "path": "model.safetensors"},
        )
        self.assertEqual(st, 200, raw.decode())
        self.assertEqual(json.loads(raw)["kind"], "safetensors_header")

        st, _, raw = self._req(
            "/api/models/compare-weights",
            method="POST",
            headers=auth,
            body={
                "source_repo": "org/a",
                "source_path": "a.safetensors",
                "target_repo": "org/b",
                "target_path": "b.safetensors.index.json",
            },
        )
        self.assertEqual(st, 200, raw.decode())
        self.assertTrue(json.loads(raw)["ok"])

        st, _, created = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "Verify Test",
                "runner": "custom",
                "load_code": 'STATE["m"] = 1\n',
                "run_code": 'RESULT = STATE["missing_key"]\n',
            },
        )
        self.assertEqual(st, 201, created.decode())
        created_data = json.loads(created)
        self.assertIn("preflight", created_data)
        self.assertFalse(created_data["preflight"]["ok"])
        nb_id = created_data["notebook"]["id"]

        st, _, ver = self._req(
            f"/api/notebooks/{nb_id}/verify",
            method="POST",
            headers=auth,
            body={"check_network": True},
        )
        self.assertEqual(st, 200, ver.decode())
        ver_data = json.loads(ver)
        self.assertFalse(ver_data["ok"])
        self.assertIn("missing_state_key", {e["code"] for e in ver_data["errors"]})

        # Fix the key and verify via PUT preflight + POST /verify
        st, _, updated = self._req(
            f"/api/notebooks/{nb_id}",
            method="PUT",
            headers=auth,
            body={"run_code": 'RESULT = STATE["m"]\n'},
        )
        self.assertEqual(st, 200, updated.decode())
        self.assertTrue(json.loads(updated)["preflight"]["ok"])

        st, _, ver2 = self._req(f"/api/notebooks/{nb_id}/verify", method="POST", headers=auth)
        self.assertEqual(st, 200, ver2.decode())
        self.assertTrue(json.loads(ver2)["ok"])

    def test_notebook_start_reuse_endpoint_enforces_vram_and_transfers_gpu(self):
        import drive_state
        import notebooks
        import pi_agent

        nb_dir = Path(self.tmp.name) / "notebooks-reuse"
        pi_dir = Path(self.tmp.name) / "pi-reuse"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        self.server.drive_state.sync_best_effort = lambda backend, fn: {"ok": True, "skipped": True}
        auth = {"Authorization": f"Bearer {self.server.key}"}

        # Create Notebook A (L4, 24GB) and start it
        st, _, raw_a = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "Small NB",
                "model": "org/small",
                "runner": "custom",
                "recommended_gpu": "L4",
                "min_vram_gb": 16,
                "load_code": "STATE['x'] = 1\n",
                "run_code": "RESULT = STATE['x']\n",
            },
        )
        self.assertEqual(st, 201, raw_a.decode())
        nb_a = json.loads(raw_a)["notebook"]["id"]
        st, _, start_a = self._req(
            f"/api/notebooks/{nb_a}/start",
            method="POST",
            headers=auth,
            body={"spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}, "keep_alive_seconds": -1},
        )
        self.assertEqual(st, 200, start_a.decode())
        st_rt0, _, rt_raw0 = self._req("/api/runtime", headers=auth)
        self.assertEqual(st_rt0, 200)
        ep_l4 = json.loads(rt_raw0)["runtimes"][0]["endpoint"]

        # Create Notebook B requiring 40GB VRAM -> attempting to reuse L4 (24GB) MUST be rejected!
        st, _, raw_b = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "Big NB",
                "model": "org/big",
                "runner": "custom",
                "recommended_gpu": "AUTO",
                "min_vram_gb": 40,
                "load_code": "STATE['x'] = 2\n",
                "run_code": "RESULT = STATE['x']\n",
            },
        )
        self.assertEqual(st, 201, raw_b.decode())
        nb_b = json.loads(raw_b)["notebook"]["id"]
        st_vram, _, err_vram = self._req(
            f"/api/notebooks/{nb_b}/start",
            method="POST",
            headers=auth,
            body={"reuse_endpoint": ep_l4},
        )
        self.assertEqual(st_vram, 400, err_vram.decode())
        self.assertEqual(json.loads(err_vram).get("code"), "insufficient_vram")

        # Create Notebook C requiring 24GB VRAM -> reusing L4 (24GB) succeeds and takes over ep_l4!
        st, _, raw_c = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "Fit NB",
                "model": "org/fit",
                "runner": "custom",
                "recommended_gpu": "L4",
                "min_vram_gb": 24,
                "load_code": "STATE['x'] = 3\n",
                "run_code": "RESULT = STATE['x']\n",
            },
        )
        self.assertEqual(st, 201, raw_c.decode())
        nb_c = json.loads(raw_c)["notebook"]["id"]
        st_ok, _, res_c = self._req(
            f"/api/notebooks/{nb_c}/start",
            method="POST",
            headers=auth,
            body={"reuse_endpoint": ep_l4, "keep_alive_seconds": -1},
        )
        self.assertEqual(st_ok, 200, res_c.decode())
        job_c = json.loads(res_c)
        self.assertTrue(job_c["stages"]["allocate"]["taken_over"])

        st_rt, _, rt_raw = self._req("/api/runtime", headers=auth)
        rts = json.loads(rt_raw)["runtimes"]
        self.assertEqual(len(rts), 1)
        self.assertEqual(rts[0]["endpoint"], ep_l4)
        self.assertEqual(rts[0]["notebook_id"], nb_c)

        # Verify POST /api/github/inspect and POST /api/runtime/probe endpoints
        self.fake_hub.inspect_github_file = lambda repo, path="", **kw: {
            "kind": "file",
            "repo": repo,
            "path": path,
            "content": "class Demo: pass",
        }
        st_gh, _, gh_raw = self._req(
            "/api/github/inspect",
            method="POST",
            headers=auth,
            body={"repo": "huggingface/diffusers", "path": "README.md"},
        )
        self.assertEqual(st_gh, 200, gh_raw.decode())
        self.assertEqual(json.loads(gh_raw)["repo"], "huggingface/diffusers")

        self.server.jobs._get_executor().probe_kernel = lambda conn, code, **kw: (
            kw.get("kernel_id"),
            {"ok": True, "stdout": "probed\n", "stderr": "", "error": None, "traceback": None},
        )
        st_pr, _, pr_raw = self._req(
            "/api/runtime/probe",
            method="POST",
            headers=auth,
            body={"notebook_id": nb_c, "code": "print('ok')"},
        )
        self.assertEqual(st_pr, 200, pr_raw.decode())
        self.assertEqual(json.loads(pr_raw)["stdout"], "probed\n")

        # Verify pi_auto_gpu_test & pi_auto_diagnose settings persist and default auto_gpu_test on /api/notebooks/<id>/chat
        st_set0, _, set0 = self._req("/api/settings", headers=auth)
        self.assertEqual(st_set0, 200)
        parsed_set0 = json.loads(set0)
        self.assertTrue(parsed_set0["pi_auto_gpu_test"])
        self.assertTrue(parsed_set0["pi_auto_diagnose"])

        st_set1, _, set1 = self._req(
            "/api/settings",
            method="PUT",
            headers=auth,
            body={"pi_auto_gpu_test": False, "pi_auto_diagnose": False},
        )
        self.assertEqual(st_set1, 200)
        parsed_set1 = json.loads(set1)["settings"]
        self.assertFalse(parsed_set1["pi_auto_gpu_test"])
        self.assertFalse(parsed_set1["pi_auto_diagnose"])

        seen_chat_flags = []
        orig_chat = self.server.pi.chat

        def fake_chat(nb_id, msg, **kw):
            seen_chat_flags.append(kw.get("auto_gpu_test"))
            return {"notebook": self.server.notebooks.get(nb_id), "assistant_message": "ok", "updated": False}

        self.server.pi.chat = fake_chat
        try:
            st_c1, _, _ = self._req(
                f"/api/notebooks/{nb_c}/chat",
                method="POST",
                headers=auth,
                body={"message": "check"},
            )
            self.assertEqual(st_c1, 200)
            st_c2, _, _ = self._req(
                f"/api/notebooks/{nb_c}/chat",
                method="POST",
                headers=auth,
                body={"message": "test", "auto_gpu_test": True},
            )
            self.assertEqual(st_c2, 200)
            self.assertEqual(seen_chat_flags, [False, True])
        finally:
            self.server.pi.chat = orig_chat

        # Verify POST /api/pi/steer and POST /api/pi/abort routes
        steer_seen = []
        abort_seen = []
        orig_steer = self.server.pi.steer
        orig_abort = self.server.pi.abort
        self.server.pi.steer = lambda msg, **kw: (steer_seen.append((msg, kw)), {"ok": True, "queued": True, "mode": kw.get("mode", "steer")})[1]
        self.server.pi.abort = lambda **kw: (abort_seen.append(kw), {"ok": True, "aborted": True})[1]
        try:
            st_st, _, st_raw = self._req(
                "/api/pi/steer",
                method="POST",
                headers=auth,
                body={"message": "use 480p", "notebook_id": nb_c, "mode": "steer"},
            )
            self.assertEqual(st_st, 200, st_raw.decode())
            self.assertEqual(steer_seen[0][0], "use 480p")
            self.assertEqual(steer_seen[0][1]["notebook_id"], nb_c)

            st_ab, _, ab_raw = self._req(
                "/api/pi/abort",
                method="POST",
                headers=auth,
                body={"notebook_id": nb_c},
            )
            self.assertEqual(st_ab, 200, ab_raw.decode())
            self.assertEqual(abort_seen[0]["notebook_id"], nb_c)
        finally:
            self.server.pi.steer = orig_steer
            self.server.pi.abort = orig_abort

        # Verify prompt-based Auto-Adapt includes draft nb_id AND cleans up orphan empty draft if Pi creates a second NB
        seen_adapt_msgs = []
        orig_chat2 = self.server.pi.chat

        def fake_chat_create_dup(nb_id, msg, **kw):
            seen_adapt_msgs.append((nb_id, msg))
            real_nb = self.server.notebooks.create({
                "title": "Real Model",
                "model": "org/real",
                "runner": "custom",
                "load_code": "STATE['ok'] = 1\n",
                "run_code": "RESULT = 'ok'\n",
            })
            return {
                "notebook": self.server.notebooks.get(nb_id),
                "active_notebook_id": real_nb["id"],
                "created_notebook_ids": [real_nb["id"]],
                "updated": True,
                "assistant_message": "Created real notebook.",
            }

        self.server.pi.chat = fake_chat_create_dup
        try:
            st_ad, _, ad_raw = self._req(
                "/api/notebooks",
                method="POST",
                headers=auth,
                body={"prompt": "Deploy org/real", "auto_adapt": True},
            )
            self.assertEqual(st_ad, 201, ad_raw.decode())
            ad_data = json.loads(ad_raw)
            draft_id, adapt_msg = seen_adapt_msgs[0]
            self.assertIn(draft_id, adapt_msg)
            self.assertEqual(ad_data["notebook"]["title"], "Real Model")
            all_ids = [n["id"] for n in ad_data["notebooks"]]
            self.assertNotIn(draft_id, all_ids, "empty orphan draft must be deleted automatically")
        finally:
            self.server.pi.chat = orig_chat2

    def test_delete_single_job_and_clear_run_history_http_endpoints(self):
        from tests.test_drive_state import FakeDriveSession
        import drive_state

        fake_drive = FakeDriveSession()
        self.fake_backend.credentials = lambda: SimpleNamespace(
            get=fake_drive.get,
            post=fake_drive.post,
            patch=fake_drive.patch,
            delete=fake_drive.delete,
            close=lambda: None,
        )
        auth = {"Authorization": f"Bearer {self.server.key}"}
        # Seed three finished jobs across two notebooks and one active job
        j1 = uuid4().hex
        j2 = uuid4().hex
        j3 = uuid4().hex
        j_run = uuid4().hex
        with self.job_queue.changed:
            for jid, nb_id, status in (
                (j1, "nb-hist-a", "succeeded"),
                (j2, "nb-hist-a", "failed"),
                (j3, "nb-hist-b", "succeeded"),
                (j_run, "nb-hist-a", "running"),
            ):
                self.job_queue.rows[jid] = {
                    "id": jid,
                    "notebook_id": nb_id,
                    "model": "org/m",
                    "runner": "transformers",
                    "status": status,
                    "phase": "return" if status == "succeeded" else "infer",
                    "resource_state": "assigned" if status == "running" else "released",
                    "logs": [],
                    "stages": {},
                }

        # Seed matching Drive output folders for j1, j2, j3
        mgr = drive_state.DriveStateManager(
            self.server.data_dir,
            self.server.data_dir / "pi-agent",
            self.server.data_dir / "notebooks",
        )
        self.server.drive_state = mgr
        out_fid = mgr._resolve_subdir(fake_drive, "outputs", create=True)
        for jid in (j1, j2, j3):
            mgr._ensure_folder(fake_drive, out_fid, jid, create=True)

        # DELETE /api/jobs/<active> -> 409 job_active
        st_act, _, raw_act = self._req(f"/api/jobs/{j_run}", method="DELETE", headers=auth)
        self.assertEqual(st_act, 409, raw_act.decode())
        self.assertEqual(json.loads(raw_act)["code"], "job_active")

        # DELETE /api/jobs/<finished> -> 200 and also removes Drive outputs/<j1>/
        st_del, _, raw_del = self._req(f"/api/jobs/{j1}", method="DELETE", headers=auth)
        self.assertEqual(st_del, 200, raw_del.decode())
        del_payload = json.loads(raw_del)
        self.assertTrue(del_payload["deleted"])
        self.assertEqual(del_payload["id"], j1)
        self.assertEqual(del_payload["drive_cleanup"]["deleted_job_ids"], [j1])
        self.assertNotIn(j1, self.job_queue.rows)
        rem_after_1 = {c["name"] for c in mgr._drive_list_children(fake_drive, out_fid, mime_type=drive_state.FOLDER_MIME)}
        self.assertEqual(rem_after_1, {j2, j3})

        # Deleting again -> 404 job_not_found
        st_nf, _, raw_nf = self._req(f"/api/jobs/{j1}", method="DELETE", headers=auth)
        self.assertEqual(st_nf, 404, raw_nf.decode())
        self.assertEqual(json.loads(raw_nf)["code"], "job_not_found")

        # DELETE /api/jobs?notebook_id=nb-hist-a -> deletes j2 locally + on Drive, skips j_run, keeps j3
        st_clr, _, raw_clr = self._req("/api/jobs?notebook_id=nb-hist-a", method="DELETE", headers=auth)
        self.assertEqual(st_clr, 200, raw_clr.decode())
        clr = json.loads(raw_clr)
        self.assertEqual(clr["deleted"], 1)
        self.assertEqual(clr["deleted_ids"], [j2])
        self.assertEqual(clr["skipped_active"], 1)
        self.assertEqual(clr["drive_cleanup"]["deleted_job_ids"], [j2])
        self.assertNotIn(j2, self.job_queue.rows)
        self.assertIn(j_run, self.job_queue.rows)
        self.assertIn(j3, self.job_queue.rows)
        rem_after_2 = {c["name"] for c in mgr._drive_list_children(fake_drive, out_fid, mime_type=drive_state.FOLDER_MIME)}
        self.assertEqual(rem_after_2, {j3})

    def test_account_auto_discovers_unmanaged_gpu_adopt_endpoint_and_notebook_delete_detaches(self):
        from tests.test_drive_state import FakeDriveSession

        fake_drive = FakeDriveSession()
        self.fake_backend.credentials = lambda: SimpleNamespace(
            get=fake_drive.get,
            post=fake_drive.post,
            patch=fake_drive.patch,
            delete=fake_drive.delete,
            close=lambda: None,
        )
        auth = {"Authorization": f"Bearer {self.server.key}"}
        # Put an unmanaged A100 runtime directly on FakeBackend
        a100_spec = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
        h_cloud = self.fake_backend.assign_runtime(None, a100_spec)
        ep_cloud = h_cloud["endpoint"]

        # GET /api/account auto-discovers and adopts ep_cloud with zero extra requests
        st_acc, _, raw_acc = self._req("/api/account", headers=auth)
        self.assertEqual(st_acc, 200, raw_acc.decode())
        acc_data = json.loads(raw_acc)
        self.assertEqual(acc_data.get("adopted_endpoints"), [ep_cloud])

        # GET /api/runtime?live=1 shows ep_cloud as managed + unassigned
        st_rt, _, raw_rt = self._req("/api/runtime?live=1", headers=auth)
        self.assertEqual(st_rt, 200, raw_rt.decode())
        rt_data = json.loads(raw_rt)
        self.assertEqual(len(rt_data["runtimes"]), 1)
        self.assertEqual(rt_data["runtimes"][0]["endpoint"], ep_cloud)
        self.assertTrue(rt_data["live_assignments"][0]["managed"])

        # Create a Notebook and explicitly adopt/bind via POST /api/runtime/adopt
        st_nb, _, raw_nb = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={"title": "Temp NB", "model": "org/temp", "runner": "transformers"},
        )
        self.assertEqual(st_nb, 201, raw_nb.decode())
        nb_id = json.loads(raw_nb)["notebook"]["id"]

        st_ad, _, raw_ad = self._req(
            "/api/runtime/adopt",
            method="POST",
            headers=auth,
            body={"endpoint": ep_cloud, "notebook_id": nb_id},
        )
        self.assertEqual(st_ad, 200, raw_ad.decode())
        self.assertEqual(json.loads(raw_ad)["runtimes"][0]["notebook_id"], nb_id)

        # Deleting that Notebook detaches its GPU instead of hiding/losing it
        st_del, _, raw_del = self._req(f"/api/notebooks/{nb_id}", method="DELETE", headers=auth)
        self.assertEqual(st_del, 200, raw_del.decode())
        st_rt2, _, raw_rt2 = self._req("/api/runtime", headers=auth)
        self.assertEqual(st_rt2, 200)
        rts2 = json.loads(raw_rt2)["runtimes"]
        self.assertEqual(len(rts2), 1)
        self.assertIsNone(rts2[0]["notebook_id"])
        self.assertTrue(rts2[0]["adopted"])

    def test_cross_origin_localhost_allowed_strictly_for_preview_sandbox_only(self):
        port = self.server.server_port
        # 1. GET /preview-sandbox on Host: localhost:<port> succeeds with strict connect-src (zero http://) and 127.0.0.1 frame-ancestors
        st, hdrs, raw = self._req("/preview-sandbox", headers={"Host": f"localhost:{port}"})
        self.assertEqual(st, 200, raw.decode(errors="ignore"))
        csp = hdrs.get("Content-Security-Policy", "")
        self.assertIn(f"frame-ancestors 'self' http://127.0.0.1:{port}", csp)
        self.assertIn("connect-src data: blob: https:", csp)
        self.assertIn("'wasm-unsafe-eval'", csp)
        self.assertIn(b'allow="camera; microphone; fullscreen; autoplay"', raw)

        # 2. Every other route (/, /health, /api/notebooks) MUST still reject Host: localhost:<port> with 400
        for blocked_path in ("/", "/health", "/api/notebooks"):
            st_b, _, _ = self._req(blocked_path, headers={"Host": f"localhost:{port}"})
            self.assertEqual(st_b, 400, f"{blocked_path} must reject localhost Host")

        # 3. Main page CSP allows framing http://localhost:<port> for cross-origin media-device previews
        st_idx, hdrs_idx, _ = self._req("/")
        self.assertEqual(st_idx, 200)
        self.assertIn(f"frame-src 'self' http://localhost:{port}", hdrs_idx.get("Content-Security-Policy", ""))

    def test_job_interact_endpoint_appends_artifacts_stages_refs_and_preserves_run_history(self):
        import drive_state
        import notebooks
        import pi_agent

        nb_dir = Path(self.tmp.name) / "notebooks-interact"
        pi_dir = Path(self.tmp.name) / "pi-interact"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        self.server.drive_state.sync_best_effort = lambda backend, fn: {"ok": True, "skipped": True}
        auth = {"Authorization": f"Bearer {self.server.key}"}

        # Create Notebook with minimal ui_schema (only reference file) + JOB_ID-aware run_code
        st, _, raw_nb = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "Album Test NB",
                "model": "org/album",
                "runner": "custom",
                "recommended_gpu": "L4",
                "ui_schema": {
                    "inputs": [{"name": "reference", "label": "Reference", "type": "file", "target": "files"}],
                    "output_type": "image",
                },
                "load_code": "STATE['seq'] = 0\n",
                "run_code": (
                    "import os\n"
                    "act = PARAMETERS.get('action') or 'init'\n"
                    "if act == 'init':\n"
                    "    p = os.path.join(ARTIFACT_DIR, 'ref_base.txt')\n"
                    "    open(p, 'w').write('baseline')\n"
                    "    add_artifact(p, mime='text/plain', name='ref_base.txt')\n"
                    "    RESULT = {'album': JOB_ID, 'items': []}\n"
                    "elif act == 'polish':\n"
                    "    RESULT = {'polished': 'better ' + str(PARAMETERS.get('prompt', '')), 'album': JOB_ID}\n"
                    "else:\n"
                    "    STATE['seq'] += 1\n"
                    "    ref_names = [f.get('name') for f in INPUT_FILES]\n"
                    "    fname = f'img_{STATE[\"seq\"]}.txt'\n"
                    "    p = os.path.join(ARTIFACT_DIR, fname)\n"
                    "    open(p, 'w').write(str(PARAMETERS.get('prompt', '')) + '|' + ','.join(ref_names))\n"
                    "    add_artifact(p, mime='text/plain', name=fname)\n"
                    "    RESULT = {'album': JOB_ID, 'prompt': PARAMETERS.get('prompt'), 'refs': ref_names, 'file': fname}\n"
                ),
            },
        )
        self.assertEqual(st, 201, raw_nb.decode())
        nb_id = json.loads(raw_nb)["notebook"]["id"]

        # 1. Start service
        st_s, _, raw_s = self._req(
            f"/api/notebooks/{nb_id}/start",
            method="POST",
            headers=auth,
            body={"spec": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}, "keep_alive_seconds": -1},
        )
        self.assertEqual(st_s, 200, raw_s.decode())

        # 2. Initial Run Test creates 1 album job with ref_base.txt artifact
        self.fake_executor.return_artifacts = [
            {"name": "ref_base.txt", "mime": "text/plain", "kind": "text", "base64": base64.b64encode(b"baseline-bytes").decode()}
        ]
        st_r, _, raw_r = self._req(
            f"/api/notebooks/{nb_id}/run",
            method="POST",
            headers=auth,
            body={"values": {}, "wait": True},
        )
        self.assertEqual(st_r, 200, raw_r.decode())
        job0 = json.loads(raw_r)
        job_id = job0.get("job_id") or job0["id"]
        self.assertEqual([a["name"] for a in job0["artifacts"]], ["ref_base.txt"])

        # 3. Interact (mutate_job=True) with extra undeclared values + artifact_refs appends in place
        self.fake_executor.return_artifacts = [
            {"name": "img_1.txt", "mime": "text/plain", "kind": "text", "base64": base64.b64encode(b"img-1-bytes").decode()}
        ]
        st_i1, _, raw_i1 = self._req(
            f"/api/jobs/{job_id}/interact",
            method="POST",
            headers=auth,
            body={
                "values": {"action": "generate", "prompt": "swimsuit"},
                "artifact_refs": ["ref_base.txt"],
                "mutate_job": True,
            },
        )
        self.assertEqual(st_i1, 200, raw_i1.decode())
        resp1 = json.loads(raw_i1)
        self.assertTrue(resp1["mutated"])
        self.assertEqual(resp1["job"]["id"], job_id)
        self.assertEqual([a["name"] for a in resp1["job"]["result"]["artifacts"]], ["ref_base.txt", "img_1.txt"])
        infer_calls = [p[2] for p in self.fake_executor.phases if p[0] == "infer"]
        last_infer = infer_calls[-1]
        self.assertEqual(last_infer["_job_id"], job_id)
        self.assertEqual(last_infer["parameters"]["action"], "generate")
        self.assertEqual(last_infer["parameters"]["prompt"], "swimsuit")
        self.assertEqual([f["name"] for f in last_infer["files"]], ["ref_base.txt"])

        # Appended artifact is served directly under the original target job's artifact URL
        st_art, _, raw_art = self._req(f"/api/jobs/{job_id}/artifacts/img_1.txt", headers=auth)
        self.assertEqual(st_art, 200)
        self.assertEqual(raw_art, b"img-1-bytes")

        # 4. Interact (mutate_job=False) runs lightweight LLM assist without mutating job artifacts/result
        self.fake_executor.return_artifacts = []
        st_i2, _, raw_i2 = self._req(
            f"/api/jobs/{job_id}/interact",
            method="POST",
            headers=auth,
            body={
                "values": {"action": "polish", "prompt": "beach"},
                "mutate_job": False,
            },
        )
        self.assertEqual(st_i2, 200, raw_i2.decode())
        resp2 = json.loads(raw_i2)
        self.assertFalse(resp2["mutated"])
        self.assertIn("step_result", resp2)
        self.assertEqual([a["name"] for a in resp2["job"]["result"]["artifacts"]], ["ref_base.txt", "img_1.txt"])
        assist_infer = [p[2] for p in self.fake_executor.phases if p[0] == "infer"][-1]
        self.assertEqual(assist_infer["parameters"]["action"], "polish")
        self.assertEqual(assist_infer["parameters"]["prompt"], "beach")

        # 5. Run History still has ONLY 1 non-load_only job for this notebook
        st_list, _, raw_list = self._req(f"/api/jobs?notebook_id={nb_id}", headers=auth)
        self.assertEqual(st_list, 200)
        non_load = [j for j in json.loads(raw_list)["jobs"] if not j.get("load_only")]
        self.assertEqual(len(non_load), 1)
        self.assertEqual(non_load[0]["id"], job_id)

    def test_notebook_export_ipynb_json_and_import_http_roundtrip(self):
        import drive_state, notebooks, pi_agent

        nb_dir = Path(self.tmp.name) / "notebooks_imp"
        pi_dir = Path(self.tmp.name) / "pi_imp"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        self.server.drive_state.sync_best_effort = lambda backend, fn: {"ok": True, "skipped": True}
        auth = {"Authorization": f"Bearer {self.server.key}"}
        st, _, raw_create = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "分享任务 Demo",
                "description": "可导入导出",
                "model": "org/shared-model",
                "runner": "custom",
                "recommended_gpu": "L4",
                "min_vram_gb": 24,
                "load_code": "STATE['v'] = 42\n",
                "run_code": "RESULT = STATE['v']\n",
                "ui_schema": {
                    "inputs": [{"name": "prompt", "label": "Prompt", "type": "text", "target": "prompt"}],
                    "hud": [],
                    "output_type": "text",
                    "preview_html": "<div>Shared Preview</div>",
                },
            },
        )
        self.assertEqual(st, 201, raw_create.decode())
        orig_id = json.loads(raw_create)["notebook"]["id"]

        # 1. Export .ipynb embeds full Colab Studio metadata and returns clean Content-Disposition
        st_ip, hdrs_ip, raw_ip = self._req(f"/api/notebooks/{orig_id}/export.ipynb", headers=auth)
        self.assertEqual(st_ip, 200)
        self.assertIn(".ipynb", hdrs_ip.get("Content-Disposition", ""))
        ipynb_doc = json.loads(raw_ip)
        self.assertEqual(ipynb_doc["metadata"]["colab_studio"]["format"], "colab-studio-task")

        # 2. Export .json also works and strips private fields
        st_js, hdrs_js, raw_js = self._req(f"/api/notebooks/{orig_id}/export.json", headers=auth)
        self.assertEqual(st_js, 200)
        self.assertIn(".colab-studio.json", hdrs_js.get("Content-Disposition", ""))
        bundle_doc = json.loads(raw_js)
        self.assertNotIn("id", bundle_doc["notebook"])

        # 3. POST /api/notebooks/import accepts the exported .ipynb losslessly under a brand-new ID
        st_imp, _, raw_imp = self._req(
            "/api/notebooks/import",
            method="POST",
            headers=auth,
            body=ipynb_doc,
        )
        self.assertEqual(st_imp, 201, raw_imp.decode())
        imp_res = json.loads(raw_imp)
        self.assertTrue(imp_res["imported"])
        imp_nb = imp_res["notebook"]
        self.assertNotEqual(imp_nb["id"], orig_id)
        self.assertEqual(imp_nb["title"], "分享任务 Demo")
        self.assertEqual(imp_nb["min_vram_gb"], 24)
        self.assertIn("Shared Preview", imp_nb["ui_schema"]["preview_html"])

        # 4. Invalid import payload returns 400 invalid_import_file
        st_bad, _, raw_bad = self._req(
            "/api/notebooks/import",
            method="POST",
            headers=auth,
            body={"not": "a notebook"},
        )
        self.assertEqual(st_bad, 400)
        self.assertEqual(json.loads(raw_bad)["code"], "invalid_import_file")

    def test_notebook_service_proxy_streaming_openai_and_hide_default_inputs(self):
        import drive_state, notebooks, pi_agent

        nb_dir = Path(self.tmp.name) / "notebooks_svc"
        pi_dir = Path(self.tmp.name) / "pi_svc"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        self.server.drive_state.sync_best_effort = lambda backend, fn: {"ok": True, "skipped": True}
        auth = {"Authorization": f"Bearer {self.server.key}"}
        # Create a Notebook with hide_default_inputs: true and custom preview_html
        st_c, _, raw_c = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "vLLM Chat",
                "kind": "custom",
                "runner": "custom",
                "model": "Qwen/Qwen4-35B-A3B-FP8",
                "load_code": "STATE['service_url'] = 'http://127.0.0.1:57807'",
                "run_code": "RESULT = {'ok': True}",
                "ui_schema": {
                    "inputs": [],
                    "hud": [],
                    "output_type": "text",
                    "preview_html": "<div>Chat UI</div>",
                    "hide_default_output": True,
                    "hide_default_inputs": True,
                },
            },
        )
        self.assertEqual(st_c, 201, raw_c.decode())
        nb = json.loads(raw_c)["notebook"]
        nb_id = nb["id"]
        self.assertTrue(nb["ui_schema"]["hide_default_inputs"])

        # 1. Cold Notebook service proxy refuses with 409 service_not_started
        st_cold, _, raw_cold = self._req(
            f"/api/notebooks/{nb_id}/service/v1/chat/completions",
            method="POST",
            headers=auth,
            body={"model": "qwen4-35b-a3b-fp8", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        self.assertEqual(st_cold, 409)
        self.assertEqual(json.loads(raw_cold)["code"], "service_not_started")

        # 2. Seed a warm loaded runtime with service_port & fake stream_http_service executor
        seen_calls = []

        def fake_stream(conn, *, port, method, path, headers, body, on_head, on_chunk, cancel_event=None, timeout=300.0):
            seen_calls.append({"port": port, "method": method, "path": path, "body": json.loads(body.decode("utf-8")) if body else None})
            on_head(200, {"Content-Type": "text/event-stream; charset=utf-8"})
            on_chunk(b'data: {"choices":[{"delta":{"content":"Hi!"}}]}\n\n')
            on_chunk(b"data: [DONE]\n\n")
            return {"status": 200, "headers": {"Content-Type": "text/event-stream; charset=utf-8"}, "ended": True}

        self.fake_executor.stream_http_service = fake_stream
        with self.server.jobs.changed:
            self.server.jobs.warm_runtimes["gpu-g4-svc"] = {
                "endpoint": "gpu-g4-svc",
                "url": "https://8080-gpu-g4-svc.prod.r.colab.dev",
                "token": "tok-123",
                "expires_at": "2099-01-01T00:00:00+00:00",
                "spec": dict(self.spec),
                "owner": "user-1",
                "notebook_id": nb_id,
                "kernel_id": "k-1",
                "loaded_runner": "custom",
                "loaded_model": "Qwen/Qwen4-35B-A3B-FP8",
                "loaded_at": "2026-12-17T12:00:00+00:00",
                "gpu": "G4",
                "state": "idle",
                "keep_alive_seconds": -1,
                "service_port": 57807,
                "service_url": "http://127.0.0.1:57807",
                "service_model": "qwen4-35b-a3b-fp8",
            }
        try:
            # 2a. Scoped notebook service proxy streams SSE chunks directly
            st_svc, hdr_svc, raw_svc = self._req(
                f"/api/notebooks/{nb_id}/service/v1/chat/completions",
                method="POST",
                headers=auth,
                body={"model": "qwen4-35b-a3b-fp8", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
            )
            self.assertEqual(st_svc, 200, raw_svc.decode())
            self.assertIn("text/event-stream", hdr_svc.get("Content-Type", ""))
            self.assertIn(b'data: {"choices":[{"delta":{"content":"Hi!"}}]}', raw_svc)
            self.assertEqual(seen_calls[0]["port"], 57807)
            self.assertEqual(seen_calls[0]["path"], "/v1/chat/completions")

            # 2b. Top-level /v1/chat/completions with stream=True ALSO streams via the live service proxy!
            st_oai, hdr_oai, raw_oai = self._req(
                "/v1/chat/completions",
                method="POST",
                headers=auth,
                body={"model": "Qwen/Qwen4-35B-A3B-FP8", "stream": True, "messages": [{"role": "user", "content": "hello"}]},
            )
            self.assertEqual(st_oai, 200, raw_oai.decode())
            self.assertIn("text/event-stream", hdr_oai.get("Content-Type", ""))
            self.assertIn(b"data: [DONE]", raw_oai)
            self.assertEqual(seen_calls[1]["body"]["model"], "qwen4-35b-a3b-fp8")

            # 2c. GET /api/notebooks/<id> and GET /api/runtime expose real local service_base_url & studio_origin
            st_nb, _, raw_nb = self._req(f"/api/notebooks/{nb_id}", headers=auth)
            self.assertEqual(st_nb, 200)
            nb_meta = json.loads(raw_nb)
            self.assertEqual(nb_meta["studio_origin"], self.base)
            self.assertEqual(nb_meta["service_base_url"], f"{self.base}/api/notebooks/{nb_id}/service")
            self.assertEqual(nb_meta["openai_base_url"], f"{self.base}/api/notebooks/{nb_id}/service/v1")

            st_rt, _, raw_rt = self._req("/api/runtime", headers=auth)
            self.assertEqual(st_rt, 200)
            rt_meta = json.loads(raw_rt)
            self.assertEqual(rt_meta["studio_origin"], self.base)
            self.assertEqual(rt_meta["runtimes"][0]["service_base_url"], f"{self.base}/api/notebooks/{nb_id}/service")

            # 2d. GET /v1/models includes served service_model AND arbitrary non-LLM VM paths (e.g. FastAPI / ComfyUI) work non-blocking
            st_m, _, raw_m = self._req("/v1/models", headers=auth)
            self.assertEqual(st_m, 200)
            model_ids = [m["id"] for m in json.loads(raw_m)["data"]]
            self.assertIn("qwen4-35b-a3b-fp8", model_ids)

            def fake_arbitrary_service(conn, *, port, method, path, headers, body, on_head, on_chunk, cancel_event=None, timeout=300.0):
                seen_calls.append({"port": port, "method": method, "path": path, "headers": headers, "raw_body": body})
                on_head(200, {"Content-Type": "image/png", "Content-Disposition": 'inline; filename="out.png"'})
                on_chunk(b"\x89PNG\r\n\x1a\nFAKEPNG")
                return {"status": 200, "headers": {"Content-Type": "image/png"}, "ended": True}

            self.fake_executor.stream_http_service = fake_arbitrary_service
            st_arb, hdr_arb, raw_arb = self._req(
                f"/api/notebooks/{nb_id}/service/view?filename=out.png&type=output",
                method="GET",
                headers=auth,
            )
            self.assertEqual(st_arb, 200)
            self.assertEqual(hdr_arb.get("Content-Type"), "image/png")
            self.assertIn("out.png", hdr_arb.get("Content-Disposition", ""))
            self.assertEqual(raw_arb, b"\x89PNG\r\n\x1a\nFAKEPNG")
            self.assertEqual(seen_calls[-1]["path"], "/view?filename=out.png&type=output")
            # Zero Run History jobs created by non-blocking service proxy calls
            self.assertEqual(self.server.jobs.list()["jobs"], [])
        finally:
            delattr(self.fake_executor, "stream_http_service")
            with self.server.jobs.changed:
                self.server.jobs.warm_runtimes.pop("gpu-g4-svc", None)

    def test_notebook_start_without_spec_inherits_own_warm_runtime_instead_of_releasing_and_switching(self):
        import drive_state
        import notebooks
        import pi_agent

        nb_dir = Path(self.tmp.name) / "notebooks-inherit-start"
        pi_dir = Path(self.tmp.name) / "pi-inherit-start"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        self.server.drive_state.sync_best_effort = lambda backend, fn: {"ok": True, "skipped": True}
        auth = {"Authorization": f"Bearer {self.server.key}"}

        spec_a100 = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
        spec_g4 = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}
        orig_account = self.fake_backend.account
        self.fake_backend.account = lambda s: {
            **orig_account(s),
            "specs": [
                {"key": spec_a100, "eligible": True},
                {"key": spec_g4, "eligible": True},
            ],
        }
        try:
            # Notebook recommends G4, but user started it on an A100
            st, _, raw_nb = self._req(
                "/api/notebooks",
                method="POST",
                headers=auth,
                body={
                    "title": "Voice Trio",
                    "model": "org/voice-trio",
                    "runner": "custom",
                    "recommended_gpu": "G4",
                    "min_vram_gb": 32,
                    "load_code": "STATE['v'] = 1\n",
                    "run_code": "RESULT = STATE['v']\n",
                },
            )
            self.assertEqual(st, 201, raw_nb.decode())
            nb_id = json.loads(raw_nb)["notebook"]["id"]

            st1, _, start1 = self._req(
                f"/api/notebooks/{nb_id}/start",
                method="POST",
                headers=auth,
                body={"spec": spec_a100, "keep_alive_seconds": -1, "use_drive_cache": False},
            )
            self.assertEqual(st1, 200, start1.decode())
            st_rt0, _, rt_raw0 = self._req("/api/runtime", headers=auth)
            self.assertEqual(st_rt0, 200)
            a100_ep = json.loads(rt_raw0)["runtimes"][0]["endpoint"]
            self.assertEqual(len(self.fake_backend.release_calls), 0)
            self.assertEqual(len(self.fake_backend.assign_calls), 1)

            # Now Pi Agent / API calls POST /api/notebooks/{id}/start with NO spec and NO reuse_endpoint
            st2, _, start2 = self._req(
                f"/api/notebooks/{nb_id}/start",
                method="POST",
                headers=auth,
                body={"use_drive_cache": False},
            )
            self.assertEqual(st2, 200, start2.decode())
            self.assertEqual(
                self.fake_backend.release_calls,
                [],
                "POST /start without spec must NEVER release the Notebook's live A100 to switch to recommended_gpu G4",
            )
            self.assertEqual(
                len(self.fake_backend.assign_calls),
                1,
                "POST /start without spec must reuse the Notebook's live A100 without allocating a new GPU",
            )
            st_rt1, _, rt_raw1 = self._req("/api/runtime", headers=auth)
            rts1 = json.loads(rt_raw1)["runtimes"]
            self.assertEqual(len(rts1), 1)
            self.assertEqual(rts1[0]["endpoint"], a100_ep)
            self.assertEqual(rts1[0]["spec"]["accelerator"], "A100")
        finally:
            self.fake_backend.account = orig_account

    def test_notebook_service_websocket_proxy_full_duplex_auth_and_query_key_stripping(self):
        import base64
        import os
        import socket
        import drive_state
        import kernel_step
        import notebooks
        import pi_agent

        nb_dir = Path(self.tmp.name) / "notebooks-ws"
        pi_dir = Path(self.tmp.name) / "pi-ws"
        self.server.notebooks = notebooks.NotebookStore(nb_dir)
        self.server.pi = pi_agent.PiAssistant(self.server.notebooks, pi_dir)
        self.server.drive_state = drive_state.DriveStateManager(Path(self.tmp.name), pi_dir, nb_dir)
        self.server.drive_state.sync_best_effort = lambda backend, fn: {"ok": True, "skipped": True}
        auth = {"Authorization": f"Bearer {self.server.key}"}

        # Verify "/" page CSP permits host ws://127.0.0.1:<port> while /preview-sandbox stays strictly https-only
        st_idx, hdr_idx, _ = self._req("/")
        self.assertEqual(st_idx, 200)
        self.assertIn(f"ws://127.0.0.1:{self.server.server_port}", hdr_idx.get("Content-Security-Policy", ""))
        st_sb, hdr_sb, _ = self._req("/preview-sandbox")
        self.assertEqual(st_sb, 200)
        self.assertIn("connect-src data: blob: https:", hdr_sb.get("Content-Security-Policy", ""))

        st, _, raw_nb = self._req(
            "/api/notebooks",
            method="POST",
            headers=auth,
            body={
                "title": "Voice WS",
                "model": "org/voice-ws",
                "runner": "custom",
                "recommended_gpu": "A100",
                "load_code": "STATE['service_url'] = 'http://127.0.0.1:8011'\n",
                "run_code": "RESULT = {'ok': True}\n",
            },
        )
        self.assertEqual(st, 201, raw_nb.decode())
        nb_id = json.loads(raw_nb)["notebook"]["id"]

        with self.server.jobs.changed:
            self.server.jobs.warm_runtimes["gpu-a100-ws"] = {
                "endpoint": "gpu-a100-ws",
                "url": "https://8080-gpu-a100-ws.example",
                "token": "tok-ws",
                "expires_at": "2099-01-01T00:00:00+00:00",
                "spec": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
                "owner": "u-1",
                "notebook_id": nb_id,
                "kernel_id": "k-ws",
                "loaded_runner": "custom",
                "loaded_model": "org/voice-ws",
                "loaded_at": "2026-12-22T00:00:00+00:00",
                "gpu": "A100",
                "state": "idle",
                "keep_alive_seconds": -1,
                "service_port": 8011,
                "service_url": "http://127.0.0.1:8011",
            }

        seen_open = []
        seen_from_client = []
        closed_evt = threading.Event()

        class _FakeWsBridge:
            def __init__(self, on_text, on_bytes, on_close):
                self.protocol = "voice.v1"
                self._on_text = on_text
                self._on_bytes = on_bytes
                self._on_close = on_close

            def send_text(self, text):
                seen_from_client.append(("text", text))
                self._on_text(f"echo:{text}")
                return True

            def send_bytes(self, data):
                seen_from_client.append(("bin", data))
                self._on_bytes(b"PCM:" + data)
                return True

            def close(self, code=1000, reason=""):
                closed_evt.set()

        def fake_open_ws(conn, *, port, path, headers=None, protocols=None, on_text, on_bytes, on_close, connect_timeout=15.0):
            seen_open.append({"port": port, "path": path, "protocols": protocols})
            return _FakeWsBridge(on_text, on_bytes, on_close)

        self.fake_executor.open_ws_service = fake_open_ws
        orig_auth = getattr(self.server, "auth_enabled", False)
        try:
            # 1) When auth_enabled=True, unauthenticated WS upgrade must be rejected with 401
            self.server.auth_enabled = True
            ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
            with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as s_unauth:
                req = (
                    f"GET /api/notebooks/{nb_id}/service/ws/voice?session=s1 HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.server.server_port}\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {ws_key}\r\n"
                    "Sec-WebSocket-Version: 13\r\n\r\n"
                ).encode("ascii")
                s_unauth.sendall(req)
                head = s_unauth.recv(4096).decode("latin-1", errors="replace")
                self.assertIn("401", head.splitlines()[0])

            # 2) Authenticated WS upgrade via ?api_key= upgrades to 101, strips api_key, and relays text+binary full-duplex!
            ws_key2 = base64.b64encode(os.urandom(16)).decode("ascii")
            with socket.create_connection(("127.0.0.1", self.server.server_port), timeout=5) as s_ok:
                req2 = (
                    f"GET /api/notebooks/{nb_id}/service/ws/voice?session=s1&api_key={self.server.key} HTTP/1.1\r\n"
                    f"Host: 127.0.0.1:{self.server.server_port}\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Key: {ws_key2}\r\n"
                    "Sec-WebSocket-Version: 13\r\n"
                    "Sec-WebSocket-Protocol: voice.v1\r\n\r\n"
                ).encode("ascii")
                s_ok.sendall(req2)
                buf = bytearray()
                while b"\r\n\r\n" not in buf:
                    chunk = s_ok.recv(4096)
                    self.assertTrue(chunk)
                    buf.extend(chunk)
                head_txt = bytes(buf[: buf.index(b"\r\n\r\n")]).decode("latin-1")
                self.assertIn("101 Switching Protocols", head_txt.splitlines()[0])
                self.assertIn(kernel_step.ws_compute_accept(ws_key2), head_txt)
                self.assertIn("Sec-WebSocket-Protocol: voice.v1", head_txt)
                self.assertEqual(seen_open[0]["port"], 8011)
                self.assertEqual(seen_open[0]["path"], "/ws/voice?session=s1")
                self.assertNotIn(self.server.key, seen_open[0]["path"], "api_key must be stripped before forwarding to VM")

                # Send masked text frame & read unmasked echo
                s_ok.sendall(kernel_step.ws_encode_frame(0x1, b"hello-ws", masked=True))
                m1 = kernel_step.ws_read_message(s_ok, expect_masked=False)
                self.assertEqual(m1, ("text", "echo:hello-ws"))

                # Send masked binary PCM frame & read unmasked binary echo
                pcm = b"\x01\x02\x03\x04\xff\xfe"
                s_ok.sendall(kernel_step.ws_encode_frame(0x2, pcm, masked=True))
                m2 = kernel_step.ws_read_message(s_ok, expect_masked=False)
                self.assertEqual(m2, ("bin", b"PCM:" + pcm))

                # Send close frame
                s_ok.sendall(kernel_step.ws_encode_frame(0x8, b"\x03\xe8bye", masked=True))
            self.assertTrue(closed_evt.wait(3.0))
            self.assertEqual(seen_from_client, [("text", "hello-ws"), ("bin", pcm)])
        finally:
            self.server.auth_enabled = orig_auth
            delattr(self.fake_executor, "open_ws_service")
            with self.server.jobs.changed:
                self.server.jobs.warm_runtimes.pop("gpu-a100-ws", None)

    def test_lan_bind_allows_private_lan_hosts_with_key_auth_and_blocks_auto_unlock_and_dns_rebinding(self):
        port = self.server.server_port
        lan_host = f"192.168.1.25:{port}"
        ts_host = f"100.88.1.2:{port}"
        mdns_host = f"macbook-pro.local:{port}"

        # 1) When bound to 127.0.0.1 (default in unit harness), LAN Host is rejected with 400
        st_closed, _, _ = self._req("/health", headers={"Host": lan_host})
        self.assertEqual(st_closed, 400)

        # 2) Enable 0.0.0.0 bind_host on the server (default auth_enabled=False: no key required on LAN!)
        orig_bind = getattr(self.server, "bind_host", None)
        orig_lan_ip = getattr(self.server, "lan_ip", None)
        orig_auth = getattr(self.server, "auth_enabled", False)
        self.server.bind_host = "0.0.0.0"
        self.server.lan_ip = "192.168.1.25"
        self.server.auth_enabled = False
        try:
            # Default no-key mode: private RFC1918, Tailscale CGNAT, and .local mDNS hosts succeed without key!
            for ok_host in (lan_host, ts_host, mdns_host):
                st, _, raw = self._req("/health", headers={"Host": ok_host})
                self.assertEqual(st, 200, f"Expected 200 for LAN Host {ok_host}")
                data = json.loads(raw)
                self.assertFalse(data["auth_enabled"])
                self.assertFalse(data["requires_key"])
                self.assertEqual(data["bind_host"], "0.0.0.0")
                self.assertEqual(data["lan_address"], f"http://192.168.1.25:{port}")

            # Default no-key mode: LAN /api/ui-session auto-unlocks even WITHOUT Sec-Fetch-Site (plain HTTP mobile/Safari!)
            st_ui_open, _, raw_ui_open = self._req(
                "/api/ui-session",
                method="POST",
                headers={"Host": lan_host, "Origin": f"http://{lan_host}"},
            )
            self.assertEqual(st_ui_open, 200)
            self.assertTrue(json.loads(raw_ui_open).get("session"))
            # Cross-site Sec-Fetch-Site on LAN MUST still be rejected with 403
            st_ui_xsite, _, _ = self._req(
                "/api/ui-session",
                method="POST",
                headers={"Host": lan_host, "Origin": f"http://{lan_host}", "Sec-Fetch-Site": "cross-site"},
            )
            self.assertEqual(st_ui_xsite, 403)
            st_rt_nokey, _, raw_rt_nokey = self._req("/api/runtime", headers={"Host": lan_host})
            self.assertEqual(st_rt_nokey, 200)
            self.assertEqual(json.loads(raw_rt_nokey)["studio_origin"], f"http://{lan_host}")

            # Page "/" on 0.0.0.0 includes ws: wss: in CSP connect-src (works for LAN & public HTTPS tunnels)
            st_idx, hdr_idx, _ = self._req("/", headers={"Host": lan_host})
            self.assertEqual(st_idx, 200)
            self.assertIn("connect-src 'self' ws: wss:", hdr_idx.get("Content-Security-Policy", ""))

            # Public tunnel hosts (Cloudflare Tunnel, ngrok, custom domains, public IPs, Host-rewriting proxies)
            # MUST all be accepted when bound to 0.0.0.0!
            for pub_host in ("my-studio.trycloudflare.com", "studio.example.com:8443", "203.0.113.10:8870", f"localhost:{port}"):
                st_pub, _, raw_pub = self._req("/health", headers={"Host": pub_host})
                self.assertEqual(st_pub, 200, f"Public tunnel Host {pub_host} must succeed on 0.0.0.0")
                st_sbx, _, raw_sbx = self._req("/preview-sandbox", headers={"Host": pub_host})
                self.assertEqual(st_sbx, 200)
                if pub_host != f"localhost:{port}":
                    self.assertIn(f'content="{pub_host}"'.encode(), raw_sbx)
                    self.assertIn(b'name="colab-studio-open" content="1"', raw_sbx)

            # HTTPS public tunnel: Origin https://<tunnel> + X-Forwarded-Proto: https unlocks UI & sets https studio_origin
            tunnel_host = "my-studio.trycloudflare.com"
            st_tui, _, raw_tui = self._req(
                "/api/ui-session",
                method="POST",
                headers={
                    "Host": tunnel_host,
                    "Origin": f"https://{tunnel_host}",
                    "Sec-Fetch-Site": "same-origin",
                    "X-Forwarded-Proto": "https",
                },
            )
            self.assertEqual(st_tui, 200, raw_tui.decode(errors="ignore"))
            self.assertTrue(json.loads(raw_tui).get("session"))
            st_trt, _, raw_trt = self._req(
                "/api/runtime",
                headers={"Host": tunnel_host, "X-Forwarded-Proto": "https"},
            )
            self.assertEqual(st_trt, 200)
            self.assertEqual(json.loads(raw_trt)["studio_origin"], f"https://{tunnel_host}")

            # Host-rewriting proxy (Host: 127.0.0.1:<port>, Origin: https://abc.cpolar.top) also succeeds on 0.0.0.0
            st_rw, _, raw_rw = self._req(
                "/api/ui-session",
                method="POST",
                headers={
                    "Origin": "https://abc.cpolar.top",
                    "Sec-Fetch-Site": "same-origin",
                },
            )
            self.assertEqual(st_rw, 200, raw_rw.decode(errors="ignore"))

            # Syntactically malformed / header-injection Host values MUST still be rejected with 400
            for bad_host in ("evil.com; script-src *", "bad host", "evil.com:99999", "evil.com/path"):
                st_bad, _, _ = self._req("/health", headers={"Host": bad_host})
                self.assertEqual(st_bad, 400, f"Malformed Host {bad_host} must be rejected")

            # Desktop opener (/ui/open) stays loopback-only even when auth_enabled=False
            st_open, _, _ = self._req(
                "/ui/open",
                method="POST",
                headers={"Host": lan_host, "Origin": f"http://{lan_host}", "Sec-Fetch-Site": "same-origin"},
            )
            self.assertEqual(st_open, 403)

            # 3) Opt-in --require-key mode (auth_enabled=True): enforces key auth on LAN & API
            self.server.auth_enabled = True
            st_h2, _, raw_h2 = self._req("/health", headers={"Host": lan_host})
            self.assertEqual(st_h2, 200)
            self.assertTrue(json.loads(raw_h2)["auth_enabled"])
            self.assertTrue(json.loads(raw_h2)["requires_key"])

            st_ui_block, _, _ = self._req(
                "/api/ui-session",
                method="POST",
                headers={"Host": lan_host, "Origin": f"http://{lan_host}", "Sec-Fetch-Site": "same-origin"},
            )
            self.assertEqual(st_ui_block, 403)

            st_rt_401, _, _ = self._req("/api/runtime", headers={"Host": lan_host})
            self.assertEqual(st_rt_401, 401)

            # Key-based unlock (/api/browser-ticket -> /api/browser-claim) succeeds when auth_enabled=True
            st_tk, _, raw_tk = self._req(
                "/api/browser-ticket",
                method="POST",
                headers={
                    "Host": lan_host,
                    "Origin": f"http://{lan_host}",
                    "Authorization": f"Bearer {self.server.key}",
                },
            )
            self.assertEqual(st_tk, 200)
            tk_data = json.loads(raw_tk)
            st_cl, cl_hdrs, raw_cl = self._req(
                "/api/browser-claim",
                method="POST",
                headers={
                    "Host": lan_host,
                    "Origin": f"http://{lan_host}",
                    "Authorization": f"Bearer {tk_data['ticket']}",
                },
            )
            self.assertEqual(st_cl, 200)
            cl_data = json.loads(raw_cl)
            self.assertTrue(cl_data.get("session"))
            self.assertIn("panel_session=", cl_hdrs.get("Set-Cookie", ""))

            st_rt, _, raw_rt = self._req(
                "/api/runtime",
                headers={"Host": lan_host, "Authorization": f"Bearer {cl_data['session']}"},
            )
            self.assertEqual(st_rt, 200)
            self.assertEqual(json.loads(raw_rt)["studio_origin"], f"http://{lan_host}")
        finally:
            self.server.bind_host = orig_bind
            self.server.lan_ip = orig_lan_ip
            self.server.auth_enabled = orig_auth


if __name__ == "__main__":
    unittest.main()
