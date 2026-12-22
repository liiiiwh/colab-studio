"""Behavior tests for kernel_step.py using a boundary-only fake ColabRuntime."""
from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import traceback
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import colab_backend
import kernel_step
import runners


class FakeColabRuntime:
    """Boundary fake modeling colab_cli.runtime.ColabRuntime."""

    def __init__(self, url, token, *, kernel_id=None, handler=None):
        self.url = url
        self.token = token
        self.kernel_id = kernel_id or "kern-001"
        self.colab_request_hook = None
        self.calls: list[dict] = []
        self.stopped = threading.Event()
        self.stop_count = 0
        self._handler = handler

    def execute_code(
        self,
        code,
        *,
        allow_stdin=False,
        stdin_hook=None,
        output_hook=None,
        timeout=None,
    ):
        if allow_stdin and output_hook is not None:
            raise NotImplementedError("output_hook is not supported when allow_stdin is True")
        call = {
            "code": code,
            "allow_stdin": allow_stdin,
            "stdin_hook": stdin_hook,
            "output_hook": output_hook,
            "timeout": timeout,
        }
        self.calls.append(call)
        if self._handler is not None:
            return self._handler(self, call)
        return []

    def stop(self, shutdown_kernel=False):
        self.stop_count += 1
        self.stopped.set()


def _conn():
    return {
        "endpoint": "m-s-test-ep",
        "url": "https://colab-proxy.example",
        "token": "proxy-secret-token-9999",
    }


class RunPhaseHappyPathTests(unittest.TestCase):
    def test_run_phase_load_infer_return_streams_redacted_logs_and_hides_colab_result(self):
        created: list[FakeColabRuntime] = []

        def handler(rt, call):
            hook = call["output_hook"]
            self.assertIsNotNone(hook)
            chunks = [
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": "Downloading weights with hf_SECRETTOKEN123456\nPart 1 ",
                },
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": "of 2 https://hub.example/file?sig=topsecret\nCOLAB_RES",
                },
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": 'ULT {"gpu": "L4", "task": "text-generation", "runner": "transformers"}\n',
                },
                {
                    "output_type": "stream",
                    "name": "stderr",
                    "text": "\x1b[33mwarn: Bearer abcdef12345678\x1b[0m\n",
                },
            ]
            for chunk in chunks:
                hook(chunk)
            return chunks

        def factory(url, token, kernel_id=None):
            rt = FakeColabRuntime(url, token, kernel_id=kernel_id, handler=handler)
            created.append(rt)
            return rt

        logs: list[str] = []
        kernel_id, result = kernel_step.run_phase(
            _conn(),
            phase="load",
            runner="transformers",
            kernel_id=None,
            selection={"repo": "org/model", "revision": "a" * 40, "kind": "text-generation"},
            payload={"load_parameters": {"attn_implementation": "sdpa"}},
            cancel_event=threading.Event(),
            on_log=logs.append,
            runtime_factory=factory,
        )

        self.assertEqual(kernel_id, "kern-001")
        self.assertEqual(result, {"gpu": "L4", "task": "text-generation", "runner": "transformers"})
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].stop_count, 1)
        self.assertEqual(created[0].calls[0]["timeout"], 900.0)
        self.assertFalse(created[0].calls[0]["allow_stdin"])
        # Non-result lines are streamed with secrets & ANSI stripped; COLAB_RESULT is never logged.
        self.assertTrue(all("COLAB_RESULT" not in line for line in logs))
        self.assertTrue(all("hf_SECRETTOKEN123456" not in line for line in logs))
        self.assertTrue(all("topsecret" not in line for line in logs))
        self.assertTrue(all("abcdef12345678" not in line for line in logs))
        self.assertTrue(all("\x1b[" not in line for line in logs))
        self.assertIn("Downloading weights with [REDACTED]", logs)
        self.assertIn("Part 1 of 2 https://hub.example/file?[REDACTED]", logs)
        self.assertIn("warn: Bearer [REDACTED]", logs)

    def test_run_phase_infer_and_return_use_default_timeouts_and_return_results(self):
        seen_calls: list[dict] = []

        def make_factory(result_json: str):
            def handler(rt, call):
                seen_calls.append(call)
                out = {"output_type": "stream", "name": "stdout", "text": f"COLAB_RESULT {result_json}\n"}
                call["output_hook"](out)
                return [out]

            return lambda url, token, kernel_id=None: FakeColabRuntime(
                url, token, kernel_id=kernel_id, handler=handler
            )

        kid1, infer_res = kernel_step.run_phase(
            _conn(),
            phase="infer",
            runner="transformers",
            kernel_id="kern-warm",
            selection={"repo": "org/model", "revision": "a" * 40},
            payload={"prompt": "hi", "parameters": {"max_new_tokens": 16}},
            cancel_event=threading.Event(),
            runtime_factory=make_factory('{"done": true, "tokens": 5}'),
        )
        self.assertEqual(kid1, "kern-warm")
        self.assertEqual(infer_res, {"done": True, "tokens": 5})
        self.assertEqual(seen_calls[-1]["timeout"], 900.0)

        kid2, ret_res = kernel_step.run_phase(
            _conn(),
            phase="return",
            runner="transformers",
            kernel_id="kern-warm",
            selection={"repo": "org/model", "revision": "a" * 40},
            payload={},
            cancel_event=threading.Event(),
            runtime_factory=make_factory('{"text": "hello", "value": "hello", "tokens": 5, "artifacts": []}'),
        )
        self.assertEqual(kid2, "kern-warm")
        self.assertEqual(ret_res["text"], "hello")
        self.assertEqual(seen_calls[-1]["timeout"], 300.0)


class HfTokenInjectionTests(unittest.TestCase):
    def test_load_phase_injects_hf_token_privately_via_getpass_before_load_script(self):
        secret_token = "hf_PrivateReadToken987654321"
        received_stdin: list[str] = []
        created: list[FakeColabRuntime] = []

        def handler(rt, call):
            if len(rt.calls) == 1:
                self.assertTrue(call["allow_stdin"])
                self.assertIsNone(call["output_hook"])
                self.assertEqual(call["timeout"], 30)
                self.assertNotIn(secret_token, call["code"])
                self.assertIsNotNone(call["stdin_hook"])
                received_stdin.append(call["stdin_hook"]("HF token"))
                return []
            self.assertFalse(call["allow_stdin"])
            self.assertIsNotNone(call["output_hook"])
            self.assertNotIn(secret_token, call["code"])
            self.assertIn("has_hf_token = True", call["code"])
            out = {"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"gpu": "L4", "runner": "transformers"}\n'}
            call["output_hook"](out)
            return [out]

        def factory(url, token, kernel_id=None):
            rt = FakeColabRuntime(url, token, kernel_id=kernel_id, handler=handler)
            created.append(rt)
            return rt

        kid, res = kernel_step.run_phase(
            _conn(),
            phase="load",
            runner="transformers",
            kernel_id=None,
            selection={"repo": "org/gated", "revision": "b" * 40},
            payload={},
            cancel_event=threading.Event(),
            hf_token=secret_token,
            runtime_factory=factory,
        )

        self.assertEqual(kid, "kern-001")
        self.assertEqual(res["gpu"], "L4")
        self.assertEqual(received_stdin, [secret_token])
        self.assertEqual(len(created[0].calls), 2)
        self.assertEqual(created[0].stop_count, 1)

    def test_load_phase_raises_redacted_problem_502_when_hf_token_getpass_fails(self):
        secret_token = "hf_ShouldNeverLeak123456789"
        created: list[FakeColabRuntime] = []

        def handler(rt, call):
            return [
                {
                    "output_type": "error",
                    "ename": "StdinNotImplementedError",
                    "evalue": f"stdin disabled while reading {secret_token}",
                    "traceback": [f"\x1b[31mStdinNotImplementedError\x1b[0m: {secret_token}"],
                }
            ]

        def factory(url, token, kernel_id=None):
            rt = FakeColabRuntime(url, token, kernel_id=kernel_id, handler=handler)
            created.append(rt)
            return rt

        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.run_phase(
                _conn(),
                phase="load",
                runner="transformers",
                kernel_id=None,
                selection={"repo": "org/gated", "revision": "b" * 40},
                payload={},
                cancel_event=threading.Event(),
                hf_token=secret_token,
                runtime_factory=factory,
            )

        self.assertEqual(ctx.exception.status, 502)
        self.assertIn("StdinNotImplementedError", str(ctx.exception))
        self.assertIn("StdinNotImplementedError", str(ctx.exception.detail or ""))
        self.assertNotIn(secret_token, str(ctx.exception))
        self.assertNotIn(secret_token, str(ctx.exception.detail or ""))
        self.assertNotIn("\x1b[", str(ctx.exception.detail or ""))
        # Must NOT proceed to load script after getpass failure
        self.assertEqual(len(created[0].calls), 1)
        self.assertEqual(created[0].stop_count, 1)


def _exec_in_namespace(kernel_ns: dict):
    """Handler executing generated remote scripts in a real isolated Python namespace."""

    def handler(rt, call):
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        outputs = []
        try:
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                exec(compile(call["code"], "<remote_kernel>", "exec"), kernel_ns)
        except Exception as exc:
            err = {
                "output_type": "error",
                "ename": type(exc).__name__,
                "evalue": str(exc),
                "traceback": traceback.format_exception(type(exc), exc, exc.__traceback__),
            }
            outputs.append(err)
        out_text = stdout_buf.getvalue()
        err_text = stderr_buf.getvalue()
        if out_text:
            item = {"output_type": "stream", "name": "stdout", "text": out_text}
            outputs.insert(0, item)
            if call["output_hook"]:
                call["output_hook"](item)
        if err_text:
            item = {"output_type": "stream", "name": "stderr", "text": err_text}
            outputs.insert(0, item)
            if call["output_hook"]:
                call["output_hook"](item)
        return outputs

    return handler


class FileStagingTests(unittest.TestCase):
    def test_infer_stages_files_sanitizes_names_omits_duplicate_base64_and_cleans_temp_dir(self):
        kernel_ns: dict = {}
        seen_scripts: list[str] = []

        def factory(url, token, kernel_id=None):
            base_handler = _exec_in_namespace(kernel_ns)

            def recording_handler(rt, call):
                seen_scripts.append(call["code"])
                return base_handler(rt, call)

            return FakeColabRuntime(url, token, kernel_id=kernel_id, handler=recording_handler)

        # Load custom runner state into the isolated kernel namespace.
        kernel_step.run_phase(
            _conn(),
            phase="load",
            runner="custom",
            kernel_id=None,
            selection={"repo": "local/demo", "source": "custom"},
            payload={},
            cancel_event=threading.Event(),
            custom_load_code="STATE['ready'] = True",
            runtime_factory=factory,
        )

        raw_img_a = b"\x89PNG\r\n\x1a\nimgA-payload-bytes"
        raw_img_b = b"\x89PNG\r\n\x1a\nimgB-different-bytes"
        raw_txt = b"hello multimodal world"
        b64_a = base64.b64encode(raw_img_a).decode("ascii")
        b64_b = base64.b64encode(raw_img_b).decode("ascii")
        b64_txt = base64.b64encode(raw_txt).decode("ascii")

        custom_infer = (
            "import os\n"
            "observed = []\n"
            "for item in INPUT_FILES:\n"
            "    with open(item['path'], 'rb') as rf:\n"
            "        data = rf.read()\n"
            "    observed.append({'name': item['name'], 'mime': item['mime'], 'path': item['path'], 'len': len(data), 'data': data.decode('latin1')})\n"
            "STATE['stage_dir'] = os.path.dirname(INPUT_FILES[0]['path'])\n"
            "STATE['payload_keys'] = sorted(PAYLOAD.keys())\n"
            "RESULT = observed\n"
        )

        _, infer_res = kernel_step.run_phase(
            _conn(),
            phase="infer",
            runner="custom",
            kernel_id="kern-001",
            selection={"repo": "local/demo", "source": "custom"},
            payload={
                "prompt": "inspect",
                "image_base64": b64_a,
                "files": [
                    {"name": "../../etc/evil photo (1).png", "mime": "image/png", "base64": b64_a},
                    {"name": "sub\\evil photo (1).png", "mime": "image/png", "base64": b64_b},
                    {"name": "../notes.txt", "mime": "text/plain", "base64": b64_txt},
                ],
            },
            cancel_event=threading.Event(),
            custom_infer_code=custom_infer,
            runtime_factory=factory,
        )
        self.assertTrue(infer_res["done"])

        # Temp staging directory MUST have been removed after infer finished.
        stage_dir = kernel_ns["_PANEL_STATE"]["state"]["stage_dir"]
        self.assertTrue(stage_dir.startswith("/tmp/panel-in-"))
        self.assertFalse(os.path.exists(stage_dir))

        # Raw base64 files array and redundant image_base64 MUST NOT be duplicated into PAYLOAD.
        self.assertNotIn("files", kernel_ns["_PANEL_STATE"]["state"]["payload_keys"])
        self.assertNotIn("image_base64", kernel_ns["_PANEL_STATE"]["state"]["payload_keys"])
        infer_script = seen_scripts[-1]
        self.assertEqual(infer_script.count(b64_a), 1)
        self.assertEqual(infer_script.count(b64_b), 1)

        # Verify return phase yields exact decoded bytes and safe unique basenames.
        _, ret_res = kernel_step.run_phase(
            _conn(),
            phase="return",
            runner="custom",
            kernel_id="kern-001",
            selection={"repo": "local/demo", "source": "custom"},
            payload={},
            cancel_event=threading.Event(),
            runtime_factory=factory,
        )
        observed = ret_res["value"]
        self.assertEqual(len(observed), 3)
        self.assertEqual(observed[0]["data"].encode("latin1"), raw_img_a)
        self.assertEqual(observed[1]["data"].encode("latin1"), raw_img_b)
        self.assertEqual(observed[2]["data"].encode("latin1"), raw_txt)
        # All paths stay inside stage_dir with distinct basenames and no traversal,
        # while entry["name"] preserves the clean basename (without the 00_ index prefix)
        # so artifact_refs / filename lookups match verbatim.
        self.assertEqual(observed[2]["name"], "notes.txt")
        paths = [item["path"] for item in observed]
        self.assertEqual(len(set(paths)), 3)
        for p in paths:
            self.assertEqual(os.path.dirname(p), stage_dir)
            self.assertNotIn("..", os.path.basename(p))
            self.assertNotIn(" ", os.path.basename(p))

    def test_infer_cleans_staged_temp_dir_even_when_remote_execution_raises(self):
        kernel_ns: dict = {}

        def factory(url, token, kernel_id=None):
            return FakeColabRuntime(url, token, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns))

        kernel_step.run_phase(
            _conn(),
            phase="load",
            runner="custom",
            kernel_id=None,
            selection={"repo": "local/demo", "source": "custom"},
            payload={},
            cancel_event=threading.Event(),
            custom_load_code="STATE['ready'] = True",
            runtime_factory=factory,
        )

        failing_infer = (
            "import os\n"
            "STATE['stage_dir'] = os.path.dirname(INPUT_FILES[0]['path'])\n"
            "assert os.path.isfile(INPUT_FILES[0]['path'])\n"
            "raise RuntimeError('inference exploded')\n"
        )

        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.run_phase(
                _conn(),
                phase="infer",
                runner="custom",
                kernel_id="kern-001",
                selection={"repo": "local/demo", "source": "custom"},
                payload={
                    "files": [
                        {
                            "name": "clip.bin",
                            "mime": "application/octet-stream",
                            "base64": base64.b64encode(b"abc123").decode("ascii"),
                        }
                    ]
                },
                cancel_event=threading.Event(),
                custom_infer_code=failing_infer,
                runtime_factory=factory,
            )

        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.code, "remote_execution_error")
        self.assertIn("inference exploded", str(ctx.exception))
        stage_dir = kernel_ns["_PANEL_STATE"]["state"]["stage_dir"]
        self.assertFalse(os.path.exists(stage_dir))

    def test_infer_preserves_legacy_image_base64_when_no_image_in_files(self):
        kernel_ns: dict = {}

        def factory(url, token, kernel_id=None):
            return FakeColabRuntime(url, token, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns))

        kernel_step.run_phase(
            _conn(),
            phase="load",
            runner="custom",
            kernel_id=None,
            selection={"repo": "local/demo", "source": "custom"},
            payload={},
            cancel_event=threading.Event(),
            custom_load_code="",
            runtime_factory=factory,
        )

        legacy_b64 = base64.b64encode(b"fake-png-data").decode("ascii")
        kernel_step.run_phase(
            _conn(),
            phase="infer",
            runner="custom",
            kernel_id="kern-001",
            selection={"repo": "local/demo", "source": "custom"},
            payload={
                "image_base64": legacy_b64,
                "files": [
                    {
                        "name": "prompt.txt",
                        "mime": "text/plain",
                        "base64": base64.b64encode(b"caption me").decode("ascii"),
                    }
                ],
            },
            cancel_event=threading.Event(),
            custom_infer_code="RESULT = {'has_legacy': PAYLOAD.get('image_base64'), 'count': len(INPUT_FILES)}",
            runtime_factory=factory,
        )
        _, ret_res = kernel_step.run_phase(
            _conn(),
            phase="return",
            runner="custom",
            kernel_id="kern-001",
            selection={"repo": "local/demo", "source": "custom"},
            payload={},
            cancel_event=threading.Event(),
            runtime_factory=factory,
        )
        self.assertEqual(ret_res["value"], {"has_legacy": legacy_b64, "count": 1})

    def test_infer_rejects_invalid_files_base64_with_problem_400_without_connecting(self):
        called = False

        def factory(url, token, kernel_id=None):
            nonlocal called
            called = True
            return FakeColabRuntime(url, token, kernel_id=kernel_id)

        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.run_phase(
                _conn(),
                phase="infer",
                runner="transformers",
                kernel_id="kern-001",
                selection={"repo": "org/m"},
                payload={"files": [{"name": "bad.png", "mime": "image/png", "base64": "!!!not-base64!!!"}]},
                cancel_event=threading.Event(),
                runtime_factory=factory,
            )

        self.assertEqual(ctx.exception.status, 400)
        self.assertFalse(called)


class FakeWsClient:
    """Minimal Jupyter wsclient boundary fake supporting session.msg & stdin_channel.send."""

    class _Session:
        def msg(self, msg_type, content):
            return {"header": {"msg_type": msg_type}, "content": content}

    class _Channel:
        def __init__(self):
            self.sent: list[dict] = []

        def send(self, msg):
            self.sent.append(msg)

    def __init__(self):
        self.session = self._Session()
        self.stdin_channel = self._Channel()


def _dfs_ephemeral_msg(msg_id="colab-msg-42"):
    return {
        "msg_type": "colab_request",
        "header": {"msg_id": "hdr-1", "msg_type": "colab_request"},
        "metadata": {"colab_msg_id": msg_id},
        "content": {"request": {"authType": "dfs_ephemeral"}},
    }


class MountDriveTests(unittest.TestCase):
    def test_mount_drive_rejects_invalid_cache_dir_before_connecting(self):
        called = False

        def factory(url, token, kernel_id=None):
            nonlocal called
            called = True
            return FakeColabRuntime(url, token, kernel_id=kernel_id)

        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.mount_drive(
                _conn(),
                kernel_id=None,
                drive_cache_dir="/etc/passwd",
                session=object(),
                cancel_event=threading.Event(),
                runtime_factory=factory,
            )

        self.assertEqual(ctx.exception.status, 400)
        self.assertFalse(called)

    def test_mount_drive_reuses_already_mounted_drive_and_creates_all_unified_subdirs(self):
        propagator_called = False

        def propagator(session, endpoint):
            nonlocal propagator_called
            propagator_called = True
            return {"authorized": True}

        with tempfile.TemporaryDirectory() as tmpdir:
            cache_dir = "/content/drive/MyDrive/my-cache"
            expected_subdirs = runners.drive_cache_subdirs(cache_dir)
            real_makedirs = os.makedirs
            real_isdir = os.path.isdir
            real_ismount = os.path.ismount

            def fake_ismount(path):
                return True if path == "/content/drive" else real_ismount(path)

            def fake_isdir(path):
                return True if path == "/content/drive/MyDrive" else real_isdir(path)

            def fake_makedirs(path, exist_ok=False):
                if path.startswith("/content/drive/MyDrive"):
                    rel = path.removeprefix("/content/drive/MyDrive").lstrip("/")
                    return real_makedirs(os.path.join(tmpdir, rel), exist_ok=exist_ok)
                return real_makedirs(path, exist_ok=exist_ok)

            kernel_ns: dict = {}

            def factory(url, token, kernel_id=None):
                return FakeColabRuntime(url, token, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns))

            with (
                patch("os.path.ismount", side_effect=fake_ismount),
                patch("os.path.isdir", side_effect=fake_isdir),
                patch("os.makedirs", side_effect=fake_makedirs),
            ):
                kid, res = kernel_step.mount_drive(
                    _conn(),
                    kernel_id="kern-drive",
                    drive_cache_dir=cache_dir,
                    session=object(),
                    cancel_event=threading.Event(),
                    runtime_factory=factory,
                    drive_propagator=propagator,
                )

            self.assertEqual(kid, "kern-drive")
            self.assertTrue(res["mounted"])
            self.assertTrue(res["reused"])
            self.assertEqual(res["cache_dir"], cache_dir)
            self.assertFalse(propagator_called)
            for key, remote_sub in expected_subdirs.items():
                rel = remote_sub.removeprefix("/content/drive/MyDrive").lstrip("/")
                self.assertTrue(os.path.isdir(os.path.join(tmpdir, rel)), f"missing subdir {key}: {remote_sub}")

    def test_mount_drive_fresh_mount_handles_dfs_ephemeral_and_ignores_unrelated_requests(self):
        fake_session = object()
        propagator_args: list[tuple] = []
        wsclient = FakeWsClient()
        hook_results: list[bool] = []
        logs: list[str] = []

        def propagator(session, endpoint):
            propagator_args.append((session, endpoint))
            return {"authorized": True}

        def handler(rt, call):
            self.assertTrue(call["allow_stdin"])
            self.assertEqual(call["timeout"], 180.0)
            self.assertIsNotNone(rt.colab_request_hook)
            # Non-dfs_ephemeral message must NOT be intercepted.
            unrelated = {
                "msg_type": "colab_request",
                "metadata": {"colab_msg_id": "other-1"},
                "content": {"request": {"authType": "other_type"}},
            }
            hook_results.append(bool(rt.colab_request_hook(unrelated, wsclient)))
            # dfs_ephemeral message MUST be intercepted and answered.
            hook_results.append(bool(rt.colab_request_hook(_dfs_ephemeral_msg("msg-99"), wsclient)))
            return [
                {"output_type": "stream", "name": "stdout", "text": "Mounted at /content/drive\n"},
                {
                    "output_type": "stream",
                    "name": "stdout",
                    "text": (
                        'COLAB_RESULT {"mounted": true, "reused": false, '
                        f'"cache_dir": "{runners.DEFAULT_DRIVE_CACHE_DIR}"}}\n'
                    ),
                },
            ]

        created: list[FakeColabRuntime] = []

        def factory(url, token, kernel_id=None):
            rt = FakeColabRuntime(url, token, kernel_id=kernel_id, handler=handler)
            created.append(rt)
            return rt

        kid, res = kernel_step.mount_drive(
            _conn(),
            kernel_id=None,
            drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
            session=fake_session,
            cancel_event=threading.Event(),
            on_log=logs.append,
            runtime_factory=factory,
            drive_propagator=propagator,
        )

        self.assertEqual(kid, "kern-001")
        self.assertEqual(res["mounted"], True)
        self.assertEqual(res["reused"], False)
        self.assertEqual(hook_results, [False, True])
        self.assertEqual(propagator_args, [(fake_session, "m-s-test-ep")])
        self.assertEqual(len(wsclient.stdin_channel.sent), 1)
        reply = wsclient.stdin_channel.sent[0]
        self.assertEqual(reply["header"]["msg_type"], "input_reply")
        self.assertEqual(reply["content"], {"value": {"type": "colab_reply", "colab_msg_id": "msg-99"}})
        self.assertEqual(reply["parent_header"], {"msg_id": "hdr-1", "msg_type": "colab_request"})
        self.assertTrue(any("Mounted at /content/drive" in line for line in logs))
        self.assertTrue(all("COLAB_RESULT" not in line for line in logs))
        self.assertEqual(created[0].stop_count, 1)

    def test_mount_drive_returns_428_with_intact_auth_url_and_sends_colab_reply_on_first_consent(self):
        auth_url = "https://accounts.google.com/o/oauth2/auth?client_id=abc&scope=drive&state=xyz"
        wsclient = FakeWsClient()
        logs: list[str] = []

        def propagator(session, endpoint):
            return {"authorized": False, "auth_url": auth_url}

        def handler(rt, call):
            intercepted = rt.colab_request_hook(_dfs_ephemeral_msg("msg-auth"), wsclient)
            self.assertTrue(intercepted)
            # Simulate socket closing after hook stops runtime.
            raise RuntimeError("Connection was lost.")

        created: list[FakeColabRuntime] = []

        def factory(url, token, kernel_id=None):
            rt = FakeColabRuntime(url, token, kernel_id=kernel_id, handler=handler)
            created.append(rt)
            return rt

        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.mount_drive(
                _conn(),
                kernel_id="kern-1",
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=threading.Event(),
                on_log=logs.append,
                runtime_factory=factory,
                drive_propagator=propagator,
            )

        self.assertEqual(ctx.exception.status, 428)
        self.assertEqual(ctx.exception.code, "drive_auth_required")
        self.assertEqual(ctx.exception.detail, {"auth_url": auth_url})
        # colab_reply MUST have been sent so the remote kernel does not hang.
        self.assertEqual(len(wsclient.stdin_channel.sent), 1)
        self.assertEqual(
            wsclient.stdin_channel.sent[0]["content"],
            {"value": {"type": "colab_reply", "colab_msg_id": "msg-auth"}},
        )
        self.assertTrue(created[0].stopped.is_set())

    def test_mount_drive_surfaces_propagator_problem_and_unexpected_exception_without_hanging_kernel(self):
        wsclient_1 = FakeWsClient()

        def raising_problem(session, endpoint):
            raise colab_backend.Problem(
                403,
                "Drive 凭据校验失败",
                code="drive_propagation_failed",
                detail="account mismatch",
            )

        def handler_1(rt, call):
            rt.colab_request_hook(_dfs_ephemeral_msg("msg-p"), wsclient_1)
            return []

        with self.assertRaises(colab_backend.Problem) as ctx1:
            kernel_step.mount_drive(
                _conn(),
                kernel_id="kern-1",
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler_1),
                drive_propagator=raising_problem,
            )

        self.assertEqual(ctx1.exception.status, 403)
        self.assertEqual(ctx1.exception.code, "drive_propagation_failed")
        self.assertEqual(len(wsclient_1.stdin_channel.sent), 1)

        wsclient_2 = FakeWsClient()

        def raising_runtime(session, endpoint):
            raise RuntimeError("unexpected boom ya29.superSecretToken999")

        def handler_2(rt, call):
            rt.colab_request_hook(_dfs_ephemeral_msg("msg-u"), wsclient_2)
            return []

        with self.assertRaises(colab_backend.Problem) as ctx2:
            kernel_step.mount_drive(
                _conn(),
                kernel_id="kern-1",
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler_2),
                drive_propagator=raising_runtime,
            )

        self.assertEqual(ctx2.exception.status, 502)
        self.assertEqual(ctx2.exception.code, "drive_mount_failed")
        self.assertNotIn("ya29.superSecretToken999", str(ctx2.exception.detail or ""))
        self.assertIn("unexpected boom", str(ctx2.exception.detail or ""))
        self.assertEqual(len(wsclient_2.stdin_channel.sent), 1)

    def test_mount_drive_surfaces_remote_kernel_error_as_drive_mount_failed(self):
        def handler(rt, call):
            return [
                {
                    "output_type": "error",
                    "ename": "ValueError",
                    "evalue": "mount failed with hf_SecretMount123456",
                    "traceback": ["\x1b[1;31mValueError\x1b[0m: mount failed with hf_SecretMount123456"],
                }
            ]

        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.mount_drive(
                _conn(),
                kernel_id="kern-1",
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler),
            )

        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.code, "drive_mount_failed")
        self.assertIn("ValueError", str(ctx.exception))
        self.assertNotIn("hf_SecretMount123456", str(ctx.exception))
        self.assertNotIn("hf_SecretMount123456", str(ctx.exception.detail or ""))
        self.assertNotIn("\x1b[", str(ctx.exception.detail or ""))


class CancellationTests(unittest.TestCase):
    def test_pre_cancelled_run_phase_and_mount_drive_raise_cancelled_without_connecting(self):
        called = False

        def factory(url, token, kernel_id=None):
            nonlocal called
            called = True
            return FakeColabRuntime(url, token, kernel_id=kernel_id)

        ev = threading.Event()
        ev.set()

        with self.assertRaises(kernel_step.Cancelled):
            kernel_step.run_phase(
                _conn(),
                phase="load",
                runner="transformers",
                kernel_id=None,
                selection={"repo": "org/m"},
                payload={},
                cancel_event=ev,
                runtime_factory=factory,
            )

        with self.assertRaises(kernel_step.Cancelled):
            kernel_step.mount_drive(
                _conn(),
                kernel_id=None,
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=ev,
                runtime_factory=factory,
            )

        self.assertFalse(called)

    def test_mid_execution_cancel_stops_runtime_promptly_and_raises_cancelled_in_run_phase(self):
        cancel_event = threading.Event()
        entered = threading.Event()
        created: list[FakeColabRuntime] = []

        def blocking_handler(rt, call):
            entered.set()
            if rt.stopped.wait(timeout=2.0):
                raise RuntimeError("Connection was lost.")
            return [{"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"done": true}\n'}]

        def factory(url, token, kernel_id=None):
            rt = FakeColabRuntime(url, token, kernel_id=kernel_id, handler=blocking_handler)
            created.append(rt)
            return rt

        def trigger_cancel():
            entered.wait(timeout=1.0)
            cancel_event.set()

        canceller = threading.Thread(target=trigger_cancel, daemon=True)
        canceller.start()
        t0 = time.monotonic()
        with self.assertRaises(kernel_step.Cancelled):
            kernel_step.run_phase(
                _conn(),
                phase="infer",
                runner="transformers",
                kernel_id="kern-1",
                selection={"repo": "org/m"},
                payload={"prompt": "hi"},
                cancel_event=cancel_event,
                runtime_factory=factory,
            )
        elapsed = time.monotonic() - t0
        canceller.join(timeout=1.0)

        self.assertLess(elapsed, 1.0)
        self.assertTrue(created[0].stopped.is_set())
        self.assertEqual(created[0].stop_count, 1)

    def test_mid_execution_cancel_stops_runtime_promptly_and_raises_cancelled_in_mount_drive(self):
        cancel_event = threading.Event()
        entered = threading.Event()
        created: list[FakeColabRuntime] = []

        def blocking_handler(rt, call):
            entered.set()
            if rt.stopped.wait(timeout=2.0):
                raise RuntimeError("Socket closed by stop")
            return []

        def factory(url, token, kernel_id=None):
            rt = FakeColabRuntime(url, token, kernel_id=kernel_id, handler=blocking_handler)
            created.append(rt)
            return rt

        def trigger_cancel():
            entered.wait(timeout=1.0)
            cancel_event.set()

        canceller = threading.Thread(target=trigger_cancel, daemon=True)
        canceller.start()
        t0 = time.monotonic()
        with self.assertRaises(kernel_step.Cancelled):
            kernel_step.mount_drive(
                _conn(),
                kernel_id="kern-1",
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=cancel_event,
                runtime_factory=factory,
            )
        elapsed = time.monotonic() - t0
        canceller.join(timeout=1.0)

        self.assertLess(elapsed, 1.0)
        self.assertTrue(created[0].stopped.is_set())
        self.assertEqual(created[0].stop_count, 1)

    def test_mount_drive_wakes_execute_interactive_immediately_when_drive_auth_required(self):
        """Regression: stop_once() must clear connection_ready and signal _message_received
        so jupyter_kernel_client.execute_interactive() exits immediately instead of hanging 180s."""

        class BlockingWS(FakeWsClient):
            def __init__(self):
                super().__init__()
                self.connection_ready = threading.Event()
                self.connection_ready.set()
                self._message_received = threading.Event()
                self.connection_thread = None
                self.socket_closed = False
                self.kernel_socket = type("Sock", (), {"close": lambda _s: setattr(self, "socket_closed", True)})()

        ws = BlockingWS()
        stop_threads: list[threading.Thread] = []

        def blocking_handler(rt, call):
            rt._kernel_client = type("KC", (), {"_manager": type("M", (), {"client": ws})()})()
            orig_stop = rt.stop

            def tracked_stop():
                stop_threads.append(threading.current_thread())
                orig_stop()

            rt.stop = tracked_stop

            def fire_hook():
                ws.connection_thread = threading.current_thread()
                msg = {
                    "header": {"msg_id": "m-auth-1"},
                    "metadata": {"colab_msg_id": "c-1"},
                    "content": {"request": {"authType": "dfs_ephemeral"}},
                }
                rt.colab_request_hook(msg, ws)

            t = threading.Thread(target=fire_hook, daemon=True)
            t.start()
            # Simulate jupyter_kernel_client.wsclient.execute_interactive waiting on _message_received
            ws._message_received.wait(timeout=5.0)
            t.join(timeout=1.0)
            if not ws.connection_ready.is_set():
                raise RuntimeError("Connection was lost.")
            raise TimeoutError("Hung waiting for message")

        t0 = time.monotonic()
        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.mount_drive(
                _conn(),
                kernel_id="kern-1",
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=blocking_handler),
                drive_propagator=lambda sess, ep: {"authorized": False, "auth_url": "https://accounts.google.com/o/oauth2/v2/auth?x=1"},
                timeout=5.0,
            )
        elapsed = time.monotonic() - t0
        self.assertLess(elapsed, 0.5)
        self.assertTrue(ws.socket_closed)
        # rt.stop() must run on the worker thread (in finally), never on ws.connection_thread
        self.assertEqual(stop_threads, [threading.current_thread()])
        self.assertEqual(ctx.exception.status, 428)
        self.assertEqual(ctx.exception.code, "drive_auth_required")
        self.assertEqual(ctx.exception.detail, {"auth_url": "https://accounts.google.com/o/oauth2/v2/auth?x=1"})

    def test_mount_drive_auto_resumes_in_place_after_browser_auth_completes(self):
        wsclient = FakeWsClient()
        auth_events: list[str | None] = []
        calls = {"n": 0}
        auth_url = "https://accounts.google.com/o/oauth2/v2/auth?client_id=auto"

        def propagator(sess, ep):
            calls["n"] += 1
            if calls["n"] == 1:
                return {"authorized": False, "auth_url": auth_url}
            return {"authorized": True}

        def handler(rt, call):
            rt.colab_request_hook(_dfs_ephemeral_msg("msg-auto"), wsclient)
            return [{"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"mounted": true, "reused": false}\n'}]

        kid, res = kernel_step.mount_drive(
            _conn(),
            kernel_id="kern-1",
            drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
            session=object(),
            cancel_event=threading.Event(),
            on_drive_auth=auth_events.append,
            runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler),
            drive_propagator=propagator,
            auth_wait_timeout=3.0,
            auth_poll_interval=0.05,
        )
        self.assertEqual(kid, "kern-1")
        self.assertTrue(res["mounted"])
        self.assertEqual(calls["n"], 2)
        self.assertEqual(auth_events, [auth_url, None])
        self.assertEqual(len(wsclient.stdin_channel.sent), 1)


class ErrorVisibilityTests(unittest.TestCase):
    def test_invalid_phase_raises_400_without_connecting(self):
        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.run_phase(
                _conn(),
                phase="bogus",
                runner="transformers",
                kernel_id=None,
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                runtime_factory=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not connect")),
            )
        self.assertEqual(ctx.exception.status, 400)
        self.assertEqual(ctx.exception.code, "invalid_phase")

    def test_timeout_transport_and_missing_result_propagate_structured_redacted_errors(self):
        # Timeout -> 504
        with self.assertRaises(colab_backend.Problem) as ctx_t:
            kernel_step.run_phase(
                _conn(),
                phase="infer",
                runner="transformers",
                kernel_id="k1",
                selection={"repo": "org/m"},
                payload={"prompt": "hi"},
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                    u, t, kernel_id=kernel_id, handler=lambda rt, call: (_ for _ in ()).throw(TimeoutError("idle 300s proxy-secret-token-9999"))
                ),
            )
        self.assertEqual(ctx_t.exception.status, 504)
        self.assertEqual(ctx_t.exception.code, "phase_timeout")
        self.assertNotIn("proxy-secret-token-9999", ctx_t.exception.detail)

        # Transport error -> 502 with cause
        with self.assertRaises(colab_backend.Problem) as ctx_tr:
            kernel_step.run_phase(
                _conn(),
                phase="load",
                runner="transformers",
                kernel_id="k1",
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                    u, t, kernel_id=kernel_id, handler=lambda rt, call: (_ for _ in ()).throw(OSError("ws reset hf_LeakSecret123456"))
                ),
            )
        self.assertEqual(ctx_tr.exception.status, 502)
        self.assertEqual(ctx_tr.exception.code, "kernel_transport_error")
        self.assertIn("ws reset", ctx_tr.exception.detail)
        self.assertNotIn("hf_LeakSecret123456", ctx_tr.exception.detail)

        # Missing COLAB_RESULT -> 502 with redacted stdout tail
        with self.assertRaises(colab_backend.Problem) as ctx_m:
            kernel_step.run_phase(
                _conn(),
                phase="return",
                runner="transformers",
                kernel_id="k1",
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                    u, t, kernel_id=kernel_id, handler=lambda rt, call: [{"output_type": "stream", "name": "stdout", "text": "only noise Bearer secret123\n"}]
                ),
            )
        self.assertEqual(ctx_m.exception.status, 502)
        self.assertEqual(ctx_m.exception.code, "missing_kernel_result")
        self.assertIn("only noise", ctx_m.exception.detail)
        self.assertNotIn("secret123", ctx_m.exception.detail)

    def test_remote_error_strips_ansi_and_redacts_secrets_in_traceback(self):
        def handler(rt, call):
            return [{
                "output_type": "error",
                "ename": "RuntimeError",
                "evalue": "\x1b[31mOOM with hf_SecretKey12345678\x1b[0m",
                "traceback": [
                    "\x1b[32mFile 'x.py', line 1\x1b[0m",
                    "RuntimeError: OOM with hf_SecretKey12345678 and proxy-secret-token-9999",
                ],
            }]

        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.run_phase(
                _conn(),
                phase="infer",
                runner="transformers",
                kernel_id="k1",
                selection={"repo": "org/m"},
                payload={"prompt": "hi"},
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler),
            )
        self.assertEqual(ctx.exception.status, 502)
        self.assertEqual(ctx.exception.code, "remote_execution_error")
        self.assertIn("RuntimeError", str(ctx.exception))
        self.assertNotIn("\x1b[", str(ctx.exception))
        self.assertNotIn("\x1b[", ctx.exception.detail)
        self.assertNotIn("hf_SecretKey12345678", str(ctx.exception))
        self.assertNotIn("hf_SecretKey12345678", ctx.exception.detail)
        self.assertNotIn("proxy-secret-token-9999", ctx.exception.detail)

    def test_run_phase_parses_colab_hud_stream_without_leaking_to_logs(self):
        def handler(rt, call):
            hook = call["output_hook"]
            chunks = [
                {"output_type": "stream", "name": "stdout", "text": "Epoch 1 start\nCOLAB_HU"},
                {"output_type": "stream", "name": "stdout", "text": 'D {"epoch": 1, "loss": 0.42}\n'},
                {"output_type": "stream", "name": "stdout", "text": "COLAB_HUD not-json\nDone\n"},
                {"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"done": true, "tokens": null}\n'},
            ]
            for c in chunks:
                hook(c)
            return chunks

        logs: list[str] = []
        hud_events: list[dict] = []
        kernel_step.run_phase(
            _conn(),
            phase="infer",
            runner="transformers",
            kernel_id="k1",
            selection={"repo": "org/m"},
            payload={"prompt": "train"},
            cancel_event=threading.Event(),
            on_log=logs.append,
            on_hud=hud_events.append,
            runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler),
        )
        self.assertEqual(hud_events, [{"epoch": 1, "loss": 0.42}])
        self.assertEqual(logs, ["Epoch 1 start", "Done"])

    def test_run_phase_retries_transient_websocket_connection_lost_before_output(self):
        attempts = {"n": 0}
        logs: list[str] = []

        def flaky_handler(rt, call):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("Connection was lost.")
            out = [{"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"done": true}\n'}]
            call["output_hook"](out[0])
            return out

        with patch.object(kernel_step, "_sleep_cancelable", return_value=False):
            kid, res = kernel_step.run_phase(
                _conn(),
                phase="load",
                runner="transformers",
                kernel_id="k1",
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                on_log=logs.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=flaky_handler),
            )
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(kid, "k1")
        self.assertEqual(res, {"done": True})
        self.assertTrue(any("reconnecting" in line for line in logs))

    def test_mount_drive_auto_recovers_after_broken_pipe_following_browser_auth(self):
        attempts = {"n": 0}
        prop_calls = {"n": 0}
        logs: list[str] = []
        auth_events: list[str | None] = []
        auth_url = "https://accounts.google.com/o/oauth2/v2/auth?client_id=brokenpipe"

        def propagator(sess, ep):
            prop_calls["n"] += 1
            if prop_calls["n"] == 1:
                return {"authorized": False, "auth_url": auth_url}
            return {"authorized": True}

        class BrokenPipeWs(FakeWsClient):
            def __init__(self, fail_send):
                super().__init__()
                if fail_send:
                    self.stdin_channel.send = lambda _msg: (_ for _ in ()).throw(BrokenPipeError(32, "Broken pipe"))

        def handler(rt, call):
            attempts["n"] += 1
            ws = BrokenPipeWs(fail_send=(attempts["n"] == 1))
            rt.colab_request_hook(_dfs_ephemeral_msg(f"msg-{attempts['n']}"), ws)
            if attempts["n"] == 1:
                raise RuntimeError("Connection was lost.")
            return [{"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"mounted": true, "reused": false}\n'}]

        with patch.object(kernel_step, "_sleep_cancelable", return_value=False):
            kid, res = kernel_step.mount_drive(
                _conn(),
                kernel_id="kern-1",
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=threading.Event(),
                on_log=logs.append,
                on_drive_auth=auth_events.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id or "kern-fresh", handler=handler),
                drive_propagator=propagator,
                auth_wait_timeout=3.0,
                auth_poll_interval=0.05,
            )
        self.assertEqual(attempts["n"], 2)
        self.assertEqual(kid, "kern-fresh")
        self.assertTrue(res["mounted"])
        self.assertEqual(auth_events, [auth_url, None])
        self.assertTrue(any("reconnecting to finish mount" in line for line in logs))

    def test_mount_drive_retries_transient_ws_handshake_error_before_hook(self):
        attempts = {"n": 0}
        logs: list[str] = []

        def flaky_mount_handler(rt, call):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("Connection was lost.")
            return [{"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"mounted": true, "reused": true}\n'}]

        with patch.object(kernel_step, "_sleep_cancelable", return_value=False):
            kid, res = kernel_step.mount_drive(
                _conn(),
                kernel_id="kern-1",
                drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
                session=object(),
                cancel_event=threading.Event(),
                on_log=logs.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=flaky_mount_handler),
                drive_propagator=lambda s, e: {"authorized": True},
            )
        self.assertEqual(attempts["n"], 2)
        self.assertTrue(res["mounted"])
        self.assertTrue(any("mount_drive kernel WebSocket blip" in line for line in logs))

    def test_mount_drive_with_drive_api_auth_injects_via_stdin_without_drive_mount_or_token_leak(self):
        seen_calls = []
        ws_inputs = []
        secret_tok = "ya29.secret_drive_api_access_token_xyz"

        class RealLikeWs:
            def input(self, val):
                ws_inputs.append(val)

        def api_handler(rt, call):
            seen_calls.append(call)
            if call.get("allow_stdin"):
                rt._kernel_client = type("KC", (), {"_manager": type("M", (), {"client": RealLikeWs()})()})()
                val = call["stdin_hook"]({"content": {"prompt": "Drive API auth", "password": True}})
                self.assertIn(secret_tok, val)
                self.assertIn("proj-1", val)
                return []
            # Script must NEVER embed the access token literal or call google.colab.drive.mount!
            self.assertNotIn(secret_tok, call["code"])
            self.assertNotIn("drive.mount", call["code"])
            out = [
                {"output_type": "stream", "name": "stdout", "text": f"[drive-api] ok token={secret_tok}\n"},
                {"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"mounted": true, "reused": false, "mode": "drive_api"}\n'},
            ]
            if call.get("output_hook"):
                for item in out:
                    call["output_hook"](item)
            return out

        logs: list[str] = []
        kid, res = kernel_step.mount_drive(
            _conn(),
            kernel_id="kern-1",
            drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
            session=object(),
            cancel_event=threading.Event(),
            on_log=logs.append,
            drive_api_auth={"access_token": secret_tok, "quota_project": "proj-1"},
            runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=api_handler),
            drive_propagator=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not call dfs_ephemeral propagator")),
        )
        self.assertEqual(kid, "kern-1")
        self.assertEqual(res["mode"], "drive_api")
        self.assertTrue(res["mounted"])
        self.assertEqual(len(seen_calls), 2)
        self.assertEqual(len(ws_inputs), 1, "stdin_hook must call ws.input() for real jupyter_kernel_client")
        self.assertIn(secret_tok, ws_inputs[0])
        self.assertTrue(all(secret_tok not in line for line in logs), f"token leaked in logs: {logs!r}")

    def test_heartbeat_is_silently_filtered_and_prevents_duplicate_execution_on_mid_run_ws_drop(self):
        attempts = 0

        def handler(rt, call):
            nonlocal attempts
            attempts += 1
            if call.get("output_hook"):
                call["output_hook"]({"output_type": "stream", "name": "stdout", "text": "COLAB_HEARTBEAT\n"})
                call["output_hook"]({"output_type": "stream", "name": "stdout", "text": "real log line\n"})
            raise RuntimeError("Connection was lost.")

        logs: list[str] = []
        with self.assertRaises(colab_backend.Problem) as ctx:
            kernel_step.run_phase(
                _conn(),
                phase="infer",
                runner="custom",
                kernel_id="kern-1",
                selection={"repo": "org/m"},
                payload={"prompt": "hi"},
                cancel_event=threading.Event(),
                custom_infer_code="RESULT = 'ok'",
                on_log=logs.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler),
            )
        self.assertEqual(ctx.exception.code, "kernel_transport_error")
        self.assertEqual(attempts, 1, "must NOT double-execute once kernel emitted COLAB_HEARTBEAT")
        self.assertEqual(logs, ["real log line"], "COLAB_HEARTBEAT must not clutter user logs")

    def test_chunked_colab_result_reassembles_large_artifacts_and_hides_chunk_lines_from_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            blob_path = Path(tmp) / "shape.glb"
            blob_bytes = bytes(range(256)) * 600  # 153,600 bytes (> 64 KiB base64)
            blob_path.write_bytes(blob_bytes)
            script = runners.build_return_script(chunk_bytes=1024)
            ns = {
                "_PANEL_OUTPUT": {
                    "text": "Reconstructed 3D mesh",
                    "value": {"ok": True},
                    "tokens": 128,
                    "artifacts": [
                        {"path": str(blob_path), "name": "shape.glb", "mime": "model/gltf-binary"},
                    ],
                }
            }
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(compile(script, "<chunked_return>", "exec"), ns, ns)
            raw_stdout = buf.getvalue()
            self.assertIn("COLAB_RESULT_BEGIN ", raw_stdout)
            self.assertIn("COLAB_RESULT_CHUNK ", raw_stdout)
            self.assertIn("COLAB_RESULT_END ", raw_stdout)

        def handler(rt, call):
            # Feed stdout in irregular fragments splitting mid-prefix and mid-chunk
            outputs = []
            for idx in range(0, len(raw_stdout), 97):
                item = {"output_type": "stream", "name": "stdout", "text": raw_stdout[idx : idx + 97]}
                outputs.append(item)
                if call.get("output_hook"):
                    call["output_hook"](item)
            return outputs

        logs: list[str] = []
        kid, res = kernel_step.run_phase(
            _conn(),
            phase="return",
            runner="custom",
            kernel_id="kern-chunk",
            selection={"repo": "org/m"},
            payload={},
            cancel_event=threading.Event(),
            on_log=logs.append,
            runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler),
        )
        self.assertEqual(kid, "kern-chunk")
        self.assertEqual(res["text"], "Reconstructed 3D mesh")
        self.assertEqual(res["tokens"], 128)
        self.assertEqual(len(res["artifacts"]), 1)
        self.assertEqual(base64.b64decode(res["artifacts"][0]["base64"]), blob_bytes)
        self.assertEqual(logs, [], "chunked COLAB_RESULT frames must never leak into user logs")

    def test_return_phase_retries_even_after_partial_output_and_interrupts_before_retry(self):
        attempts = 0
        interrupts = 0

        class _Mgr:
            def interrupt_kernel(self, timeout=8.0):
                nonlocal interrupts
                interrupts += 1

        class _Client:
            def __init__(self):
                self._manager = _Mgr()

        def handler(rt, call):
            nonlocal attempts
            attempts += 1
            rt._kernel_client = _Client()
            if attempts == 1:
                if call.get("output_hook"):
                    call["output_hook"]({"output_type": "stream", "name": "stdout", "text": "[drive-api] synced\n"})
                raise RuntimeError("Connection was lost.")
            out = [
                {"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"text": "recovered", "artifacts": []}\n'}
            ]
            if call.get("output_hook"):
                for item in out:
                    call["output_hook"](item)
            return out

        logs: list[str] = []
        with patch.object(kernel_step, "_sleep_cancelable", return_value=False):
            _, res = kernel_step.run_phase(
                _conn(),
                phase="return",
                runner="custom",
                kernel_id="kern-ret",
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                on_log=logs.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler),
            )
        self.assertEqual(attempts, 2)
        self.assertEqual(interrupts, 1)
        self.assertEqual(res["text"], "recovered")

    def test_cancel_sends_interrupt_kernel_to_stop_remote_gpu_work(self):
        interrupted = threading.Event()
        entered = threading.Event()

        class _Mgr:
            def interrupt_kernel(self, timeout=8.0):
                interrupted.set()

        class _Client:
            def __init__(self):
                self._manager = _Mgr()

        def handler(rt, call):
            rt._kernel_client = _Client()
            entered.set()
            rt.stopped.wait(timeout=2.0)
            raise RuntimeError("Connection was lost.")

        cancel_ev = threading.Event()
        logs: list[str] = []

        def _trigger_cancel():
            entered.wait(timeout=2.0)
            cancel_ev.set()

        t = threading.Thread(target=_trigger_cancel, daemon=True)
        t.start()
        with self.assertRaises(kernel_step.Cancelled):
            kernel_step.run_phase(
                _conn(),
                phase="infer",
                runner="custom",
                kernel_id="kern-cancel",
                selection={"repo": "org/m"},
                payload={"prompt": "go"},
                cancel_event=cancel_ev,
                custom_infer_code="RESULT = 'x'",
                on_log=logs.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(u, t, kernel_id=kernel_id, handler=handler),
            )
        t.join(timeout=2.0)
        self.assertTrue(interrupted.is_set(), "cancel MUST send interrupt_kernel to stop remote GPU execution")
        self.assertTrue(any("interrupt signal" in line for line in logs), f"expected interrupt log, got {logs!r}")

    def test_kernel_step_logs_follow_zh_locale_when_requested(self):
        logs_zh: list[str] = []
        kernel_step.mount_drive(
            _conn(),
            kernel_id="kern-zh",
            drive_cache_dir=runners.DEFAULT_DRIVE_CACHE_DIR,
            session=object(),
            cancel_event=threading.Event(),
            on_log=logs_zh.append,
            drive_api_auth={"access_token": "ya29.test_zh_token", "quota_project": ""},
            locale="zh",
            runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                u,
                t,
                kernel_id=kernel_id,
                handler=lambda rt, call: (
                    []
                    if call["allow_stdin"]
                    else [{"output_type": "stream", "name": "stdout", "text": 'COLAB_RESULT {"mounted": true, "mode": "drive_api"}\n'}]
                ),
            ),
        )
        self.assertTrue(any("正在直连 Google Drive API 缓存" in line for line in logs_zh), logs_zh)

    def test_wait_ws_handshake_handles_slow_connect_and_dead_thread(self):
        # 1. Slow handshake finishes while connection_thread is still alive -> returns True promptly
        ready = threading.Event()

        def _slow_open():
            time.sleep(0.08)
            ready.set()

        t_live = threading.Thread(target=_slow_open, daemon=True)
        t_live.start()

        class _SlowWs:
            connection_ready = ready
            connection_thread = t_live
            shutting_down = False

        self.assertTrue(kernel_step._wait_ws_handshake(_SlowWs(), max_wait=2.0))
        t_live.join(timeout=1.0)

        # 2. Dead connection_thread exits immediately without waiting for max_wait
        t_dead = threading.Thread(target=lambda: None, daemon=True)
        t_dead.start()
        t_dead.join(timeout=1.0)

        class _DeadWs:
            connection_ready = threading.Event()
            connection_thread = t_dead
            shutting_down = False

        t0 = time.monotonic()
        self.assertFalse(kernel_step._wait_ws_handshake(_DeadWs(), max_wait=5.0))
        self.assertLess(time.monotonic() - t0, 0.5)

    def test_probe_kernel_executes_against_panel_state_via_managed_runtime(self):
        kernel_ns = {"_PANEL_STATE": {"runner": "custom", "state": {"pipe": "loaded-pipe", "vram": 42}}}
        kid, res = kernel_step.probe_kernel(
            _conn(),
            "print('keys:', sorted(STATE.keys()), PANEL_STATE_KEYS)",
            kernel_id="kern-probe",
            runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                u, t, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns)
            ),
        )
        self.assertEqual(kid, "kern-probe")
        self.assertTrue(res["ok"], res)
        self.assertIn("['pipe', 'vram']", res["stdout"])
        self.assertIn("['runner', 'state']", res["stdout"])

    def test_return_phase_downloads_large_artifacts_via_http_files_with_inline_small_and_404_fallback(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            big_path = Path(tmp) / "clip.mp4"
            small_path = Path(tmp) / "meta.json"
            big_bytes = b"MP4DATA" * 4000  # 28 KiB (> 16 KiB threshold)
            small_bytes = b'{"ok":true}'  # 11 B (<= 16 KiB -> stays inline)
            big_path.write_bytes(big_bytes)
            small_path.write_bytes(small_bytes)

            # 1. Direct HTTP /files/ streaming succeeds (with retry after one transient 503)
            kernel_ns = {
                "_PANEL_STATE": {"runner": "custom"},
                "_PANEL_OUTPUT": {
                    "text": "done",
                    "value": {"ok": True},
                    "tokens": None,
                    "artifacts": [
                        {"path": str(big_path), "name": "clip.mp4", "mime": "video/mp4", "kind": "video"},
                        {"path": str(small_path), "name": "meta.json", "mime": "application/json", "kind": "file"},
                    ],
                },
            }
            seen_urls = []
            attempts = {"n": 0}

            class _FakeResp:
                def __init__(self, status_code, body=b"", headers=None):
                    self.status_code = status_code
                    self._body = body
                    self.headers = headers or {}

                def iter_content(self, chunk_size=262144):
                    for i in range(0, len(self._body), chunk_size):
                        yield self._body[i : i + chunk_size]

                def close(self):
                    pass

            class _FlakyHttp:
                def get(self, url, headers=None, timeout=None, stream=True):
                    seen_urls.append((url, dict(headers or {})))
                    attempts["n"] += 1
                    if attempts["n"] == 1:
                        return _FakeResp(503)
                    return _FakeResp(200, big_bytes, headers={"Content-Length": str(len(big_bytes))})

            logs: list[str] = []
            _, res = kernel_step.run_phase(
                _conn(),
                phase="return",
                runner="custom",
                kernel_id="kern-http",
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                on_log=logs.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                    u, t, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns)
                ),
                artifact_http_session=_FlakyHttp(),
            )
            self.assertEqual(len(seen_urls), 2, "must retry once on transient 503 and skip HTTP for small inline file")
            self.assertIn("/files/", seen_urls[0][0])
            self.assertEqual(seen_urls[0][1]["X-Colab-Runtime-Proxy-Token"], _conn()["token"])
            arts_by_name = {a["name"]: a for a in res["artifacts"]}
            self.assertEqual(arts_by_name["clip.mp4"]["bytes"], big_bytes)
            self.assertNotIn("base64", arts_by_name["clip.mp4"])
            self.assertEqual(base64.b64decode(arts_by_name["meta.json"]["base64"]), small_bytes)
            self.assertTrue(any("[http-files] Downloaded clip.mp4" in line for line in logs), logs)

            # 2. If /files/ returns 404, seamlessly falls back to inline WebSocket base64 without failing
            class _NotFoundHttp:
                def get(self, url, headers=None, timeout=None, stream=True):
                    return _FakeResp(404)

            fb_logs: list[str] = []
            _, res_fb = kernel_step.run_phase(
                _conn(),
                phase="return",
                runner="custom",
                kernel_id="kern-http",
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                on_log=fb_logs.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                    u, t, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns)
                ),
                artifact_http_session=_NotFoundHttp(),
            )
            fb_by_name = {a["name"]: a for a in res_fb["artifacts"]}
            self.assertEqual(base64.b64decode(fb_by_name["clip.mp4"]["base64"]), big_bytes)
            self.assertTrue(any("falling back to inline" in line for line in fb_logs), fb_logs)

    def test_parallel_http_range_download_handles_206_retries_hedging_200_fallback_and_404(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            big_path = Path(tmp) / "video.mp4"
            # 600 KiB (> 256 KiB parallel Range threshold -> 5 chunks of 128 KiB)
            big_bytes = bytes((i * 31 + (i >> 8)) & 0xFF for i in range(600 * 1024))
            big_path.write_bytes(big_bytes)

            class _FakeResp:
                def __init__(self, status_code, body=b"", headers=None):
                    self.status_code = status_code
                    self._body = body
                    self.headers = headers or {}

                def iter_content(self, chunk_size=262144):
                    for i in range(0, len(self._body), chunk_size):
                        yield self._body[i : i + chunk_size]

                def close(self):
                    pass

            # 1. Parallel 206 Range with one transient 503 + one truncated short read -> exact assembly
            seen_ranges: list[str] = []
            req_lock = threading.Lock()
            injected_faults = {"503": False, "short": False}

            class _RangeHttp:
                def get(self, url, headers=None, timeout=None, stream=True):
                    rng = (headers or {}).get("Range", "")
                    with req_lock:
                        seen_ranges.append(rng)
                        if rng.startswith("bytes=131072-") and not injected_faults["503"]:
                            injected_faults["503"] = True
                            return _FakeResp(503)
                        if rng.startswith("bytes=262144-") and not injected_faults["short"]:
                            injected_faults["short"] = True
                            return _FakeResp(206, big_bytes[262144:262200])
                    assert rng.startswith("bytes=")
                    s_str, e_str = rng[6:].split("-", 1)
                    s, e = int(s_str), int(e_str)
                    return _FakeResp(206, big_bytes[s : e + 1], headers={"Content-Range": f"bytes {s}-{e}/{len(big_bytes)}"})

            kernel_ns = {
                "_PANEL_STATE": {"runner": "custom"},
                "_PANEL_OUTPUT": {
                    "text": "done",
                    "value": {"ok": True},
                    "tokens": None,
                    "artifacts": [
                        {"path": str(big_path), "name": "video.mp4", "mime": "video/mp4", "kind": "video"},
                    ],
                },
            }
            logs: list[str] = []
            _, res = kernel_step.run_phase(
                _conn(),
                phase="return",
                runner="custom",
                kernel_id="kern-range",
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                on_log=logs.append,
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                    u, t, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns)
                ),
                artifact_http_session=_RangeHttp(),
            )
            self.assertEqual(res["artifacts"][0]["bytes"], big_bytes)
            self.assertGreaterEqual(len(seen_ranges), 7, "5 chunks + 2 injected retries")
            self.assertTrue(any("parallel" in line for line in logs), logs)

            # 2. Straggler hedging races a slow first request on chunk 0 and finishes fast
            chunk0_calls = {"n": 0}
            straggler_release = threading.Event()

            class _StragglerHttp:
                def get(self, url, headers=None, timeout=None, stream=True):
                    rng = (headers or {}).get("Range", "")
                    s_str, e_str = rng[6:].split("-", 1)
                    s, e = int(s_str), int(e_str)
                    if s == 0:
                        with req_lock:
                            chunk0_calls["n"] += 1
                            call_no = chunk0_calls["n"]
                        if call_no == 1:
                            straggler_release.wait(timeout=3.0)
                    return _FakeResp(206, big_bytes[s : e + 1])

            t0 = time.monotonic()
            hedged_res = kernel_step._download_remote_artifact_parallel(
                "https://proxy.example/files/tmp/video.mp4",
                {"X-Colab-Runtime-Proxy-Token": "tok"},
                expected_size=len(big_bytes),
                http_session=_StragglerHttp(),
                max_workers=4,
                hedge_after=0.05,
            )
            elapsed = time.monotonic() - t0
            straggler_release.set()
            self.assertIsNotNone(hedged_res)
            self.assertEqual(hedged_res[0], big_bytes)
            self.assertGreaterEqual(chunk0_calls["n"], 2, "must hedge slow straggler chunk")
            self.assertLess(elapsed, 2.0, "must complete promptly via hedge without waiting for 3s straggler")

            # 3. Server ignores Range (returns 200) -> completes cleanly without error
            class _NoRangeHttp:
                def get(self, url, headers=None, timeout=None, stream=True):
                    return _FakeResp(200, big_bytes, headers={"Content-Length": str(len(big_bytes))})

            got_200 = kernel_step._download_remote_artifact(
                _conn(),
                str(big_path),
                expected_size=len(big_bytes),
                http_session=_NoRangeHttp(),
            )
            self.assertEqual(got_200, big_bytes)

            # 4. 404 during parallel Range raises _ArtifactHttpUnavailable so run_phase falls back to inline WS
            class _NotFoundRangeHttp:
                def get(self, url, headers=None, timeout=None, stream=True):
                    return _FakeResp(404)

            _, res_fb = kernel_step.run_phase(
                _conn(),
                phase="return",
                runner="custom",
                kernel_id="kern-range-fb",
                selection={"repo": "org/m"},
                payload={},
                cancel_event=threading.Event(),
                runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                    u, t, kernel_id=kernel_id, handler=_exec_in_namespace(kernel_ns)
                ),
                artifact_http_session=_NotFoundRangeHttp(),
            )
            self.assertEqual(base64.b64decode(res_fb["artifacts"][0]["base64"]), big_bytes)

    def test_mid_infer_websocket_drop_recovers_via_http_journal_without_duplicate_logs_and_detects_real_crash(self):
        import io
        import json
        import re
        import shutil
        import sys
        import urllib.parse
        from pathlib import Path
        from unittest import mock

        class _LocalFilesHttp:
            def __init__(self, kernel_state_fn):
                self._kernel_state_fn = kernel_state_fn

            def get(self, url, headers=None, timeout=None, stream=False):
                parsed = urllib.parse.urlparse(url)
                path = urllib.parse.unquote(parsed.path)
                if "/api/kernels/" in path:
                    st = self._kernel_state_fn()
                    if st == "gone":
                        return type("R", (), {"status_code": 404, "content": b"", "json": lambda self: {}, "close": lambda self: None})()
                    body = json.dumps({"execution_state": st}).encode("utf-8")
                    return type("R", (), {"status_code": 200, "content": body, "json": lambda self: {"execution_state": st}, "close": lambda self: None})()
                idx = path.find("/files/")
                if idx == -1:
                    return type("R", (), {"status_code": 404, "content": b"", "close": lambda self: None})()
                fs_path = Path("/" + path[idx + len("/files/") :])
                if not fs_path.is_file():
                    return type("R", (), {"status_code": 404, "content": b"", "close": lambda self: None})()
                data = fs_path.read_bytes()
                rng = (headers or {}).get("Range")
                if rng and rng.startswith("bytes="):
                    start = int(rng[6:].split("-", 1)[0])
                    if start >= len(data):
                        return type("R", (), {"status_code": 416, "content": b"", "close": lambda self: None})()
                    return type("R", (), {"status_code": 206, "content": data[start:], "close": lambda self: None})()
                return type("R", (), {"status_code": 200, "content": data, "close": lambda self: None})()

        # 1. Remote infer script keeps running in background after WS drops mid-run -> recovers cleanly with live HUD & zero duplicate logs
        created_dirs: list[str] = []
        bg_threads: list[threading.Thread] = []
        bg_done = threading.Event()
        kernel_ns: dict = {
            "_PANEL_STATE": {
                "runner": "custom",
                "model": "org/video",
                "state": {},
                "cache_dirs": None,
                "drive_cache_dir": None,
            }
        }
        custom_infer = (
            "import time\n"
            "print('step-0 before drop', flush=True)\n"
            "emit_hud(step='0/2')\n"
            "time.sleep(0.25)\n"
            "print('step-1 after drop', flush=True)\n"
            "emit_hud(step='2/2')\n"
            "RESULT = {'text': 'video ok', 'value': {'frames': 89}}\n"
        )

        def dropping_handler(rt, call):
            code = call["code"]
            m = re.search(r"_exec_dir = '([^']+)'", code)
            if m:
                created_dirs.append(m.group(1))
            hook = call.get("output_hook")
            ws_alive = {"ok": True}
            first_seen = threading.Event()

            class _WsBridgeOut(io.StringIO):
                def write(self, s):
                    if ws_alive["ok"] and hook is not None and s:
                        hook({"output_type": "stream", "name": "stdout", "text": s})
                        if "0/2" in s:
                            first_seen.set()
                    return len(s)

                def flush(self):
                    pass

            def _run_remote():
                orig_out, orig_err = sys.stdout, sys.stderr
                sys.stdout = _WsBridgeOut()
                sys.stderr = _WsBridgeOut()
                try:
                    exec(compile(code, "<remote-ws-drop>", "exec"), kernel_ns)
                finally:
                    sys.stdout, sys.stderr = orig_out, orig_err
                    bg_done.set()

            t = threading.Thread(target=_run_remote, daemon=True)
            bg_threads.append(t)
            t.start()
            first_seen.wait(timeout=3.0)
            ws_alive["ok"] = False
            raise RuntimeError("Connection was lost.")

        logs: list[str] = []
        huds: list[dict] = []
        try:
            with mock.patch.object(kernel_step, "_HTTP_RECOVERY_POLL_SECONDS", 0.05):
                kid, res = kernel_step.run_phase(
                    _conn(),
                    phase="infer",
                    runner="custom",
                    kernel_id="kern-h3",
                    selection={"repo": "org/video"},
                    payload={"prompt": "dance"},
                    custom_infer_code=custom_infer,
                    cancel_event=threading.Event(),
                    on_log=logs.append,
                    on_hud=huds.append,
                    runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                        u, t, kernel_id=kernel_id, handler=dropping_handler
                    ),
                    artifact_http_session=_LocalFilesHttp(lambda: "idle" if bg_done.is_set() else "busy"),
                    locale="en",
                )
            for t in bg_threads:
                t.join(timeout=3.0)
            self.assertEqual(kid, "kern-h3")
            self.assertTrue(res.get("done"))
            self.assertEqual(logs.count("step-0 before drop"), 1, f"must not duplicate pre-drop logs: {logs}")
            self.assertIn("step-1 after drop", logs)
            self.assertTrue(any("tracking progress over HTTP" in l for l in logs), logs)
            self.assertTrue(any("recovered cleanly over HTTP" in l for l in logs), logs)
            self.assertTrue(any(h.get("step") == "2/2" for h in huds), huds)

            # 2. If kernel actually crashes (idle with no done.json), surfaces kernel_crashed instead of kernel_transport_error
            def crash_handler(rt, call):
                m = re.search(r"_exec_dir = '([^']+)'", call["code"])
                if m:
                    edir = Path(m.group(1))
                    edir.mkdir(parents=True, exist_ok=True)
                    (edir / "started.flag").write_text("99999")
                    created_dirs.append(str(edir))
                hook = call.get("output_hook")
                if hook:
                    hook({"output_type": "stream", "name": "stdout", "text": "starting denoise\n"})
                raise RuntimeError("Connection was lost.")

            with mock.patch.object(kernel_step, "_HTTP_RECOVERY_POLL_SECONDS", 0.02), mock.patch.object(
                kernel_step, "_HTTP_RECOVERY_KERNEL_CHECK_EVERY", 1
            ):
                with self.assertRaises(colab_backend.Problem) as crash_ctx:
                    kernel_step.run_phase(
                        _conn(),
                        phase="infer",
                        runner="custom",
                        kernel_id="kern-oom",
                        selection={"repo": "org/video"},
                        payload={"prompt": "dance"},
                        custom_infer_code="RESULT = {'text': 'never'}",
                        cancel_event=threading.Event(),
                        runtime_factory=lambda u, t, kernel_id=None: FakeColabRuntime(
                            u, t, kernel_id=kernel_id, handler=crash_handler
                        ),
                        artifact_http_session=_LocalFilesHttp(lambda: "idle"),
                        locale="en",
                    )
            self.assertEqual(crash_ctx.exception.code, "kernel_crashed")
        finally:
            for d in created_dirs:
                shutil.rmtree(d, ignore_errors=True)

    def test_stream_http_service_relays_real_sse_chunks_and_errors_cleanly(self):
        import io
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        received_bodies = []

        class _SseHandler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(length) if length else b""
                received_bodies.append((self.path, json.loads(body.decode("utf-8"))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for tok in ("Hello", " world", "!"):
                    frame = f'data: {json.dumps({"choices": [{"delta": {"content": tok}}]})}\n\n'.encode("utf-8")
                    self.wfile.write(frame)
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _SseHandler)
        port = srv.server_port
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()

        class _ExecRelayRuntime:
            """Mirrors real colab_cli.runtime.ColabRuntime: connects lazily via `kernel_client` (no `.connect()`)."""
            def __init__(self, url, token, kernel_id=None):
                self.url = url
                self.token = token
                self.kernel_id = kernel_id
                self.stopped = False
                self._kernel_client = None

            @property
            def kernel_client(self):
                if self._kernel_client is None:
                    self.kernel_id = self.kernel_id or "relay-k1"
                    ready = threading.Event()
                    ready.set()
                    ws = type("_WS", (), {"connection_ready": ready, "shutting_down": False})()
                    mgr = type("_Mgr", (), {"client": ws})()
                    self._kernel_client = type("_KC", (), {"_manager": mgr, "id": self.kernel_id})()
                return self._kernel_client

            def stop(self):
                self.stopped = True
                if self._kernel_client is not None:
                    self._kernel_client._manager.client.connection_ready.clear()

            def execute_code(self, code, output_hook=None, timeout=30.0):
                _ = self.kernel_client
                class _HookWriter(io.TextIOBase):
                    def write(self, s):
                        if s and output_hook:
                            output_hook({"output_type": "stream", "name": "stdout", "text": s})
                        return len(s)

                    def flush(self):
                        pass

                import sys as _sys

                old_stdout = _sys.stdout
                _sys.stdout = _HookWriter()
                try:
                    exec(compile(code, "<relay>", "exec"), {})
                finally:
                    _sys.stdout = old_stdout
                return []

        # Verify _ServiceRelayPool acquires & reuses ColabRuntime-style slots without .connect(),
        # even after heartbeat refreshes the runtime proxy token while the WS stays alive.
        pool = kernel_step._ServiceRelayPool(max_idle_per_ep=2)
        s1 = pool.acquire(_conn(), runtime_factory=_ExecRelayRuntime)
        self.assertEqual(s1.kernel_id, "relay-k1")
        self.assertTrue(s1.is_ws_alive())
        pool.release(s1, healthy=True)
        refreshed_conn = dict(_conn(), token="refreshed-proxy-token-999")
        s2 = pool.acquire(refreshed_conn, runtime_factory=_ExecRelayRuntime)
        self.assertIs(s2, s1)
        self.assertEqual(s2.token, "refreshed-proxy-token-999")
        pool.close_endpoint()
        s2.close(delete_kernel=False)
        self.assertFalse(s2.is_ws_alive())

        heads = []
        chunks = []
        try:
            res = kernel_step.stream_http_service(
                _conn(),
                port=port,
                method="POST",
                path="/v1/chat/completions",
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
                body=json.dumps({"model": "qwen4", "stream": True, "messages": [{"role": "user", "content": "hi"}]}).encode("utf-8"),
                on_head=lambda st, h: heads.append((st, h)),
                on_chunk=lambda c: chunks.append(c),
                runtime_factory=_ExecRelayRuntime,
            )
        finally:
            srv.shutdown()
            srv.server_close()

        self.assertEqual(res["status"], 200)
        self.assertTrue(res["ended"])
        self.assertEqual(len(heads), 1)
        self.assertEqual(heads[0][0], 200)
        self.assertIn("text/event-stream", heads[0][1].get("Content-Type", ""))
        full_sse = b"".join(chunks).decode("utf-8")
        self.assertIn('"Hello"', full_sse)
        self.assertIn('" world"', full_sse)
        self.assertIn("data: [DONE]", full_sse)
        self.assertEqual(received_bodies[0][0], "/v1/chat/completions")

        # Port validation & closed port surface clear structured Problem
        with self.assertRaises(colab_backend.Problem) as bad_port:
            kernel_step.stream_http_service(
                _conn(),
                port=80,
                method="GET",
                path="/health",
                on_head=lambda *a: None,
                on_chunk=lambda *a: None,
                runtime_factory=_ExecRelayRuntime,
            )
        self.assertEqual(bad_port.exception.code, "invalid_service_port")

        with self.assertRaises(colab_backend.Problem) as dead_ctx:
            kernel_step.stream_http_service(
                _conn(),
                port=port,
                method="GET",
                path="/health",
                on_head=lambda *a: None,
                on_chunk=lambda *a: None,
                runtime_factory=_ExecRelayRuntime,
            )
        self.assertEqual(dead_ctx.exception.code, "service_unreachable")

    def test_ws_framing_and_open_ws_service_full_duplex_over_comm_relay(self):
        import queue
        import socket
        import types

        # 1) Verify RFC 6455 accept calculation & frame roundtrip over socketpair
        self.assertEqual(
            kernel_step.ws_compute_accept("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=",
        )
        s1, s2 = socket.socketpair()
        try:
            pongs = []
            s1.sendall(kernel_step.ws_encode_frame(0x9, b"ping-data", masked=True))
            s1.sendall(kernel_step.ws_encode_frame(0x1, "你好 WS".encode("utf-8"), masked=True))
            s1.sendall(kernel_step.ws_encode_frame(0x2, b"\x00\x01\xff\xfe", masked=True))
            s1.sendall(kernel_step.ws_encode_frame(0x8, b"\x03\xe8bye", masked=True))
            m1 = kernel_step.ws_read_message(s2, expect_masked=True, on_ping=pongs.append)
            m2 = kernel_step.ws_read_message(s2, expect_masked=True)
            m3 = kernel_step.ws_read_message(s2, expect_masked=True)
            self.assertEqual(pongs, [b"ping-data"])
            self.assertEqual(m1, ("text", "你好 WS"))
            self.assertEqual(m2, ("bin", b"\x00\x01\xff\xfe"))
            self.assertEqual(m3, ("close", (1000, "bye")))
        finally:
            s1.close()
            s2.close()

        # 2) Spin up a real loopback RFC 6455 echo server and run the ACTUAL _build_ws_relay_script!
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(4)
        ws_port = srv_sock.getsockname()[1]
        srv_paths = []
        srv_stop = threading.Event()

        def _ws_echo_server():
            srv_sock.settimeout(0.5)
            while not srv_stop.is_set():
                try:
                    conn, _ = srv_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                try:
                    buf = bytearray()
                    while b"\r\n\r\n" not in buf:
                        c = conn.recv(4096)
                        if not c:
                            break
                        buf.extend(c)
                    head = bytes(buf[: buf.index(b"\r\n\r\n")]).decode("latin-1")
                    lines = head.split("\r\n")
                    srv_paths.append(lines[0].split(" ")[1])
                    hdrs = {k.strip().lower(): v.strip() for ln in lines[1:] if ":" in ln for k, v in [ln.split(":", 1)]}
                    acc = kernel_step.ws_compute_accept(hdrs["sec-websocket-key"])
                    conn.sendall(
                        (
                            "HTTP/1.1 101 Switching Protocols\r\n"
                            "Upgrade: websocket\r\n"
                            "Connection: Upgrade\r\n"
                            f"Sec-WebSocket-Accept: {acc}\r\n"
                            "Sec-WebSocket-Protocol: voice.v1\r\n\r\n"
                        ).encode("ascii")
                    )
                    conn.settimeout(2.0)
                    while not srv_stop.is_set():
                        m = kernel_step.ws_read_message(conn, expect_masked=True)
                        if m is None or m[0] == "close":
                            conn.sendall(kernel_step.ws_encode_frame(0x8, b"\x03\xe8ok", masked=False))
                            break
                        if m[0] == "text":
                            conn.sendall(kernel_step.ws_encode_frame(0x1, ("ECHO:" + m[1]).encode("utf-8"), masked=False))
                        elif m[0] == "bin":
                            conn.sendall(kernel_step.ws_encode_frame(0x2, b"BIN:" + m[1], masked=False))
                except Exception:
                    pass
                finally:
                    try:
                        conn.close()
                    except Exception:
                        pass

        srv_t = threading.Thread(target=_ws_echo_server, daemon=True)
        srv_t.start()

        iopub_q = queue.Queue()
        comm_registry = {}

        class _FakeComm:
            def __init__(self, target_name="", comm_id=""):
                self.comm_id = comm_id
                self._msg_cb = None
                self._close_cb = None
                comm_registry[comm_id] = self

            def on_msg(self, cb):
                self._msg_cb = cb

            def on_close(self, cb):
                self._close_cb = cb

            def send(self, data):
                iopub_q.put({"header": {"msg_type": "comm_msg"}, "content": {"comm_id": self.comm_id, "data": data}})

            def close(self):
                iopub_q.put({"header": {"msg_type": "comm_close"}, "content": {"comm_id": self.comm_id}})

        class _FakeShellChannel:
            def send(self, msg):
                c = msg["content"]
                comm = comm_registry.get(c["comm_id"])
                if comm and comm._msg_cb:
                    comm._msg_cb(msg)

        class _FakeSession:
            def msg(self, msg_type, content):
                return {"header": {"msg_type": msg_type}, "content": content}

        class _FakeWsClient:
            def __init__(self):
                self.session = _FakeSession()
                self.shell_channel = _FakeShellChannel()
                self.connection_ready = threading.Event()
                self.connection_ready.set()

            def get_iopub_msg(self, timeout=0.25):
                return iopub_q.get(timeout=timeout)

        class _ExecWsRelayRuntime:
            def __init__(self, url, token, kernel_id=None):
                self.kernel_id = kernel_id or "relay-ws-1"
                self._ws = _FakeWsClient()
                self._kernel_client = types.SimpleNamespace(_manager=types.SimpleNamespace(client=self._ws))

            def connect(self):
                pass

            def execute_code(self, code, output_hook=None, timeout=None):
                import io
                from contextlib import redirect_stdout
                fake_ipy = types.ModuleType("ipykernel")
                fake_comm_mod = types.ModuleType("ipykernel.comm")
                fake_comm_mod.Comm = _FakeComm
                fake_ipy.comm = fake_comm_mod
                buf = io.StringIO()
                ns = {}
                with patch.dict(sys.modules, {"ipykernel": fake_ipy, "ipykernel.comm": fake_comm_mod}):
                    with redirect_stdout(buf):
                        exec(compile(code, "<ws-relay>", "exec"), ns)
                return [{"output_type": "stream", "name": "stdout", "text": buf.getvalue()}]

            def stop(self):
                pass

        got_texts = []
        got_bins = []
        got_closes = []
        got_all = threading.Event()

        def _on_t(t):
            got_texts.append(t)
            if got_texts and got_bins:
                got_all.set()

        def _on_b(b):
            got_bins.append(b)
            if got_texts and got_bins:
                got_all.set()

        try:
            bridge = kernel_step.open_ws_service(
                _conn(),
                port=ws_port,
                path="/ws/voice?session=test1",
                protocols=["voice.v1"],
                on_text=_on_t,
                on_bytes=_on_b,
                on_close=lambda c, r: got_closes.append((c, r)),
                runtime_factory=_ExecWsRelayRuntime,
            )
            self.assertEqual(bridge.protocol, "voice.v1")
            self.assertEqual(srv_paths, ["/ws/voice?session=test1"])
            self.assertTrue(bridge.send_text("hello-realtime"))
            self.assertTrue(bridge.send_bytes(b"\x11\x22\x33"))
            self.assertTrue(got_all.wait(5.0), f"timed out waiting for WS echo: texts={got_texts} bins={got_bins}")
            self.assertEqual(got_texts, ["ECHO:hello-realtime"])
            self.assertEqual(got_bins, [b"BIN:\x11\x22\x33"])
            bridge.close(1000, "done")
        finally:
            srv_stop.set()
            srv_sock.close()
            srv_t.join(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
