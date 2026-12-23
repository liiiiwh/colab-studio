"""Behavior tests for drive_state.py (Google Drive single-source-of-truth state sync)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab_backend import Problem
import drive_state


class FakeDriveSession:
    """In-memory Google Drive v3 API boundary fake supporting folders, multipart upload, download, delete."""

    def __init__(self, *, fail_status=None):
        self.fail_status = fail_status
        self.files = {}  # file_id -> {id, name, mimeType, parents, content: bytes}
        self._seq = 0

    def _resp(self, status=200, *, json_data=None, content=b""):
        r = MagicMock()
        r.status_code = status
        r.ok = 200 <= status < 300
        r.text = json.dumps(json_data) if json_data is not None else content.decode("utf-8", errors="replace")
        r.content = content if content else r.text.encode("utf-8")
        r.json.return_value = json_data if json_data is not None else {}
        return r

    def _parse_query(self, q):
        # Supports queries of the form: name = '...' and '...' in parents and trashed = false
        import re
        name_m = re.search(r"name\s*=\s*'([^']+)'", q or "")
        parent_m = re.search(r"'([^']+)'\s+in\s+parents", q or "")
        mime_m = re.search(r"mimeType\s*=\s*'([^']+)'", q or "")
        return (
            name_m.group(1) if name_m else None,
            parent_m.group(1) if parent_m else None,
            mime_m.group(1) if mime_m else None,
        )

    def _parse_multipart(self, headers, data):
        ct = headers.get("Content-Type", "")
        boundary = ct.split("boundary=")[-1].strip()
        raw = data if isinstance(data, bytes) else data.encode("utf-8")
        parts = raw.split(("--" + boundary).encode("utf-8"))
        meta = {}
        body = b""
        for part in parts:
            if b"\r\n\r\n" not in part:
                continue
            head, payload = part.split(b"\r\n\r\n", 1)
            payload = payload.rstrip(b"\r\n")
            if not meta:
                meta = json.loads(payload.decode("utf-8"))
            else:
                body = payload
        return meta, body

    def get(self, url, params=None, headers=None, timeout=None):
        if self.fail_status:
            return self._resp(self.fail_status, json_data={"error": {"message": "forbidden ya29.secret123456"}})
        params = params or {}
        if url.rstrip("/").endswith("/files"):
            name, parent, mime = self._parse_query(params.get("q", ""))
            matched = []
            for f in self.files.values():
                if name and f["name"] != name:
                    continue
                if parent and parent not in (f.get("parents") or []):
                    continue
                if mime and f["mimeType"] != mime:
                    continue
                matched.append({
                    "id": f["id"],
                    "name": f["name"],
                    "mimeType": f["mimeType"],
                    "modifiedTime": f.get("modifiedTime"),
                    "size": str(len(f.get("content") or b"")),
                })
            return self._resp(200, json_data={"files": matched})
        fid = url.rstrip("/").rsplit("/", 1)[-1]
        if fid not in self.files:
            return self._resp(404, json_data={"error": {"message": "not found"}})
        if params.get("alt") == "media":
            return self._resp(200, content=self.files[fid]["content"])
        f = self.files[fid]
        return self._resp(200, json_data={"id": f["id"], "name": f["name"], "mimeType": f["mimeType"]})

    def post(self, url, params=None, json=None, data=None, headers=None, timeout=None):
        if self.fail_status:
            return self._resp(self.fail_status, json_data={"error": {"message": "forbidden"}})
        self._seq += 1
        fid = f"drv-{self._seq}"
        if json is not None:
            self.files[fid] = {
                "id": fid,
                "name": json["name"],
                "mimeType": json.get("mimeType", "application/octet-stream"),
                "parents": list(json.get("parents") or ["root"]),
                "content": b"",
                "modifiedTime": drive_state._utc(),
            }
            return self._resp(200, json_data={"id": fid, "name": json["name"]})
        meta, body = self._parse_multipart(headers or {}, data or b"")
        self.files[fid] = {
            "id": fid,
            "name": meta["name"],
            "mimeType": meta.get("mimeType", "application/octet-stream"),
            "parents": list(meta.get("parents") or ["root"]),
            "content": body,
            "modifiedTime": drive_state._utc(),
        }
        return self._resp(200, json_data={"id": fid, "name": meta["name"]})

    def patch(self, url, params=None, data=None, headers=None, timeout=None):
        if self.fail_status:
            return self._resp(self.fail_status, json_data={"error": {"message": "forbidden"}})
        fid = url.rstrip("/").rsplit("/", 1)[-1]
        if fid not in self.files:
            return self._resp(404, json_data={"error": {"message": "not found"}})
        meta, body = self._parse_multipart(headers or {}, data or b"")
        self.files[fid]["content"] = body
        self.files[fid]["modifiedTime"] = drive_state._utc()
        if meta.get("name"):
            self.files[fid]["name"] = meta["name"]
        return self._resp(200, json_data={"id": fid, "name": self.files[fid]["name"]})

    def delete(self, url, headers=None, timeout=None):
        if self.fail_status:
            return self._resp(self.fail_status, json_data={"error": {"message": "forbidden"}})
        fid = url.rstrip("/").rsplit("/", 1)[-1]
        self.files.pop(fid, None)
        return self._resp(204)


class DriveStateSyncTests(unittest.TestCase):
    def test_push_on_computer_a_and_pull_all_on_fresh_computer_b_restores_everything(self):
        drive = FakeDriveSession()

        # Computer A: configure Studio settings, Pi config (auth/models/settings), notebook, and Pi session
        with tempfile.TemporaryDirectory() as dir_a, tempfile.TemporaryDirectory() as dir_b:
            a_data = Path(dir_a)
            a_pi = a_data / "pi-agent"
            a_nb_dir = a_data / "notebooks"
            a_nb_dir.mkdir(parents=True)
            (a_pi / "sessions").mkdir(parents=True)

            mgr_a = drive_state.DriveStateManager(a_data, a_pi, a_nb_dir)
            pub, sync_res = mgr_a.update_settings(
                {"default_gpu": "H100", "keep_alive_seconds": -1, "hf_token": "hf_TestReadToken123456"},
                session=drive,
            )
            self.assertEqual(pub["default_gpu"], "H100")
            self.assertEqual(pub["keep_alive_seconds"], -1)
            self.assertTrue(pub["has_hf_token"])
            self.assertNotIn("hf_TestReadToken123456", json.dumps(pub))
            self.assertTrue(sync_res["ok"])

            # Write Pi native config + session on Computer A and push to Drive
            (a_pi / "settings.json").write_text(json.dumps({"defaultProvider": "openai", "defaultModel": "gpt-4o"}))
            (a_pi / "auth.json").write_text(json.dumps({"openai": {"type": "api_key", "key": "sk-portable-999"}}))
            (a_pi / "models.json").write_text(json.dumps({"providers": {"custom": {"baseUrl": "https://x.test/v1"}}}))
            mgr_a.push_pi_config(drive)

            nb = {
                "id": "nb-h3video00001",
                "title": "Minimax H3",
                "model": "lightx2v/Minimax-H3-Turbo-Fusion",
                "updated_at": "2026-12-09T01:00:00Z",
            }
            (a_nb_dir / "nb-h3video00001.json").write_text(json.dumps(nb))
            sess_file = a_pi / "sessions" / "nb-h3video00001.jsonl"
            sess_file.write_text('{"type":"session","id":"nb-h3video00001"}\n')
            mgr_a.push_notebook(drive, nb, ipynb={"nbformat": 4, "cells": []}, session_file=sess_file)

            # Computer B: completely empty local state, same Google account!
            b_data = Path(dir_b)
            b_pi = b_data / "pi-agent"
            b_nb_dir = b_data / "notebooks"
            mgr_b = drive_state.DriveStateManager(b_data, b_pi, b_nb_dir)

            pulled = mgr_b.pull_all(drive)
            self.assertTrue(pulled["ok"])
            self.assertTrue(pulled["pulled_settings"])
            self.assertEqual(pulled["pulled_pi_files"], 3)
            self.assertEqual(pulled["pulled_notebooks"], 1)
            self.assertEqual(pulled["pulled_sessions"], 1)

            # Verify Computer B restored settings, HF token, Pi auth/models/settings, notebook, and session!
            b_settings = mgr_b.get_settings()
            self.assertEqual(b_settings["default_gpu"], "H100")
            self.assertEqual(b_settings["keep_alive_seconds"], -1)
            self.assertTrue(b_settings["has_hf_token"])
            self.assertEqual(mgr_b.get_hf_token(), "hf_TestReadToken123456")
            self.assertEqual(json.loads((b_pi / "settings.json").read_text())["defaultModel"], "gpt-4o")
            self.assertEqual(json.loads((b_pi / "auth.json").read_text())["openai"]["key"], "sk-portable-999")
            self.assertEqual(json.loads((b_nb_dir / "nb-h3video00001.json").read_text())["title"], "Minimax H3")
            self.assertIn("nb-h3video00001", (b_pi / "sessions" / "nb-h3video00001.jsonl").read_text())

            # Deleting notebook on Computer B deletes Drive copies too
            mgr_b.delete_notebook(drive, "nb-h3video00001")
            remaining_names = [f["name"] for f in drive.files.values()]
            self.assertNotIn("nb-h3video00001.json", remaining_names)
            self.assertNotIn("nb-h3video00001.ipynb", remaining_names)
            self.assertNotIn("nb-h3video00001.jsonl", remaining_names)

    def test_drive_403_raises_actionable_drive_scope_required_problem_redacted(self):
        drive = FakeDriveSession(fail_status=403)
        with tempfile.TemporaryDirectory() as tmp:
            mgr = drive_state.DriveStateManager(Path(tmp), Path(tmp) / "pi", Path(tmp) / "notebooks")
            with self.assertRaises(Problem) as ctx:
                mgr.pull_all(drive)
            self.assertEqual(ctx.exception.status, 403)
            self.assertEqual(ctx.exception.code, "drive_scope_required")
            self.assertNotIn("ya29.secret123456", str(ctx.exception.detail or ""))

    def test_drive_auto_discovers_quota_project_on_adc_403_and_surfaces_enable_url_when_disabled(self):
        seen_headers = []

        class AdcSession:
            def __init__(self, enabled_project=None):
                self.enabled_project = enabled_project

            def get(self, url, params=None, headers=None, timeout=None):
                headers = headers or {}
                r = MagicMock()
                if "cloudresourcemanager.googleapis.com" in url:
                    r.status_code = 200
                    r.ok = True
                    r.json.return_value = {
                        "projects": [
                            {"projectId": "proj-disabled", "lifecycleState": "ACTIVE"},
                            {"projectId": "proj-enabled", "lifecycleState": "ACTIVE"},
                        ]
                    }
                    r.text = ""
                    return r
                seen_headers.append(dict(headers))
                proj = headers.get("X-Goog-User-Project")
                if not proj:
                    r.status_code = 403
                    r.ok = False
                    r.text = '{"error":{"message":"requires a quota project"}}'
                    return r
                if proj == self.enabled_project:
                    r.status_code = 200
                    r.ok = True
                    r.json.return_value = {"files": []}
                    r.text = '{"files":[]}'
                    return r
                r.status_code = 403
                r.ok = False
                r.text = f'{{"error":{{"message":"Google Drive API has not been used in project {proj}"}}}}'
                return r

            def post(self, url, params=None, json=None, data=None, headers=None, timeout=None):
                seen_headers.append(dict(headers or {}))
                r = MagicMock()
                r.status_code = 200
                r.ok = True
                r.json.return_value = {"id": "folder-1", "name": "colab-inference-cache"}
                r.text = ""
                return r

        with tempfile.TemporaryDirectory() as tmp:
            mgr = drive_state.DriveStateManager(Path(tmp), Path(tmp) / "pi", Path(tmp) / "notebooks")
            # Case 1: none enabled -> actionable drive_api_not_enabled with console enable_url
            with self.assertRaises(Problem) as ctx:
                mgr.pull_all(AdcSession(enabled_project=None))
            self.assertEqual(ctx.exception.status, 403)
            self.assertEqual(ctx.exception.code, "drive_api_not_enabled")
            self.assertEqual(ctx.exception.detail["project_id"], "proj-disabled")
            self.assertIn("drive.googleapis.com/overview?project=proj-disabled", ctx.exception.detail["enable_url"])

            # Case 2: second project enabled -> auto-selects it and attaches X-Goog-User-Project
            seen_headers.clear()
            res = mgr.pull_all(AdcSession(enabled_project="proj-enabled"))
            self.assertTrue(res["ok"])
            self.assertTrue(any(h.get("X-Goog-User-Project") == "proj-enabled" for h in seen_headers))

    def test_reconcile_all_auto_pushes_unsynced_local_notebooks_and_marks_synced(self):
        import notebooks as nb_mod

        fake_drive = FakeDriveSession()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            store = nb_mod.NotebookStore(tmp_path / "notebooks")
            created = store.create({"title": "Unsynced Local NB", "model": "org/local-m"})
            self.assertIsNone(created.get("synced_to_drive_at"))

            mgr = drive_state.DriveStateManager(tmp_path, tmp_path / "pi", tmp_path / "notebooks")
            res = mgr.reconcile_all(fake_drive, store, ipynb_builder=nb_mod.export_ipynb)
            self.assertTrue(res["ok"])
            self.assertTrue(res["auto"])
            self.assertEqual(res["pushed_notebooks"], 1)

            reloaded = store.get(created["id"])
            self.assertTrue(reloaded.get("synced_to_drive_at"))
            self.assertTrue(reloaded.get("drive_file_id"))

            # Running reconcile_all again does not re-push already-synced notebook
            res2 = mgr.reconcile_all(fake_drive, store, ipynb_builder=nb_mod.export_ipynb)
            self.assertEqual(res2["pushed_notebooks"], 0)

    def test_reconcile_all_syncs_per_notebook_and_global_sessions_and_respects_delete_session(self):
        fake_drive = FakeDriveSession()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            mgr = drive_state.DriveStateManager(tmp_path, tmp_path / "pi", tmp_path / "notebooks")
            sess_dir = tmp_path / "pi" / "sessions"
            nb_sess = sess_dir / "nb-alpha001.jsonl"
            global_sess = sess_dir / "studio-global.jsonl"
            nb_sess.write_text('{"role":"user","text":"hello alpha"}\n', encoding="utf-8")
            global_sess.write_text('{"role":"user","text":"hello global"}\n', encoding="utf-8")

            res = mgr.reconcile_all(fake_drive)
            self.assertTrue(res["ok"])
            self.assertEqual(res["pushed_sessions"], 2)

            # Second machine pulls both sessions cleanly
            with tempfile.TemporaryDirectory() as tmp_b:
                b_path = Path(tmp_b)
                mgr_b = drive_state.DriveStateManager(b_path, b_path / "pi", b_path / "notebooks")
                pulled = mgr_b.pull_all(fake_drive)
                self.assertEqual(pulled["pulled_sessions"], 2)
                self.assertIn("hello alpha", (b_path / "pi" / "sessions" / "nb-alpha001.jsonl").read_text(encoding="utf-8"))
                self.assertIn("hello global", (b_path / "pi" / "sessions" / "studio-global.jsonl").read_text(encoding="utf-8"))

            # Deleting nb-alpha001 session on Drive prevents resurrection on next pull
            nb_sess.unlink()
            del_res = mgr.delete_session(fake_drive, "nb-alpha001")
            self.assertTrue(del_res["deleted"])
            pulled2 = mgr.pull_all(fake_drive)
            self.assertFalse(nb_sess.exists())
            self.assertEqual(pulled2["pulled_sessions"], 0)

    def test_default_settings_disable_weight_cache_and_enable_output_storage(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            mgr = drive_state.DriveStateManager(p, p / "pi", p / "notebooks")
            defaults = mgr.get_settings()
            self.assertFalse(defaults["use_drive_cache"])
            self.assertTrue(defaults["save_outputs_to_drive"])

            pub, _ = mgr.update_settings({"use_drive_cache": True, "save_outputs_to_drive": False})
            self.assertTrue(pub["use_drive_cache"])
            self.assertFalse(pub["save_outputs_to_drive"])
            reloaded = drive_state.DriveStateManager(p, p / "pi", p / "notebooks").get_settings()
            self.assertTrue(reloaded["use_drive_cache"])
            self.assertFalse(reloaded["save_outputs_to_drive"])

    def test_delete_job_outputs_and_prune_orphan_job_outputs(self):
        fake_drive = FakeDriveSession()
        j1 = "a" * 32
        j2 = "b" * 32
        j3 = "c" * 32
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            mgr = drive_state.DriveStateManager(p, p / "pi", p / "notebooks")
            out_fid = mgr._resolve_subdir(fake_drive, "outputs", create=True)
            mgr._ensure_folder(fake_drive, out_fid, j1, create=True)
            mgr._ensure_folder(fake_drive, out_fid, j2, create=True)
            mgr._ensure_folder(fake_drive, out_fid, j3, create=True)
            mgr._ensure_folder(fake_drive, out_fid, "manual-notes", create=True)

            # Delete single job output folder j1
            res1 = mgr.delete_job_outputs(fake_drive, [j1, "not-a-job-id"])
            self.assertTrue(res1["ok"])
            self.assertEqual(res1["deleted_job_ids"], [j1])
            names_after_1 = {c["name"] for c in mgr._drive_list_children(fake_drive, out_fid, mime_type=drive_state.FOLDER_MIME)}
            self.assertEqual(names_after_1, {j2, j3, "manual-notes"})

            # Prune orphans keeping only j3 -> deletes j2, leaves j3 and non-job folder untouched
            res2 = mgr.prune_orphan_job_outputs(fake_drive, {j3})
            self.assertTrue(res2["ok"])
            self.assertEqual(res2["deleted_job_ids"], [j2])
            names_after_2 = {c["name"] for c in mgr._drive_list_children(fake_drive, out_fid, mime_type=drive_state.FOLDER_MIME)}
            self.assertEqual(names_after_2, {j3, "manual-notes"})

    def test_sync_best_effort_handles_google_auth_transport_and_refresh_errors(self):
        class _DummySession:
            def __init__(self, exc):
                self._exc = exc
                self.closed = False

            def get(self, *args, **kwargs):
                raise self._exc

            def close(self):
                self.closed = True

        class _DummyBackend:
            def __init__(self, exc):
                self._exc = exc
                self.last_session = None

            def credentials(self):
                self.last_session = _DummySession(self._exc)
                return self.last_session

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            mgr = drive_state.DriveStateManager(p, p / "pi", p / "notebooks")

            # TransportError during OAuth refresh must convert cleanly to drive_network_error (no uncaught crash)
            b_net = _DummyBackend(drive_state._GoogleTransportError("Connection reset by peer"))
            r_net = mgr.sync_best_effort(b_net, lambda s: mgr._drive_get(s, drive_state.DRIVE_FILES_URL))
            self.assertFalse(r_net["ok"])
            self.assertEqual(r_net["code"], "drive_network_error")
            self.assertTrue(b_net.last_session.closed)

            # RefreshError must convert cleanly to auth_expired
            b_auth = _DummyBackend(drive_state._GoogleRefreshError("invalid_grant"))
            r_auth = mgr.sync_best_effort(b_auth, lambda s: mgr._drive_get(s, drive_state.DRIVE_FILES_URL))
            self.assertFalse(r_auth["ok"])
            self.assertEqual(r_auth["code"], "auth_expired")
            self.assertTrue(b_auth.last_session.closed)

    def test_quota_project_persists_across_restarts_and_crm_timeout_surfaces_503(self):
        import colab_backend
        import requests

        class _FakeResp:
            def __init__(self, status_code, payload=None, text=""):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self._payload = payload
                self.text = text or (json.dumps(payload) if payload is not None else "")

            def json(self):
                return self._payload

        crm_calls = []

        class _QuotaSession:
            def __init__(self, *, fail_crm=False):
                self.fail_crm = fail_crm

            def get(self, url, params=None, headers=None, timeout=None):
                hdrs = headers or {}
                if url == drive_state.CRM_PROJECTS_URL:
                    crm_calls.append(url)
                    if self.fail_crm:
                        raise requests.ConnectTimeout("timed out connecting to cloudresourcemanager")
                    return _FakeResp(
                        200,
                        {"projects": [{"projectId": "proj-disabled", "lifecycleState": "ACTIVE"}, {"projectId": "proj-ok", "lifecycleState": "ACTIVE"}]},
                    )
                if hdrs.get("X-Goog-User-Project") == "proj-ok":
                    return _FakeResp(200, {"files": []})
                if hdrs.get("X-Goog-User-Project") == "proj-disabled":
                    return _FakeResp(403, text="Google Drive API has not been used in project proj-disabled")
                return _FakeResp(403, text="The drive.googleapis.com API requires a quota project")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            colab_backend.set_persisted_quota_project(None)
            self.addCleanup(lambda: colab_backend.set_persisted_quota_project(None))

            # 1. CRM timeout surfaces clear 503 drive_network_error (NOT false 403 permission denied!)
            mgr0 = drive_state.DriveStateManager(p, p / "pi", p / "notebooks")
            with self.assertRaises(colab_backend.Problem) as ctx:
                mgr0._drive_get(_QuotaSession(fail_crm=True), drive_state.DRIVE_FILES_URL)
            self.assertEqual(ctx.exception.status, 503)
            self.assertEqual(ctx.exception.code, "drive_network_error")

            # 2. First successful discovery persists drive_quota_project on disk
            crm_calls.clear()
            resp1 = mgr0._drive_get(_QuotaSession(fail_crm=False), drive_state.DRIVE_FILES_URL)
            self.assertTrue(resp1.ok)
            self.assertEqual(mgr0.get_quota_project(), "proj-ok")
            self.assertEqual(colab_backend.get_persisted_quota_project(), "proj-ok")
            self.assertEqual(len(crm_calls), 1)

            # 3. New DriveStateManager after restart reuses persisted quota project with ZERO CRM calls!
            mgr_restarted = drive_state.DriveStateManager(p, p / "pi", p / "notebooks")
            self.assertEqual(mgr_restarted.get_quota_project(), "proj-ok")
            resp2 = mgr_restarted._drive_get(_QuotaSession(fail_crm=True), drive_state.DRIVE_FILES_URL)
            self.assertTrue(resp2.ok)
            self.assertEqual(len(crm_calls), 1)

    def test_large_file_uses_resumable_chunked_upload_with_chunk_retry_and_no_ping_pong(self):
        import os
        import requests
        import notebooks as nb_mod

        class ResumableFakeDrive(FakeDriveSession):
            def __init__(self):
                super().__init__()
                self.resumable_sessions = {}
                self.put_calls = []
                self.download_calls = []
                self.upload_calls = []
                self._inject_timeout_once = True

            def _resp(self, status=200, *, json_data=None, content=b"", headers=None):
                r = super()._resp(status, json_data=json_data, content=content)
                r.headers = dict(headers or {})
                return r

            def get(self, url, params=None, headers=None, timeout=None):
                if (params or {}).get("alt") == "media":
                    self.download_calls.append(url)
                return super().get(url, params=params, headers=headers, timeout=timeout)

            def post(self, url, params=None, json=None, data=None, headers=None, timeout=None):
                params = params or {}
                if params.get("uploadType") == "resumable":
                    meta = _json_loads(data)
                    self._seq += 1
                    fid = f"drv-{self._seq}"
                    uri = f"https://upload.example/resumable/{fid}"
                    self.resumable_sessions[uri] = {
                        "fid": fid,
                        "meta": meta,
                        "buf": bytearray(),
                        "is_update": False,
                    }
                    self.upload_calls.append(("resumable_init_create", meta.get("name")))
                    return self._resp(200, headers={"Location": uri})
                r = super().post(url, params=params, json=json, data=data, headers=headers, timeout=timeout)
                if json is None:
                    meta, _ = self._parse_multipart(headers or {}, data or b"")
                    self.upload_calls.append(("multipart_create", meta.get("name")))
                    fid = r.json()["id"]
                    r.json.return_value = {"id": fid, "name": meta["name"], "modifiedTime": self.files[fid]["modifiedTime"]}
                return r

            def patch(self, url, params=None, data=None, headers=None, timeout=None):
                params = params or {}
                if params.get("uploadType") == "resumable":
                    fid = url.rstrip("/").rsplit("/", 1)[-1]
                    meta = _json_loads(data)
                    uri = f"https://upload.example/resumable/{fid}-upd"
                    self.resumable_sessions[uri] = {
                        "fid": fid,
                        "meta": meta,
                        "buf": bytearray(),
                        "is_update": True,
                    }
                    self.upload_calls.append(("resumable_init_update", meta.get("name")))
                    return self._resp(200, headers={"Location": uri})
                r = super().patch(url, params=params, data=data, headers=headers, timeout=timeout)
                meta, _ = self._parse_multipart(headers or {}, data or b"")
                self.upload_calls.append(("multipart_update", meta.get("name")))
                fid = r.json()["id"]
                r.json.return_value = {"id": fid, "name": self.files[fid]["name"], "modifiedTime": self.files[fid]["modifiedTime"]}
                return r

            def put(self, url, headers=None, data=None, timeout=None):
                hdrs = headers or {}
                cr = hdrs.get("Content-Range", "")
                self.put_calls.append((url, cr, len(data or b"")))
                sess = self.resumable_sessions[url]
                if cr.startswith("bytes */"):
                    if len(sess["buf"]) == 0:
                        return self._resp(308)
                    return self._resp(308, headers={"Range": f"bytes=0-{len(sess['buf']) - 1}"})
                rng, total_s = cr.removeprefix("bytes ").split("/")
                start_s, end_s = rng.split("-")
                start, end, total = int(start_s), int(end_s), int(total_s)
                # Inject a transient ReadTimeout on the 2nd chunk once to prove probe + resume works!
                if start > 0 and self._inject_timeout_once:
                    self._inject_timeout_once = False
                    raise requests.ReadTimeout("simulated proxy read timeout on chunk 2")
                if start == len(sess["buf"]):
                    sess["buf"].extend(data or b"")
                if len(sess["buf"]) < total:
                    return self._resp(308, headers={"Range": f"bytes=0-{len(sess['buf']) - 1}"})
                # Simulate Drive stamping modifiedTime 25s AFTER upload started (causing old ping-pong bug!)
                future_mod = drive_state.datetime.fromtimestamp(
                    drive_state.time.time() + 25.0, tz=drive_state.timezone.utc
                ).isoformat(timespec="milliseconds")
                fid = sess["fid"]
                meta = sess["meta"]
                self.files[fid] = {
                    "id": fid,
                    "name": meta["name"],
                    "mimeType": meta.get("mimeType", "application/octet-stream"),
                    "parents": list(meta.get("parents") or self.files.get(fid, {}).get("parents") or ["root"]),
                    "content": bytes(sess["buf"]),
                    "modifiedTime": future_mod,
                }
                return self._resp(200, json_data={"id": fid, "name": meta["name"], "modifiedTime": future_mod})

        def _json_loads(raw):
            return json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)

        drive = ResumableFakeDrive()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            store = nb_mod.NotebookStore(p / "notebooks")
            created = store.create({"title": "Big Session NB", "model": "org/m"})
            sess_dir = p / "pi" / "sessions"
            sess_dir.mkdir(parents=True, exist_ok=True)
            sess_file = sess_dir / f"{created['id']}.jsonl"
            big_payload = (b'{"role":"assistant","text":"chunk-line"}\n' * 130000)[: 5 * 1024 * 1024]  # 5 MiB
            sess_file.write_bytes(big_payload)
            # Backdate mtime by 30s so pull_all won't skip due to active-write guard
            old_ts = drive_state.time.time() - 30.0
            os.utime(sess_file, (old_ts, old_ts))

            mgr = drive_state.DriveStateManager(p, p / "pi", p / "notebooks", retry_delay=0.0)
            res = mgr.reconcile_all(drive, store, ipynb_builder=nb_mod.export_ipynb)
            self.assertTrue(res["ok"])
            self.assertEqual(res["pushed_notebooks"], 1)
            self.assertEqual(res["pushed_sessions"], 1)

            # Confirm resumable upload was used for the 5 MiB session file across 3 chunks + 1 probe + retry
            self.assertIn(("resumable_init_create", f"{created['id']}.jsonl"), drive.upload_calls)
            self.assertTrue(any(cr.startswith("bytes */") for _, cr, _ in drive.put_calls))
            stored = [f for f in drive.files.values() if f["name"] == f"{created['id']}.jsonl"][0]
            self.assertEqual(stored["content"], big_payload)

            # Next reconcile_all MUST NOT ping-pong re-download the 5 MiB session or unchanged notebook!
            drive.download_calls.clear()
            drive.upload_calls.clear()
            res2 = mgr.reconcile_all(drive, store, ipynb_builder=nb_mod.export_ipynb)
            self.assertEqual(res2["pulled_sessions"], 0)
            self.assertEqual(res2["pushed_sessions"], 0)
            self.assertEqual(res2["pulled_notebooks"], 0)
            self.assertEqual(res2["pushed_notebooks"], 0)
            self.assertEqual(drive.download_calls, [])
            self.assertEqual(drive.upload_calls, [])

            # Editing only the notebook title MUST NOT re-upload the unchanged 5 MiB session file!
            updated = store.update(created["id"], {"title": "Renamed NB"})
            mgr.push_notebook(drive, updated, ipynb=nb_mod.export_ipynb(updated), session_file=sess_file)
            self.assertFalse(any(name.endswith(".jsonl") for _, name in drive.upload_calls))

    def test_pull_never_clobbers_active_or_longer_local_session_jsonl(self):
        import os
        drive = FakeDriveSession()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            sess_dir = p / "pi" / "sessions"
            sess_dir.mkdir(parents=True, exist_ok=True)
            mgr = drive_state.DriveStateManager(p, p / "pi", p / "notebooks", retry_delay=0.0)

            # Seed Drive with a shorter, stale session snapshot stamped with a NEWER modifiedTime
            # (reproducing a slow earlier background upload finishing after newer local writes).
            sess_file = sess_dir / "nb-active123.jsonl"
            short_remote = b'{"type":"session","id":"s1"}\n{"type":"message","id":"m1","parentId":null,"message":{"role":"user","content":"hi"}}\n'
            sess_file.write_bytes(short_remote)
            mgr.push_session_file(drive, "nb-active123", sess_file)

            # Stamp remote modifiedTime +60s into the future and give it an explicit size
            remote_item = [f for f in drive.files.values() if f["name"] == "nb-active123.jsonl"][0]
            future_mod = drive_state.datetime.fromtimestamp(
                drive_state.time.time() + 60.0, tz=drive_state.timezone.utc
            ).isoformat(timespec="milliseconds")
            remote_item["modifiedTime"] = future_mod
            remote_item["size"] = str(len(short_remote))

            # Local session now has an extra appended turn (longer valid JSONL) and old mtime (>15s ago)
            longer_local = (
                short_remote
                + b'{"type":"message","id":"m2","parentId":"m1","message":{"role":"assistant","content":"ok"}}\n'
            )
            sess_file.write_bytes(longer_local)
            old_ts = drive_state.time.time() - 40.0
            os.utime(sess_file, (old_ts, old_ts))

            # 1) While session is active in Pi Agent, reconcile_all MUST neither pull nor push it!
            active = {"nb-active123"}
            mgr.active_sessions_getter = lambda: set(active)
            res_active = mgr.reconcile_all(drive)
            self.assertEqual(res_active["pulled_sessions"], 0)
            self.assertEqual(res_active["pushed_sessions"], 0)
            self.assertEqual(sess_file.read_bytes(), longer_local)

            # 2) Once idle, pull MUST STILL refuse to overwrite the longer valid local JSONL
            #    with the shorter remote copy, and push MUST upload the longer local file!
            active.clear()
            res_idle = mgr.reconcile_all(drive)
            self.assertEqual(res_idle["pulled_sessions"], 0)
            self.assertEqual(res_idle["pushed_sessions"], 1)
            self.assertEqual(sess_file.read_bytes(), longer_local)
            updated_remote = [f for f in drive.files.values() if f["name"] == "nb-active123.jsonl"][0]
            self.assertEqual(updated_remote["content"].strip(), longer_local.strip())


if __name__ == "__main__":
    unittest.main()
