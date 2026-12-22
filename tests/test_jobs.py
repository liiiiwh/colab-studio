"""Behavior tests for jobs.py using boundary-only fakes (Colab backend, HF hub, remote executor)."""
import base64
import json
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import colab_backend
from colab_backend import Problem
import jobs


class FakeBackend:
    def __init__(self, spec):
        self.spec = spec
        self.specs = None
        self.usage = {"paid_compute_units_balance": 50.0, "consumption_rate_hourly": 0.0, "assignments_count": 0}
        self.active = {}  # endpoint -> handle
        self.assign_calls = []
        self.release_calls = []
        self.drop_release = False
        self.seq = 0
        self._lock = threading.Lock()

    def credentials(self):
        return SimpleNamespace(close=lambda: None)

    def identity(self, session):
        return {"sub": "user-1", "email": "u@example.com"}

    def account(self, session):
        with self._lock:
            active_vals = list(self.active.values())
        return {
            "connected": True,
            "identity_verified": True,
            "owner": "user-1",
            "email": "u@example.com",
            "tier": "PRO",
            "specs": [{"key": s, "eligible": True} for s in (self.specs or [self.spec])],
            "specs_source": "public_api",
            "usage": self.usage,
            "active_assignments": active_vals,
            "warnings": {},
            "errors": {},
            "blocker": None,
        }

    def assign_runtime(self, session, spec):
        with self._lock:
            self.seq += 1
            ep = f"m-s-ep{self.seq}"
            handle = {
                "endpoint": ep,
                "url": f"https://{ep}.colab.example",
                "token": f"tok-{self.seq}",
                "expires_at": "2099-01-01T00:00:00+00:00",
                "spec": dict(spec),
            }
            self.active[ep] = handle
            self.assign_calls.append(dict(spec))
            return handle

    def list_runtimes(self, session):
        with self._lock:
            items = list(self.active.items())
        return [
            {
                "endpoint": ep,
                "accelerator": h["spec"]["accelerator"],
                "variant": h["spec"]["variant"],
                "shape": h["spec"]["shape"],
                "url": h["url"],
                "token": h["token"],
                "expires_at": h["expires_at"],
            }
            for ep, h in items
        ]

    def refresh_runtime_connection(self, session, endpoint):
        with self._lock:
            if endpoint not in self.active:
                raise Problem(404, "gone", code="runtime_not_found")
            h = self.active[endpoint]
        return {"endpoint": ep if (ep := endpoint) else ep, "url": h["url"], "token": h["token"], "expires_at": h["expires_at"]}

    def release_runtime(self, session, endpoint):
        with self._lock:
            self.release_calls.append(endpoint)
            if self.drop_release:
                raise Problem(503, f"release failed for {endpoint}", code="unassign_failed", detail="network timeout")
            self.active.pop(endpoint, None)

    def propagate_drive_credentials(self, session, endpoint):
        return {"authorized": True}


class FakeHub:
    def resolve_model_target(self, model, runner="auto", revision=None):
        if model.endswith(".pt"):
            return {
                "repo": model,
                "revision": None,
                "kind": "object-detection",
                "architecture": "YOLO",
                "restricted": False,
                "suggested_runner": "ultralytics",
                "source": "direct",
                "pt_files": [model],
            }
        return {
            "repo": model,
            "revision": "a" * 40,
            "kind": "text-generation",
            "architecture": "Qwen3ForCausalLM",
            "restricted": False,
            "suggested_runner": "transformers",
            "source": "huggingface",
            "pt_files": [],
        }

    def validate_selection(self, selection, body):
        pass

    def hf_token(self):
        return None


class FakeExecutor:
    class Cancelled(Exception):
        pass

    def __init__(self):
        self.phases = []
        self.mount_calls = 0
        self.block_load = threading.Event()
        self.block_load.set()
        self.entered_load = threading.Event()
        self.fail_load = None
        self.fail_infer = None
        self.drive_auth_url = None
        self.return_artifacts = []

    def mount_drive(self, connection, *, kernel_id, drive_cache_dir, session, cancel_event, on_log=None, **kw):
        self.mount_calls += 1
        if on_log:
            on_log("Mounting Drive...")
        if self.drive_auth_url:
            raise Problem(428, "需要授权 Drive", code="drive_auth_required", detail={"auth_url": self.drive_auth_url})
        return kernel_id or "kern-1", {"mounted": True, "reused": False, "cache_dir": drive_cache_dir}

    def run_phase(self, connection, *, phase, runner, kernel_id, selection, payload, cancel_event, on_log=None, **kw):
        self.phases.append((phase, runner, payload))
        if phase == "load":
            self.entered_load.set()
            while not self.block_load.wait(0.01):
                if cancel_event.is_set():
                    raise self.Cancelled()
            if self.fail_load:
                raise self.fail_load
            if on_log:
                on_log(f"Loaded {selection['repo']} on L4")
            return kernel_id or "kern-1", {"gpu": "NVIDIA L4", "task": selection["kind"], "runner": runner, "cache_source": "hub"}
        if phase == "infer":
            if self.fail_infer:
                raise self.fail_infer
            return kernel_id or "kern-1", {"done": True, "tokens": 12}
        return kernel_id or "kern-1", {
            "text": "hello world",
            "value": {"reply": "hello world", "params": payload.get("parameters", {})},
            "tokens": 12,
            "artifacts": list(self.return_artifacts),
        }


class JobLifecycleSliceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.spec = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
        self.backend = FakeBackend(self.spec)
        self.hub = FakeHub()
        self.executor = FakeExecutor()
        self.notifications = []
        self.queue = jobs.Jobs(
            Path(self.tmp.name),
            backend=self.backend,
            hub_client=self.hub,
            executor=self.executor,
            reaper_interval=0.2,
            assign_retry_delays=(0.02, 0.02),
            desktop_notifier=lambda title, sub, msg: self.notifications.append((title, sub, msg)),
        )
        self.addCleanup(self.queue.shutdown)

    def _body(self, **overrides):
        base = {
            "model": "Qwen/Qwen3-8B",
            "prompt": "hi",
            "spec": self.spec,
            "confirm_cu": True,
            "request_id": str(uuid4()),
        }
        base.update(overrides)
        return base

    def _wait(self, job, timeout=3.0):
        job_id = job["id"] if isinstance(job, dict) else job
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            snap = self.queue.get(job_id)
            if snap["status"] in jobs.TERMINAL and self.queue.active != job_id:
                return snap
            time.sleep(0.01)
        self.fail(f"Job {job_id} did not reach terminal state")

    def test_ephemeral_job_runs_persists_artifacts_streams_logs_and_releases(self):
        png_bytes = b"\x89PNG\r\n\x1a\nfake-image"
        self.executor.return_artifacts = [
            {"name": "result.png", "mime": "image/png", "kind": "image", "base64": base64.b64encode(png_bytes).decode()}
        ]
        submitted = self.queue.submit(
            self._body(
                keep_alive_seconds=0,
                parameters={"temperature": 0.2, "custom_engine_flag": "abc"},
                load_parameters={"tp_size": 1},
            )
        )
        done = self._wait(submitted["id"])
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(done["resource_state"], "released")
        self.assertEqual(done["runner"], "transformers")
        self.assertEqual(done["output_tokens"], 12)
        self.assertTrue(any("Requesting Colab L4 runtime" in line for line in done["logs"]))
        self.assertIn("Loaded Qwen/Qwen3-8B on L4", done["logs"])
        self.assertEqual(len(done["result"]["artifacts"]), 1)
        art = done["result"]["artifacts"][0]
        self.assertEqual(art["kind"], "image")
        self.assertEqual(art["url"], f"/api/jobs/{done['id']}/artifacts/{art['name']}")
        art_path, mime = self.queue.artifact_path(done["id"], art["name"])
        self.assertEqual(mime, "image/png")
        self.assertEqual(art_path.read_bytes(), png_bytes)
        self.assertFalse(self.backend.active)

    def test_release_failure_marks_cleanup_pending_and_exposes_visible_recovery_error(self):
        self.backend.drop_release = True
        self.executor.fail_infer = Problem(502, "OOM on GPU", code="remote_execution_error", detail="CUDA OOM")
        submitted = self.queue.submit(self._body())
        done = self._wait(submitted["id"])
        self.assertEqual(done["status"], "failed")
        self.assertEqual(done["resource_state"], "cleanup_pending")
        self.assertIn("OOM on GPU", done["error"])
        self.assertIn("release failed", done["error"])
        with self.assertRaises(Problem) as exc:
            self.queue.submit(self._body())
        self.assertEqual(exc.exception.status, 409)

        # Trigger recovery while release still failing -> recovery_error must be visible, not swallowed
        self.queue.recover()
        status = self.queue.runtime_status()
        self.assertIsNotNone(status["recovery_error"])
        self.assertIn("release failed", status["recovery_error"])

        # Now recover succeeds -> resource_state becomes released and stale billing warning is cleared
        self.backend.drop_release = False
        self.queue.recover()
        recovered = self.queue.get(done["id"])
        self.assertEqual(recovered["resource_state"], "released")
        self.assertNotIn("释放待核实", recovered["error"])
        self.assertNotIn("可能持续计费", recovered["error"])
        self.assertIn("已核实 GPU 运行时已释放", recovered["error"])
        self.assertIn("OOM on GPU", recovered["error"])
        self.assertIsNone(self.queue.runtime_status()["recovery_error"])
        self.assertFalse(self.backend.active)

    def test_warm_runtime_reuses_same_spec_switches_on_diff_spec_and_reaps_on_idle_expiry(self):
        # 1. Retain warm runtime
        first = self._wait(self.queue.submit(self._body(keep_alive_seconds=60)))
        self.assertEqual(first["status"], "succeeded")
        self.assertEqual(first["resource_state"], "retained")
        self.assertEqual(len(self.backend.assign_calls), 1)
        self.assertEqual(self.queue.runtime_status()["warm"]["endpoint"], "m-s-ep1")

        # 2. Second job with same spec reuses warm runtime without allocating again
        second = self._wait(self.queue.submit(self._body(keep_alive_seconds=60)))
        self.assertEqual(second["status"], "succeeded")
        self.assertTrue(second["stages"]["allocate"]["reused"])
        self.assertEqual(len(self.backend.assign_calls), 1)

        # 3. Switching to another GPU spec releases old runtime first
        a100 = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}
        self.backend.spec = a100
        third = self._wait(self.queue.submit(self._body(spec=a100, keep_alive_seconds=1)))
        self.assertEqual(third["status"], "succeeded")
        self.assertEqual(len(self.backend.assign_calls), 2)
        self.assertIn("m-s-ep1", self.backend.release_calls)

        # 4. Wait for 1s idle TTL to auto-reap m-s-ep2
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and self.queue.runtime_status()["warm"] is not None:
            time.sleep(0.05)
        self.assertIsNone(self.queue.runtime_status()["warm"])
        self.assertIn("m-s-ep2", self.backend.release_calls)
        self.assertFalse(self.backend.active)

    def test_warm_runtime_reclaimed_by_google_triggers_bounded_single_reallocation(self):
        self._wait(self.queue.submit(self._body(keep_alive_seconds=60)))
        # Simulate Google externally reclaiming m-s-ep1 and expiring token
        self.backend.active.clear()
        with self.queue.changed:
            self.queue.warm_runtime["expires_at"] = "2020-01-01T00:00:00+00:00"

        second = self._wait(self.queue.submit(self._body(keep_alive_seconds=0)))
        self.assertEqual(second["status"], "succeeded")
        self.assertEqual(len(self.backend.assign_calls), 2)
        self.assertTrue(any("reclaimed by Colab" in line for line in second["logs"]))
        self.assertFalse(self.backend.active)

    def test_drive_cache_mount_reused_and_drive_auth_required_retains_warm_vm(self):
        self.executor.drive_auth_url = "https://accounts.google.com/o/oauth2/auth?drive=1"
        first = self._wait(self.queue.submit(self._body(use_drive_cache=True, keep_alive_seconds=120)))
        self.assertEqual(first["status"], "failed")
        self.assertEqual(first["error_code"], "drive_auth_required")
        self.assertEqual(first["error_detail"]["auth_url"], self.executor.drive_auth_url)
        self.assertEqual(first["resource_state"], "retained")
        self.assertEqual(len(self.backend.assign_calls), 1)

        # User completes Drive consent and retries -> reuses the same warm VM and mounts Drive!
        self.executor.drive_auth_url = None
        second = self._wait(self.queue.submit(self._body(use_drive_cache=True, keep_alive_seconds=120)))
        self.assertEqual(second["status"], "succeeded")
        self.assertTrue(second["stages"]["allocate"]["reused"])
        self.assertEqual(self.executor.mount_calls, 2)

        # Third call with Drive cache skips mount completely!
        third = self._wait(self.queue.submit(self._body(use_drive_cache=True, keep_alive_seconds=0)))
        self.assertEqual(third["status"], "succeeded")
        self.assertTrue(third["stages"]["mount_drive"]["reused"])
        self.assertEqual(self.executor.mount_calls, 2)

        # Sync infer_sync also exposes top-level detail.auth_url for UI Drive banner
        self.executor.drive_auth_url = "https://accounts.google.com/o/oauth2/auth?drive=sync"
        with self.assertRaises(Problem) as exc:
            self.queue.infer_sync(self._body(use_drive_cache=True, keep_alive_seconds=0))
        self.assertEqual(exc.exception.status, 428)
        self.assertEqual(exc.exception.code, "drive_auth_required")
        self.assertEqual(exc.exception.detail["auth_url"], self.executor.drive_auth_url)

    def test_sync_infer_and_openai_chat_completions_passthrough_and_warm_reuse(self):
        # Cold OpenAI request without spec rejected with 400; stream=True rejected with 400
        with self.assertRaises(Problem) as exc:
            self.queue.openai_chat_completions({"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "hi"}], "stream": True})
        self.assertEqual(exc.exception.status, 400)
        with self.assertRaises(Problem) as exc:
            self.queue.openai_chat_completions({"model": "Qwen/Qwen3-8B", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(exc.exception.status, 400)

        # Cold OpenAI start with colab.spec + confirm_cu=True retains warm runtime by default (600s)
        completion = self.queue.openai_chat_completions({
            "model": "Qwen/Qwen3-8B",
            "messages": [{"role": "user", "content": "hello"}],
            "temperature": 0.3,
            "extra_body": {"top_k": 20},
            "colab": {
                "spec": self.spec,
                "runner": "sglang",
                "confirm_cu": True,
                "load_parameters": {"mem_fraction_static": 0.85},
            },
        })
        self.assertEqual(completion["object"], "chat.completion")
        self.assertEqual(completion["choices"][0]["message"]["content"], "hello world")
        self.assertEqual(completion["colab"]["runner"], "sglang")
        # Verify passthrough reached executor!
        infer_calls = [p for p in self.executor.phases if p[0] == "infer"]
        self.assertEqual(infer_calls[-1][2]["parameters"], {"temperature": 0.3, "extra_body": {"top_k": 20}})
        self.assertEqual(infer_calls[-1][2]["load_parameters"], {"mem_fraction_static": 0.85})

        # /v1/models lists loaded model
        models = self.queue.openai_models()
        self.assertEqual(models["data"][0]["id"], "Qwen/Qwen3-8B")
        self.assertTrue(models["data"][0]["loaded"])

        # Subsequent OpenAI call WITHOUT colab.spec or confirm_cu reuses the hot runtime!
        completion2 = self.queue.openai_chat_completions({
            "model": "Qwen/Qwen3-8B",
            "messages": [{"role": "user", "content": "turn 2"}],
        })
        self.assertEqual(completion2["choices"][0]["message"]["content"], "hello world")
        self.assertEqual(len(self.backend.assign_calls), 1)

        # Manual release cleans up
        rel = self.queue.release_active_runtime()
        self.assertTrue(rel["released"])
        self.assertIsNone(self.queue.runtime_status()["warm"])

    def test_cleanup_orphans_reports_partial_failures_visibly(self):
        # Put two live runtimes on Google
        self.backend.assign_runtime(None, self.spec)
        self.backend.assign_runtime(None, self.spec)
        orig_release = self.backend.release_runtime

        def flaky_release(session, ep):
            if ep == "m-s-ep2":
                raise Problem(503, "ep2 locked")
            return orig_release(session, ep)

        self.backend.release_runtime = flaky_release
        res = self.queue.cleanup_orphans()
        self.assertEqual(res["released"], ["m-s-ep1"])
        self.assertEqual(len(res["failed"]), 1)
        self.assertEqual(res["failed"][0]["endpoint"], "m-s-ep2")
        self.assertIn("ep2 locked", res["failed"][0]["error"])

    def test_cancel_running_and_queued_jobs_and_idempotent_retry(self):
        self.executor.block_load.clear()
        body1 = self._body()
        j1 = self.queue.submit(body1)
        self.assertTrue(self.executor.entered_load.wait(2.0))
        # Idempotent retry returns same job ID
        self.assertEqual(self.queue.submit(body1)["id"], j1["id"])
        j2 = self.queue.submit(self._body())
        self.assertEqual(j2["queue_position"], 1)
        # Cancel queued job immediately
        self.assertEqual(self.queue.get(j2["id"], cancel=True)["status"], "cancelled")
        # Cancel running job releases runtime
        self.queue.get(j1["id"], cancel=True)
        done1 = self._wait(j1["id"])
        self.assertEqual(done1["status"], "cancelled")
        self.assertEqual(done1["resource_state"], "released")
        self.assertFalse(self.backend.active)

    def test_default_keep_alive_is_always_on_and_switchable_and_persists_across_restart(self):
        # 1. Default keep_alive_seconds when omitted is -1 (always-on)
        first = self._wait(self.queue.submit(self._body()))
        self.assertEqual(first["status"], "succeeded")
        self.assertEqual(first["keep_alive_seconds"], -1)
        self.assertEqual(first["resource_state"], "retained")
        warm = self.queue.runtime_status()["warm"]
        self.assertTrue(warm["always_on"])
        self.assertIsNone(warm["idle_remaining_seconds"])

        # 2. Switch live warm runtime to 30 min (1800) and back to always-on (-1)
        timed = self.queue.update_keep_alive(1800)
        self.assertFalse(timed["warm"]["always_on"])
        self.assertGreater(timed["warm"]["idle_remaining_seconds"], 1700)
        updated = self.queue.update_keep_alive(-1)
        self.assertTrue(updated["warm"]["always_on"])
        self.assertEqual(updated["warm"]["keep_alive_seconds"], -1)
        self.assertIsNone(updated["warm"]["idle_remaining_seconds"])

        # 3. Shutdown local service MUST NOT kill persistent always-on Colab runtime!
        self.queue.shutdown()
        self.assertIn("m-s-ep1", self.backend.active)
        self.assertEqual(self.backend.release_calls, [])

        # 4. Restarting a new Jobs instance restores the warm runtime and reuses it without re-allocating!
        restarted = jobs.Jobs(
            Path(self.tmp.name),
            backend=self.backend,
            hub_client=self.hub,
            executor=self.executor,
            reaper_interval=0.2,
        )
        self.addCleanup(restarted.shutdown)
        restored_warm = restarted.runtime_status()["warm"]
        self.assertIsNotNone(restored_warm)
        self.assertEqual(restored_warm["endpoint"], "m-s-ep1")
        self.assertTrue(restored_warm["always_on"])
        self.assertEqual(restored_warm["model"], "Qwen/Qwen3-8B")

        # Next job on restarted service reuses m-s-ep1 (refreshes token, zero new assign calls)
        j2 = restarted.submit(self._body(keep_alive_seconds=-1))
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            snap = restarted.get(j2["id"])
            if snap["status"] in jobs.TERMINAL and restarted.active != j2["id"]:
                break
            time.sleep(0.01)
        self.assertEqual(snap["status"], "succeeded")
        self.assertTrue(snap["stages"]["allocate"]["reused"])
        self.assertEqual(len(self.backend.assign_calls), 1)

        # Setting keep_alive to 0 via update_keep_alive releases immediately
        rel = restarted.update_keep_alive(0)
        self.assertIsNone(rel["warm"])
        self.assertFalse(self.backend.active)

    def test_submit_does_not_require_personal_consent_checkboxes(self):
        # Personal use: omitting confirm_cu and allow_hf_runtime succeeds cleanly
        body = {
            "model": "Qwen/Qwen3-8B",
            "prompt": "direct submit",
            "spec": self.spec,
            "keep_alive_seconds": 0,
        }
        done = self._wait(self.queue.submit(body))
        self.assertEqual(done["status"], "succeeded")

    def test_job_streams_live_hud_records_notebook_id_and_drive_output_dir(self):
        orig_run_phase = self.executor.run_phase

        def hud_run_phase(connection, *, phase, runner, kernel_id, selection, payload, cancel_event, on_log=None, on_hud=None, **kw):
            if phase == "infer":
                self.assertIn("_job_id", payload)
                if on_hud:
                    on_hud({"epoch": 2, "loss": 0.15, "secret": "hf_SecretToken12345678"})
            kid, res = orig_run_phase(
                connection,
                phase=phase,
                runner=runner,
                kernel_id=kernel_id,
                selection=selection,
                payload=payload,
                cancel_event=cancel_event,
                on_log=on_log,
                **kw,
            )
            if phase == "return":
                res = dict(res, drive_output_dir="/content/drive/MyDrive/colab-inference-cache/outputs/job123")
            return kid, res

        self.executor.run_phase = hud_run_phase
        res = self.queue.infer_sync(
            self._body(notebook_id="nb-train123", use_drive_cache=True, keep_alive_seconds=0)
        )
        self.assertEqual(res["hud"]["epoch"], 2)
        self.assertEqual(res["hud"]["loss"], 0.15)
        self.assertNotIn("hf_SecretToken12345678", str(res["hud"]["secret"]))
        self.assertEqual(res["drive_output_dir"], "/content/drive/MyDrive/colab-inference-cache/outputs/job123")
        snap = self.queue.get(res["job_id"])
        self.assertEqual(snap["notebook_id"], "nb-train123")
        self.assertEqual(snap["drive_output_dir"], "/content/drive/MyDrive/colab-inference-cache/outputs/job123")
        self.assertEqual(snap["hud"]["epoch"], 2)

    def test_load_only_start_service_requires_no_prompt_skips_infer_and_retains_warm_runtime(self):
        start_body = {
            "model": "Qwen/Qwen3-8B",
            "spec": self.spec,
            "notebook_id": "nb-svc001",
            "load_only": True,
            "keep_alive_seconds": 1800,
        }
        started = self._wait(self.queue.submit(start_body))
        self.assertEqual(started["status"], "succeeded")
        self.assertEqual(started["resource_state"], "retained")
        self.assertTrue(started["result"]["ready"])
        self.assertEqual([p[0] for p in self.executor.phases], ["load"])
        warm = self.queue.runtime_status()["warm"]
        self.assertIsNotNone(warm)
        self.assertEqual(warm["notebook_id"], "nb-svc001")

        # Subsequent call reuses the already-warm runtime cleanly
        call_res = self._wait(self.queue.submit(self._body(notebook_id="nb-svc001", keep_alive_seconds=0)))
        self.assertEqual(call_res["status"], "succeeded")
        self.assertTrue(call_res["stages"]["allocate"]["reused"])
        self.assertEqual(len(self.notifications), 1)
        self.assertIn("Service ready for testing", self.notifications[0][1])

    def test_load_only_queues_through_503_until_allocated_supports_mid_run_keep_alive_and_notifies_on_ready(self):
        attempts = {"n": 0}
        orig_assign = self.backend.assign_runtime
        mid_switched = {"done": False}

        def flaky_assign(session, spec):
            attempts["n"] += 1
            if attempts["n"] <= 2:
                if attempts["n"] == 2 and not mid_switched["done"]:
                    mid_switched["done"] = True
                    # Switch keep-alive mid-startup while still queueing for GPU
                    self.queue.update_keep_alive(600)
                raise jobs.Problem(503, "算力池繁忙", code="assign_failed")
            return orig_assign(session, spec)

        self.backend.assign_runtime = flaky_assign
        submitted = self.queue.submit({
            "model": "Qwen/Qwen3-8B",
            "spec": self.spec,
            "notebook_id": "nb-queue503",
            "load_only": True,
        })
        self.assertEqual(submitted["keep_alive_seconds"], -1)
        done = self._wait(submitted["id"])
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(attempts["n"], 3)
        self.assertEqual(done["keep_alive_seconds"], 600)
        self.assertTrue(any("queue retry" in line for line in done["logs"]))
        self.assertTrue(any("Allocated" in line for line in done["logs"]))
        self.assertNotIn("Queued", str((done.get("hud") or {}).get("stage") or ""))
        self.assertEqual(len(self.notifications), 1)
        self.assertIn("Service ready for testing", self.notifications[0][1])

    def test_load_only_503_queue_cancels_promptly_when_user_stops(self):
        entered = threading.Event()

        def always_503(session, spec):
            entered.set()
            raise jobs.Problem(503, "算力池繁忙", code="assign_failed")

        self.backend.assign_runtime = always_503
        submitted = self.queue.submit({
            "model": "Qwen/Qwen3-8B",
            "spec": self.spec,
            "notebook_id": "nb-cancel503",
            "load_only": True,
        })
        self.assertTrue(entered.wait(timeout=2.0))
        t0 = time.monotonic()
        self.queue.get(submitted["id"], cancel=True)
        done = self._wait(submitted["id"])
        self.assertLess(time.monotonic() - t0, 1.5)
        self.assertEqual(done["status"], "cancelled")
        self.assertEqual(self.notifications, [])

    def test_backend_suppresses_unconditional_desktop_notify_when_browser_ui_is_actively_open(self):
        self.queue.mark_ui_active()
        done = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-in-view",
                "load_only": True,
            })
        )
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(self.notifications, [], "must not pop desktop banner from backend while browser UI is active")

    def test_candidate_specs_auto_rotates_on_503_reuses_notebook_hash_and_records_winning_gpu(self):
        g4 = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}
        h100 = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}
        a100hm = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}

        orig_account = self.backend.account
        def account_with_all(session):
            info = dict(orig_account(session))
            info["specs"] = [{"key": s, "eligible": True} for s in (self.spec, g4, h100, a100hm)]
            return info
        self.backend.account = account_with_all

        calls = []
        orig_assign = self.backend.assign_runtime

        def rotating_assign(session, spec, *, notebook_hash=None):
            calls.append((spec["accelerator"], spec["shape"], notebook_hash))
            # Round 1: G4=503, H100=503, A100 Highmem=503 -> Round 2: G4 succeeds (same notebook_hash as round 1!)
            if len(calls) <= 3:
                raise jobs.Problem(503, "算力池繁忙", code="assign_failed")
            return orig_assign(session, spec)

        self.backend.assign_runtime = rotating_assign
        submitted = self.queue.submit({
            "model": "Qwen/Qwen3-8B",
            "spec": g4,
            "candidate_specs": [g4, h100, a100hm],
            "notebook_id": "nb-autorot",
            "load_only": True,
        })
        done = self._wait(submitted["id"])
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual([c[:2] for c in calls], [
            ("G4", "SHAPE_STANDARD"),
            ("H100", "SHAPE_STANDARD"),
            ("A100", "SHAPE_HIGHMEM"),
            ("G4", "SHAPE_STANDARD"),
        ])
        self.assertIsNotNone(calls[0][2])
        self.assertEqual(calls[0][2], calls[3][2], "same GPU spec must reuse notebook_hash across rounds")
        self.assertNotEqual(calls[0][2], calls[1][2], "distinct GPU specs must have distinct notebook_hashes")
        self.assertEqual(done["spec"], g4)
        self.assertEqual(self.queue.runtime_status()["warm"]["spec"], g4)
        self.assertTrue(any("switching to H100" in line for line in done["logs"]))

    def test_failed_inference_on_reused_warm_runtime_retains_warm_gpu_instead_of_releasing(self):
        # 1. Start and warm up service
        started = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-keepwarm",
                "load_only": True,
                "keep_alive_seconds": 1800,
            })
        )
        self.assertEqual(started["status"], "succeeded")
        self.assertEqual(started["resource_state"], "retained")
        self.assertIsNotNone(self.queue.runtime_status()["warm"])

        # 2. Inference fails (e.g. transient transport error or bad prompt) on reused warm runtime
        self.executor.fail_infer = jobs.Problem(502, "模拟推理抖动", code="kernel_transport_error")
        failed = self._wait(
            self.queue.submit(self._body(notebook_id="nb-keepwarm", keep_alive_seconds=1800))
        )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["resource_state"], "retained", "reused warm GPU must be retained after failed test call")
        self.assertIsNotNone(self.queue.runtime_status()["warm"])
        self.assertEqual(len(self.backend.release_calls), 0)

        # 3. Retry inference immediately reuses the exact same warm GPU AND skips reload!
        self.executor.fail_infer = None
        self.executor.phases.clear()
        recovered = self._wait(
            self.queue.submit(self._body(notebook_id="nb-keepwarm", keep_alive_seconds=1800))
        )
        self.assertEqual(recovered["status"], "succeeded")
        self.assertTrue(recovered["stages"]["allocate"]["reused"])
        self.assertTrue(recovered["stages"]["load"]["reused"])
        self.assertEqual([p[0] for p in self.executor.phases], ["infer", "return"], "must call infer directly without reloading warm service")
        self.assertEqual(len(self.backend.assign_calls), 1)

    def test_drive_auth_callback_notifies_desktop_when_ui_closed_and_suppresses_when_active(self):
        orig_mount = self.executor.mount_drive

        def mount_with_auth_cb(conn, *, kernel_id, drive_cache_dir, session, cancel_event, on_log=None, on_drive_auth=None):
            if on_drive_auth is not None:
                on_drive_auth("https://accounts.google.com/o/oauth2/auth?cb=1")
                on_drive_auth(None)
            return orig_mount(
                conn,
                kernel_id=kernel_id,
                drive_cache_dir=drive_cache_dir,
                session=session,
                cancel_event=cancel_event,
                on_log=on_log,
            )

        self.executor.mount_drive = mount_with_auth_cb

        # UI closed (not polling) -> fires Drive auth desktop notification + ready notification
        done = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-auth-notify",
                "load_only": True,
                "use_drive_cache": True,
            })
        )
        self.assertEqual(done["status"], "succeeded")
        self.assertTrue(
            any("Google Drive Authorization Required" in sub for _title, sub, _msg in self.notifications),
            f"expected Drive auth notification, got {self.notifications!r}",
        )

        # Reset and mark UI active -> backend stays silent (frontend owns popup/notification)
        self.notifications.clear()
        self.queue.release_active_runtime()
        self.queue.mark_ui_active()
        done2 = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-auth-notify",
                "load_only": True,
                "use_drive_cache": True,
            })
        )
        self.assertEqual(done2["status"], "succeeded")
        self.assertEqual(self.notifications, [])

    def test_warm_zero_reload_auto_recovers_when_remote_kernel_was_reset(self):
        started = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-reset-kernel",
                "load_only": True,
                "keep_alive_seconds": -1,
            })
        )
        self.assertEqual(started["status"], "succeeded")
        self.executor.phases.clear()

        # Simulate remote kernel OOM/reset on the very first infer after skipping load
        orig_run_phase = self.executor.run_phase
        infer_calls = {"n": 0}

        def flaky_reset_run_phase(conn, **kwargs):
            if kwargs["phase"] == "infer":
                infer_calls["n"] += 1
                if infer_calls["n"] == 1:
                    raise jobs.Problem(
                        502,
                        "Colab infer · NameError: name '_PANEL_STATE' is not defined",
                        code="remote_execution_error",
                    )
            return orig_run_phase(conn, **kwargs)

        self.executor.run_phase = flaky_reset_run_phase
        recovered = self._wait(
            self.queue.submit(self._body(notebook_id="nb-reset-kernel", keep_alive_seconds=-1))
        )
        self.assertEqual(recovered["status"], "succeeded")
        self.assertEqual(infer_calls["n"], 2)
        self.assertTrue(any("Warm kernel was reset" in line for line in recovered["logs"]))
        self.assertIn("load", [p[0] for p in self.executor.phases])
        self.assertEqual(len(self.backend.assign_calls), 1, "must reuse warm GPU without allocating a new one")

    def test_heartbeat_clears_stale_kernel_on_kernel_404_and_ghost_warm_on_vm_404(self):
        started = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-hb",
                "load_only": True,
                "keep_alive_seconds": -1,
            })
        )
        self.assertEqual(started["status"], "succeeded")
        self.assertIsNotNone(self.queue.warm_runtime["kernel_id"])
        self.assertIsNotNone(self.queue.warm_runtime["loaded_fingerprint"])

        # 1) Heartbeat detects 404 kernel -> clears kernel_id & loaded_fingerprint while preserving warm VM
        self.queue._kernel_pinger = lambda url, tok, kid: 404
        self.queue._last_heartbeat_monotonic = 0.0
        self.queue.heartbeat_interval = 1.0
        self.queue._heartbeat_warm_runtime()
        self.assertIsNotNone(self.queue.warm_runtime)
        self.assertIsNone(self.queue.warm_runtime["kernel_id"])
        self.assertIsNone(self.queue.warm_runtime["loaded_fingerprint"])

        # 2) Heartbeat detects 404 VM (evicted by Colab) -> clears ghost warm_runtime cleanly
        orig_refresh = self.backend.refresh_runtime_connection
        self.backend.refresh_runtime_connection = lambda sess, ep: (_ for _ in ()).throw(
            jobs.Problem(404, "Colab 运行时已不存在", code="runtime_not_found")
        )
        self.queue._last_heartbeat_monotonic = 0.0
        self.queue._heartbeat_warm_runtime()
        self.assertIsNone(self.queue.warm_runtime)
        self.backend.refresh_runtime_connection = orig_refresh

    def test_drive_api_credentials_passed_to_mount_load_and_return_without_browser_auth(self):
        seen_mount_auth = []
        seen_phase_auth = []
        self.backend.drive_api_credentials = lambda sess: {"access_token": "ya29.fake_tok", "quota_project": "proj-q"}

        orig_mount = self.executor.mount_drive
        orig_run = self.executor.run_phase

        def mount_spy(conn, *, kernel_id, drive_cache_dir, session, cancel_event, on_log=None, on_drive_auth=None, drive_api_auth=None):
            seen_mount_auth.append(drive_api_auth)
            kid, res = orig_mount(
                conn,
                kernel_id=kernel_id,
                drive_cache_dir=drive_cache_dir,
                session=session,
                cancel_event=cancel_event,
                on_log=on_log,
            )
            res["mode"] = "drive_api"
            return kid, res

        def run_spy(conn, **kwargs):
            seen_phase_auth.append((kwargs["phase"], kwargs.get("drive_api_auth")))
            kwargs.pop("drive_api_auth", None)
            return orig_run(conn, **kwargs)

        self.executor.mount_drive = mount_spy
        self.executor.run_phase = run_spy

        done = self._wait(
            self.queue.submit(self._body(use_drive_cache=True, keep_alive_seconds=600))
        )
        self.assertEqual(done["status"], "succeeded")
        self.assertEqual(seen_mount_auth, [{"access_token": "ya29.fake_tok", "quota_project": "proj-q"}])
        self.assertEqual(
            seen_phase_auth,
            [
                ("load", {"access_token": "ya29.fake_tok", "quota_project": "proj-q"}),
                ("infer", None),
                ("return", {"access_token": "ya29.fake_tok", "quota_project": "proj-q"}),
            ],
        )
        self.assertEqual(self.queue.warm_runtime.get("drive_mode"), "drive_api")

    def test_multi_notebook_concurrent_gpus_isolation_keep_alive_limit_and_restart_restore(self):
        spec_l4 = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
        spec_h100 = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}
        spec_t4 = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
        self.backend.specs = [spec_l4, spec_h100, spec_t4]

        # Track true parallel execution across two different Notebooks
        entered_models = set()
        both_running = threading.Event()
        orig_run = self.executor.run_phase

        def parallel_run_phase(conn, **kwargs):
            if kwargs["phase"] == "load":
                entered_models.add(kwargs["selection"]["repo"])
                if len(entered_models) >= 2:
                    both_running.set()
                both_running.wait(timeout=1.5)
            return orig_run(conn, **kwargs)

        self.executor.run_phase = parallel_run_phase
        self.queue.max_concurrent_runtimes = 2

        j_a = self.queue.submit(
            self._body(
                notebook_id="nb-alpha",
                model="org/model-a",
                spec=spec_l4,
                load_only=True,
                keep_alive_seconds=-1,
            )
        )
        j_b = self.queue.submit(
            self._body(
                notebook_id="nb-beta",
                model="org/model-b",
                spec=spec_h100,
                load_only=True,
                keep_alive_seconds=-1,
            )
        )
        r_a = self._wait(j_a, timeout=5.0)
        r_b = self._wait(j_b, timeout=5.0)
        self.assertEqual(r_a["status"], "succeeded")
        self.assertEqual(r_b["status"], "succeeded")
        self.assertTrue(both_running.is_set(), "Two different Notebooks must execute load in parallel!")
        self.assertNotEqual(r_a["endpoint"], r_b["endpoint"])

        st = self.queue.runtime_status()
        self.assertEqual(len(st["runtimes"]), 2)
        by_nb = {rt["notebook_id"]: rt for rt in st["runtimes"]}
        self.assertEqual(by_nb["nb-alpha"]["spec"], spec_l4)
        self.assertEqual(by_nb["nb-beta"]["spec"], spec_h100)

        # Inference on each Notebook reuses its own GPU & skips reload without disturbing the other
        self.executor.run_phase = orig_run
        inf_a = self._wait(
            self.queue.submit(
                self._body(notebook_id="nb-alpha", model="org/model-a", spec=spec_l4, prompt="hi a", keep_alive_seconds=-1)
            )
        )
        inf_b = self._wait(
            self.queue.submit(
                self._body(notebook_id="nb-beta", model="org/model-b", spec=spec_h100, prompt="hi b", keep_alive_seconds=-1)
            )
        )
        self.assertEqual(inf_a["status"], "succeeded")
        self.assertEqual(inf_b["status"], "succeeded")
        self.assertTrue(inf_a["stages"]["allocate"]["reused"])
        self.assertTrue(inf_a["stages"]["load"]["reused"])
        self.assertTrue(inf_b["stages"]["allocate"]["reused"])
        self.assertTrue(inf_b["stages"]["load"]["reused"])
        self.assertEqual(inf_a["endpoint"], r_a["endpoint"])
        self.assertEqual(inf_b["endpoint"], r_b["endpoint"])

        # 3rd concurrent Notebook rejected cleanly at max_concurrent_runtimes=2
        j_c = self._wait(
            self.queue.submit(
                self._body(notebook_id="nb-gamma", model="org/model-c", spec=spec_t4, load_only=True, keep_alive_seconds=-1)
            )
        )
        self.assertEqual(j_c["status"], "failed")
        self.assertEqual(j_c["error_code"], "runtime_limit_reached")

        # Update keep-alive on nb-alpha ONLY -> nb-beta stays always_on (-1)
        ka_st = self.queue.update_keep_alive(1800, notebook_id="nb-alpha")
        by_nb_ka = {rt["notebook_id"]: rt for rt in ka_st["runtimes"]}
        self.assertEqual(by_nb_ka["nb-alpha"]["keep_alive_seconds"], 1800)
        self.assertEqual(by_nb_ka["nb-beta"]["keep_alive_seconds"], -1)

        # Restart preserves BOTH concurrent runtimes via runtime-state.json v2
        self.queue.shutdown()
        restarted = jobs.Jobs(
            Path(self.tmp.name),
            backend=self.backend,
            hub_client=self.hub,
            executor=self.executor,
            reaper_interval=0.2,
            desktop_notifier=lambda *a: None,
        )
        self.addCleanup(restarted.shutdown)
        self.assertEqual(len(restarted.runtime_status()["runtimes"]), 2)

        # Release nb-alpha ONLY -> nb-beta stays warm & alive!
        rel = restarted.release_active_runtime(notebook_id="nb-alpha")
        self.assertTrue(rel["released"])
        self.assertEqual(rel["endpoint"], r_a["endpoint"])
        rem = restarted.runtime_status()["runtimes"]
        self.assertEqual(len(rem), 1)
        self.assertEqual(rem[0]["notebook_id"], "nb-beta")
        self.assertIn(r_b["endpoint"], self.backend.active)
        self.assertNotIn(r_a["endpoint"], self.backend.active)

    def test_reuse_existing_gpu_takeover_restarts_kernel_and_transfers_ownership_without_reallocating(self):
        restarted_kernels = []

        def fake_restart_kernel(conn, kid, **kw):
            restarted_kernels.append((conn.get("url"), kid))
            return True, f"{kid}-fresh"

        self.executor.restart_kernel = fake_restart_kernel
        spec_a100 = dict(self.spec)

        # 1. Start nb-alpha on A100 Highmem
        j_a = self._wait(
            self.queue.submit(
                self._body(notebook_id="nb-alpha", model="org/model-a", spec=spec_a100, load_only=True, keep_alive_seconds=-1)
            )
        )
        self.assertEqual(j_a["status"], "succeeded")
        ep = j_a["endpoint"]
        self.assertEqual(self.backend.seq, 1)

        # 2. nb-beta takes over nb-alpha's existing idle A100 via reuse_endpoint
        j_b = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-beta",
                    model="org/model-b",
                    spec=spec_a100,
                    load_only=True,
                    keep_alive_seconds=-1,
                    reuse_endpoint=ep,
                )
            )
        )
        self.assertEqual(j_b["status"], "succeeded", j_b.get("error"))
        self.assertEqual(j_b["endpoint"], ep)
        self.assertTrue(j_b["stages"]["allocate"]["reused"])
        self.assertTrue(j_b["stages"]["allocate"]["taken_over"])
        self.assertEqual(self.backend.seq, 1)  # NO new allocation!
        self.assertEqual(len(restarted_kernels), 1)  # Kernel restarted to clear VRAM!
        self.assertIn(ep, self.backend.active)

        # Ownership transferred to nb-beta; nb-alpha no longer holds the runtime
        rts = self.queue.runtime_status()["runtimes"]
        self.assertEqual(len(rts), 1)
        self.assertEqual(rts[0]["endpoint"], ep)
        self.assertEqual(rts[0]["notebook_id"], "nb-beta")
        self.assertEqual(rts[0]["model"], "org/model-b")

        # 3. Non-existent reuse_endpoint fails cleanly with 404 reuse_runtime_not_found
        j_bad = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-gamma",
                    model="org/model-c",
                    spec=spec_a100,
                    load_only=True,
                    reuse_endpoint="ep-does-not-exist",
                )
            )
        )
        self.assertEqual(j_bad["status"], "failed")
        self.assertEqual(j_bad["error_code"], "reuse_runtime_not_found")

    def test_probe_warm_runtime_and_custom_hf_503_offline_fallback(self):
        # 1. Start a warm runtime for nb-probe
        probed_codes = []

        def fake_probe_kernel(conn, code, *, kernel_id=None, timeout=30.0):
            probed_codes.append((conn.get("url"), kernel_id, code))
            return kernel_id, {"ok": True, "stdout": "diffusers 0.43.0\n", "stderr": "", "error": None, "traceback": None}

        self.executor.probe_kernel = fake_probe_kernel
        j = self._wait(
            self.queue.submit(
                self._body(notebook_id="nb-probe", model="org/m", spec=self.spec, load_only=True, keep_alive_seconds=-1)
            )
        )
        self.assertEqual(j["status"], "succeeded")

        # Probe runs cleanly on idle warm runtime and preserves idle state
        res = self.queue.probe_warm_runtime("print('hi')", notebook_id="nb-probe")
        self.assertTrue(res["ok"])
        self.assertIn("diffusers 0.43.0", res["stdout"])
        self.assertEqual(len(probed_codes), 1)
        self.assertEqual(self.queue.runtime_status()["runtimes"][0]["state"], "idle")

        # Boundary checks enforced on probe code (forbids drive.mount)
        with self.assertRaises(Problem) as ctx_b:
            self.queue.probe_warm_runtime("from google.colab import drive\ndrive.mount('/x')", notebook_id="nb-probe")
        self.assertEqual(ctx_b.exception.code, "forbidden_platform_code")

        # Missing notebook warm runtime -> 404 no_warm_runtime (zero allocation)
        with self.assertRaises(Problem) as ctx_m:
            self.queue.probe_warm_runtime("print(1)", notebook_id="nb-none")
        self.assertEqual(ctx_m.exception.code, "no_warm_runtime")

        # 2. Custom runner tolerates transient local HF 503 when submitting
        import hub as hub_mod

        orig_resolve = self.hub.resolve_model_target
        self.hub.resolve_model_target = lambda *a, **kw: (_ for _ in ()).throw(
            hub_mod.HubError("无法连接 Hugging Face", 503)
        )
        try:
            j_offline = self._wait(
                self.queue.submit(
                    self._body(
                        notebook_id="nb-probe",
                        model="org/m",
                        runner="custom",
                        custom_load_code="STATE['ok'] = True\n",
                        custom_infer_code="RESULT = 'ok'\n",
                        spec=self.spec,
                        load_only=True,
                        keep_alive_seconds=-1,
                    )
                )
            )
            self.assertEqual(j_offline["status"], "succeeded", j_offline.get("error"))
        finally:
            self.hub.resolve_model_target = orig_resolve

    def test_dead_kernel_state_recovery_and_crash_invalidation(self):
        # 1. Warm up a runtime with Drive cache mounted
        j0 = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-recover",
                    model="org/m",
                    runner="custom",
                    custom_load_code="STATE['ok'] = True\n",
                    custom_infer_code="RESULT = 'ok'\n",
                    spec=self.spec,
                    load_only=True,
                    keep_alive_seconds=-1,
                    use_drive_cache=True,
                )
            )
        )
        self.assertEqual(j0["status"], "succeeded")
        ep = j0["endpoint"]

        # 2. Simulate stale blank kernel returning runners.py's exact message:
        #    "Runner 'custom' is not loaded in kernel state."
        #    jobs.py MUST auto-refresh, re-mount Drive, re-load, and complete infer + return!
        orig_run = self.executor.run_phase
        orig_mount = self.executor.mount_drive
        calls = []
        failed_once = {"done": False}

        def wrapped_mount(conn, **kw):
            calls.append("mount_drive")
            return orig_mount(conn, **kw)

        def wrapped_run(conn, **kw):
            phase = kw.get("phase")
            calls.append(phase)
            if phase == "infer" and not failed_once["done"]:
                failed_once["done"] = True
                raise Problem(
                    500,
                    "Colab infer · RuntimeError: Runner 'custom' is not loaded in kernel state.",
                    code="remote_execution_error",
                )
            return orig_run(conn, **kw)

        self.executor.mount_drive = wrapped_mount
        self.executor.run_phase = wrapped_run
        try:
            j1 = self._wait(
                self.queue.submit(
                    self._body(
                        notebook_id="nb-recover",
                        model="org/m",
                        runner="custom",
                        custom_load_code="STATE['ok'] = True\n",
                        custom_infer_code="RESULT = 'ok'\n",
                        spec=self.spec,
                        keep_alive_seconds=-1,
                        use_drive_cache=True,
                    )
                )
            )
            self.assertEqual(j1["status"], "succeeded", j1.get("error"))
            self.assertEqual(j1["endpoint"], ep)
            self.assertEqual(calls, ["infer", "mount_drive", "load", "infer", "return"])

            # 3. Simulate kernel OOM crash ("Kernel restarting before the code finished.")
            calls.clear()

            def crash_infer(conn, **kw):
                phase = kw.get("phase")
                calls.append(phase)
                if phase == "infer":
                    raise Problem(
                        502,
                        "Colab infer 远端通信失败：RuntimeError",
                        code="kernel_transport_error",
                        detail="Kernel restarting before the code finished.",
                    )
                return orig_run(conn, **kw)

            self.executor.run_phase = crash_infer
            j2 = self._wait(
                self.queue.submit(
                    self._body(
                        notebook_id="nb-recover",
                        model="org/m",
                        runner="custom",
                        custom_load_code="STATE['ok'] = True\n",
                        custom_infer_code="RESULT = 'ok'\n",
                        spec=self.spec,
                        keep_alive_seconds=-1,
                        use_drive_cache=True,
                    )
                )
            )
            self.assertEqual(j2["status"], "failed")
            self.assertEqual(j2["error_code"], "kernel_crashed")
            # Warm GPU is retained, and loaded/drive state was invalidated so next run reloads cleanly
            warm_entry = self.queue.warm_runtimes[ep]
            self.assertEqual(warm_entry["state"], "idle")
            self.assertIsNone(warm_entry.get("loaded_fingerprint"))
            self.assertFalse(warm_entry.get("drive_mounted"))

            # 4. Next Run Test automatically re-mounts Drive + reloads without hitting stale kernel error!
            calls.clear()
            self.executor.run_phase = lambda conn, **kw: (calls.append(kw.get("phase")), orig_run(conn, **kw))[1]
            j3 = self._wait(
                self.queue.submit(
                    self._body(
                        notebook_id="nb-recover",
                        model="org/m",
                        runner="custom",
                        custom_load_code="STATE['ok'] = True\n",
                        custom_infer_code="RESULT = 'ok'\n",
                        spec=self.spec,
                        keep_alive_seconds=-1,
                        use_drive_cache=True,
                    )
                )
            )
            self.assertEqual(j3["status"], "succeeded", j3.get("error"))
            self.assertEqual(calls, ["mount_drive", "load", "infer", "return"])
        finally:
            self.executor.mount_drive = orig_mount
            self.executor.run_phase = orig_run

    def test_delete_and_clear_run_history_removes_files_and_protects_active_jobs(self):
        # Submit and finish two jobs on nb-a and one on nb-b
        j_a1 = self._wait(self.queue.submit(self._body(notebook_id="nb-a", model="org/m-a")))
        j_a2 = self._wait(self.queue.submit(self._body(notebook_id="nb-a", model="org/m-a")))
        j_b1 = self._wait(self.queue.submit(self._body(notebook_id="nb-b", model="org/m-b")))
        self.assertEqual(j_a1["status"], "succeeded")
        self.assertEqual(j_a2["status"], "succeeded")
        self.assertEqual(j_b1["status"], "succeeded")

        # Create a fake artifact file for j_a1 to ensure artifacts/<id>/ is also cleaned up
        art_dir = self.queue.artifacts_dir / j_a1["id"]
        art_dir.mkdir(parents=True, exist_ok=True)
        (art_dir / "out.png").write_bytes(b"png")
        job_file_a1 = self.queue.folder / f"job-{j_a1['id']}.json"
        self.assertTrue(job_file_a1.exists())

        # Delete single finished job
        del_res = self.queue.delete(j_a1["id"])
        self.assertEqual(del_res, {"deleted": True, "id": j_a1["id"]})
        self.assertNotIn(j_a1["id"], self.queue.rows)
        self.assertFalse(job_file_a1.exists())
        self.assertFalse(art_dir.exists())

        # Deleting a non-existent ID raises 404 job_not_found
        with self.assertRaises(Problem) as ctx_nf:
            self.queue.delete(j_a1["id"])
        self.assertEqual(ctx_nf.exception.status, 404)
        self.assertEqual(ctx_nf.exception.code, "job_not_found")

        # Inject a running job and a cleanup_pending job on nb-a -> both must be protected (409)
        running_id = uuid4().hex
        cleanup_id = uuid4().hex
        with self.queue.changed:
            self.queue.rows[running_id] = {
                "id": running_id,
                "notebook_id": "nb-a",
                "status": "running",
                "resource_state": "assigned",
            }
            self.queue.rows[cleanup_id] = {
                "id": cleanup_id,
                "notebook_id": "nb-a",
                "status": "failed",
                "resource_state": "cleanup_pending",
            }

        for protected_id in (running_id, cleanup_id):
            with self.assertRaises(Problem) as ctx_act:
                self.queue.delete(protected_id)
            self.assertEqual(ctx_act.exception.status, 409)
            self.assertEqual(ctx_act.exception.code, "job_active")

        # clear_history(notebook_id="nb-a") deletes j_a2, skips running+cleanup_pending, leaves j_b1 untouched
        clr_res = self.queue.clear_history(notebook_id="nb-a")
        self.assertEqual(clr_res["deleted"], 1)
        self.assertEqual(clr_res["deleted_ids"], [j_a2["id"]])
        self.assertEqual(clr_res["skipped_active"], 2)
        self.assertEqual(clr_res["notebook_id"], "nb-a")
        self.assertNotIn(j_a2["id"], self.queue.rows)
        self.assertFalse((self.queue.folder / f"job-{j_a2['id']}.json").exists())
        self.assertIn(running_id, self.queue.rows)
        self.assertIn(cleanup_id, self.queue.rows)
        self.assertIn(j_b1["id"], self.queue.rows)

    def test_crash_recovery_preserves_persistent_busy_gpu_and_resets_kernel_while_reaping_ephemeral(self):
        # Allocate two live GPUs on Colab: ep1 (persistent always-on) and ep2 (ephemeral keep_alive=0)
        h1 = self.backend.assign_runtime(None, self.spec)
        h2 = self.backend.assign_runtime(None, self.spec)
        ep1, ep2 = h1["endpoint"], h2["endpoint"]

        with tempfile.TemporaryDirectory() as crash_dir:
            folder = Path(crash_dir)
            # Simulate crash mid-load: ep1 was busy with keep_alive=-1, ep2 was busy with keep_alive=0
            (folder / "runtime-state.json").write_text(
                json.dumps(
                    {
                        "version": 2,
                        "runtimes": [
                            {
                                "endpoint": ep1,
                                "url": h1["url"],
                                "spec": dict(self.spec),
                                "owner": "user-1",
                                "notebook_id": "nb-crash",
                                "kernel_id": "k-old",
                                "gpu": "NVIDIA L4",
                                "state": "busy",
                                "keep_alive_seconds": -1,
                                "idle_deadline_epoch": None,
                            }
                        ],
                    }
                )
            )
            j1_id = uuid4().hex
            j2_id = uuid4().hex
            (folder / f"job-{j1_id}.json").write_text(
                json.dumps(
                    {
                        "id": j1_id,
                        "owner": "user-1",
                        "notebook_id": "nb-crash",
                        "model": "org/m1",
                        "runner": "custom",
                        "spec": dict(self.spec),
                        "endpoint": ep1,
                        "status": "running",
                        "phase": "load",
                        "resource_state": "allocated",
                        "keep_alive_seconds": -1,
                        "logs": [],
                        "stages": {},
                    }
                )
            )
            (folder / f"job-{j2_id}.json").write_text(
                json.dumps(
                    {
                        "id": j2_id,
                        "owner": "user-1",
                        "notebook_id": "nb-ephem",
                        "model": "org/m2",
                        "runner": "custom",
                        "spec": dict(self.spec),
                        "endpoint": ep2,
                        "status": "running",
                        "phase": "load",
                        "resource_state": "allocated",
                        "keep_alive_seconds": 0,
                        "logs": [],
                        "stages": {},
                    }
                )
            )

            restarted = jobs.Jobs(
                folder,
                backend=self.backend,
                hub_client=self.hub,
                executor=self.executor,
                reaper_interval=0.1,
                discover_interval=0.0,
                desktop_notifier=lambda *args: None,
            )
            try:
                # Wait for recover() to release ep2 while keeping ep1 alive
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and ep2 in self.backend.active:
                    time.sleep(0.05)

                self.assertNotIn(ep2, self.backend.active, "ephemeral crashed GPU must still be released")
                self.assertIn(ep1, self.backend.active, "persistent crashed GPU must be preserved")
                self.assertEqual(restarted.rows[j1_id]["resource_state"], "retained")
                self.assertEqual(restarted.rows[j2_id]["resource_state"], "released")

                rts = restarted.runtime_status()["runtimes"]
                self.assertEqual(len(rts), 1)
                self.assertEqual(rts[0]["endpoint"], ep1)
                self.assertEqual(rts[0]["state"], "idle")
                self.assertTrue(rts[0]["recovered"])
                self.assertTrue(rts[0]["needs_kernel_restart"])

                # Next run on nb-crash reuses ep1 (zero new assign_runtime calls) and calls restart_kernel
                restart_calls = []
                self.executor.restart_kernel = lambda conn, kid=None: (restart_calls.append((conn["url"], kid)), (True, "k-fresh"))[1]
                assign_before = len(self.backend.assign_calls)
                submitted = restarted.submit(
                    self._body(
                        notebook_id="nb-crash",
                        model="org/m1",
                        keep_alive_seconds=-1,
                    )
                )
                deadline = time.monotonic() + 8.0
                res = restarted.get(submitted["id"])
                while res["status"] not in jobs.TERMINAL and time.monotonic() < deadline:
                    time.sleep(0.02)
                    res = restarted.get(submitted["id"])
                self.assertEqual(res["status"], "succeeded", res.get("error"))
                self.assertEqual(res["endpoint"], ep1)
                self.assertEqual(len(self.backend.assign_calls), assign_before)
                self.assertEqual(len(restart_calls), 1)
                self.assertFalse(restarted.runtime_status()["runtimes"][0]["needs_kernel_restart"])
            finally:
                restarted.shutdown()

    def test_auto_discover_unmanaged_live_gpu_reuse_and_detach_on_delete(self):
        # Put an unmanaged GPU directly on Google Colab (e.g., started on another Mac or after losing local state)
        a100_spec = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
        self.backend.specs = [self.spec, a100_spec]
        h_cloud = self.backend.assign_runtime(None, a100_spec)
        ep_cloud = h_cloud["endpoint"]

        with tempfile.TemporaryDirectory() as fresh_dir:
            fresh = jobs.Jobs(
                Path(fresh_dir),
                backend=self.backend,
                hub_client=self.hub,
                executor=self.executor,
                reaper_interval=0.1,
                discover_interval=60.0,
                desktop_notifier=lambda *args: None,
            )
            try:
                # Startup background discovery automatically adopts ep_cloud as an unassigned reusable GPU
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline and not fresh.runtime_status()["runtimes"]:
                    time.sleep(0.05)

                rts = fresh.runtime_status()["runtimes"]
                self.assertEqual(len(rts), 1)
                self.assertEqual(rts[0]["endpoint"], ep_cloud)
                self.assertIsNone(rts[0]["notebook_id"])
                self.assertTrue(rts[0]["adopted"])
                self.assertTrue(rts[0]["needs_kernel_restart"])
                self.assertTrue(rts[0]["always_on"])

                # Any Notebook can immediately reuse the auto-discovered GPU via reuse_endpoint
                restart_calls = []
                self.executor.restart_kernel = lambda conn, kid=None: (restart_calls.append(kid), (True, "k-new"))[1]
                assign_before = len(self.backend.assign_calls)
                submitted = fresh.submit(
                    self._body(
                        notebook_id="nb-any",
                        model="org/big",
                        spec=a100_spec,
                        reuse_endpoint=ep_cloud,
                        keep_alive_seconds=-1,
                    )
                )
                deadline = time.monotonic() + 8.0
                res = fresh.get(submitted["id"])
                while res["status"] not in jobs.TERMINAL and time.monotonic() < deadline:
                    time.sleep(0.02)
                    res = fresh.get(submitted["id"])
                self.assertEqual(res["status"], "succeeded", res.get("error"))
                self.assertEqual(res["endpoint"], ep_cloud)
                self.assertEqual(len(self.backend.assign_calls), assign_before)
                self.assertEqual(len(restart_calls), 1)
                self.assertEqual(fresh.runtime_status()["runtimes"][0]["notebook_id"], "nb-any")
                self.assertFalse(fresh.runtime_status()["runtimes"][0]["adopted"])

                # Detaching when Notebook is deleted returns it cleanly to unassigned reusable state
                detached = fresh.detach_notebook_runtimes("nb-any")
                self.assertEqual(detached, [ep_cloud])
                self.assertIsNone(fresh.runtime_status()["runtimes"][0]["notebook_id"])
                self.assertTrue(fresh.runtime_status()["runtimes"][0]["adopted"])
            finally:
                fresh.shutdown()

    def test_save_outputs_to_drive_works_without_weight_cache_or_mount_drive(self):
        self.backend.drive_api_credentials = lambda sess: {"access_token": "ya29.out-only", "quota_project": "qp-1"}
        seen = []
        orig_run = self.executor.run_phase
        orig_mount = self.executor.mount_drive
        mount_calls = []

        def track_mount(conn, **kw):
            mount_calls.append(kw)
            return orig_mount(conn, **kw)

        def track_run(conn, **kw):
            seen.append(
                {
                    "phase": kw.get("phase"),
                    "use_drive_cache": kw.get("use_drive_cache"),
                    "save_outputs_to_drive": kw.get("save_outputs_to_drive"),
                    "drive_api_auth": kw.get("drive_api_auth"),
                    "payload_save": (kw.get("payload") or {}).get("_save_outputs_to_drive"),
                }
            )
            return orig_run(conn, **kw)

        self.executor.mount_drive = track_mount
        self.executor.run_phase = track_run
        try:
            res = self._wait(
                self.queue.submit(
                    self._body(
                        use_drive_cache=False,
                        save_outputs_to_drive=True,
                    )
                )
            )
        finally:
            self.executor.mount_drive = orig_mount
            self.executor.run_phase = orig_run

        self.assertEqual(res["status"], "succeeded", res.get("error"))
        self.assertEqual(mount_calls, [], "must not mount Drive when weight cache is off")
        by_phase = {item["phase"]: item for item in seen}
        self.assertFalse(by_phase["load"]["use_drive_cache"])
        self.assertIsNone(by_phase["load"]["drive_api_auth"], "load must not pull weights from Drive")
        self.assertTrue(by_phase["infer"]["payload_save"])
        self.assertTrue(by_phase["return"]["save_outputs_to_drive"])
        self.assertEqual(by_phase["return"]["drive_api_auth"], {"access_token": "ya29.out-only", "quota_project": "qp-1"})

        # Conversely, when use_drive_cache=True but save_outputs_to_drive=False, return must NOT sync outputs to Drive
        seen.clear()
        self.executor.mount_drive = track_mount
        self.executor.run_phase = track_run
        try:
            res2 = self._wait(
                self.queue.submit(
                    self._body(
                        model="org/m-cache-no-out",
                        use_drive_cache=True,
                        save_outputs_to_drive=False,
                    )
                )
            )
        finally:
            self.executor.mount_drive = orig_mount
            self.executor.run_phase = orig_run
        self.assertEqual(res2["status"], "succeeded", res2.get("error"))
        by_phase2 = {item["phase"]: item for item in seen}
        self.assertTrue(by_phase2["load"]["use_drive_cache"])
        self.assertFalse(by_phase2["infer"]["payload_save"])
        self.assertFalse(by_phase2["return"]["save_outputs_to_drive"])
        self.assertIsNone(by_phase2["return"]["drive_api_auth"])

    def test_auto_gpu_deprioritizes_running_type_skips_412_capped_gpu_and_fails_if_all_412(self):
        spec_g4 = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}
        spec_l4 = {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
        spec_h100 = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}
        self.backend.specs = [spec_g4, spec_l4, spec_h100]
        self.queue._assign_retry_delays = (0.01, 0.01)

        # 1. Start Notebook A on G4 (keep alive)
        ja = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-g4",
                    model="org/ltx",
                    spec=spec_g4,
                    keep_alive_seconds=-1,
                    load_only=True,
                )
            )
        )
        self.assertEqual(ja["status"], "succeeded", ja.get("error"))

        # 2. Launch Notebook B in AUTO mode [G4, L4, H100]:
        #    - G4 must be moved behind L4/H100 since G4 is already running
        #    - Round 1: L4 -> 503, H100 -> 503, G4 -> 412 (per-GPU cap) -> G4 dropped!
        #    - Round 2: L4 succeeds (and G4 is never tried again)
        orig_assign = self.backend.assign_runtime
        tried = []
        l4_attempts = [0]

        def smart_assign(session, spec):
            acc = spec["accelerator"]
            tried.append(acc)
            if acc == "G4":
                raise Problem(409, "limit", code="too_many_assignments", detail="Precondition Failed")
            if acc == "H100":
                raise Problem(503, "busy", code="assign_failed")
            if acc == "L4":
                l4_attempts[0] += 1
                if l4_attempts[0] == 1:
                    raise Problem(503, "busy", code="assign_failed")
            return orig_assign(session, spec)

        self.backend.assign_runtime = smart_assign
        try:
            jb = self._wait(
                self.queue.submit(
                    self._body(
                        notebook_id="nb-qwen",
                        model="org/qwen",
                        spec=spec_g4,
                        candidate_specs=[spec_g4, spec_l4, spec_h100],
                        keep_alive_seconds=-1,
                        load_only=True,
                    )
                )
            )
        finally:
            self.backend.assign_runtime = orig_assign

        self.assertEqual(jb["status"], "succeeded", jb.get("error"))
        self.assertEqual(jb["spec"]["accelerator"], "L4")
        self.assertEqual(tried, ["L4", "H100", "G4", "L4"])
        self.assertTrue(any(("concurrency quota" in line or "配额" in line) and "G4" in line for line in jb["logs"]))

        # 3. If ALL candidates return 412 (global account concurrency cap), fail cleanly with too_many_assignments
        def all_412(session, spec):
            raise Problem(409, "limit", code="too_many_assignments", detail="Precondition Failed")

        self.backend.assign_runtime = all_412
        try:
            jc = self._wait(
                self.queue.submit(
                    self._body(
                        notebook_id="nb-cap",
                        model="org/cap",
                        spec=spec_h100,
                        candidate_specs=[spec_h100, spec_g4],
                        keep_alive_seconds=-1,
                        load_only=True,
                    )
                )
            )
        finally:
            self.backend.assign_runtime = orig_assign

        self.assertEqual(jc["status"], "failed")
        self.assertEqual(jc["error_code"], "too_many_assignments")

    def test_heartbeat_calls_colab_tfe_keep_alive_and_kernel_touch_for_idle_persistent_runtime(self):
        tfe_calls = []
        touched_calls = []

        self.backend.keep_alive_runtime = lambda sess, ep: (tfe_calls.append(ep) or True)
        self.queue._kernel_pinger = lambda url, tok, kid: 200
        self.queue._kernel_toucher = lambda conn, kid: (touched_calls.append((conn["endpoint"], kid)) or True)
        self.queue.heartbeat_interval = 3600.0

        j = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-ka",
                    model="org/ka",
                    keep_alive_seconds=-1,
                    load_only=True,
                )
            )
        )
        self.assertEqual(j["status"], "succeeded")
        ep = next(iter(self.queue.warm_runtimes.keys()))
        kid = self.queue.warm_runtimes[ep]["kernel_id"]
        self.queue.heartbeat_interval = 0.01
        self.queue._last_heartbeat_monotonic = 0.0
        self.queue._heartbeat_warm_runtime()
        self.assertGreaterEqual(len(tfe_calls), 1)
        self.assertTrue(all(x == ep for x in tfe_calls))
        self.assertGreaterEqual(len(touched_calls), 1)
        self.assertTrue(all(x == (ep, kid) for x in touched_calls))

        # Also verify colab_backend.keep_alive_runtime hits /tun/m/<ep>/keep-alive/ with X-Colab-Tunnel: Google
        seen_req = []

        class _FakeSess:
            def get(self, url, params=None, headers=None, timeout=None):
                seen_req.append((url, params, headers))
                return type("R", (), {"status_code": 200})()

        self.assertTrue(colab_backend.keep_alive_runtime(_FakeSess(), "gpu-g4-test"))
        self.assertEqual(len(seen_req), 1)
        self.assertIn("/tun/m/gpu-g4-test/keep-alive/", seen_req[0][0])
        self.assertEqual(seen_req[0][2]["X-Colab-Tunnel"], "Google")

    def test_interact_appends_artifacts_in_place_stages_artifact_refs_and_supports_non_mutating_assist(self):
        seen_payloads = []
        orig_run_phase = self.executor.run_phase

        def custom_run_phase(conn, **kwargs):
            phase = kwargs["phase"]
            payload = kwargs.get("payload") or {}
            if phase == "infer":
                seen_payloads.append(payload)
                return kwargs.get("kernel_id") or "k-1", {"tokens": 0}
            if phase == "return":
                params = payload.get("parameters") or {}
                action = params.get("action") or "init"
                if action == "init":
                    return kwargs.get("kernel_id") or "k-1", {
                        "text": "Album initialized",
                        "value": {"album_id": payload.get("_job_id"), "items": []},
                        "artifacts": [{"name": "ref_baseline.png", "mime": "image/png", "bytes": b"BASE_PNG"}],
                    }
                if action == "generate":
                    return kwargs.get("kernel_id") or "k-1", {
                        "text": "Generated #1",
                        "value": {"album_id": payload.get("_job_id"), "items": [{"id": 1, "file": "img_0001.png"}]},
                        "artifacts": [{"name": "img_0001.png", "mime": "image/png", "bytes": b"GEN_PNG_1"}],
                    }
                if action == "polish":
                    return kwargs.get("kernel_id") or "k-1", {
                        "text": "polished prompt",
                        "value": {"action": "polish", "polished": "cinematic sunlit portrait"},
                        "artifacts": [],
                    }
            return orig_run_phase(conn, **kwargs)

        self.executor.run_phase = custom_run_phase

        # 1. Initial Run Test creates 1 Run History entry with ref_baseline.png
        j0 = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-album",
                    model="org/qwen",
                    keep_alive_seconds=-1,
                    parameters={"action": "init"},
                )
            )
        )
        self.assertEqual(j0["status"], "succeeded")
        self.assertEqual(len(self.queue.list()["jobs"]), 1)
        self.assertEqual([a["name"] for a in j0["result"]["artifacts"]], ["ref_baseline.png"])

        # 2. Interact (mutate_job=True) with artifact_refs stages ref_baseline.png and appends img_0001.png to the SAME job
        res_gen = self.queue.interact(
            j0["id"],
            self._body(
                notebook_id="nb-album",
                model="org/qwen",
                keep_alive_seconds=-1,
                parameters={"action": "generate", "prompt": "swimsuit"},
            ),
            mutate_job=True,
            artifact_refs=["ref_baseline.png"],
        )
        self.assertTrue(res_gen["ok"])
        self.assertEqual(res_gen["job_id"], j0["id"])
        self.assertEqual(len(self.queue.list()["jobs"]), 1, "interact must NOT create a new Run History entry")
        merged_names = [a["name"] for a in res_gen["job"]["result"]["artifacts"]]
        self.assertEqual(merged_names, ["ref_baseline.png", "img_0001.png"])
        self.assertEqual(seen_payloads[-1]["_job_id"], j0["id"])
        self.assertEqual(seen_payloads[-1]["files"][0]["name"], "ref_baseline.png")
        self.assertEqual(base64.b64decode(seen_payloads[-1]["files"][0]["base64"]), b"BASE_PNG")

        # 3. Interact (mutate_job=False) returns LLM polish result without overwriting album value/artifacts
        res_polish = self.queue.interact(
            j0["id"],
            self._body(
                notebook_id="nb-album",
                model="org/qwen",
                keep_alive_seconds=-1,
                parameters={"action": "polish", "prompt": "beach"},
            ),
            mutate_job=False,
        )
        self.assertTrue(res_polish["ok"])
        self.assertFalse(res_polish["mutated"])
        self.assertEqual(res_polish["step_result"]["value"]["polished"], "cinematic sunlit portrait")
        latest_job = self.queue.get(j0["id"])
        self.assertEqual(len(self.queue.list()["jobs"]), 1)
        self.assertEqual(latest_job["result"]["value"]["items"][0]["file"], "img_0001.png")
        self.assertEqual([a["name"] for a in latest_job["result"]["artifacts"]], ["ref_baseline.png", "img_0001.png"])

    def test_stale_cleanup_pending_without_endpoint_or_gone_endpoint_unblocks_on_live_reconcile(self):
        jid_no_ep = "a" * 32
        jid_gone_ep = "b" * 32
        with self.queue.changed:
            self.queue.rows[jid_no_ep] = {
                "id": jid_no_ep,
                "status": "failed",
                "resource_state": "cleanup_pending",
                "endpoint": None,
                "error": "本机服务意外中断；正在核实运行时释放状态。",
                "logs": [],
            }
            self.queue.rows[jid_gone_ep] = {
                "id": jid_gone_ep,
                "status": "failed",
                "resource_state": "cleanup_pending",
                "endpoint": "m-s-already-gone",
                "error": "本机服务意外中断；正在核实运行时释放状态。",
                "logs": [],
            }
            self.queue.orphaned_endpoints.add("m-s-already-gone")
            self.queue.save(self.queue.rows[jid_no_ep])
            self.queue.save(self.queue.rows[jid_gone_ep])

        # Before live check, submit is safely blocked with 409 cleanup_pending
        with self.assertRaises(Problem) as ctx:
            self.queue.submit(self._body(model="org/m1"))
        self.assertEqual(ctx.exception.status, 409)
        self.assertEqual(ctx.exception.code, "cleanup_pending")

        # Live check confirms Colab has 0 live runtimes -> BOTH stale cleanup_pending rows auto-reconcile!
        rt = self.queue.runtime_status(live=True)
        self.assertEqual(rt["live_assignments"], [])
        self.assertEqual(rt["orphaned_endpoints"], [])
        self.assertEqual(self.queue.rows[jid_no_ep]["resource_state"], "not_acquired")
        self.assertEqual(self.queue.rows[jid_gone_ep]["resource_state"], "released")

        # Submitting a new job now succeeds immediately!
        j_new = self._wait(self.queue.submit(self._body(model="org/m1")))
        self.assertEqual(j_new["status"], "succeeded")

    def test_interact_rejects_non_succeeded_or_busy_target_job(self):
        failed_id = "c" * 32
        cancelled_id = "d" * 32
        ok_id = "e" * 32
        with self.queue.changed:
            self.queue.rows[failed_id] = {
                "id": failed_id,
                "notebook_id": "nb-h3",
                "status": "failed",
                "load_only": False,
                "resource_state": "not_acquired",
                "logs": [],
            }
            self.queue.rows[cancelled_id] = {
                "id": cancelled_id,
                "notebook_id": "nb-h3",
                "status": "cancelled",
                "load_only": False,
                "resource_state": "not_acquired",
                "logs": [],
            }
            self.queue.rows[ok_id] = {
                "id": ok_id,
                "notebook_id": "nb-h3",
                "status": "succeeded",
                "load_only": False,
                "resource_state": "retained",
                "logs": [],
            }
            self.queue._active_interact_by_job[ok_id] = "interact-1111222233334444"

        for bad_id in (failed_id, cancelled_id):
            with self.assertRaises(Problem) as ctx:
                self.queue.interact(bad_id, self._body(notebook_id="nb-h3", model="org/m1"))
            self.assertEqual(ctx.exception.status, 400)
            self.assertEqual(ctx.exception.code, "invalid_interact_target")

        with self.assertRaises(Problem) as busy_ctx:
            self.queue.interact(ok_id, self._body(notebook_id="nb-h3", model="org/m1"))
        self.assertEqual(busy_ctx.exception.status, 409)
        self.assertEqual(busy_ctx.exception.code, "interact_busy")

        # Cancelling a queued interactive step clears interacting flag immediately
        with self.queue.changed:
            queued_step = {"id": "interact-1111222233334444", "status": "queued"}
            self.queue.waiting.append((queued_step, {}, 0.0))
        snap = self.queue.get(ok_id, cancel=True)
        self.assertFalse(snap["interacting"])
        self.assertEqual(queued_step["status"], "cancelled")

    def test_probe_busy_lane_queues_notebook_job_and_reuses_gpu_without_duplicate_alloc(self):
        spec_g4 = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}
        self.backend.specs = [spec_g4]
        started = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-qwen4",
                    model="Qwen/Qwen4-35B-A3B-FP8",
                    spec=spec_g4,
                    load_only=True,
                    keep_alive_seconds=-1,
                )
            )
        )
        self.assertEqual(started["status"], "succeeded")
        ep = started["endpoint"]
        self.assertEqual(len(self.backend.assign_calls), 1)

        # Hold probe_warm_runtime mid-flight so warm runtime stays state="busy"
        probe_entered = threading.Event()
        probe_release = threading.Event()

        def blocking_probe(conn, code, *, kernel_id=None, timeout=30.0):
            probe_entered.set()
            probe_release.wait(5.0)
            return kernel_id or "k-1", {"ok": True, "stdout": "ok", "stderr": "", "error": None}

        self.executor.probe_kernel = blocking_probe
        orig_assign = self.backend.assign_runtime

        def forbid_second_g4(session, spec):
            raise Problem(409, "G4 cap reached", code="too_many_assignments")

        self.backend.assign_runtime = forbid_second_g4
        probe_err = []

        def _run_probe():
            try:
                self.queue.probe_warm_runtime("print('hi')", notebook_id="nb-qwen4")
            except Exception as exc:
                probe_err.append(exc)

        t = threading.Thread(target=_run_probe, daemon=True)
        t.start()
        self.assertTrue(probe_entered.wait(2.0))

        # Submit Reload while probe holds G4 busy -> must queue behind probe, NOT trigger HTTP 412!
        reload_job = self.queue.submit(
            self._body(
                notebook_id="nb-qwen4",
                model="Qwen/Qwen4-35B-A3B-FP8",
                spec=spec_g4,
                load_only=True,
                keep_alive_seconds=-1,
            )
        )
        time.sleep(0.1)
        mid = self.queue.get(reload_job["id"])
        self.assertEqual(mid["status"], "queued", "Job on busy Notebook runtime must queue instead of allocating a second GPU")

        probe_release.set()
        t.join(timeout=3.0)
        self.assertEqual(probe_err, [])

        try:
            done = self._wait(reload_job["id"])
        finally:
            self.backend.assign_runtime = orig_assign
        self.assertEqual(done["status"], "succeeded", done.get("error"))
        self.assertEqual(done["endpoint"], ep)
        self.assertTrue(done["stages"]["allocate"]["reused"])
        self.assertEqual(len(self.backend.assign_calls), 1)

    def test_auto_claims_unassigned_adopted_gpu_of_matching_spec_without_412(self):
        spec_g4 = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}
        self.backend.specs = [spec_g4]
        cloud = self.backend.assign_runtime(None, spec_g4)
        ep_cloud = cloud["endpoint"]
        self.queue.reconcile_live_assignments(
            [{"endpoint": ep_cloud, "accelerator": "G4", "variant": "VARIANT_GPU", "shape": "SHAPE_STANDARD"}],
            owner="user-1",
            adopt_unmanaged=True,
        )
        restart_calls = []
        self.executor.restart_kernel = lambda conn, kid=None: (restart_calls.append(kid), (True, "k-clean"))[1]
        orig_assign = self.backend.assign_runtime
        self.backend.assign_runtime = lambda session, spec: (_ for _ in ()).throw(
            Problem(409, "G4 cap reached", code="too_many_assignments")
        )
        try:
            res = self._wait(
                self.queue.submit(
                    self._body(
                        notebook_id="nb-claim",
                        model="Qwen/Qwen4-35B-A3B-FP8",
                        spec=spec_g4,
                        load_only=True,
                        keep_alive_seconds=-1,
                    )
                )
            )
        finally:
            self.backend.assign_runtime = orig_assign
        self.assertEqual(res["status"], "succeeded", res.get("error"))
        self.assertEqual(res["endpoint"], ep_cloud)
        self.assertTrue(res["stages"]["allocate"]["reused"])
        self.assertEqual(len(restart_calls), 1)
        rts = self.queue.runtime_status()["runtimes"]
        self.assertEqual(rts[0]["notebook_id"], "nb-claim")
        self.assertFalse(rts[0]["adopted"])

    def test_load_only_retains_persistent_gpu_on_load_failure_and_cancel_and_resets_kernel_on_reload(self):
        spec_g4 = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}
        self.backend.specs = [spec_g4]
        restart_calls = []
        self.executor.restart_kernel = lambda conn, kid=None: (restart_calls.append(kid), (True, f"k-r{len(restart_calls)}"))[1]

        # 1. Cold-start load_only fails during load -> brand-new persistent GPU MUST be retained (not destroyed!)
        self.executor.fail_load = Problem(502, "vLLM startup failed", code="remote_execution_error")
        failed = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-retain",
                    model="Qwen/Qwen4-35B-A3B-FP8",
                    spec=spec_g4,
                    load_only=True,
                    keep_alive_seconds=-1,
                )
            )
        )
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["resource_state"], "retained")
        self.assertEqual(len(self.backend.release_calls), 0)
        rt1 = self.queue.runtime_status()["runtimes"][0]
        self.assertEqual(rt1["endpoint"], failed["endpoint"])
        self.assertIsNone(rt1["loaded_at"])
        self.assertIsNone(rt1["model"])

        # 2. Cancelling an in-progress load_only on the preserved GPU STILL retains the GPU and marks needs_kernel_restart
        self.executor.fail_load = None
        self.executor.block_load.clear()
        self.executor.entered_load.clear()
        hanging = self.queue.submit(
            self._body(
                notebook_id="nb-retain",
                model="Qwen/Qwen4-35B-A3B-FP8",
                spec=spec_g4,
                load_only=True,
                keep_alive_seconds=-1,
            )
        )
        self.assertTrue(self.executor.entered_load.wait(2.0))
        self.queue.get(hanging["id"], cancel=True)
        cancelled = self._wait(hanging["id"])
        self.assertEqual(cancelled["status"], "cancelled")
        self.assertEqual(cancelled["resource_state"], "retained")
        self.assertEqual(len(self.backend.release_calls), 0)
        rt2 = self.queue.runtime_status()["runtimes"][0]
        self.assertTrue(rt2["needs_kernel_restart"])
        self.assertIsNone(rt2["loaded_at"])

        # 3. Reload succeeds on same GPU after automatic kernel restart
        self.executor.block_load.set()
        reloaded = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-retain",
                    model="Qwen/Qwen4-35B-A3B-FP8",
                    spec=spec_g4,
                    load_only=True,
                    keep_alive_seconds=-1,
                    load_parameters={"max_running_requests": "16"},
                )
            )
        )
        self.assertEqual(reloaded["status"], "succeeded", reloaded.get("error"))
        self.assertEqual(len(self.backend.assign_calls), 1)
        self.assertEqual(len(restart_calls), 1)

        # 4. Run with DIFFERENT load_parameters restarts kernel to clear previous VRAM before reloading
        changed_run = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-retain",
                    model="Qwen/Qwen4-35B-A3B-FP8",
                    spec=spec_g4,
                    keep_alive_seconds=-1,
                    load_parameters={"max_running_requests": "1"},
                )
            )
        )
        self.assertEqual(changed_run["status"], "succeeded", changed_run.get("error"))
        self.assertEqual(len(restart_calls), 2, "Changing load_parameters must reset kernel to clear old VRAM before reload")
        self.assertEqual(len(self.backend.assign_calls), 1)

        # 5. Subsequent run with SAME load_parameters skips load AND does NOT restart kernel
        self.executor.phases.clear()
        fast_run = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-retain",
                    model="Qwen/Qwen4-35B-A3B-FP8",
                    spec=spec_g4,
                    keep_alive_seconds=-1,
                    load_parameters={"max_running_requests": "1"},
                )
            )
        )
        self.assertEqual(fast_run["status"], "succeeded")
        self.assertTrue(fast_run["stages"]["load"]["reused"])
        self.assertEqual(len(restart_calls), 2)
        self.assertEqual([p[0] for p in self.executor.phases], ["infer", "return"])

    def test_fast_interact_skips_redundant_hub_and_account_calls_and_maps_active_id(self):
        first = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-fast",
                    model="Qwen/Qwen3-8B",
                    spec=self.spec,
                    keep_alive_seconds=-1,
                )
            )
        )
        self.assertEqual(first["status"], "succeeded")
        target_jid = first["id"]

        # Count resolve_model_target & account calls during interact() on a warm loaded Notebook
        resolve_calls = []
        orig_resolve = self.hub.resolve_model_target
        self.hub.resolve_model_target = lambda *a, **kw: (resolve_calls.append(a), orig_resolve(*a, **kw))[1]

        account_calls = []
        orig_account = self.backend.account
        self.backend.account = lambda sess: (account_calls.append(1), orig_account(sess))[1]

        try:
            res = self.queue.interact(
                target_jid,
                self._body(notebook_id="nb-fast", model="Qwen/Qwen3-8B", spec=self.spec, prompt="step 2"),
                mutate_job=False,
            )
        finally:
            self.hub.resolve_model_target = orig_resolve
            self.backend.account = orig_account

        self.assertTrue(res["ok"])
        self.assertEqual(resolve_calls, [], "interact() on matching model must reuse cached selection without HF lookup")
        self.assertEqual(account_calls, [], "interact() on warm loaded runtime must skip redundant Colab account check")

        # list() must map ephemeral interact-* active_id to the real 32-hex target job ID
        with self.queue.changed:
            self.queue.active_ids["interact-deadbeef12345678"] = "nb:nb-fast"
            self.queue._active_interact_by_job[target_jid] = "interact-deadbeef12345678"
        try:
            listed = self.queue.list()
            self.assertEqual(listed["active_id"], target_jid)
            self.assertEqual(listed["active_ids"], [target_jid])
        finally:
            with self.queue.changed:
                self.queue.active_ids.pop("interact-deadbeef12345678", None)
                self.queue._active_interact_by_job.pop(target_jid, None)

    def test_auto_claims_unassigned_adopted_a100_standard_for_a100_highmem_request(self):
        a100_std = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
        a100_hm = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}
        self.backend.spec = a100_hm
        self.queue.reconcile_live_assignments(
            [
                {
                    "endpoint": "gpu-a100-console",
                    "url": "https://8080-gpu-a100-console.prod.r.colab.dev",
                    "token": "tok-a100",
                    "expires_at": "2099-01-01T00:00:00+00:00",
                    "variant": "VARIANT_GPU",
                    "accelerator": "A100",
                    "shape": "SHAPE_STANDARD",
                }
            ],
            owner="user-1",
            adopt_unmanaged=True,
            prune_missing=False,
        )
        self.assertEqual(self.queue.warm_runtimes["gpu-a100-console"]["spec"], a100_std)
        self.assertIsNone(self.queue.warm_runtimes["gpu-a100-console"]["notebook_id"])

        row = self._wait(
            self.queue.submit(
                self._body(
                    notebook_id="nb-qwen4",
                    model="Qwen/Qwen4-35B-A3B-FP8",
                    spec=a100_hm,
                    keep_alive_seconds=-1,
                    load_only=True,
                )
            )
        )
        self.assertEqual(row["status"], "succeeded", row.get("error"))
        self.assertEqual(row["endpoint"], "gpu-a100-console")
        self.assertEqual(self.backend.assign_calls, [], "must claim unassigned adopted A100 without allocating a second A100")
        self.assertEqual(self.queue.warm_runtimes["gpu-a100-console"]["notebook_id"], "nb-qwen4")

    def test_heartbeat_touches_proxy_and_idle_kernel_even_when_kernel_id_is_none(self):
        tfe_calls = []
        touched_calls = []

        self.backend.keep_alive_runtime = lambda sess, ep: (tfe_calls.append(ep) or True)
        self.backend.active["gpu-g4-adopted-idle"] = {
            "endpoint": "gpu-g4-adopted-idle",
            "url": "https://8080-gpu-g4-adopted-idle.prod.r.colab.dev",
            "token": "tok-g4-idle",
            "expires_at": "2099-01-01T00:00:00+00:00",
            "spec": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
        }
        self.queue._kernel_toucher = lambda conn, kid: (touched_calls.append((conn["endpoint"], kid)) or True)
        self.queue.heartbeat_interval = 3600.0

        # Simulate an adopted Web UI GPU or failed-load GPU with kernel_id=None and needs_kernel_restart=True
        self.queue.reconcile_live_assignments(
            [
                {
                    "endpoint": "gpu-g4-adopted-idle",
                    "runtime_name": "runtimes/gpu-g4-adopted-idle",
                    "url": "https://8080-gpu-g4-adopted-idle.prod.r.colab.dev",
                    "token": "tok-g4-idle",
                    "expires_at": "2099-01-01T00:00:00+00:00",
                    "variant": "VARIANT_GPU",
                    "accelerator": "G4",
                    "shape": "SHAPE_STANDARD",
                }
            ],
            owner="user-1",
            adopt_unmanaged=True,
            keep_alive_seconds=-1,
            prune_missing=False,
        )
        self.assertIsNone(self.queue.warm_runtimes["gpu-g4-adopted-idle"]["kernel_id"])
        self.assertTrue(self.queue.warm_runtimes["gpu-g4-adopted-idle"]["needs_kernel_restart"])

        self.queue.heartbeat_interval = 0.01
        self.queue._last_heartbeat_monotonic = 0.0
        self.queue._heartbeat_warm_runtime()

        self.assertEqual(tfe_calls, ["gpu-g4-adopted-idle"])
        self.assertEqual(touched_calls, [("gpu-g4-adopted-idle", None)])
        # Heartbeat must never clear needs_kernel_restart on an adopted/failed runtime
        self.assertTrue(self.queue.warm_runtimes["gpu-g4-adopted-idle"]["needs_kernel_restart"])

        # Also exercise the real _touch_warm_kernel_activity HTTP/probe path when kernel_id is None
        seen_urls = []
        probed = []

        class _FakeResp:
            def __init__(self, status, data):
                self.status_code = status
                self._data = data

            def json(self):
                return self._data

        def fake_get(url, headers=None, timeout=None):
            seen_urls.append(url)
            if url.endswith("/api/colab/resources"):
                return _FakeResp(200, {"ram": {}})
            if url.endswith("/api/kernels"):
                return _FakeResp(200, [{"id": "k-idle-1", "execution_state": "idle"}])
            return _FakeResp(404, {})

        class _FakeProbeExec:
            def probe_kernel(self, conn, code, kernel_id=None, timeout=10.0):
                probed.append((code, kernel_id))
                return kernel_id, {"ok": True}

        orig_exec = self.queue._executor
        orig_get_exec = self.queue._get_executor
        self.queue._kernel_toucher = None
        self.queue._executor = None
        self.queue._get_executor = lambda: _FakeProbeExec()
        try:
            with mock.patch("requests.get", side_effect=fake_get):
                ok = self.queue._touch_warm_kernel_activity(
                    {"url": "https://8080-gpu-g4-adopted-idle.prod.r.colab.dev", "token": "tok-g4-idle"},
                    None,
                )
        finally:
            self.queue._executor = orig_exec
            self.queue._get_executor = orig_get_exec

        self.assertTrue(ok)
        self.assertTrue(any(u.endswith("/api/colab/resources") for u in seen_urls))
        self.assertTrue(any(u.endswith("/api/kernels") for u in seen_urls))
        self.assertEqual(probed, [("pass", "k-idle-1")])

    def test_queue_unlimited_by_default_still_supports_explicit_cap_and_never_retries_denylisted_or_quota(self):
        self.assertIsNone(self.queue._max_assign_rounds, "default queue must have no 6-round cap")
        orig_assign = self.backend.assign_runtime
        attempts_unbounded = {"n": 0}

        def succeed_on_eighth(session, spec):
            attempts_unbounded["n"] += 1
            if attempts_unbounded["n"] < 8:
                raise jobs.Problem(503, "暂无空闲算力", code="no_runtimes", detail="NO_RUNTIMES")
            return orig_assign(session, spec)

        self.backend.assign_runtime = succeed_on_eighth
        ok_row = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-unbounded",
                "load_only": True,
            })
        )
        self.assertEqual(ok_row["status"], "succeeded", ok_row.get("error"))
        self.assertEqual(attempts_unbounded["n"], 8, "default unbounded queue must continue past 6 retries")
        self.assertTrue(
            any("#7" in line and "/6" not in line for line in ok_row["logs"]),
            f"expected unbounded attempt numbering without '/6', got: {ok_row['logs']}",
        )

        # Explicit cap remains supported when configured
        self.queue._max_assign_rounds = 3
        attempts = {"n": 0}

        def always_no_runtimes(session, spec):
            attempts["n"] += 1
            raise jobs.Problem(503, "暂无空闲算力", code="no_runtimes", detail="NO_RUNTIMES")

        self.backend.assign_runtime = always_no_runtimes
        stopped = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-bounded",
                "load_only": True,
            })
        )
        self.assertEqual(stopped["status"], "failed")
        self.assertEqual(stopped["error_code"], "no_runtimes")
        self.assertEqual(attempts["n"], 3, "explicit max_assign_rounds must cap retries when configured")
        self.assertIn("3", stopped["error"])
        self.queue._max_assign_rounds = None

        for err_status, err_code in ((403, "account_denylisted"), (429, "insufficient_quota")):
            with self.subTest(err_code=err_code):
                calls = {"n": 0}

                def hard_fail(session, spec, _st=err_status, _cd=err_code):
                    calls["n"] += 1
                    raise jobs.Problem(_st, f"hard stop {_cd}", code=_cd)

                self.backend.assign_runtime = hard_fail
                failed = self._wait(
                    self.queue.submit({
                        "model": "Qwen/Qwen3-8B",
                        "spec": self.spec,
                        "notebook_id": f"nb-{err_code}",
                        "load_only": True,
                    })
                )
                self.assertEqual(failed["status"], "failed")
                self.assertEqual(failed["error_code"], err_code)
                self.assertEqual(calls["n"], 1, f"{err_code} must fail immediately without retrying")

    def test_queue_auto_adopts_live_web_ui_gpu_during_backoff_wait(self):
        g4 = {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}
        orig_account = self.backend.account
        self.backend.account = lambda s: {**orig_account(s), "specs": [{"key": self.spec, "eligible": True}, {"key": g4, "eligible": True}]}
        attempts = {"n": 0}
        web_ui_gpu_ready = {"on": False}

        def busy_assign(session, spec):
            attempts["n"] += 1
            if attempts["n"] == 1:
                web_ui_gpu_ready["on"] = True
            raise jobs.Problem(503, "暂无空闲算力", code="no_runtimes")

        orig_list = self.backend.list_runtimes

        def list_with_web_ui_gpu(session):
            items = list(orig_list(session))
            if web_ui_gpu_ready["on"]:
                items.append({
                    "endpoint": "gpu-g4-webui-1",
                    "runtime_name": "runtimes/r-webui-g4-1",
                    "variant": "VARIANT_GPU",
                    "accelerator": "G4",
                    "shape": "SHAPE_STANDARD",
                    "spec": dict(g4),
                    "url": "https://8080-gpu-g4-webui-1.prod.r.colab.dev",
                    "token": "tok-webui-g4",
                    "expires_at": "2099-01-01T00:00:00+00:00",
                })
            return items

        self.backend.assign_runtime = busy_assign
        self.backend.list_runtimes = list_with_web_ui_gpu

        row = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": g4,
                "notebook_id": "nb-webui-adopt",
                "load_only": True,
            })
        )
        self.assertEqual(row["status"], "succeeded", row.get("error"))
        self.assertEqual(row["endpoint"], "gpu-g4-webui-1")
        self.assertEqual(row["runtime"], "runtimes/r-webui-g4-1")
        self.assertEqual(attempts["n"], 1, "must immediately adopt Web UI GPU instead of retrying CreateRuntime again")
        self.assertTrue(row["stages"]["allocate"].get("adopted_during_queue"))
        self.assertEqual(self.queue.warm_runtimes["gpu-g4-webui-1"]["runtime_name"], "runtimes/r-webui-g4-1")
        self.assertEqual(self.queue.warm_runtimes["gpu-g4-webui-1"]["notebook_id"], "nb-webui-adopt")

    def test_public_api_runtime_name_persists_and_forwards_to_refresh_and_release(self):
        seen_refresh = []
        seen_release = []
        orig_assign = self.backend.assign_runtime
        orig_release = self.backend.release_runtime

        def assign_with_rn(session, spec, *, cancel_event=None):
            res = orig_assign(session, spec)
            res["runtime_name"] = f"runtimes/r-pub-{res['endpoint']}"
            return res

        def refresh_with_rn(session, endpoint, *, runtime_name=None):
            seen_refresh.append((endpoint, runtime_name))
            return {
                "endpoint": endpoint,
                "runtime_name": runtime_name,
                "url": f"https://{endpoint}.example",
                "token": "tok-refreshed",
                "expires_at": "2099-01-01T00:00:00+00:00",
            }

        def release_with_rn(session, endpoint, *, runtime_name=None):
            seen_release.append((endpoint, runtime_name))
            return orig_release(session, endpoint)

        self.backend.assign_runtime = assign_with_rn
        self.backend.refresh_runtime_connection = refresh_with_rn
        self.backend.release_runtime = release_with_rn

        started = self._wait(
            self.queue.submit({
                "model": "Qwen/Qwen3-8B",
                "spec": self.spec,
                "notebook_id": "nb-pub-rn",
                "load_only": True,
                "keep_alive_seconds": 600,
            })
        )
        ep = started["endpoint"]
        expected_rn = f"runtimes/r-pub-{ep}"
        self.assertEqual(started["runtime"], expected_rn)
        self.assertEqual(self.queue.warm_runtimes[ep]["runtime_name"], expected_rn)

        # Force token expiry so next run triggers refresh_runtime_connection with runtime_name
        with self.queue.changed:
            self.queue.warm_runtimes[ep]["expires_at"] = "2000-01-01T00:00:00+00:00"
        self._wait(self.queue.submit(self._body(notebook_id="nb-pub-rn", keep_alive_seconds=600)))
        self.assertEqual(seen_refresh, [(ep, expected_rn)])

        # Release forwards runtime_name to backend.release_runtime
        rel = self.queue.release_active_runtime(endpoint=ep)
        self.assertTrue(rel["released"])
        self.assertEqual(seen_release, [(ep, expected_rn)])


if __name__ == "__main__":
    unittest.main()
