"""Behavior tests for colab_backend.py (Colab Public API v1beta) using boundary-only fakes."""
import base64
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import colab_backend as backend


def _make_jwt(aud: str) -> str:
    hdr = base64.urlsafe_b64encode(b'{"alg":"ES256"}').decode().rstrip("=")
    payload = base64.urlsafe_b64encode(json.dumps({"aud": aud, "exp": 2000000000}).encode()).decode().rstrip("=")
    return f"{hdr}.{payload}.sig"


def _resp(status_code=200, *, json_data=None, text=None, reason="OK"):
    r = MagicMock()
    r.status_code = status_code
    r.ok = 200 <= status_code < 400
    r.reason = reason
    if json_data is not None:
        r.json.return_value = json_data
        r.text = json.dumps(json_data) if text is None else text
    else:
        r.text = "" if text is None else text
        r.json.side_effect = ValueError("not json")
    return r


def _fake_runtime_resource(
    runtime_id="r-001",
    *,
    endpoint=None,
    jwt_aud="gpu-l4-s-001",
    acc="L4",
    variant="VARIANT_GPU",
    shape="SHAPE_STANDARD",
    expire_time="2026-12-18T12:00:00.123456789Z",
):
    conn = {
        "url": f"https://8080-{endpoint or jwt_aud}.prod.r.colab.dev",
        "token": _make_jwt(jwt_aud),
        "expireTime": expire_time,
    }
    if endpoint is not None:
        conn["endpoint"] = endpoint
    return {
        "name": f"runtimes/{runtime_id}",
        "runtimeSpec": {"variant": variant, "accelerator": acc, "shape": shape},
        "connectionInfo": conn,
    }


class RedactionAndLoginTests(unittest.TestCase):
    def test_redact_secrets_masks_tokens_and_query_strings(self):
        raw = (
            "Authorization: Bearer secret_abc123 "
            "hf_ABCDEFGHIJKL123456 "
            "ya29.a0AfH6SMBx-token_val "
            "https://example.com/path?token=xyz&sig=123"
        )
        cleaned = backend.redact_secrets(raw)
        self.assertNotIn("secret_abc123", cleaned)
        self.assertNotIn("hf_ABCDEFGHIJKL123456", cleaned)
        self.assertNotIn("ya29.a0AfH6SMBx-token_val", cleaned)
        self.assertNotIn("token=xyz", cleaned)
        self.assertIn("https://example.com/path", cleaned)

    def test_login_start_does_not_require_vpn_or_pf_policy_and_requests_public_scopes(self):
        login = backend.Login()
        reply = login.start()
        try:
            self.assertIn("attempt", reply)
            parsed = urlsplit(reply["url"])
            query = parse_qs(parsed.query)
            self.assertEqual((parsed.scheme, parsed.hostname), ("https", "accounts.google.com"))
            self.assertEqual(query["redirect_uri"], [backend.auth.REMOTE_REDIRECT_URI])
            self.assertEqual(query["code_challenge_method"], ["S256"])
            self.assertEqual(query["access_type"], ["offline"])
            requested_scopes = set(query["scope"][0].split())
            self.assertTrue(set(backend.auth.PUBLIC_SCOPES).issubset(requested_scopes))
            self.assertIn("https://www.googleapis.com/auth/drive.file", requested_scopes)
        finally:
            login.cancel(reply["attempt"])

    def test_login_finish_saves_credentials_and_reports_drive_scope(self):
        login = backend.Login()
        flow = MagicMock()
        flow.credentials.refresh_token = "refresh-token"
        flow.credentials.to_json.return_value = '{"token": "ok"}'
        flow.fetch_token.return_value = {"scope": list(backend.auth.PUBLIC_SCOPES)}
        import threading
        login.pending = ("attempt-1", flow, threading.Timer(600, lambda: None))

        with patch.object(backend.auth, "_run_with_timeout") as store:
            result = login.finish("valid-auth-code", "attempt-1")

        self.assertEqual(result, {"saved": True, "has_drive_scope": True})
        store.assert_called_once()
        flow.oauth2session.close.assert_called_once()

    def test_login_finish_rejects_missing_colab_scope_without_overwriting_keychain(self):
        login = backend.Login()
        flow = MagicMock()
        flow.credentials.refresh_token = "refresh-token"
        flow.fetch_token.return_value = {"scope": "openid https://www.googleapis.com/auth/userinfo.email"}
        import threading
        login.pending = ("attempt-2", flow, threading.Timer(600, lambda: None))

        with patch.object(backend.auth, "_run_with_timeout") as store:
            with self.assertRaises(backend.Problem) as exc:
                login.finish("code", "attempt-2")

        self.assertEqual(exc.exception.status, 403)
        store.assert_not_called()
        self.assertIsNone(login.pending)


class ConnectivityAndAccountTests(unittest.TestCase):
    def test_check_connectivity_reports_google_and_hf_status_and_errors(self):
        fake_session = MagicMock()
        google_resp = MagicMock(status_code=200)
        fake_session.get.side_effect = [google_resp, backend.requests.ConnectionError("DNS fail hf_secret123456")]
        fake_session.__enter__.return_value = fake_session
        fake_session.__exit__.return_value = False

        result = backend.check_connectivity(session_factory=lambda: fake_session)
        self.assertFalse(result["ok"])
        self.assertTrue(result["google"]["ok"])
        self.assertEqual(result["google"]["status"], 200)
        self.assertFalse(result["huggingface"]["ok"])
        self.assertIn("DNS fail", result["huggingface"]["error"])
        self.assertNotIn("hf_secret123456", result["huggingface"]["error"])

    def test_check_connectivity_detects_google_region_restricted_and_cloudflare_egress(self):
        class _FakeResp:
            def __init__(self, status_code=200, text="", json_data=None):
                self.status_code = status_code
                self.text = text
                self._json = json_data

            def json(self):
                if self._json is None:
                    raise ValueError("no json")
                return self._json

            def close(self):
                pass

        class _DispatchSession:
            def __init__(self):
                self.trust_env = True

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def get(self, url, **kw):
                if "colab.research.google.com" in url:
                    return _FakeResp(200)
                if "huggingface.co" in url:
                    return _FakeResp(200)
                if "www.google.com" in url:
                    return _FakeResp(
                        200,
                        text=(
                            '<html lang="en-HK"><body><div class="O3yKUb">Hong Kong</div>'
                            '<div><a href="https://about.google/?utm_source=google-HK">About</a></div></body></html>'
                        ),
                    )
                if "cloudflare.com/cdn-cgi/trace" in url:
                    return _FakeResp(200, text="ip=23.236.118.85\nloc=SG\ncolo=SIN\n")
                if "ipinfo.io" in url:
                    return _FakeResp(
                        200,
                        json_data={"ip": "23.236.118.85", "country": "SG", "city": "Singapore", "region": "Central"},
                    )
                raise backend.requests.ConnectionError(f"unexpected url {url}")

        res = backend.check_connectivity(
            session_factory=_DispatchSession,
            include_egress=True,
            stun_probe=lambda: "129.227.142.130",
        )
        self.assertTrue(res["ok"])
        egress = res["egress"]
        self.assertTrue(egress["google_region"]["ok"])
        self.assertEqual(egress["google_region"]["ip"], "129.227.142.130")
        self.assertEqual(egress["google_region"]["country_code"], "HK")
        self.assertEqual(egress["google_region"]["country_name"], "Hong Kong")
        self.assertTrue(egress["google_region"]["colab_restricted"])
        self.assertEqual(egress["ipv4"]["ip"], "23.236.118.85")
        self.assertEqual(egress["ipv4"]["country_code"], "SG")
        self.assertEqual(egress["ipv4"]["colo"], "SIN")

    def test_account_succeeds_via_public_api_with_live_specs_subscription_and_runtimes(self):
        backend.clear_credential_cache()
        backend.set_persisted_quota_project("proj-colab-1")
        try:
            session = MagicMock()
            session.credentials.granted_scopes = list(backend.auth.PUBLIC_SCOPES)
            session.credentials.refresh_token = "rt-acc-1"
            session.credentials.quota_project_id = None

            def fake_get(url, **kw):
                if "userinfo" in url:
                    return _resp(200, json_data={"sub": "user-123", "email": "me@example.com"})
                if "/tun/m/ccu-info" in url:
                    return _resp(
                        200,
                        text=")]}'\n" + json.dumps({"currentBalance": 120.5, "consumptionRateHourly": 2.5, "assignmentsCount": 1}),
                    )
                raise AssertionError(f"Unexpected GET {url}")

            def fake_request(method, url, **kw):
                self.assertEqual(kw["headers"]["X-Goog-User-Project"], "proj-colab-1")
                if url.endswith("/v1beta/runtimespecs"):
                    return _resp(
                        200,
                        json_data={
                            "runtimeSpecs": [
                                {"eligible": True, "key": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}},
                                {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
                                {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"}},
                                {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "B200", "shape": "SHAPE_STANDARD"}},
                                {"eligible": True, "key": {"variant": "VARIANT_GPU", "accelerator": "GPU_NEXT", "shape": "SHAPE_STANDARD"}},
                            ]
                        },
                    )
                if url.endswith("/v1beta/subscription"):
                    return _resp(200, json_data={"name": "subscription", "tier": "SUBSCRIPTION_TIER_PRO_PLUS"})
                if url.endswith("/v1beta/runtimes"):
                    return _resp(200, json_data={"runtimes": [_fake_runtime_resource("r-live-1", jwt_aud="gpu-l4-s-live1", acc="L4")]})
                raise AssertionError(f"Unexpected {method} {url}")

            session.get.side_effect = fake_get
            session.request.side_effect = fake_request

            info = backend.account(session)
            self.assertTrue(info["connected"])
            self.assertEqual(info["email"], "me@example.com")
            self.assertEqual(info["tier"], "SUBSCRIPTION_TIER_PRO_PLUS")
            self.assertEqual(info["specs_source"], "colab_live")
            accs = [s["key"]["accelerator"] for s in info["specs"]]
            self.assertIn("L4", accs)
            self.assertIn("G4", accs)
            self.assertIn("B200", accs)
            self.assertIn("GPU_NEXT", accs)
            self.assertEqual(info["usage"]["paid_compute_units_balance"], 120.5)
            self.assertEqual(len(info["active_assignments"]), 1)
            self.assertEqual(info["active_assignments"][0]["endpoint"], "gpu-l4-s-live1")
            self.assertEqual(info["active_assignments"][0]["runtime_name"], "runtimes/r-live-1")
            self.assertIsNone(info["blocker"])
            self.assertTrue(backend.is_valid_gpu_accelerator("GPU_NEXT"))
        finally:
            backend.clear_credential_cache()

    def test_account_surfaces_colab_api_not_enabled_blocker_with_enable_url(self):
        backend.clear_credential_cache()
        try:
            session = MagicMock()
            session.credentials.granted_scopes = list(backend.auth.PUBLIC_SCOPES)
            session.credentials.refresh_token = "rt-acc-disabled"
            session.credentials.quota_project_id = None

            def fake_get(url, **kw):
                if "userinfo" in url:
                    return _resp(200, json_data={"sub": "user-123", "email": "me@example.com"})
                if "cloudresourcemanager" in url:
                    return _resp(200, json_data={"projects": [{"projectId": "proj-disabled-1", "lifecycleState": "ACTIVE"}]})
                raise AssertionError(f"Unexpected GET {url}")

            disabled_body = {
                "error": {
                    "code": 403,
                    "message": "Colab API has not been used in project proj-disabled-1 before or it is disabled.",
                    "status": "PERMISSION_DENIED",
                    "details": [{"reason": "SERVICE_DISABLED", "metadata": {"service": "colaboratory.googleapis.com"}}],
                }
            }
            session.get.side_effect = fake_get
            session.request.return_value = _resp(403, json_data=disabled_body, reason="Forbidden")

            info = backend.account(session)
            self.assertFalse(info["connected"])
            self.assertIsNotNone(info["blocker"])
            self.assertEqual(info["blocker"]["status"], 403)
            self.assertEqual(info["blocker"]["code"], "colab_api_not_enabled")
            self.assertIn("proj-disabled-1", info["blocker"]["detail"]["enable_url"])
        finally:
            backend.clear_credential_cache()

    def test_public_api_auto_enables_colaboratory_service_and_persists_quota_project(self):
        backend.clear_credential_cache()
        saved_qps = []
        backend.set_quota_project_callback(lambda pid: saved_qps.append(pid))
        try:
            session = MagicMock()
            session.credentials.refresh_token = "rt-auto-enable"
            session.credentials.quota_project_id = None
            session.get.return_value = _resp(
                200,
                json_data={"projects": [{"projectId": "proj-auto-1", "lifecycleState": "ACTIVE"}]},
            )
            state = {"enabled": False}

            def fake_request(method, url, **kw):
                if ":enable" in url:
                    state["enabled"] = True
                    return _resp(200, json_data={"name": "operations/en-1", "done": True})
                if "/v1beta/subscription" in url:
                    if not state["enabled"]:
                        return _resp(
                            403,
                            json_data={"error": {"code": 403, "message": "Colab API has not been used in project proj-auto-1", "details": [{"reason": "SERVICE_DISABLED"}]}},
                        )
                    return _resp(200, json_data={"name": "subscription", "tier": "SUBSCRIPTION_TIER_PRO"})
                raise AssertionError(f"Unexpected {method} {url}")

            session.request.side_effect = fake_request
            with patch.object(backend.time, "sleep", return_value=None):
                pid = backend.ensure_colab_quota_project(session)
            self.assertEqual(pid, "proj-auto-1")
            self.assertEqual(saved_qps, ["proj-auto-1"])
            self.assertEqual(backend.get_persisted_quota_project(), "proj-auto-1")
        finally:
            backend.set_quota_project_callback(None)
            backend.clear_credential_cache()


class RuntimeControlTests(unittest.TestCase):
    def setUp(self):
        backend.clear_credential_cache()
        backend.set_persisted_quota_project("proj-test-1")

    def tearDown(self):
        backend.clear_credential_cache()

    def _session(self):
        sess = MagicMock()
        sess.credentials.refresh_token = "rt-test-1"
        sess.credentials.quota_project_id = None
        return sess

    def test_assign_runtime_uses_public_api_lro_wait_and_returns_connection_handle(self):
        sess = self._session()
        rt_res = _fake_runtime_resource("r-a100-hm", jwt_aud="gpu-a100-hm-1", acc="A100", shape="SHAPE_HIGHMEM")
        sess.request.side_effect = [
            _resp(200, json_data={"name": "operations/op-1", "metadata": {"runtime": "runtimes/r-a100-hm"}}),
            _resp(200, json_data={"name": "operations/op-1", "done": True, "response": rt_res}),
        ]
        spec = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}

        handle = backend.assign_runtime(sess, spec)
        self.assertEqual(handle["endpoint"], "gpu-a100-hm-1")
        self.assertEqual(handle["runtime_name"], "runtimes/r-a100-hm")
        self.assertEqual(handle["url"], "https://8080-gpu-a100-hm-1.prod.r.colab.dev")
        self.assertEqual(handle["spec"], spec)
        self.assertEqual(sess.request.call_count, 2)
        post_call = sess.request.call_args_list[0]
        self.assertEqual(post_call.args[0], "POST")
        self.assertTrue(post_call.args[1].endswith("/v1beta/runtimes"))
        self.assertEqual(post_call.kwargs["json"], {"runtimeSpec": spec})
        self.assertEqual(post_call.kwargs["headers"]["X-Goog-User-Project"], "proj-test-1")
        wait_call = sess.request.call_args_list[1]
        self.assertEqual(wait_call.args[0], "GET")
        self.assertTrue(wait_call.args[1].endswith("/v1/operations/op-1:wait"))

    def test_assign_runtime_maps_public_api_lro_errors(self):
        cases = [
            ("TOO_MANY_ACTIVE_RUNTIMES", 9, 409, "too_many_assignments"),
            ("DENYLISTED", 7, 403, "account_denylisted"),
            ("QUOTA_EXCEEDED_USAGE_TIME", 8, 429, "insufficient_quota"),
            ("NO_RUNTIMES", 9, 503, "no_runtimes"),
        ]
        for reason, rpc_code, exp_status, exp_code in cases:
            with self.subTest(reason=reason):
                sess = self._session()
                sess.request.return_value = _resp(
                    200,
                    json_data={
                        "name": "operations/op-err",
                        "done": True,
                        "error": {
                            "code": rpc_code,
                            "message": f"CreateAssignment failed: {reason}",
                            "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}],
                        },
                    },
                )
                with self.assertRaises(backend.Problem) as exc:
                    backend.assign_runtime(sess, {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"})
                self.assertEqual(exc.exception.status, exp_status)
                self.assertEqual(exc.exception.code, exp_code)

    def test_assign_runtime_rejects_invalid_accelerator_with_400(self):
        with self.assertRaises(backend.Problem) as exc:
            backend.assign_runtime(
                self._session(),
                {"variant": "VARIANT_GPU", "accelerator": "RTX9999", "shape": "SHAPE_STANDARD"},
            )
        self.assertEqual(exc.exception.status, 400)

    def test_assign_runtime_timeout_returns_504_when_reconcile_finds_no_runtime(self):
        sess = self._session()
        sess.request.side_effect = [
            _resp(200, json_data={"name": "operations/op-slow", "metadata": {"runtime": "runtimes/r-slow"}}),
            backend.requests.ReadTimeout("Read timed out"),
            _resp(404, json_data={"error": {"code": 404, "message": "not found"}}),
            backend.requests.ReadTimeout("still timed out"),
        ]
        spec = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}
        with self.assertRaises(backend.Problem) as exc:
            backend.assign_runtime(sess, spec)
        self.assertEqual(exc.exception.status, 504)
        self.assertIn("超时", str(exc.exception))

    def test_assign_runtime_reconciles_uncertain_wait_timeout_without_leaking_orphan(self):
        sess = self._session()
        rt_res = _fake_runtime_resource("r-reconciled", jwt_aud="gpu-l4-reconciled", acc="L4")
        sess.request.side_effect = [
            _resp(200, json_data={"name": "operations/op-rec", "metadata": {"runtime": "runtimes/r-reconciled"}}),
            backend.requests.ReadTimeout("timed out during wait"),
            _resp(200, json_data=rt_res),
        ]
        handle = backend.assign_runtime(sess, {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"})
        self.assertEqual(handle["endpoint"], "gpu-l4-reconciled")
        self.assertEqual(handle["runtime_name"], "runtimes/r-reconciled")

    def test_assign_runtime_cancels_promptly_and_cleans_up_pending_runtime(self):
        sess = self._session()
        cancel_ev = threading.Event()
        cancel_ev.set()
        sess.request.side_effect = [
            _resp(200, json_data={"name": "operations/op-cancel", "metadata": {"runtime": "runtimes/r-cancel"}}),
            _resp(200, json_data={}),
        ]
        with self.assertRaises(backend.Problem) as exc:
            backend.assign_runtime(
                sess,
                {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
                cancel_event=cancel_ev,
            )
        self.assertEqual(exc.exception.code, "cancelled")
        self.assertEqual(sess.request.call_args_list[1].args[0], "DELETE")
        self.assertIn("runtimes/r-cancel", sess.request.call_args_list[1].args[1])

    def test_release_runtime_deletes_by_runtime_name_and_verifies_absence(self):
        sess = self._session()
        sess.request.side_effect = [
            _resp(200, json_data={}),  # DELETE /v1beta/runtimes/r-001
            _resp(200, json_data={"runtimes": []}),  # GET /v1beta/runtimes verify
        ]
        backend.release_runtime(sess, "gpu-l4-s-001", runtime_name="runtimes/r-001")
        self.assertEqual(sess.request.call_args_list[0].args[0], "DELETE")
        self.assertTrue(sess.request.call_args_list[0].args[1].endswith("/v1beta/runtimes/r-001"))
        self.assertEqual(sess.request.call_args_list[1].args[0], "GET")

    def test_release_runtime_resolves_runtime_name_by_endpoint_and_raises_503_if_still_listed(self):
        sess = self._session()
        rt_res = _fake_runtime_resource("r-stuck", jwt_aud="gpu-l4-stuck", acc="L4")
        sess.request.side_effect = [
            _resp(200, json_data={"runtimes": [rt_res]}),  # lookup by endpoint
            _resp(200, json_data={}),  # DELETE
            _resp(200, json_data={"runtimes": [rt_res]}),  # still listed!
        ]
        with self.assertRaises(backend.Problem) as exc:
            backend.release_runtime(sess, "gpu-l4-stuck")
        self.assertEqual(exc.exception.status, 503)
        self.assertEqual(exc.exception.code, "release_unverified")

    def test_refresh_runtime_connection_uses_get_runtime_and_raises_404_when_gone(self):
        sess = self._session()
        rt_res = _fake_runtime_resource("r-live", jwt_aud="gpu-g4-live", acc="G4")
        sess.request.side_effect = [
            _resp(200, json_data=rt_res),
            _resp(404, json_data={"error": {"code": 404, "message": "not found"}}),
        ]
        conn = backend.refresh_runtime_connection(sess, "gpu-g4-live", runtime_name="runtimes/r-live")
        self.assertEqual(conn["endpoint"], "gpu-g4-live")
        self.assertEqual(conn["runtime_name"], "runtimes/r-live")
        self.assertEqual(conn["url"], "https://8080-gpu-g4-live.prod.r.colab.dev")

        with self.assertRaises(backend.Problem) as exc:
            backend.refresh_runtime_connection(sess, "gpu-g4-live", runtime_name="runtimes/r-live")
        self.assertEqual(exc.exception.status, 404)
        self.assertEqual(exc.exception.code, "runtime_not_found")

    def test_single_shape_gpus_omit_invalid_highmem_shape_and_map_to_standard(self):
        catalog = backend.standard_gpu_catalog()
        for acc_name in ("L4", "H100", "G4"):
            shapes = [s["key"]["shape"] for s in catalog if s["key"]["accelerator"] == acc_name]
            self.assertEqual(shapes, ["SHAPE_STANDARD"], f"{acc_name} must only expose SHAPE_STANDARD")
            norm = backend._normalize_public_spec(
                {"variant": "VARIANT_GPU", "accelerator": acc_name, "shape": "SHAPE_HIGHMEM"}
            )
            self.assertEqual(norm, {"variant": "VARIANT_GPU", "accelerator": acc_name, "shape": "SHAPE_STANDARD"})
        for acc_name in ("T4", "A100"):
            shapes = [s["key"]["shape"] for s in catalog if s["key"]["accelerator"] == acc_name]
            self.assertEqual(shapes, ["SHAPE_STANDARD", "SHAPE_HIGHMEM"])
            norm = backend._normalize_public_spec(
                {"variant": "VARIANT_GPU", "accelerator": acc_name, "shape": "SHAPE_HIGHMEM"}
            )
            self.assertEqual(norm["shape"], "SHAPE_HIGHMEM")

    def test_list_runtimes_retries_once_on_transient_network_error(self):
        sess = self._session()
        rt_res = _fake_runtime_resource("r-t4-ok", jwt_aud="gpu-t4-ok", acc="T4")
        sess.request.side_effect = [
            backend.requests.ConnectionError("transient reset"),
            _resp(200, json_data={"runtimes": [rt_res]}),
        ]
        with patch.object(backend.time, "sleep", return_value=None):
            runtimes = backend.list_runtimes(sess)
        self.assertEqual(len(runtimes), 1)
        self.assertEqual(runtimes[0]["endpoint"], "gpu-t4-ok")
        self.assertEqual(runtimes[0]["runtime_name"], "runtimes/r-t4-ok")
        self.assertEqual(sess.request.call_count, 2)

    def test_identity_retries_transient_timeout_and_caches_per_refresh_token(self):
        backend.clear_credential_cache()
        try:
            session = MagicMock()
            session.credentials.refresh_token = "rt-cache-test-001"
            ok_resp = MagicMock(ok=True, status_code=200)
            ok_resp.json.return_value = {"sub": "u-99", "email": "cached@example.com"}
            session.get.side_effect = [backend.TransportError("Read timed out"), ok_resp]

            first = backend.identity(session)
            self.assertEqual(first["email"], "cached@example.com")
            self.assertEqual(session.get.call_count, 2)

            # Second call with same refresh_token hits cache (no extra network round-trip)
            second = backend.identity(session)
            self.assertEqual(second["email"], "cached@example.com")
            self.assertEqual(session.get.call_count, 2)
        finally:
            backend.clear_credential_cache()


class DrivePropagationTests(unittest.TestCase):
    def test_propagate_drive_credentials_succeeds_via_live_post_when_already_authorized(self):
        session = MagicMock()
        r1 = MagicMock(status_code=200, text=")]}'\n{\"token\":\"xsrf-1\"}")
        r2 = MagicMock(status_code=200, text=")]}'\n{\"success\":true}")
        session.request.side_effect = [r1, r2]

        result = backend.propagate_drive_credentials(session, "m-s-001")
        self.assertEqual(result, {"authorized": True})
        self.assertEqual(session.request.call_count, 2)
        self.assertEqual(session.request.call_args_list[1].kwargs["params"]["dryrun"], "false")

    def test_propagate_drive_credentials_returns_auth_url_and_falls_back_to_dryrun_if_omitted(self):
        session = MagicMock()
        auth_url = "https://accounts.google.com/o/oauth2/auth?client_id=test"
        r1 = MagicMock(status_code=200, text=")]}'\n{\"token\":\"xsrf-2\"}")
        r2 = MagicMock(status_code=200, text=f")]}}'\n{{\"success\":false,\"unauthorized_redirect_uri\":\"{auth_url}\"}}")
        session.request.side_effect = [r1, r2]

        result = backend.propagate_drive_credentials(session, "m-s-001")
        self.assertEqual(result, {"authorized": False, "auth_url": auth_url})
        self.assertEqual(session.request.call_count, 2)
        self.assertEqual(session.request.call_args_list[1].kwargs["params"]["dryrun"], "false")

        # Fallback to dryrun=true with a fresh XSRF token when dryrun=false returns HTTP 400 on a new VM
        session2 = MagicMock()
        session2.request.side_effect = [
            MagicMock(status_code=200, text=")]}'\n{\"token\":\"xsrf-3\"}"),
            MagicMock(status_code=400, text="<!DOCTYPE html><title>Error 400 (Bad Request)!!1</title>"),
            MagicMock(status_code=200, text=")]}'\n{\"token\":\"xsrf-4\"}"),
            MagicMock(status_code=200, text=f")]}}'\n{{\"success\":false,\"unauthorized_redirect_uri\":\"{auth_url}\"}}"),
        ]
        result2 = backend.propagate_drive_credentials(session2, "m-s-001")
        self.assertEqual(result2, {"authorized": False, "auth_url": auth_url})
        self.assertEqual(session2.request.call_args_list[3].kwargs["params"]["dryrun"], "true")

        # Polling mode (fetch_auth_url=False) does not re-call dryrun=true while waiting on HTTP 400
        session3 = MagicMock()
        session3.request.side_effect = [
            MagicMock(status_code=200, text=")]}'\n{\"token\":\"xsrf-5\"}"),
            MagicMock(status_code=400, text="<!DOCTYPE html><title>Error 400 (Bad Request)!!1</title>"),
        ]
        result3 = backend.propagate_drive_credentials(session3, "m-s-001", fetch_auth_url=False)
        self.assertEqual(result3, {"authorized": False, "auth_url": None})
        self.assertEqual(session3.request.call_count, 2)

    def test_propagate_drive_credentials_raises_problem_on_unexpected_failure(self):
        session = MagicMock()
        r1 = MagicMock(status_code=403, text="forbidden")
        session.request.return_value = r1

        with self.assertRaises(backend.Problem) as exc:
            backend.propagate_drive_credentials(session, "m-s-001")
        self.assertEqual(exc.exception.status, 403)
        self.assertEqual(exc.exception.code, "drive_propagation_failed")

    def test_drive_api_credentials_discovers_quota_project_and_never_exposes_refresh_token(self):
        backend.clear_credential_cache()
        creds = MagicMock()
        creds.scopes = [backend.DRIVE_SCOPE]
        creds.granted_scopes = None
        creds.token = "ya29.short_lived_drive_token"
        creds.refresh_token = "1//super_secret_refresh_token"
        creds.expired = False
        creds.expiry = None

        sess = MagicMock()
        sess.credentials = creds
        sess.get.side_effect = [
            MagicMock(status_code=403, ok=False, text="requires a quota project"),
            MagicMock(status_code=200, ok=True, json=lambda: {"projects": [{"projectId": "proj-drive-1", "lifecycleState": "ACTIVE"}]}),
            MagicMock(status_code=200, ok=True, json=lambda: {"files": []}),
        ]
        info = backend.drive_api_credentials(sess)
        self.assertEqual(info, {"access_token": "ya29.short_lived_drive_token", "quota_project": "proj-drive-1"})
        self.assertNotIn("refresh_token", info)
        # Cached quota project reused on second call without re-probing
        sess.get.reset_mock()
        info2 = backend.drive_api_credentials(sess)
        self.assertEqual(info2, info)
        sess.get.assert_not_called()
        backend.clear_credential_cache()

    def test_drive_api_credentials_refreshes_proactively_under_45_min_remaining(self):
        from datetime import datetime, timedelta, timezone

        backend.clear_credential_cache()
        creds = MagicMock()
        creds.scopes = [backend.DRIVE_SCOPE]
        creds.granted_scopes = None
        creds.token = "ya29.expiring_soon"
        creds.refresh_token = "1//refresh_tok_45m"
        creds.expired = False
        creds.expiry = datetime.now(timezone.utc) + timedelta(minutes=30)

        def _do_refresh(_req):
            creds.token = "ya29.fresh_59m_token"
            creds.expiry = datetime.now(timezone.utc) + timedelta(minutes=59)

        creds.refresh.side_effect = _do_refresh
        sess = MagicMock()
        sess.credentials = creds
        sess._refresh_session = MagicMock()
        sess.get.return_value = MagicMock(status_code=200, ok=True, json=lambda: {"files": []})

        with patch.object(backend, "_persist_refreshed_credentials"):
            info = backend.drive_api_credentials(sess)
        self.assertEqual(info["access_token"], "ya29.fresh_59m_token")
        self.assertEqual(creds.refresh.call_count, 1)

        # Second call with 59 min remaining must NOT refresh again
        with patch.object(backend, "_persist_refreshed_credentials"):
            info2 = backend.drive_api_credentials(sess)
        self.assertEqual(info2["access_token"], "ya29.fresh_59m_token")
        self.assertEqual(creds.refresh.call_count, 1)
        backend.clear_credential_cache()


if __name__ == "__main__":
    unittest.main()
