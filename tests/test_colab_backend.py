"""Behavior tests for colab_backend.py using boundary-only fakes (no real Google network)."""
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import colab_backend as backend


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

    def test_account_succeeds_via_tunnel_api_without_calling_disabled_v1beta(self):
        session = MagicMock()
        session.credentials.granted_scopes = list(backend.auth.PUBLIC_SCOPES)
        user_resp = MagicMock(ok=True, status_code=200)
        user_resp.json.return_value = {"sub": "user-123", "email": "me@example.com"}
        session.get.return_value = user_resp

        fake_client = MagicMock()
        fake_usage = MagicMock()
        fake_usage.model_dump.return_value = {
            "paid_compute_units_balance": 120.5,
            "consumption_rate_hourly": 0.0,
            "assignments_count": 1,
        }
        fake_client.get_consumption_user_info.return_value = fake_usage
        fake_assignment = MagicMock()
        fake_assignment.endpoint = "m-s-abc"
        fake_assignment.accelerator.value = "L4"
        fake_assignment.variant.name = "GPU"
        fake_assignment.machine_shape.name = "STANDARD"
        fake_assignment.runtime_proxy_info.url = "https://proxy.example"
        fake_assignment.runtime_proxy_info.token = "tok"
        fake_assignment.runtime_proxy_info.expires_at.return_value = backend.datetime(2026, 12, 9, tzinfo=backend.timezone.utc)
        fake_client.list_assignments.return_value = [fake_assignment]

        info = backend.account(session, client_factory=lambda s: fake_client)
        self.assertTrue(info["connected"])
        self.assertEqual(info["email"], "me@example.com")
        self.assertEqual(info["specs_source"], "catalog")
        self.assertTrue(any(s["key"]["accelerator"] == "L4" and s["eligible"] for s in info["specs"]))
        self.assertTrue(any(s["key"]["accelerator"] == "H100" and s["eligible"] for s in info["specs"]))
        self.assertEqual(info["warnings"], {})
        self.assertEqual(info["usage"]["paid_compute_units_balance"], 120.5)
        self.assertEqual(len(info["active_assignments"]), 1)
        self.assertEqual(info["active_assignments"][0]["endpoint"], "m-s-abc")
        self.assertIsNone(info["blocker"])
        session.request.assert_not_called()

    def test_account_surfaces_blocker_and_usage_warning_when_tunnel_api_fails(self):
        session = MagicMock()
        session.credentials.granted_scopes = list(backend.auth.PUBLIC_SCOPES)
        user_resp = MagicMock(ok=True, status_code=200)
        user_resp.json.return_value = {"sub": "user-123", "email": "me@example.com"}
        session.get.return_value = user_resp

        fake_client = MagicMock()
        err_resp = MagicMock(status_code=401, reason="Unauthorized", text="expired")
        fake_client.get_consumption_user_info.side_effect = backend.ColabRequestError("401", None, err_resp, "expired")
        fake_client.list_assignments.side_effect = backend.ColabRequestError("401", None, err_resp, "expired")

        info = backend.account(session, client_factory=lambda s: fake_client)
        self.assertFalse(info["connected"])
        self.assertIn("usage", info["warnings"])
        self.assertIn("assignments", info["warnings"])
        self.assertIsNotNone(info["blocker"])
        self.assertEqual(info["blocker"]["status"], 401)


class RuntimeControlTests(unittest.TestCase):
    def _fake_assignment(self, endpoint="m-s-001", acc="L4", shape="STANDARD"):
        item = MagicMock()
        item.endpoint = endpoint
        item.accelerator.value = acc
        item.variant.name = "GPU"
        item.machine_shape.name = shape
        item.runtime_proxy_info.url = f"https://{endpoint}.colab.example"
        item.runtime_proxy_info.token = "proxy-tok-1"
        item.runtime_proxy_info.expires_at.return_value = backend.datetime(2026, 12, 9, 12, 0, tzinfo=backend.timezone.utc)
        return item

    def test_assign_runtime_maps_spec_and_returns_connection_handle(self):
        fake_client = MagicMock()
        fake_client.assign.return_value = self._fake_assignment("m-s-a100", "A100", "HIGH_RAM")
        spec = {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"}

        handle = backend.assign_runtime(MagicMock(), spec, client_factory=lambda s: fake_client)
        self.assertEqual(handle["endpoint"], "m-s-a100")
        self.assertEqual(handle["url"], "https://m-s-a100.colab.example")
        self.assertEqual(handle["token"], "proxy-tok-1")
        self.assertEqual(handle["spec"], spec)
        _, kwargs = fake_client.assign.call_args
        self.assertEqual(kwargs["variant"], backend.Variant.GPU)
        self.assertEqual(kwargs["accelerator"], backend.Accelerator.A100)
        self.assertEqual(kwargs["shape"], backend.Shape.HIGH_RAM)

    def test_assign_runtime_maps_too_many_assignments_to_409(self):
        fake_client = MagicMock()
        fake_client.assign.side_effect = backend.TooManyAssignmentsError("limit reached")
        spec = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}

        with self.assertRaises(backend.Problem) as exc:
            backend.assign_runtime(MagicMock(), spec, client_factory=lambda s: fake_client)
        self.assertEqual(exc.exception.status, 409)
        self.assertEqual(exc.exception.code, "too_many_assignments")

    def test_assign_runtime_rejects_invalid_accelerator_with_400(self):
        with self.assertRaises(backend.Problem) as exc:
            backend.assign_runtime(
                MagicMock(),
                {"variant": "VARIANT_GPU", "accelerator": "RTX9999", "shape": "SHAPE_STANDARD"},
                client_factory=lambda s: MagicMock(),
            )
        self.assertEqual(exc.exception.status, 400)

    def test_assign_runtime_timeout_returns_504_with_clear_timeout_hint_and_generous_default_timeout(self):
        self.assertGreaterEqual(int(backend.os.environ.get("COLAB_CLI_REQUEST_TIMEOUT", "0")), 180)
        fake_client = MagicMock()
        fake_client.assign.side_effect = backend.requests.ReadTimeout("Read timed out. (read timeout=180.0)")
        spec = {"variant": "VARIANT_GPU", "accelerator": "H100", "shape": "SHAPE_STANDARD"}
        with self.assertRaises(backend.Problem) as exc:
            backend.assign_runtime(MagicMock(), spec, client_factory=lambda s: fake_client)
        self.assertEqual(exc.exception.status, 504)
        self.assertIn("超时", str(exc.exception))

    def test_release_runtime_unassigns_and_verifies_absence(self):
        fake_client = MagicMock()
        fake_client.list_assignments.return_value = []

        backend.release_runtime(MagicMock(), "m-s-001", client_factory=lambda s: fake_client)
        fake_client.unassign.assert_called_once_with("m-s-001")
        fake_client.list_assignments.assert_called_once()

    def test_release_runtime_raises_503_if_runtime_still_listed(self):
        fake_client = MagicMock()
        fake_client.list_assignments.return_value = [self._fake_assignment("m-s-001")]

        with self.assertRaises(backend.Problem) as exc:
            backend.release_runtime(MagicMock(), "m-s-001", client_factory=lambda s: fake_client)
        self.assertEqual(exc.exception.status, 503)
        self.assertEqual(exc.exception.code, "release_unverified")

    def test_refresh_runtime_connection_returns_fresh_token_or_404_when_gone(self):
        fake_client = MagicMock()
        fake_client.list_assignments.return_value = [self._fake_assignment("m-s-live")]

        conn = backend.refresh_runtime_connection(MagicMock(), "m-s-live", client_factory=lambda s: fake_client)
        self.assertEqual(conn["url"], "https://m-s-live.colab.example")
        self.assertEqual(conn["token"], "proxy-tok-1")

        with self.assertRaises(backend.Problem) as exc:
            backend.refresh_runtime_connection(MagicMock(), "m-s-gone", client_factory=lambda s: fake_client)
        self.assertEqual(exc.exception.status, 404)
        self.assertEqual(exc.exception.code, "runtime_not_found")

    def test_single_shape_gpus_omit_invalid_highmem_shape_and_map_to_standard(self):
        catalog = backend.standard_gpu_catalog()
        for acc_name, acc_enum in (
            ("L4", backend.Accelerator.L4),
            ("H100", backend.Accelerator.H100),
            ("G4", backend.Accelerator.G4),
        ):
            shapes = [s["key"]["shape"] for s in catalog if s["key"]["accelerator"] == acc_name]
            self.assertEqual(shapes, ["SHAPE_STANDARD"], f"{acc_name} must only expose SHAPE_STANDARD")
            _variant, acc, shape = backend._parse_spec_to_tunnel(
                {"variant": "VARIANT_GPU", "accelerator": acc_name, "shape": "SHAPE_HIGHMEM"}
            )
            self.assertEqual(acc, acc_enum)
            self.assertEqual(shape, backend.Shape.STANDARD)
        for acc_name in ("T4", "A100"):
            shapes = [s["key"]["shape"] for s in catalog if s["key"]["accelerator"] == acc_name]
            self.assertEqual(shapes, ["SHAPE_STANDARD", "SHAPE_HIGHMEM"])

    def test_assign_runtime_forwards_explicit_notebook_hash_for_retry_reconciliation(self):
        from uuid import UUID

        fixed = UUID("11111111-2222-4333-8444-555555555555")
        fake_client = MagicMock()
        proxy = MagicMock(url="https://rt.example", token="tok")
        proxy.expires_at.return_value = MagicMock(isoformat=lambda: "2026-12-09T12:00:00+00:00")
        fake_client.assign.return_value = MagicMock(endpoint="m-s-fixed", runtime_proxy_info=proxy)

        res = backend.assign_runtime(
            MagicMock(),
            {"variant": "VARIANT_GPU", "accelerator": "G4", "shape": "SHAPE_STANDARD"},
            client_factory=lambda s: fake_client,
            notebook_hash=fixed,
        )
        self.assertEqual(res["endpoint"], "m-s-fixed")
        self.assertEqual(fake_client.assign.call_args.args[0], fixed)

    def test_assign_503_html_response_returns_clean_capacity_message_without_raw_html(self):
        fake_client = MagicMock()
        resp = MagicMock(
            status_code=503,
            reason="Service Unavailable",
            text="<!DOCTYPE html><html><style>*{margin:0}</style><title>Error 503 (Service Unavailable)!!1</title><body>Temporarily unavailable</body></html>",
        )
        fake_client.assign.side_effect = backend.ColabRequestError("503", MagicMock(), resp, response_body=resp.text)
        with self.assertRaises(backend.Problem) as exc:
            backend.assign_runtime(
                MagicMock(),
                {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
                client_factory=lambda s: fake_client,
            )
        self.assertEqual(exc.exception.status, 503)
        self.assertIn("503", str(exc.exception))
        self.assertIn("繁忙", str(exc.exception))
        self.assertNotIn("<style>", exc.exception.detail or "")
        self.assertNotIn("<!DOCTYPE", exc.exception.detail or "")
        self.assertIn("Error 503", exc.exception.detail or "")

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

    def test_assign_runtime_reconciles_uncertain_timeout_without_leaking_orphan(self):
        reconciled_proxy = MagicMock()
        reconciled_proxy.url = "https://8080-m-s-reconciled.colab.example"
        reconciled_proxy.token = "tok-reconciled"
        reconciled_proxy.expires_at.return_value = MagicMock(isoformat=lambda: "2026-12-09T18:00:00+00:00")
        reconciled_assignment = MagicMock(endpoint="gpu-l4-reconciled", runtime_proxy_info=reconciled_proxy)

        fake_client = MagicMock()
        fake_client.assign.side_effect = backend.requests.ReadTimeout("timed out after 30s")
        fake_client._get_assignment.return_value = reconciled_assignment

        handle = backend.assign_runtime(
            MagicMock(),
            {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            client_factory=lambda _sess: fake_client,
        )
        self.assertEqual(handle["endpoint"], "gpu-l4-reconciled")
        self.assertEqual(handle["token"], "tok-reconciled")
        fake_client._get_assignment.assert_called_once()

    def test_list_runtimes_retries_once_on_transient_network_error(self):
        proxy = MagicMock()
        proxy.url = "https://8080-m-s-ok.colab.example"
        proxy.token = "tok-ok"
        proxy.expires_at.return_value = MagicMock(isoformat=lambda: "2026-12-09T18:00:00+00:00")
        item = MagicMock(
            endpoint="gpu-t4-ok",
            variant=MagicMock(name="GPU"),
            machine_shape=MagicMock(name="STANDARD"),
            accelerator=MagicMock(value="T4"),
            runtime_proxy_info=proxy,
        )
        item.variant.name = "GPU"
        item.machine_shape.name = "STANDARD"

        fake_client = MagicMock()
        fake_client.list_assignments.side_effect = [backend.requests.ConnectionError("transient reset"), [item]]
        with patch.object(backend.time, "sleep", return_value=None):
            runtimes = backend.list_runtimes(MagicMock(), client_factory=lambda _sess: fake_client)
        self.assertEqual(len(runtimes), 1)
        self.assertEqual(runtimes[0]["endpoint"], "gpu-t4-ok")
        self.assertEqual(fake_client.list_assignments.call_count, 2)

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

    def test_account_syncs_new_eligible_gpus_dynamically_from_colab_ccu_info(self):
        backend.clear_credential_cache()
        fake_client = MagicMock()
        fake_client.colab_domain = "https://colab.research.google.com"
        fake_client._issue_request.return_value = {
            "currentBalance": 120.5,
            "consumptionRateHourly": 0,
            "assignmentsCount": 0,
            "eligibleGpus": ["B200", "GPU_NEXT", "H100", "L4", "T4"],
        }
        fake_client.list_assignments.return_value = []
        sess = MagicMock()
        sess.credentials.granted_scopes = ["https://www.googleapis.com/auth/colaboratory"]

        with patch.object(backend, "identity", return_value={"sub": "u1", "email": "u@example.com"}):
            data = backend.account(sess, client_factory=lambda _s: fake_client)

        self.assertEqual(data["specs_source"], "colab_live")
        accs = [item["key"]["accelerator"] for item in data["specs"]]
        self.assertIn("B200", accs)
        self.assertIn("GPU_NEXT", accs)
        b200_entry = next(item for item in data["specs"] if item["key"]["accelerator"] == "B200")
        next_entry = next(item for item in data["specs"] if item["key"]["accelerator"] == "GPU_NEXT")
        self.assertEqual(b200_entry["vram_gb"], 180)
        self.assertIsNone(next_entry["vram_gb"])
        self.assertTrue(backend.is_valid_gpu_accelerator("GPU_NEXT"))
        variant, acc, shape = backend._parse_spec_to_tunnel({"variant": "VARIANT_GPU", "accelerator": "GPU_NEXT", "shape": "SHAPE_STANDARD"})
        self.assertEqual(variant, backend.Variant.GPU)
        self.assertEqual(acc.value, "GPU_NEXT")
        self.assertEqual(shape, backend.Shape.STANDARD)
        backend.clear_credential_cache()


if __name__ == "__main__":
    unittest.main()
