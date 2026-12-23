"""Behavior tests for cli.py (`mycolab` start/stop/restart/status/open/logs/version)."""
import io
import json
import os
import plistlib
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cli


class _FakeHTTPResponse:
    def __init__(self, payload: dict):
        self._bytes = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._bytes

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class _FakeEnvironment:
    def __init__(self, data_dir: Path, key_file: Path, *, build="build-v2", version="0.1.0"):
        self.data_dir = data_dir
        self.key_file = key_file
        self.build = build
        self.version = version
        self.loaded = False
        self.pid = None
        self.running_build = None
        self.running_url = None
        self.jobs_payload = {"active_id": None, "waiting_ids": [], "jobs": []}
        self.runtime_payload = {"runtimes": []}
        self.launchctl_calls = []
        self.opened_urls = []
        self.fail_open = False
        self.next_pid = 42420

    def run_cmd(self, cmd, **kwargs):
        self.launchctl_calls.append(list(cmd))
        if cmd[:2] == ["launchctl", "print"]:
            if self.loaded:
                out = f"gui/501/test = {{\n\tstate = running\n\tpid = {self.pid}\n}}\n"
                return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")
            return subprocess.CompletedProcess(cmd, 113, stdout="", stderr="Could not find service")
        if cmd[:2] == ["launchctl", "bootout"]:
            self.loaded = False
            self.pid = None
            self.running_build = None
            self.running_url = None
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["launchctl", "bootstrap"]:
            plist_path = Path(cmd[3])
            pl = plistlib.loads(plist_path.read_bytes())
            args = pl["ProgramArguments"]
            port = 8870
            if "--port" in args:
                port = int(args[args.index("--port") + 1])
            self.loaded = True
            self.pid = self.next_pid
            self.next_pid += 1
            self.running_build = self.build
            self.running_url = f"http://127.0.0.1:{port}"
            (self.data_dir / "address").write_text(self.running_url)
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    def http_open(self, req_or_url, timeout=5):
        url = req_or_url.full_url if hasattr(req_or_url, "full_url") else str(req_or_url)
        if not self.running_url or not url.startswith(self.running_url):
            raise OSError("connection refused")
        path = url[len(self.running_url) :]
        if path == "/health":
            return _FakeHTTPResponse(
                {
                    "version": self.version,
                    "build": self.running_build,
                    "key_file": str(self.key_file),
                }
            )
        if path == "/api/jobs":
            return _FakeHTTPResponse(self.jobs_payload)
        if path == "/api/runtime?live=0":
            return _FakeHTTPResponse(self.runtime_payload)
        if path == "/api/browser-ticket":
            return _FakeHTTPResponse({"ticket": "tk-once-123"})
        raise OSError(f"unexpected path: {path}")

    def open_desktop(self, url: str) -> bool:
        if self.fail_open:
            return False
        self.opened_urls.append(url)
        return True


class CLITests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)
        self.root = self.base / "app-root"
        self.root.mkdir()
        self.data = self.base / "home" / ".colab-panel"
        self.key = self.base / "home" / ".local-inference-key"
        self.key.parent.mkdir(parents=True, exist_ok=True)
        self.key.write_text("A" * 40 + "\n")
        self.env = _FakeEnvironment(self.data, self.key)

    def tearDown(self):
        self.tmp.cleanup()

    def _ctrl(self, *, build="build-v2", version="0.1.0"):
        self.env.build = build
        self.env.version = version
        opener = type("Opener", (), {"open": lambda _s, r, timeout=5: self.env.http_open(r, timeout=timeout)})()
        return cli.ServiceController(
            root=self.root,
            data=self.data,
            key=self.key,
            build=build,
            version=version,
            label="local.colab-panel.testlabel",
            domain="gui/501",
            python_bin="/opt/venv/bin/python",
            run_cmd=self.env.run_cmd,
            http_opener=opener,
            open_desktop_fn=self.env.open_desktop,
            sleep_fn=lambda _s: None,
        )

    def _run_cli(self, argv, ctrl=None):
        out = io.StringIO()
        err = io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = cli.main(argv, controller=ctrl or self._ctrl())
        return code, out.getvalue(), err.getvalue()

    def test_compute_label_stable_across_root_upgrades_when_studio_home_set(self):
        data = self.base / "user-home" / ".colab-panel"
        l1 = cli.compute_label(Path("/opt/homebrew/Cellar/colab-studio/0.1.0/libexec"), data, studio_home="/tmp/x")
        l2 = cli.compute_label(Path("/opt/homebrew/Cellar/colab-studio/0.2.0/libexec"), data, studio_home="/tmp/x")
        self.assertEqual(l1, l2)
        # Without COLAB_STUDIO_HOME, label remains keyed to ROOT for backwards compatibility.
        r1 = cli.compute_label(Path("/work/a"), data, studio_home="")
        r2 = cli.compute_label(Path("/work/b"), data, studio_home="")
        self.assertNotEqual(r1, r2)

    def test_start_status_stop_restart_open_and_logs(self):
        ctrl = self._ctrl()

        # Initially stopped -> status exits 1
        code, out, _ = self._run_cli(["status"], ctrl)
        self.assertEqual(code, 1)
        self.assertIn("stopped", out)

        # Start with --no-open and custom port + COLAB_STUDIO_HOME propagated to plist
        with mock.patch.dict(os.environ, {"COLAB_STUDIO_HOME": str(self.base / "home")}):
            code, out, err = self._run_cli(["start", "--no-open", "--port", "9911"], ctrl)
        self.assertEqual(code, 0, err)
        self.assertIn("http://127.0.0.1:9911", out)
        self.assertEqual(self.env.opened_urls, [])
        plist = plistlib.loads(ctrl.plist_file.read_bytes())
        self.assertIn("--port", plist["ProgramArguments"])
        self.assertIn("9911", plist["ProgramArguments"])
        self.assertEqual(plist["EnvironmentVariables"]["COLAB_STUDIO_HOME"], str((self.base / "home").resolve()))
        self.assertIn("/opt/homebrew/bin", plist["EnvironmentVariables"]["PATH"])

        # Status when running -> exits 0, includes JSON fields
        self.env.runtime_payload = {"runtimes": [{"accelerator": "G4", "endpoint": "gpu-g4-1", "status": "idle"}]}
        code, out, _ = self._run_cli(["status", "--json"], ctrl)
        self.assertEqual(code, 0)
        st = json.loads(out)
        self.assertTrue(st["running"])
        self.assertEqual(st["url"], "http://127.0.0.1:9911")
        self.assertEqual(st["gpus"][0]["accelerator"], "G4")

        # Open reuses running server and requests browser ticket
        code, out, _ = self._run_cli(["open"], ctrl)
        self.assertEqual(code, 0)
        self.assertEqual(self.env.opened_urls, ["http://127.0.0.1:9911/#tk-once-123"])

        # Restart bounces service without opening browser by default
        old_pid = self.env.pid
        code, out, _ = self._run_cli(["restart"], ctrl)
        self.assertEqual(code, 0)
        self.assertNotEqual(self.env.pid, old_pid)
        self.assertEqual(len(self.env.opened_urls), 1)

        # Logs reads tail cleanly
        ctrl.log_file.write_text("line1\nline2\nline3\n")
        code, out, _ = self._run_cli(["logs", "-n", "2"], ctrl)
        self.assertEqual(code, 0)
        self.assertEqual(out, "line2\nline3\n")

        # Stop cleanly shuts down
        code, out, _ = self._run_cli(["stop"], ctrl)
        self.assertEqual(code, 0)
        self.assertIn("stopped", out.lower())
        code, out, _ = self._run_cli(["stop"], ctrl)
        self.assertEqual(code, 0)
        self.assertIn("already stopped", out.lower())

    def test_stop_and_upgrade_guard_active_jobs_unless_forced(self):
        ctrl = self._ctrl(build="build-v1")
        code, _, err = self._run_cli(["start", "--no-open"], ctrl)
        self.assertEqual(code, 0, err)

        self.env.jobs_payload = {"active_id": "job-1", "waiting_ids": ["job-2"], "jobs": []}

        # Stop refuses while busy
        code, _, err = self._run_cli(["stop"], ctrl)
        self.assertEqual(code, 1)
        self.assertIn("1 active", err)
        self.assertTrue(self.env.loaded)

        # Upgrade start refuses while busy
        ctrl_v2 = self._ctrl(build="build-v2")
        code, _, err = self._run_cli(["start", "--no-open"], ctrl_v2)
        self.assertEqual(code, 1)
        self.assertIn("jobs are running", err)

        # --force overrides guard cleanly
        code, out, err = self._run_cli(["restart", "--force"], ctrl_v2)
        self.assertEqual(code, 0, err)
        self.assertEqual(self.env.running_build, "build-v2")
        self.assertIn("restarted", out)

    def test_version_and_help(self):
        ctrl = self._ctrl(build="build-xyz", version="0.1.0")
        code, out, _ = self._run_cli(["version"], ctrl)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), "colab-studio 0.1.0 (build-xyz)")

        code, out, _ = self._run_cli(["--version"], ctrl)
        self.assertEqual(code, 0)
        self.assertIn("0.1.0", out)

    def test_build_plist_does_not_freeze_shell_proxy_env_vars(self):
        ctrl = self._ctrl(build="build-proxy")
        with mock.patch.dict(
            os.environ,
            {
                "http_proxy": "http://127.0.0.1:7890",
                "https_proxy": "http://127.0.0.1:7890",
                "ALL_PROXY": "socks5://127.0.0.1:7891",
                "NO_PROXY": "localhost,127.0.0.1",
            },
            clear=False,
        ):
            pl = ctrl._build_plist(8870)
            env_vars = pl["EnvironmentVariables"]
            for k in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy", "NO_PROXY", "no_proxy"):
                self.assertNotIn(k, env_vars)
            self.assertIn("--host", pl["ProgramArguments"])
            self.assertIn("0.0.0.0", pl["ProgramArguments"])

    def test_start_with_custom_host_and_lan_url_display(self):
        ctrl = self._ctrl(build="build-lan")
        code, out, err = self._run_cli(["start", "--no-open", "--host", "127.0.0.1", "--port", "9922"], ctrl)
        self.assertEqual(code, 0, err)
        pl = plistlib.loads(ctrl.plist_file.read_bytes())
        idx = pl["ProgramArguments"].index("--host")
        self.assertEqual(pl["ProgramArguments"][idx + 1], "127.0.0.1")


if __name__ == "__main__":
    unittest.main()
