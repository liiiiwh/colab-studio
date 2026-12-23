"""CLI and launchd lifecycle manager for Colab Studio (`mycolab`)."""
import argparse
import fcntl
import hashlib
import json
import os
import plistlib
import re
import subprocess
import sys
import time
import urllib.request
from collections import deque
from pathlib import Path

from app import BUILD, DATA, KEY, ROOT, VERSION, open_desktop


class CLIError(RuntimeError):
    """Actionable user-facing CLI error."""


def compute_label(root: Path = ROOT, data: Path = DATA, studio_home: str | None = None) -> str:
    """Stable launchd label: keyed by DATA when COLAB_STUDIO_HOME is set, else ROOT."""
    if studio_home is None:
        studio_home = os.environ.get("COLAB_STUDIO_HOME", "").strip()
    anchor = str(data) if studio_home else str(root)
    return "local.colab-panel." + hashlib.sha256(anchor.encode()).hexdigest()[:12]


LABEL = compute_label()
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _default_port() -> int:
    raw = os.environ.get("COLAB_STUDIO_PORT", "").strip()
    if raw:
        try:
            port = int(raw)
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return 8870


def _merge_path(python_bin: str) -> str:
    entries: list[str] = []
    py_dir = str(Path(python_bin).resolve().parent) if python_bin else ""
    candidates = [
        *(os.environ.get("PATH", "").split(":")),
        py_dir,
        "/opt/homebrew/opt/node/bin",
        "/opt/homebrew/bin",
        "/usr/local/bin",
        "/usr/bin",
        "/bin",
        "/usr/sbin",
        "/sbin",
    ]
    for item in candidates:
        item = item.strip()
        if item and item not in entries:
            entries.append(item)
    return ":".join(entries)


def _extract_port(url: str | None) -> int | None:
    if not url:
        return None
    m = re.fullmatch(r"http://127\.0\.0\.1:(\d+)", url.strip())
    return int(m.group(1)) if m else None


class ServiceController:
    """Manages Colab Studio's macOS launchd background service."""

    def __init__(
        self,
        *,
        root: Path = ROOT,
        data: Path = DATA,
        key: Path = KEY,
        build: str = BUILD,
        version: str = VERSION,
        label: str | None = None,
        domain: str | None = None,
        python_bin: str | None = None,
        run_cmd=None,
        http_opener=None,
        open_desktop_fn=None,
        sleep_fn=None,
    ):
        self.root = Path(root)
        self.data = Path(data)
        self.key = Path(key)
        self.build = build
        self.version = version
        self.label = label or compute_label(self.root, self.data)
        self.domain = domain or f"gui/{os.getuid()}"
        self.python_bin = python_bin or sys.executable
        self.run_cmd = run_cmd or subprocess.run
        self.http_opener = http_opener or http
        self.open_desktop_fn = open_desktop_fn or open_desktop
        self.sleep_fn = sleep_fn or time.sleep

    @property
    def service_target(self) -> str:
        return f"{self.domain}/{self.label}"

    @property
    def log_file(self) -> Path:
        return self.data / "service.log"

    @property
    def plist_file(self) -> Path:
        return self.data / f"{self.label}.plist"

    def endpoint(self) -> tuple[str | None, dict | None]:
        try:
            url = (self.data / "address").read_text().strip()
            if not re.fullmatch(r"http://127\.0\.0\.1:\d+", url):
                return None, None
            with self.http_opener.open(url + "/health", timeout=2) as res:
                data = json.load(res)
            if data.get("key_file") != str(self.key):
                return None, None
            return url, data
        except (OSError, ValueError):
            return None, None

    def api(self, url: str, path: str, method: str = "GET", timeout: float = 5) -> dict:
        token = os.environ.get("LOCAL_INFERENCE_KEY") or self.key.read_text().strip()
        req = urllib.request.Request(
            url + "/api/" + path.lstrip("/"),
            method=method,
            headers={"Authorization": "Bearer " + token},
        )
        with self.http_opener.open(req, timeout=timeout) as res:
            return json.load(res)

    def launchd_info(self) -> dict:
        proc = self.run_cmd(
            ["launchctl", "print", self.service_target],
            capture_output=True,
            text=True,
            check=False,
        )
        loaded = proc.returncode == 0
        pid = None
        if loaded and proc.stdout:
            m = re.search(r"^\s*pid\s*=\s*(\d+)\s*$", proc.stdout, flags=re.MULTILINE)
            if m:
                pid = int(m.group(1))
        return {"loaded": loaded, "pid": pid}

    def _busy_job_summary(self, url: str) -> tuple[bool, str]:
        try:
            queue = self.api(url, "jobs", "GET", timeout=3)
        except Exception:
            return False, ""
        active = 1 if queue.get("active_id") else 0
        waiting = len(queue.get("waiting_ids") or [])
        cleanup = sum(
            1 for j in (queue.get("jobs") or []) if j.get("resource_state") == "cleanup_pending"
        )
        if active or waiting or cleanup:
            parts = []
            if active:
                parts.append(f"{active} active")
            if waiting:
                parts.append(f"{waiting} queued")
            if cleanup:
                parts.append(f"{cleanup} pending cleanup")
            return True, ", ".join(parts)
        return False, ""

    def _bootout_and_wait(self, max_steps: int = 200) -> None:
        self.run_cmd(
            ["launchctl", "bootout", self.service_target],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        for _ in range(max_steps):
            loaded = self.launchd_info()["loaded"]
            if not loaded and self.endpoint()[1] is None:
                return
            self.sleep_fn(0.1)

    def _build_plist(self, port: int, host: str | None = None, require_key: bool = False) -> dict:
        # Intentionally do NOT freeze transient shell HTTP_PROXY/HTTPS_PROXY/ALL_PROXY vars
        # into the LaunchAgent plist: follow the host Mac's live network (TUN mode, macOS
        # System Proxy via SystemConfiguration, or direct) dynamically without stale ports.
        bind_host = (host or os.environ.get("COLAB_STUDIO_HOST") or "0.0.0.0").strip() or "0.0.0.0"
        env: dict[str, str] = {"PATH": _merge_path(self.python_bin)}
        studio_home = os.environ.get("COLAB_STUDIO_HOME", "").strip()
        if studio_home:
            env["COLAB_STUDIO_HOME"] = str(Path(studio_home).expanduser().resolve())
        local_key = os.environ.get("LOCAL_INFERENCE_KEY", "").strip()
        if local_key:
            env["LOCAL_INFERENCE_KEY"] = local_key
        prog_args = [self.python_bin, str(self.root / "app.py"), "--host", bind_host, "--port", str(port)]
        if require_key:
            prog_args.append("--require-key")
        return {
            "Label": self.label,
            "ProgramArguments": prog_args,
            "WorkingDirectory": str(self.root),
            "EnvironmentVariables": env,
            "ProcessType": "Interactive",
            "RunAtLoad": True,
            "StandardOutPath": str(self.log_file),
            "StandardErrorPath": str(self.log_file),
        }

    def _lock(self):
        os.umask(0o077)
        self.data.mkdir(parents=True, exist_ok=True)
        lock_fh = (self.data / "launcher.lock").open("a")
        fcntl.flock(lock_fh, fcntl.LOCK_EX)
        return lock_fh

    def open_browser(self, url: str) -> None:
        ticket = self.api(url, "browser-ticket", "POST")["ticket"]
        if not self.open_desktop_fn(url + "/#" + ticket):
            raise CLIError(
                f"Could not open desktop browser automatically. Open {url} manually and unlock with {self.key}."
            )

    def start(
        self,
        *,
        open_browser: bool = True,
        port: int | None = None,
        host: str | None = None,
        require_key: bool = False,
        force: bool = False,
    ) -> dict:
        target_port = port if port is not None else _default_port()
        target_host = (host or os.environ.get("COLAB_STUDIO_HOST") or "0.0.0.0").strip() or "0.0.0.0"
        lock_fh = self._lock()
        try:
            url, health = self.endpoint()
            reused = False
            needs_reload = False
            if health:
                if health.get("build") != self.build:
                    needs_reload = True
                elif port is not None and _extract_port(url) != port:
                    needs_reload = True
                elif host is not None and health.get("bind_host") and health.get("bind_host") != target_host:
                    needs_reload = True
                elif bool(health.get("auth_enabled", False)) != bool(require_key):
                    needs_reload = True
            if health and needs_reload:
                busy, detail = self._busy_job_summary(url)
                if busy and not force:
                    raise CLIError(
                        f"Cannot reload while jobs are running ({detail}). Finish them first or run 'mycolab restart --force'."
                    )
                self._bootout_and_wait(max_steps=200)
                url, health = self.endpoint()

            if health and health.get("build") == self.build:
                reused = True
            else:
                self._bootout_and_wait(max_steps=50)
                self.plist_file.write_bytes(
                    plistlib.dumps(self._build_plist(target_port, host=target_host, require_key=require_key))
                )
                self.run_cmd(["launchctl", "bootstrap", self.domain, str(self.plist_file)], check=True)
                for _ in range(450):
                    url, health = self.endpoint()
                    if health and health.get("build") == self.build:
                        break
                    self.sleep_fn(0.1)

            if not health or health.get("build") != self.build or not url:
                raise CLIError(f"Service failed to start. Check logs at {self.log_file}")

            opened = False
            if open_browser:
                self.open_browser(url)
                opened = True

            info = self.launchd_info()
            return {
                "url": url,
                "lan_url": health.get("lan_address"),
                "bind_host": health.get("bind_host") or target_host,
                "key_file": health.get("key_file") or str(self.key),
                "build": self.build,
                "version": health.get("version") or self.version,
                "pid": info.get("pid"),
                "reused": reused,
                "opened": opened,
                "data_dir": str(self.data),
                "log_file": str(self.log_file),
            }
        finally:
            lock_fh.close()

    def stop(self, *, force: bool = False) -> dict:
        lock_fh = self._lock()
        try:
            url, health = self.endpoint()
            info = self.launchd_info()
            if not health and not info["loaded"]:
                return {"stopped": True, "already_stopped": True}
            if health and url and not force:
                busy, detail = self._busy_job_summary(url)
                if busy:
                    raise CLIError(
                        f"Refusing to stop while jobs are running ({detail}). Finish them first or run 'mycolab stop --force'."
                    )
            self._bootout_and_wait(max_steps=200)
            still_health = self.endpoint()[1] is not None
            still_loaded = self.launchd_info()["loaded"]
            if still_health or still_loaded:
                raise CLIError(f"Service did not stop cleanly. Check logs at {self.log_file}")
            return {"stopped": True, "already_stopped": False}
        finally:
            lock_fh.close()

    def restart(
        self,
        *,
        open_browser: bool = False,
        port: int | None = None,
        host: str | None = None,
        require_key: bool = False,
        force: bool = False,
    ) -> dict:
        self.stop(force=force)
        return self.start(open_browser=open_browser, port=port, host=host, require_key=require_key, force=force)

    def status(self) -> dict:
        url, health = self.endpoint()
        info = self.launchd_info()
        running = bool(health and url)
        result = {
            "running": running,
            "loaded": info["loaded"],
            "pid": info["pid"],
            "url": url if running else None,
            "lan_url": (health or {}).get("lan_address") if running else None,
            "bind_host": (health or {}).get("bind_host") if running else None,
            "auth_enabled": bool((health or {}).get("auth_enabled", False)) if running else False,
            "key_file": (health or {}).get("key_file") or str(self.key),
            "version": (health or {}).get("version") or self.version,
            "build": (health or {}).get("build") if running else self.build,
            "label": self.label,
            "data_dir": str(self.data),
            "log_file": str(self.log_file),
            "active_jobs": 0,
            "queued_jobs": 0,
            "gpus": [],
        }
        if running and url:
            try:
                queue = self.api(url, "jobs", "GET", timeout=2)
                result["active_jobs"] = 1 if queue.get("active_id") else 0
                result["queued_jobs"] = len(queue.get("waiting_ids") or [])
            except Exception:
                pass
            try:
                rt = self.api(url, "runtime?live=0", "GET", timeout=2)
                gpus = []
                for item in rt.get("runtimes") or []:
                    spec = item.get("spec") if isinstance(item.get("spec"), dict) else {}
                    gpus.append(
                        {
                            "accelerator": item.get("accelerator") or spec.get("accelerator") or "GPU",
                            "endpoint": item.get("endpoint") or "",
                            "status": item.get("state") or item.get("status") or "",
                        }
                    )
                result["gpus"] = gpus
            except Exception:
                pass
        return result

    def open_ui(self) -> dict:
        url, health = self.endpoint()
        if health and url:
            self.open_browser(url)
            return {"url": url, "started": False}
        res = self.start(open_browser=True)
        return {"url": res["url"], "started": True}

    def read_logs(self, lines: int = 50) -> str | None:
        if not self.log_file.is_file():
            return None
        with self.log_file.open("r", encoding="utf-8", errors="replace") as fh:
            tail = deque(fh, maxlen=max(1, lines))
        return "".join(tail)


def _format_status(st: dict) -> str:
    if not st["running"]:
        return "\n".join(
            [
                "Colab Studio: stopped",
                f"  Data:    {st['data_dir']}",
                f"  Log:     {st['log_file']}",
                "  Hint:    Run 'mycolab start' to launch Colab Studio.",
            ]
        )
    pid_part = f" (PID {st['pid']})" if st.get("pid") else ""
    gpu_list = st.get("gpus") or []
    gpu_text = (
        ", ".join(f"{g['accelerator']} ({g['endpoint']})" for g in gpu_list)
        if gpu_list
        else "none"
    )
    lines = [
        f"Colab Studio: running{pid_part}",
        f"  URL:     {st['url']}",
    ]
    if st.get("lan_url"):
        lan_suffix = f" (unlock key: {st.get('key_file') or ''})" if st.get("auth_enabled") else ""
        lines.append(f"  LAN:     {st['lan_url']}{lan_suffix}")
    lines.extend(
        [
            f"  Version: {st['version']} ({st['build']})",
            f"  Jobs:    {st['active_jobs']} active, {st['queued_jobs']} queued",
            f"  GPUs:    {gpu_text}",
            f"  Data:    {st['data_dir']}",
            f"  Log:     {st['log_file']}",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mycolab",
        description="Manage the local Colab Studio service.",
    )
    parser.add_argument("-V", "--version", action="store_true", help="Show version and exit")
    sub = parser.add_subparsers(dest="command")

    p_start = sub.add_parser("start", help="Start Colab Studio and open the Web UI")
    p_start.add_argument("--no-open", "--serve-only", dest="no_open", action="store_true", help="Start in background without opening a browser tab")
    p_start.add_argument("--host", default=None, help="Bind address (default: 0.0.0.0; use 127.0.0.1 for loopback-only)")
    p_start.add_argument("--port", type=int, default=None, help="Local port (default: 8870)")
    p_start.add_argument("--require-key", dest="require_key", action="store_true", help="Enable API key authentication (off by default)")
    p_start.add_argument("--force", action="store_true", help="Reload even if jobs are active")

    p_stop = sub.add_parser("stop", help="Stop the background Colab Studio service")
    p_stop.add_argument("--force", action="store_true", help="Stop even if jobs are active")

    p_restart = sub.add_parser("restart", help="Restart the background Colab Studio service")
    p_restart.add_argument("--open", action="store_true", help="Open the Web UI after restarting")
    p_restart.add_argument("--host", default=None, help="Bind address (default: 0.0.0.0; use 127.0.0.1 for loopback-only)")
    p_restart.add_argument("--port", type=int, default=None, help="Local port (default: 8870)")
    p_restart.add_argument("--require-key", dest="require_key", action="store_true", help="Enable API key authentication (off by default)")
    p_restart.add_argument("--force", action="store_true", help="Restart even if jobs are active")

    p_status = sub.add_parser("status", help="Show service status, URL, jobs, and active GPUs")
    p_status.add_argument("--json", action="store_true", help="Output status as JSON")

    sub.add_parser("open", help="Open Colab Studio in your browser (starts service if stopped)")

    p_logs = sub.add_parser("logs", help="Show or follow service logs")
    p_logs.add_argument("-n", "--lines", type=int, default=50, help="Number of lines to display (default: 50)")
    p_logs.add_argument("-f", "--follow", action="store_true", help="Follow log output")

    sub.add_parser("version", help="Show Colab Studio version")
    sub.add_parser("help", help="Show this help message")
    return parser


def main(argv: list[str] | None = None, controller: ServiceController | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    ctrl = controller or ServiceController()

    if args.version or args.command == "version":
        print(f"colab-studio {ctrl.version} ({ctrl.build})")
        return 0

    if not args.command or args.command == "help":
        parser.print_help()
        return 0

    try:
        if args.command == "start":
            res = ctrl.start(
                open_browser=not args.no_open,
                port=args.port,
                host=args.host,
                require_key=args.require_key,
                force=args.force,
            )
            verb = "already running" if res["reused"] else "started"
            pid_part = f" (PID {res['pid']})" if res.get("pid") else ""
            print(f"Colab Studio {verb}{pid_part}")
            print(f"  URL:  {res['url']}")
            if res.get("lan_url"):
                print(f"  LAN:  {res['lan_url']}")
            print(f"  Data: {res['data_dir']}")
            return 0

        if args.command == "stop":
            res = ctrl.stop(force=args.force)
            if res["already_stopped"]:
                print("Colab Studio is already stopped.")
            else:
                print("Colab Studio stopped.")
            return 0

        if args.command == "restart":
            res = ctrl.restart(
                open_browser=args.open,
                port=args.port,
                host=args.host,
                require_key=args.require_key,
                force=args.force,
            )
            pid_part = f" (PID {res['pid']})" if res.get("pid") else ""
            print(f"Colab Studio restarted{pid_part}")
            print(f"  URL:  {res['url']}")
            if res.get("lan_url"):
                print(f"  LAN:  {res['lan_url']}")
            print(f"  Data: {res['data_dir']}")
            return 0

        if args.command == "status":
            st = ctrl.status()
            if args.json:
                print(json.dumps(st, ensure_ascii=False, indent=2))
            else:
                print(_format_status(st))
            return 0 if st["running"] else 1

        if args.command == "open":
            res = ctrl.open_ui()
            print(f"Opened {res['url']}")
            return 0

        if args.command == "logs":
            if not ctrl.log_file.is_file():
                print(f"No log file yet at {ctrl.log_file}")
                return 0
            if args.follow:
                try:
                    proc = ctrl.run_cmd(
                        ["tail", "-n", str(max(1, args.lines)), "-f", str(ctrl.log_file)],
                        check=False,
                    )
                    return proc.returncode
                except KeyboardInterrupt:
                    return 0
            content = ctrl.read_logs(lines=args.lines)
            if content:
                sys.stdout.write(content)
                if not content.endswith("\n"):
                    sys.stdout.write("\n")
            return 0

    except CLIError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as exc:
        print(f"Error: command failed ({exc})", file=sys.stderr)
        return 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
