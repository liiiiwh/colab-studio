"""Start or reuse this project's launchd service; optionally open a one-time UI ticket."""
import hashlib
import fcntl
import json
import os
import plistlib
import re
import subprocess
import sys
import time
import urllib.request

from app import BUILD, DATA, KEY, ROOT, open_desktop

LABEL = "local.colab-panel." + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def endpoint():
    try:
        url = (DATA/"address").read_text().strip()
        if not re.fullmatch(r"http://127\.0\.0\.1:\d+", url):
            return None, None
        with http.open(url+"/health", timeout=2) as res:
            data = json.load(res)
        if data.get("key_file") != str(KEY):
            return None, None
        return url, data
    except (OSError, ValueError):
        return None, None


def api(url, path, method):
    req = urllib.request.Request(url+"/api/"+path, method=method,
                                 headers={"Authorization":"Bearer "+KEY.read_text().strip()})
    with http.open(req, timeout=5) as res:
        return json.load(res)


def main():
    os.umask(0o077)
    DATA.mkdir(exist_ok=True)
    launch_lock = (DATA/"launcher.lock").open("a")
    fcntl.flock(launch_lock, fcntl.LOCK_EX)
    url, health = endpoint()
    domain = f"gui/{os.getuid()}"
    if health and health["build"] != BUILD:
        queue = api(url, "jobs", "GET")
        has_cleanup = any(j.get("resource_state") == "cleanup_pending" for j in queue.get("jobs", []))
        if queue.get("active_id") or queue.get("waiting_ids") or has_cleanup:
            sys.exit("旧版仍有运行中/排队任务或待核实释放资源，请先从旧面板完成清理。")
        subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(200):
            still_loaded = subprocess.run(["launchctl", "print", f"{domain}/{LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
            if not still_loaded and endpoint()[1] is None:
                break
            time.sleep(.1)
        url, health = endpoint()
    if not health:
        # Clean up any stopped/stale launchd registration before bootstrapping.
        subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(50):
            if subprocess.run(["launchctl", "print", f"{domain}/{LABEL}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0:
                break
            time.sleep(.1)
        config = DATA / (LABEL + ".plist")
        config.write_bytes(plistlib.dumps({
            "Label": LABEL,
            "ProgramArguments": [sys.executable, str(ROOT / "app.py")],
            "WorkingDirectory": str(ROOT),
            "ProcessType": "Interactive",
            "RunAtLoad": True,
            "StandardOutPath": str(DATA / "service.log"),
            "StandardErrorPath": str(DATA / "service.log"),
        }))
        subprocess.run(["launchctl", "bootstrap", domain, str(config)], check=True)
        for _ in range(450):
            url, health = endpoint()
            if health and health["build"] == BUILD:
                break
            time.sleep(.1)
    if not health or health["build"] != BUILD:
        sys.exit("服务启动未确认，请检查 .colab-panel/service.log。")
    if "--serve-only" not in sys.argv:
        ticket = api(url, "browser-ticket","POST")["ticket"]
        if not open_desktop(url+"/#"+ticket):
            sys.exit("本机浏览器未打开。请手动打开 "+url+" 并选择本机密钥文件。")
    print(BUILD, url)


if __name__ == "__main__":
    main()
