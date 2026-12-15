"""Start or reuse this project's launchd service; optionally open a one-time UI ticket."""
import sys

from app import BUILD, DATA, KEY, ROOT, open_desktop
from cli import CLIError, LABEL, ServiceController, http


def endpoint():
    return ServiceController(root=ROOT, data=DATA, key=KEY, build=BUILD, label=LABEL, http_opener=http).endpoint()


def api(url, path, method):
    return ServiceController(root=ROOT, data=DATA, key=KEY, build=BUILD, label=LABEL, http_opener=http).api(
        url, path, method
    )


def main():
    ctrl = ServiceController(
        root=ROOT,
        data=DATA,
        key=KEY,
        build=BUILD,
        label=LABEL,
        http_opener=http,
        open_desktop_fn=open_desktop,
    )
    try:
        res = ctrl.start(open_browser="--serve-only" not in sys.argv)
    except CLIError as exc:
        sys.exit(str(exc))
    print(res["build"], res["url"])


if __name__ == "__main__":
    main()
