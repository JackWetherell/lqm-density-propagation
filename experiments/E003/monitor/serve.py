"""Serve the E003 training monitor on this machine only.

    python experiments/E003/monitor/serve.py --runs runs/E003/train --port 8766

Then open http://127.0.0.1:8766 in a browser on this machine. The server reads the files a
training run writes under `<runs>/<run-id>/monitor/` and never writes anything. It binds to
127.0.0.1, so nothing is reachable from the network. Stopping or restarting it has no effect
on a run.

Routes: `/` the page, `/static/...` its files, `/api/runs` the runs that have a monitor
directory, `/data/<run>/<file>` one of a run's JSON files, and `/api/scalars/<run>?from=N` the
update log from byte N, with the next offset in the `X-Next-Offset` header.
"""

from __future__ import annotations

import argparse
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATIC = Path(__file__).resolve().parent / "static"
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
         ".css": "text/css; charset=utf-8", ".json": "application/json", ".txt": "text/plain; charset=utf-8",
         ".md": "text/plain; charset=utf-8"}


RUN_ID = re.compile(r"[a-z0-9][a-z0-9-]{0,63}")


def monitor_directory(runs: Path, run_id: str) -> Path | None:
    """Return the monitor directory of a run, or None for a name that is not a run ID."""
    return runs / run_id / "monitor" if RUN_ID.fullmatch(run_id) else None


def inside(base: Path | None, relative: str) -> Path | None:
    """Return the file `relative` names under `base`, or None if it would leave `base`."""
    if base is None:
        return None
    target = (base / relative).resolve()
    return target if target.is_file() and base.resolve() in target.parents else None


def make_handler(runs: Path):
    class Handler(BaseHTTPRequestHandler):
        server_version = "LQMMonitor/1"

        def log_message(self, *args) -> None:  # quiet: the page polls every second
            return

        def send(self, status: int, body: bytes, content_type: str, extra: dict | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - the name the base class calls
            url = urlparse(self.path)
            parts = [part for part in url.path.split("/") if part]
            if not parts:
                return self.file(inside(STATIC, "index.html"))
            if parts[0] == "static":
                return self.file(inside(STATIC, "/".join(parts[1:])))
            if parts == ["api", "runs"]:
                # newest first, by when each run's monitor started, so the page follows the latest run
                metas = sorted(runs.glob("*/monitor/meta.json"), key=lambda p: p.stat().st_mtime, reverse=True)
                found = [path.parent.parent.name for path in metas]
                return self.send(200, json.dumps({"runs": found}).encode(), TYPES[".json"])
            if parts[0] == "data" and len(parts) >= 3:
                return self.file(inside(monitor_directory(runs, parts[1]), "/".join(parts[2:])))
            if parts[:2] == ["api", "scalars"] and len(parts) == 3:
                path = inside(monitor_directory(runs, parts[2]), "scalars.jsonl")
                if path is None:
                    return self.send(404, b"no such run", TYPES[".txt"])
                start = max(0, int(parse_qs(url.query).get("from", ["0"])[0]))
                with path.open("rb") as handle:
                    handle.seek(start)
                    body = handle.read()
                body = body[: body.rfind(b"\n") + 1]            # whole lines only
                return self.send(200, body, TYPES[".txt"], {"X-Next-Offset": str(start + len(body))})
            self.send(404, b"not found", TYPES[".txt"])

        def file(self, path: Path | None) -> None:
            if path is None:
                return self.send(404, b"not found", TYPES[".txt"])
            self.send(200, path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"))

    return Handler


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, default=Path("runs/E003/train"), help="Directory holding the run directories")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args(argv)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(args.runs))
    print(f"LQM training monitor: http://127.0.0.1:{args.port}  (runs under {args.runs})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
