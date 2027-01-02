from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import time
from typing import Any

import typer

from ..core.runner import shutdown_workers


def _dispatch_argv(app: typer.Typer, argv: list[str]) -> dict[str, Any]:
    """Run one subhue CLI command in-process, capturing structured stdout JSON."""
    t0 = time.perf_counter()
    buf = io.StringIO()
    err_buf = io.StringIO()
    exit_code = 0
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err_buf):
            rv = app(args=argv, standalone_mode=False)
            if isinstance(rv, int) and not isinstance(rv, bool):
                exit_code = rv
    except (typer.Exit, SystemExit) as exc:
        code = getattr(exc, "exit_code", None)
        if code is None:
            code = getattr(exc, "code", 0)
        exit_code = int(code) if isinstance(code, int) and not isinstance(code, bool) else (0 if code is None else 1)
    except Exception as exc:
        exit_code = 1
        return {
            "ok": False,
            "exit_code": exit_code,
            "duration_ms": round((time.perf_counter() - t0) * 1000),
            "error": {"code": type(exc).__name__, "message": str(exc)},
            "stderr": err_buf.getvalue()[-1000:],
        }

    raw_out = buf.getvalue().strip()
    parsed: Any = None
    if raw_out:
        try:
            parsed = json.loads(raw_out)
        except Exception:
            for line in reversed([ln.strip() for ln in raw_out.splitlines() if ln.strip()]):
                try:
                    parsed = json.loads(line)
                    break
                except Exception:
                    continue
    ok = (exit_code == 0) and (parsed.get("ok", True) if isinstance(parsed, dict) else True)
    resp: dict[str, Any] = {
        "ok": bool(ok),
        "exit_code": exit_code,
        "duration_ms": round((time.perf_counter() - t0) * 1000),
        "result": parsed if parsed is not None else raw_out,
    }
    err_txt = err_buf.getvalue().strip()
    if err_txt:
        resp["stderr"] = err_txt[-1000:]
    return resp


def run_serve_loop(
    app: typer.Typer,
    *,
    in_stream: Any = None,
    out_stream: Any = None,
    keepalive: bool = True,
) -> int:
    """Serve newline-delimited JSON CLI requests while reusing Python imports and warm workers."""
    inp = sys.stdin if in_stream is None else in_stream
    out = sys.stdout if out_stream is None else out_stream
    prev_keepalive = os.environ.get("SUBHUE_WORKER_KEEPALIVE")
    if keepalive:
        os.environ["SUBHUE_WORKER_KEEPALIVE"] = "1"
    handled = 0
    try:
        out.write(json.dumps({"ok": True, "ready": True, "keepalive": keepalive}, ensure_ascii=False) + "\n")
        out.flush()
        for raw_line in inp:
            text = raw_line.strip()
            if not text:
                continue
            try:
                req = json.loads(text)
            except Exception as exc:
                out.write(
                    json.dumps(
                        {"ok": False, "error": {"code": "BAD_REQUEST", "message": f"invalid JSON: {exc}"}},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                out.flush()
                continue
            if not isinstance(req, dict):
                out.write(
                    json.dumps(
                        {"ok": False, "error": {"code": "BAD_REQUEST", "message": "request must be a JSON object"}},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                out.flush()
                continue
            req_id = req.get("id")
            if str(req.get("cmd") or "").lower() in {"quit", "exit", "shutdown"}:
                out.write(
                    json.dumps({"id": req_id, "ok": True, "bye": True, "handled": handled}, ensure_ascii=False) + "\n"
                )
                out.flush()
                break
            raw_argv = req.get("argv")
            if not isinstance(raw_argv, list) or not all(isinstance(x, str) for x in raw_argv):
                out.write(
                    json.dumps(
                        {
                            "id": req_id,
                            "ok": False,
                            "error": {"code": "BAD_REQUEST", "message": "'argv' must be a list of strings"},
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                out.flush()
                continue
            res = _dispatch_argv(app, raw_argv)
            if req_id is not None:
                res["id"] = req_id
            out.write(json.dumps(res, ensure_ascii=False) + "\n")
            out.flush()
            handled += 1
    finally:
        shutdown_workers()
        if prev_keepalive is None:
            os.environ.pop("SUBHUE_WORKER_KEEPALIVE", None)
        else:
            os.environ["SUBHUE_WORKER_KEEPALIVE"] = prev_keepalive
    return handled


def register(app: typer.Typer) -> None:
    @app.command("serve")
    def serve_cmd(
        keepalive: bool = typer.Option(
            True,
            "--keepalive/--no-keepalive",
            help="keep ML worker subprocesses warm across requests in this session",
        ),
    ) -> None:
        """Run a persistent NDJSON stdin/stdout command session to avoid CLI and worker cold starts."""
        run_serve_loop(app, keepalive=keepalive)
