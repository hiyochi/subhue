from __future__ import annotations

import json
import sys
from typing import Any

from ..core.sanitize import redact_obj

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_DEPENDENCY = 10
EXIT_NETWORK = 20
EXIT_POLICY = 25
EXIT_HARDWARE = 30
EXIT_BUDGET = 40


class SubhueError(Exception):
    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        exit_code: int = EXIT_USAGE,
        hint: str | None = None,
        options: list[dict[str, Any]] | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.exit_code = exit_code
        self.hint = hint
        self.options = options or []
        self.details = details or {}

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {
                "code": self.error_code,
                "message": self.message,
                "hint": self.hint,
                "options": self.options,
                "details": self.details,
            },
        }


def dependency_missing(what: str, *, size_mb: str, install_cmd: list[str], degrade: str) -> SubhueError:
    return SubhueError(
        "DEPENDENCY_MISSING",
        f"missing optional dependency: {what}",
        exit_code=EXIT_DEPENDENCY,
        hint=f"install with: {' '.join(install_cmd)}",
        options=[
            {"id": "install", "label": f"install {what} ({size_mb})", "command": install_cmd},
            {"id": "degrade", "label": f"degrade: {degrade}", "command": None},
        ],
        details={"dependency": what, "size_mb": size_mb},
    )


def binary_missing(what: str, hint: str) -> SubhueError:
    return SubhueError(
        "BINARY_MISSING",
        f"required media binary unavailable: {what}",
        exit_code=EXIT_DEPENDENCY,
        hint=hint,
        options=[
            {
                "id": "managed_install",
                "label": "install managed portable ffmpeg",
                "command": ["subhue", "env", "install", "ffmpeg", "--async"],
            },
            {"id": "manual", "label": hint, "command": None},
        ],
    )


def emit_json(payload: Any) -> None:
    from ..cli.output import get_output_format

    if get_output_format() != "json":
        from ..cli.output import emit_output

        emit_output(payload)
        return
    sys.stdout.write(json.dumps(redact_obj(payload), ensure_ascii=False) + "\n")
    sys.stdout.flush()


def log(msg: str) -> None:
    from ..core.sanitize import redact_text

    sys.stderr.write(redact_text(msg) + "\n")
    sys.stderr.flush()
