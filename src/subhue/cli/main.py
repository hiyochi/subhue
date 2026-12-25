from __future__ import annotations

import sys

import typer
import typer.core

from .. import SCHEMA_VERSION, __version__
from ..schema.response import EXIT_USAGE, emit_json
from . import edit_cmd, env_cmd, io_cmd, pipeline_cmd, workspace_cmd


class JsonTyperGroup(typer.core.TyperGroup):
    """Emit structured JSON on Click/Typer usage errors instead of Rich panels."""

    def main(
        self,
        args=None,
        prog_name=None,
        complete_var=None,
        standalone_mode=True,
        windows_expand_args=True,
        **extra,
    ):
        _configure()
        try:
            rv = super().main(
                args=args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=False,
                windows_expand_args=windows_expand_args,
                **extra,
            )
            if standalone_mode:
                sys.exit(rv if isinstance(rv, int) and not isinstance(rv, bool) else 0)
            return rv
        except (typer.core.Exit, typer.Exit) as exc:
            code = getattr(exc, "exit_code", 0)
            if standalone_mode:
                sys.exit(code)
            raise
        except (typer.core.Abort, typer.Abort):
            emit_json(
                {
                    "ok": False,
                    "error": {
                        "code": "ABORTED",
                        "message": "command aborted",
                        "hint": None,
                        "options": [],
                        "details": {},
                    },
                }
            )
            if standalone_mode:
                sys.exit(1)
            raise
        except Exception as exc:
            format_msg = getattr(exc, "format_message", None)
            if callable(format_msg) and hasattr(exc, "exit_code"):
                param = getattr(exc, "param", None)
                param_name = getattr(param, "name", None)
                emit_json(
                    {
                        "ok": False,
                        "error": {
                            "code": "CLI_USAGE_ERROR",
                            "message": str(format_msg()),
                            "hint": f"run `{prog_name or 'subhue'} --help` for usage",
                            "options": [],
                            "details": {"param": param_name} if param_name else {},
                        },
                    }
                )
                if standalone_mode:
                    sys.exit(EXIT_USAGE)
                raise
            raise


app = typer.Typer(
    name="subhue",
    cls=JsonTyperGroup,
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    help="Multi-engine ASR subtitle production and burn-in CLI",
)


def _configure() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def _version_callback(value: bool) -> None:
    if value:
        _configure()
        emit_json({"ok": True, "version": __version__, "schema_version": SCHEMA_VERSION})
        raise typer.Exit(code=0)


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="print version JSON and exit",
    ),
) -> None:
    _configure()


env_cmd.register(app)
workspace_cmd.register(app)
pipeline_cmd.register(app)
edit_cmd.register(app)
io_cmd.register(app)


if __name__ == "__main__":
    app()
