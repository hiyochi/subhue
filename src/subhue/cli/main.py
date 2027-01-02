from __future__ import annotations

import sys

import typer
import typer.core

from .. import SCHEMA_VERSION, __version__
from ..core.jobs import finish_job_from_env, update_job_progress_from_env
from ..schema.response import EXIT_USAGE, emit_json
from . import (
    align_cmd,
    ass_cmd,
    batch_cmd,
    edit_cmd,
    env_cmd,
    fonts_cmd,
    fx_cmd,
    import_cmd,
    io_cmd,
    lyrics_cmd,
    pipeline_cmd,
    plan_cmd,
    review_cmd,
    serve_cmd,
    translate_cmd,
    workspace_cmd,
)
from .output import VALID_FORMATS, resolve_output_format, set_output_format


def _extract_global_format(args: list[str]) -> tuple[str | None, list[str], str | None]:
    """Extract global --output-format/--json/--pretty/--human/-H flags anywhere before `--`."""
    explicit: str | None = None
    cleaned: list[str] = []
    error: str | None = None
    idx = 0
    passthrough = False
    while idx < len(args):
        tok = args[idx]
        if passthrough:
            cleaned.append(tok)
            idx += 1
            continue
        if tok == "--":
            passthrough = True
            cleaned.append(tok)
            idx += 1
            continue
        if tok == "--json":
            explicit = "json"
            idx += 1
            continue
        if tok == "--pretty":
            explicit = "pretty"
            idx += 1
            continue
        if tok in {"--human", "-H"}:
            explicit = "human"
            idx += 1
            continue
        if tok.startswith("--output-format="):
            val = tok.split("=", 1)[1].strip().lower()
            if val not in VALID_FORMATS:
                error = f"invalid value for --output-format: {val!r} (expected one of {', '.join(VALID_FORMATS)})"
            else:
                explicit = val
            idx += 1
            continue
        if tok == "--output-format":
            if idx + 1 >= len(args):
                error = "--output-format requires a value (auto | json | pretty | human)"
                idx += 1
                continue
            val = args[idx + 1].strip().lower()
            if val not in VALID_FORMATS:
                error = f"invalid value for --output-format: {val!r} (expected one of {', '.join(VALID_FORMATS)})"
            else:
                explicit = val
            idx += 2
            continue
        cleaned.append(tok)
        idx += 1
    return explicit, cleaned, error


class JsonTyperGroup(typer.core.TyperGroup):
    """Emit structured output (JSON by default) on Click/Typer usage errors and avoid truncating long option flags."""

    def format_help(self, ctx, formatter):
        # Widen help layout so long option flags (e.g. --skip-transcribe) stay readable without ellipsis.
        if getattr(formatter, "width", None) is not None and formatter.width < 110:
            formatter.width = 110
        return super().format_help(ctx, formatter)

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
        raw_args = list(sys.argv[1:] if args is None else args)
        explicit_fmt, cleaned_args, fmt_error = _extract_global_format(raw_args)
        set_output_format(resolve_output_format(explicit_fmt))
        if fmt_error:
            err_payload = {
                "ok": False,
                "error": {
                    "code": "CLI_USAGE_ERROR",
                    "message": fmt_error,
                    "hint": f"run `{prog_name or 'subhue'} --help` for usage",
                    "options": [],
                    "details": {"param": "output_format"},
                },
            }
            emit_json(err_payload)
            finish_job_from_env(EXIT_USAGE, err_payload)
            if standalone_mode:
                sys.exit(EXIT_USAGE)
            raise typer.Exit(code=EXIT_USAGE)
        update_job_progress_from_env({"phase": "cli_dispatch"})
        try:
            rv = super().main(
                args=cleaned_args,
                prog_name=prog_name,
                complete_var=complete_var,
                standalone_mode=False,
                windows_expand_args=windows_expand_args,
                **extra,
            )
            if standalone_mode:
                if isinstance(rv, int) and not isinstance(rv, bool):
                    sys.exit(rv)
                return None
            return rv
        except (typer.core.Exit, typer.Exit) as exc:
            code = getattr(exc, "exit_code", 0)
            if standalone_mode:
                sys.exit(code)
            raise
        except (typer.core.Abort, typer.Abort):
            err_payload = {
                "ok": False,
                "error": {
                    "code": "ABORTED",
                    "message": "command aborted",
                    "hint": None,
                    "options": [],
                    "details": {},
                },
            }
            emit_json(err_payload)
            finish_job_from_env(1, err_payload)
            if standalone_mode:
                sys.exit(1)
            raise
        except (BrokenPipeError, OSError) as exc:
            if isinstance(exc, BrokenPipeError) or getattr(exc, "errno", None) in {22, 32}:
                if standalone_mode:
                    sys.exit(0)
                return None
            raise
        except Exception as exc:
            format_msg = getattr(exc, "format_message", None)
            if callable(format_msg) and hasattr(exc, "exit_code"):
                param = getattr(exc, "param", None)
                param_name = getattr(param, "name", None)
                err_payload = {
                    "ok": False,
                    "error": {
                        "code": "CLI_USAGE_ERROR",
                        "message": str(format_msg()),
                        "hint": f"run `{prog_name or 'subhue'} --help` for usage",
                        "options": [],
                        "details": {"param": param_name} if param_name else {},
                    },
                }
                emit_json(err_payload)
                finish_job_from_env(EXIT_USAGE, err_payload)
                if standalone_mode:
                    sys.exit(EXIT_USAGE)
                raise
            import os
            import traceback

            if os.environ.get("SUBHUE_JOB_ID"):
                tb = traceback.format_exc()
                sys.stderr.write(tb)
                sys.stderr.flush()
                finish_job_from_env(1, error_summary=f"{type(exc).__name__}: {exc}")
            raise


app = typer.Typer(
    name="subhue",
    cls=JsonTyperGroup,
    add_completion=False,
    no_args_is_help=True,
    pretty_exceptions_enable=False,
    context_settings={"max_content_width": 120},
    help="Multi-engine ASR subtitle production and burn-in CLI",
    epilog=(
        "Quick examples:\n"
        "  Check setup:        subhue doctor --brief\n"
        "  Plan routing:       subhue plan --for mv.webm --brief\n"
        "  Lyrics-first MV:    subhue align-lyrics --for mv.webm --ref lyrics.txt --energy-report\n"
        "  Check ASS fonts:    subhue fonts check-ass custom.ass --strict\n"
        "  Preview own ASS:    subhue preview-ass --for mv.webm --ass custom.ass --contact-sheet 2x2\n"
        "  Lint & burn ASS:    subhue lint-ass custom.ass --audio mv.webm && subhue render-ass --for mv.webm --ass custom.ass"
    ),
)


def _configure() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass
    try:
        import shutil

        import typer.rich_utils as _ru

        cols = shutil.get_terminal_size(fallback=(120, 24)).columns
        if cols < 120 and not _ru._TERMINAL_WIDTH:
            _ru.MAX_WIDTH = 120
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
        help="print version info and exit",
    ),
    output_format: str | None = typer.Option(
        None,
        "--output-format",
        help="output format: auto (default: human on TTY, json on pipe) | json | pretty | human",
    ),
    json_out: bool = typer.Option(False, "--json", help="shortcut for --output-format json"),
    pretty_out: bool = typer.Option(False, "--pretty", help="shortcut for --output-format pretty"),
    human_out: bool = typer.Option(False, "--human", "-H", help="shortcut for --output-format human"),
) -> None:
    _ = (output_format, json_out, pretty_out, human_out)
    _configure()


env_cmd.register(app)
fonts_cmd.register(app)
workspace_cmd.register(app)
pipeline_cmd.register(app)
align_cmd.register(app)
lyrics_cmd.register(app)
edit_cmd.register(app)
io_cmd.register(app)
import_cmd.register(app)
fx_cmd.register(app)
ass_cmd.register(app)
plan_cmd.register(app)
review_cmd.register(app)
batch_cmd.register(app)
translate_cmd.register(app)
serve_cmd.register(app)


if __name__ == "__main__":
    app()
