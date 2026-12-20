from __future__ import annotations

import sys

import typer

from . import edit_cmd, env_cmd, io_cmd, pipeline_cmd, workspace_cmd

app = typer.Typer(
    name="subcli",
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


@app.callback()
def main_callback() -> None:
    _configure()


env_cmd.register(app)
workspace_cmd.register(app)
pipeline_cmd.register(app)
edit_cmd.register(app)
io_cmd.register(app)


if __name__ == "__main__":
    app()
