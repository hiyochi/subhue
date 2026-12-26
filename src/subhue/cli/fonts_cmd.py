from __future__ import annotations

from typing import Annotated, Any

import typer

from ..core.config import load_config
from ..core.font_manager import (
    fonts_status,
    install_managed_fonts_to_system,
    list_catalog_fonts,
    load_catalog,
    managed_fonts_dir,
    pull_fonts,
    remove_managed_fonts,
    system_user_font_dir,
)
from .common import guarded, project_dir, start_background

fonts_app = typer.Typer(add_completion=False, no_args_is_help=True, help="Manage curated open-source subtitle fonts")


def _impl_fonts_list(
    lang: str | None = None,
    category: str | None = None,
    pack: str | None = None,
    source: str | None = None,
) -> dict[str, Any]:
    cat = load_catalog()
    cfg = load_config(project_dir())
    items = list_catalog_fonts(lang=lang, category=category, pack=pack, source_mode=source, catalog=cat)
    return {
        "ok": True,
        "managed_dir": str(managed_fonts_dir(cfg)),
        "system_font_dir": str(system_user_font_dir()),
        "packs": cat.get("packs") or {},
        "count": len(items),
        "fonts": [
            {
                "id": item["id"],
                "display_name": item.get("display_name"),
                "lang": item.get("lang"),
                "category": item.get("category"),
                "license": item.get("license"),
                "source_mode": item.get("source_mode"),
                "variable": bool(item.get("variable")),
                "packs": item.get("packs") or [],
                "family_names": item.get("family_names") or [],
                "estimated_mb": round(sum(float(f.get("size_mb") or 0.0) for f in (item.get("files") or [])), 2),
                "homepage_url": item.get("homepage_url"),
                "notes": item.get("notes"),
            }
            for item in items
        ],
    }


def _impl_fonts_status() -> dict[str, Any]:
    pdir = project_dir()
    cfg = load_config(pdir)
    return fonts_status(cfg, pdir)


def _impl_fonts_pull(
    ids: list[str] | None = None,
    pack: str | None = None,
    dest: str = "global",
    install_system: bool = False,
    dry_run: bool = False,
    force: bool = False,
    mirror: str | None = None,
    async_: bool = False,
) -> dict[str, Any]:
    if async_ and not dry_run:
        argv = ["fonts", "pull"]
        if pack:
            argv.extend(["--pack", pack])
        if dest != "global":
            argv.extend(["--dest", dest])
        if install_system:
            argv.append("--install-system")
        if force:
            argv.append("--force")
        if mirror:
            argv.extend(["--mirror", mirror])
        argv.extend(ids or [])
        label = pack or ",".join(ids or ["starter"])
        return start_background(argv, description=f"fonts pull {label}")
    pdir = project_dir()
    cfg = load_config(pdir)
    return pull_fonts(
        ids,
        pack,
        cfg,
        pdir,
        dest=dest,
        install_system=install_system,
        dry_run=dry_run,
        force=force,
        mirror=mirror,
    )


def _impl_fonts_install_system(
    ids: list[str] | None = None,
    pack: str | None = None,
) -> dict[str, Any]:
    cfg = load_config(project_dir())
    return install_managed_fonts_to_system(ids, pack, cfg)


def _impl_fonts_remove(
    ids: list[str],
    keep_system: bool = False,
    system_only: bool = False,
) -> dict[str, Any]:
    cfg = load_config(project_dir())
    return remove_managed_fonts(ids, cfg, keep_system=keep_system, system_only=system_only)


@fonts_app.command("list")
def fonts_list_cmd(
    lang: str | None = typer.Option(None, "--lang", help="filter by language: zh | ja | en"),
    category: str | None = typer.Option(None, "--category", help="filter by style: sans | rounded | serif | display"),
    pack: str | None = typer.Option(
        None, "--pack", help="filter by pack: starter | rounded | lyric | variety | all-direct"
    ),
    source: str | None = typer.Option(None, "--source", help="filter by source_mode: direct | manual"),
) -> None:
    return guarded(_impl_fonts_list)(lang=lang, category=category, pack=pack, source=source)


@fonts_app.command("status")
def fonts_status_cmd() -> None:
    return guarded(_impl_fonts_status)()


@fonts_app.command("pull")
def fonts_pull_cmd(
    ids: Annotated[list[str] | None, typer.Argument(help="font ids from `subhue fonts list`")] = None,
    pack: str | None = typer.Option(
        None, "--pack", help="download a curated pack: starter | rounded | lyric | variety | all-direct"
    ),
    dest: str = typer.Option(
        "global", "--dest", help="target directory: global (~/.local/share/subhue/fonts) | project"
    ),
    install_system: bool = typer.Option(
        False,
        "--install-system",
        help="also copy and register downloaded fonts into the current user's OS font directory (no admin required)",
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="preview files, estimated size, and manual-only entries"),
    force: bool = typer.Option(
        False, "--force", help="re-download and replace already installed fonts (resolves latest upstream release)"
    ),
    mirror: str | None = typer.Option(None, "--mirror", help="optional download mirror prefix"),
    async_: bool = typer.Option(False, "--async", help="run download in background"),
) -> None:
    return guarded(_impl_fonts_pull)(
        ids=list(ids or []),
        pack=pack,
        dest=dest,
        install_system=install_system,
        dry_run=dry_run,
        force=force,
        mirror=mirror,
        async_=async_,
    )


@fonts_app.command("install-system")
def fonts_install_system_cmd(
    ids: Annotated[
        list[str] | None, typer.Argument(help="managed font ids to copy into the user's OS font directory")
    ] = None,
    pack: str | None = typer.Option(None, "--pack", help="install managed fonts belonging to a pack"),
) -> None:
    return guarded(_impl_fonts_install_system)(ids=list(ids or []), pack=pack)


@fonts_app.command("remove")
def fonts_remove_cmd(
    ids: Annotated[list[str], typer.Argument(help="managed font ids to remove")],
    keep_system: bool = typer.Option(False, "--keep-system", help="keep copies installed in the OS user font dir"),
    system_only: bool = typer.Option(False, "--system-only", help="remove only OS user font dir copies"),
) -> None:
    return guarded(_impl_fonts_remove)(ids=list(ids), keep_system=keep_system, system_only=system_only)


def register(app: typer.Typer) -> None:
    app.add_typer(fonts_app, name="fonts")
