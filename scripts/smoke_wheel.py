"""Check the installed distribution in an isolated environment outside the source tree."""

import subprocess
import sys
import tomllib
from pathlib import Path

import subhue
from subhue.cli.env_cmd import _resolve_skill_source
from subhue.export.fx_suggest import find_styles_dir


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    package = Path(subhue.__file__).resolve().parent
    if not package.is_relative_to(Path(sys.prefix).resolve()):
        raise SystemExit(f"Expected an installed wheel, imported {package}")

    version = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]["version"]
    if subhue.__version__ != version:
        raise SystemExit(f"Installed version {subhue.__version__} differs from {version}")

    cli = Path(sys.executable).with_name("subhue.exe" if sys.platform == "win32" else "subhue")
    subprocess.run([cli, "--help"], check=True, stdout=subprocess.DEVNULL)
    skill = _resolve_skill_source()
    if find_styles_dir() != skill / "templates" / "styles":
        raise SystemExit("Cannot locate installed style presets")

    for source, installed in [(root / "skill", skill), (root / "src/subhue/data", package / "data")]:
        for path in source.rglob("*"):
            if path.is_file():
                target = installed / path.relative_to(source)
                if not target.is_file() or target.read_bytes() != path.read_bytes():
                    raise SystemExit(f"Missing or changed wheel resource: {target}")
    print(f"Verified subhue {version} CLI and bundled resources")


if __name__ == "__main__":
    main()
