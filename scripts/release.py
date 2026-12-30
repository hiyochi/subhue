from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time

CHECKS: tuple[tuple[str, list[str]], ...] = (
    ("Ruff check", ["uv", "run", "--locked", "ruff", "check", "."]),
    ("Ruff format check", ["uv", "run", "--locked", "ruff", "format", "--check", "."]),
    ("ty check", ["uv", "run", "--locked", "ty", "check"]),
)


def _run(cmd: list[str], *, capture: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, check=False, text=True, capture_output=capture)


def _require_ok(cmd: list[str], error_prefix: str) -> str:
    res = _run(cmd, capture=True)
    if res.returncode != 0:
        detail = (res.stderr or res.stdout).strip()
        raise SystemExit(f"{error_prefix}: {detail}")
    return res.stdout.strip()


def _wait_for_ci(branch: str, head_sha: str, timeout_s: int = 1200) -> int:
    deadline = time.monotonic() + timeout_s
    run_id: int | None = None
    while time.monotonic() < deadline:
        res = _run(
            [
                "gh",
                "run",
                "list",
                "--workflow",
                "CI",
                "--branch",
                branch,
                "--commit",
                head_sha,
                "--limit",
                "5",
                "--json",
                "databaseId,status,conclusion",
            ],
            capture=True,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout).strip()
            raise SystemExit(f"failed to query CI runs via gh: {detail}")
        runs = json.loads(res.stdout or "[]")
        if runs:
            run_id = int(runs[0]["databaseId"])
            break
        time.sleep(3)

    if run_id is None:
        raise SystemExit(f"timed out waiting for CI run on {branch} ({head_sha[:7]})")

    print(f"Watching CI run {run_id} for {head_sha[:7]}...")
    watch = _run(["gh", "run", "watch", str(run_id), "--exit-status"])
    if watch.returncode != 0:
        raise SystemExit(f"CI run {run_id} failed; aborting tag creation")
    return run_id


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify checks, push branch, wait for CI, then tag and push release.")
    parser.add_argument("--dry-run", action="store_true", help="Run checks and validate release preconditions only.")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin).")
    parser.add_argument("--timeout", type=int, default=1200, help="Max seconds to wait for CI run to appear.")
    args = parser.parse_args()

    dirty = _require_ok(["git", "status", "--porcelain"], "git status failed")
    if dirty:
        raise SystemExit("working tree is not clean; commit or stash changes before releasing")

    branch = _require_ok(["git", "rev-parse", "--abbrev-ref", "HEAD"], "failed to detect branch")
    if branch not in {"master", "main"}:
        raise SystemExit(f"release must run from master/main, got '{branch}'")

    version = _require_ok(["uv", "version", "--short"], "failed to read project version")
    tag = f"v{version}"

    local_tag = _run(["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{tag}"], capture=True)
    if local_tag.returncode == 0:
        raise SystemExit(f"tag '{tag}' already exists locally")

    remote_tag = _require_ok(["git", "ls-remote", "--tags", args.remote, f"refs/tags/{tag}"], "git ls-remote failed")
    if remote_tag:
        raise SystemExit(f"tag '{tag}' already exists on remote '{args.remote}'")

    failed: list[str] = []
    for label, cmd in CHECKS:
        print(f"==> {label}: {' '.join(cmd)}")
        if _run(cmd).returncode != 0:
            failed.append(label)
    if failed:
        raise SystemExit(f"checks failed: {', '.join(failed)}")

    head_sha = _require_ok(["git", "rev-parse", "HEAD"], "failed to read HEAD sha")
    if args.dry_run:
        print(f"[dry-run] ready to push {branch} ({head_sha[:7]}), wait for CI, then tag and push {tag}")
        return 0

    print(f"==> Pushing {branch} to {args.remote}")
    if _run(["git", "push", args.remote, branch]).returncode != 0:
        raise SystemExit(f"git push {args.remote} {branch} failed")

    _wait_for_ci(branch, head_sha, timeout_s=args.timeout)

    print(f"==> Creating and pushing tag {tag}")
    if _run(["git", "tag", tag]).returncode != 0:
        raise SystemExit(f"git tag {tag} failed")
    if _run(["git", "push", args.remote, tag]).returncode != 0:
        raise SystemExit(f"git push {args.remote} {tag} failed")

    print(f"Released {tag} ({head_sha[:7]})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
