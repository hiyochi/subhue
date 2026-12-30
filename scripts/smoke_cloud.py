"""Opt-in real cloud smoke check. Use a short recording cleared for upload."""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from typing import Any

import httpx

from subhue.core.config import get_secret, load_config
from subhue.core.workspace import file_fingerprint, read_json
from subhue.media.ffmpeg import probe_media
from subhue.providers.base import ProviderContext
from subhue.providers.cloud_asr import CloudAsrProvider
from subhue.providers.gemini import API_BASE, GeminiProvider
from subhue.schema.response import SubhueError

KEYS = {
    "gemini": "GEMINI_API_KEY",
    "deepgram": "DEEPGRAM_API_KEY",
    "assemblyai": "ASSEMBLYAI_API_KEY",
    "moss": "MOSS_API_KEY",
}


def _smoke_provider(name: str, ctx: ProviderContext, key: str) -> dict[str, Any]:
    requests = 0

    def count_requests(_request: httpx.Request) -> None:
        nonlocal requests
        requests += 1

    with httpx.Client(timeout=httpx.Timeout(60, connect=15), event_hooks={"request": [count_requests]}) as client:
        provider = GeminiProvider(api_key=key, client=client) if name == "gemini" else CloudAsrProvider(name, client)
        result = provider.transcribe(ctx)
        if not result.segments or not any(seg.text.strip() and seg.end_ms > seg.start_ms for seg in result.segments):
            raise SubhueError("SMOKE_EMPTY_TRANSCRIPT", f"{name} returned no timed speech")
        report: dict[str, Any] = {"segments": len(result.segments), "requests": requests}
        if name == "gemini":
            ctx.resume = True
            resumed = provider.transcribe(ctx)
            if resumed.segments != result.segments or requests != report["requests"]:
                raise SubhueError("SMOKE_CACHE_MISS", "Gemini resume changed the output or made a network request")
            entries = read_json(ctx.workspace_dir / "remote_files.json")
            names = {entry["name"] for entry in entries}
            if not names:
                raise SubhueError("SMOKE_UPLOAD_UNVERIFIED", "Gemini did not record an uploaded resource")
            for filename in sorted(names):
                response = client.get(f"{API_BASE}/{filename}", headers={"x-goog-api-key": key})
                if response.status_code != 404:
                    raise SubhueError(
                        "SMOKE_REMOTE_CLEANUP_UNVERIFIED",
                        f"Gemini resource verification returned HTTP {response.status_code}",
                    )
            report.update(resume_requests=0, deleted_files=len(names))
        return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=tuple(KEYS), action="append", help="Repeat to select multiple providers.")
    parser.add_argument("--language", default="en")
    parser.add_argument("--gemini-model")
    parser.add_argument("--project", type=Path, default=Path.cwd(), help="Project config and credential location.")
    parser.add_argument(
        "--allow-upload", action="store_true", help="Confirm the recording can be sent to the providers."
    )
    parser.add_argument("media", type=Path, nargs="?", help="A recording with speech, at most 30 seconds and 10 MiB.")
    args = parser.parse_args()
    names = list(dict.fromkeys(args.provider or KEYS))
    project = args.project.resolve()
    keys = {name: get_secret(KEYS[name], project) for name in names}
    if not args.allow_upload:
        print(json.dumps({"credentials_configured": {name: bool(key) for name, key in keys.items()}}))
        return 0
    media_path = args.media.resolve() if args.media else None
    if media_path is None or not media_path.is_file() or media_path.stat().st_size > 10 * 1024 * 1024:
        parser.error("--allow-upload requires a local recording no larger than 10 MiB")
    cfg = load_config(project)
    if not cfg["policies"].get("allow_cloud_upload", True):
        parser.error("cloud upload is disabled in project configuration")
    media = probe_media(media_path, cfg)
    if media.get("audio_stream_index") is None or not 0 < (media.get("duration_ms") or 0) <= 30_000:
        parser.error("the recording must contain audio and be at most 30 seconds long")
    media["fingerprint"] = file_fingerprint(media_path)
    reports = {}
    for name, key in keys.items():
        if not key:
            reports[name] = {"status": "blocked", "reason": f"{KEYS[name]} missing"}
            continue
        profile = {"provider": name, "modality": "audio"}
        if name == "gemini" and args.gemini_model:
            profile["model"] = args.gemini_model
        workspace = Path(tempfile.mkdtemp(prefix=f"subhue-cloud-{name}-"))
        ctx = ProviderContext(cfg, profile, workspace, media_path, media, "cloud_smoke", project)
        ctx.extra["language"] = args.language
        try:
            reports[name] = {"status": "passed", **_smoke_provider(name, ctx, key), "workspace": str(workspace)}
        except (SubhueError, httpx.HTTPError) as exc:
            code = exc.error_code if isinstance(exc, SubhueError) else type(exc).__name__
            reports[name] = {"status": "failed", "error_code": code, "workspace": str(workspace)}
    print(json.dumps(reports, ensure_ascii=False, indent=2))
    return int(any(report["status"] != "passed" for report in reports.values()))


if __name__ == "__main__":
    raise SystemExit(main())
