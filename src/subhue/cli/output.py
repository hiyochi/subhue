from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

VALID_FORMATS = ("auto", "json", "pretty", "human")
_current_format: str = "json"
_current_command: str | None = None


def _resolve_auto_format() -> str:
    ci = os.environ.get("CI", "").strip().lower()
    if ci in {"1", "true", "yes"}:
        return "json"
    isatty = getattr(sys.stdout, "isatty", None)
    return "human" if bool(callable(isatty) and isatty()) else "json"


def set_output_format(fmt: str) -> None:
    global _current_format
    normalized = fmt.strip().lower()
    if normalized not in VALID_FORMATS:
        raise ValueError(f"unsupported output format {fmt!r}; expected one of {', '.join(VALID_FORMATS)}")
    _current_format = _resolve_auto_format() if normalized == "auto" else normalized


def get_output_format() -> str:
    return _current_format


def set_output_command(cmd: str | None) -> None:
    global _current_command
    _current_command = cmd


def get_output_command() -> str | None:
    return _current_command


def resolve_output_format(explicit: str | None = None, project_dir: Path | None = None) -> str:
    chosen: str | None = None
    if explicit:
        norm = explicit.strip().lower()
        if norm in VALID_FORMATS:
            chosen = norm
    if chosen is None:
        env_fmt = os.environ.get("SUBHUE_FORMAT", "").strip().lower()
        if env_fmt in VALID_FORMATS:
            chosen = env_fmt
    if chosen is None:
        try:
            from ..core.config import load_config

            cfg = load_config(project_dir or Path.cwd())
            cfg_fmt = str(cfg.get("cli", {}).get("format") or "").strip().lower()
            if cfg_fmt in VALID_FORMATS:
                chosen = cfg_fmt
        except Exception:
            pass
    if chosen is None or chosen == "auto":
        return _resolve_auto_format()
    return chosen


def _use_color() -> bool:
    if os.environ.get("NO_COLOR"):
        return False
    isatty = getattr(sys.stdout, "isatty", None)
    return bool(callable(isatty) and isatty())


def _c(text: str, code: str) -> str:
    if not _use_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _ok_badge(flag: bool, ok_label: str = "OK", fail_label: str = "MISS") -> str:
    return _c(f"[{ok_label}]", "32") if flag else _c(f"[{fail_label}]", "31")


def _warn_badge(label: str = "WARN") -> str:
    return _c(f"[{label}]", "33")


def _format_error(data: dict[str, Any]) -> str:
    err = data.get("error") or {}
    code = err.get("code", "ERROR")
    msg = err.get("message", "")
    lines = [f"{_c('ERROR', '31')} [{code}] {msg}".rstrip()]
    hint = err.get("hint")
    if hint:
        lines.append(f"  hint: {hint}")
    options = err.get("options") or []
    if options:
        lines.append("  options:")
        for opt in options:
            label = opt.get("label") or opt.get("id") or ""
            cmd = opt.get("command")
            cmd_str = f" -> {' '.join(cmd)}" if isinstance(cmd, list) and cmd else ""
            lines.append(f"    - {label}{cmd_str}")
    details = err.get("details") or {}
    if isinstance(details, dict):
        for key in ("returncode", "extra", "task", "python"):
            if key in details and details[key] is not None:
                lines.append(f"  {key}: {details[key]}")
        for key in ("stderr", "stdout"):
            val = details.get(key)
            if val:
                lines.append(f"  {key}: {str(val).strip()}")
    return "\n".join(lines)


def _format_doctor(data: dict[str, Any]) -> str:
    lines: list[str] = []
    ver = data.get("version") or "?"
    overall = _ok_badge(bool(data.get("ok")), "READY", "ISSUE")
    lines.append(f"subhue {ver}  {overall}")

    ff = data.get("ffmpeg") or {}
    filters = ff.get("filters") or {}
    filter_summary = (
        " ".join(f"{name}={'ok' if ok else 'no'}" for name, ok in filters.items()) if isinstance(filters, dict) else ""
    )
    ff_ok = bool(ff.get("ok"))
    lines.append(f"  FFmpeg   {_ok_badge(ff_ok, 'OK', 'MISS')}  {filter_summary}".rstrip())

    gpu = data.get("gpu") or {}
    gpu_desc = gpu.get("name") or gpu.get("kind") or "cpu"
    cuda = gpu.get("cuda_version")
    if cuda:
        gpu_desc = f"{gpu_desc} (CUDA {cuda})"
    lines.append(f"  GPU      {gpu_desc}")

    envs = (data.get("envs") or {}).get("groups") or {}
    if envs:
        lines.append("  Envs:")
        for name, info in envs.items():
            installed = bool(info.get("installed"))
            probe = info.get("probe") or {}
            if installed and probe and not probe.get("exec_ok", True):
                badge = _warn_badge("BROKEN")
            else:
                badge = _ok_badge(installed, "OK", "MISS")
            size = info.get("size_mb") or ""
            if str(size).isdigit():
                size = f"{size} MB"
            extra_notes: list[str] = []
            cuda_probe = info.get("cuda_probe") or {}
            torch_probe = cuda_probe.get("torch") or {}
            if torch_probe:
                if torch_probe.get("cuda_available"):
                    extra_notes.append(f"torch={torch_probe.get('version')} cuda")
                else:
                    extra_notes.append(f"torch={torch_probe.get('version')} cpu")
            ct2_probe = cuda_probe.get("ctranslate2") or {}
            if ct2_probe:
                extra_notes.append(f"ct2_cuda={ct2_probe.get('cuda_device_count', 0)}")
            cuda_libs = info.get("cuda_libs") or {}
            if name == "local-asr" and cuda_libs.get("cublas13_bundled") and not cuda_libs.get("cublas12_bundled"):
                extra_notes.append("missing cublas64_12")
            suffix = f"  [{', '.join(extra_notes)}]" if extra_notes else ""
            lines.append(f"    {name:<12} {badge}  {size}{suffix}".rstrip())

    models = (data.get("models") or {}).get("models") or {}
    if models:
        cached = [name for name, info in models.items() if info.get("cached")]
        lines.append(f"  Models   {len(cached)}/{len(models)} cached" + (f" ({', '.join(cached)})" if cached else ""))

    fonts = data.get("fonts") or {}
    music_ready = bool(fonts.get("music_note_ready"))
    proj_count = fonts.get("count", 0)
    lines.append(
        f"  Fonts    {_ok_badge(music_ready, 'OK', 'WARN')}  project={proj_count}, music_note_ready={music_ready}"
    )
    resolved = fonts.get("resolved_defaults") or {}
    for fam, info in resolved.items():
        if isinstance(info, dict):
            lines.append(f"    {fam}: {info.get('path')} ({info.get('source')})")

    skill = data.get("skill") or {}
    if skill:
        if skill.get("installed"):
            synced = bool(skill.get("all_up_to_date"))
            badge = _ok_badge(synced, "SYNC", "OUTDATED")
            lines.append(f"  Skill    {badge}  {len(skill.get('copies') or [])} copy(ies)")
            for cp in skill.get("copies") or []:
                c_ver = cp.get("version") or "legacy"
                drift = " [content drift]" if cp.get("content_changed") else ""
                lines.append(f"    {cp.get('dest')} ({c_ver}){drift}")
        else:
            lines.append(f"  Skill    {_warn_badge('NOT INSTALLED')}  default: {skill.get('default_dest')}")

    keys = data.get("api_keys_present") or {}
    if keys:
        set_keys = [k for k, v in keys.items() if v]
        unset_keys = [k for k, v in keys.items() if not v]
        lines.append(
            f"  API Keys set={', '.join(set_keys) or 'none'}"
            + (f" | unset={', '.join(unset_keys)}" if unset_keys else "")
        )
    recs = data.get("recommendations") or []
    if recs:
        lines.append("  Tips:")
        for rec in recs:
            env_var = rec.get("env_var") or rec.get("provider") or "tip"
            lines.append(f"    - {env_var}: {rec.get('message', '')}")
    auth_notes = data.get("authorization_notes") or []
    if auth_notes:
        lines.append("  Notes:")
        for note in auth_notes:
            kind = note.get("kind") or "note"
            lines.append(f"    - [{kind}] {note.get('message', '')}")
    return "\n".join(lines)


def _format_plan(data: dict[str, Any]) -> str:
    profile = data.get("profile") or "?"
    provider = data.get("provider") or "?"
    tier = data.get("provider_tier") or "experimental"
    modality = data.get("modality") or "audio"
    ready_badge = _ok_badge(bool(data.get("ready", True)), "READY", "BLOCKED")
    lines = [
        f"Plan {ready_badge}: profile={profile}  provider={provider} ({tier})  modality={modality}",
    ]
    selected_model = data.get("selected_model")
    selection_reason = data.get("selection_reason")
    if selected_model or selection_reason:
        model_desc = selected_model or "default"
        reason_desc = f" ({selection_reason})" if selection_reason else ""
        lines.append(f"  Model    {model_desc}{reason_desc}")
    tier_opts = data.get("tier_options") or []
    if tier_opts:
        tier_parts = []
        for t in tier_opts:
            t_name = t.get("tier") or "?"
            t_status = t.get("status") or "?"
            t_reason = f":{t.get('reason')}" if t_status != "ready" and t.get("reason") else ""
            if t_status == "ready" and t.get("capability_source") == "assumed":
                t_reason = "(assumed)"
            tier_parts.append(f"{t_name}={t_status}{t_reason}")
        lines.append(f"  Tiers    {', '.join(tier_parts)}")
    cand_map = data.get("candidate_options") or {}
    if isinstance(cand_map, dict):
        active_tier = data.get("tier") or ""
        tier_items = cand_map.get(active_tier) or []
        ready_items = [c for c in tier_items if c.get("status") == "ready"]
        if len(ready_items) > 1:
            opt_labels = [
                f"{c.get('provider')}:{c.get('default_model')}" if c.get("default_model") else str(c.get("provider"))
                for c in ready_items[:5]
            ]
            lines.append(f"  Options  {', '.join(opt_labels)}")
    dp = data.get("data_policy") or {}
    upload = "yes" if dp.get("will_upload_media") else "no"
    recipient = dp.get("recipient") or "local (no media upload)"
    align_mode = data.get("align_mode") or "direct"
    aligner = data.get("aligner") or "auto"
    lines.append(f"  Data     upload={upload} ({recipient})")
    lines.append(
        f"  Align    mode={align_mode}  aligner={aligner}  vocal_sep={bool(data.get('vocal_sep'))} ({data.get('vocal_sep_stage')})"
    )
    aligner_opts = data.get("aligner_options") or []
    if aligner_opts:
        ready_aligners = [a.get("aligner") for a in aligner_opts if a.get("status") == "ready"]
        if ready_aligners:
            lines.append(f"  Aligners {', '.join(str(x) for x in ready_aligners)}")
    skipped = data.get("skipped_providers") or []
    if skipped:
        parts = [f"{s.get('provider')} ({s.get('reason')})" for s in skipped]
        lines.append(f"  Skipped  {', '.join(parts)}")
    licenses = data.get("licenses") or []
    if licenses:
        lic_parts = [f"{lic.get('component')}: {lic.get('license')}" for lic in licenses]
        lines.append(f"  Licenses {'; '.join(lic_parts)}")
    blockers = data.get("blockers") or []
    if blockers:
        lines.append(f"  Blockers ({len(blockers)}):")
        for blk in blockers:
            lines.append(f"    - [{blk.get('gate')}] {blk.get('message', '')}")
    ha_est = data.get("host_agent_estimate")
    if isinstance(ha_est, dict):
        chunks = ha_est.get("estimated_chunks")
        frames = ha_est.get("estimated_video_frames")
        sheets = ha_est.get("estimated_keyframe_sheets")
        parts = [f"modality={ha_est.get('modality')}", f"chunk={ha_est.get('chunk_minutes')}m"]
        if chunks is not None:
            parts.append(f"est_chunks={chunks}")
        if frames is not None and ha_est.get("modality") == "video":
            parts.append(f"est_video_frames≈{frames} (@{ha_est.get('fps'):g}fps)")
        if sheets is not None and sheets > 0:
            parts.append(f"keyframe_sheets={sheets} (if audio+keyframes)")
        lines.append(f"  Host     {'  '.join(parts)}")
        lines.append(
            "    - save tokens: prefer `--modality audio+keyframes` / `audio`, or local ASR + `subhue review-clips`"
        )
    recs = data.get("recommendations") or []
    if recs:
        lines.append("  Tips:")
        for rec in recs:
            env_var = rec.get("env_var") or rec.get("provider") or "tip"
            lines.append(f"    - {env_var}: {rec.get('message', '')}")
    auth_notes = data.get("authorization_notes") or []
    if auth_notes:
        lines.append("  Notes:")
        for note in auth_notes:
            kind = note.get("kind") or "note"
            lines.append(f"    - [{kind}] {note.get('message', '')}")
    return "\n".join(lines)


def _format_env_status(data: dict[str, Any]) -> str:
    lines = [f"Managed envs: {data.get('env_root')}"]
    groups = data.get("groups") or {}
    for name, info in groups.items():
        badge = _ok_badge(bool(info.get("installed")), "OK", "MISS")
        size = info.get("size_mb") or ""
        if str(size).isdigit():
            size = f"{size} MB"
        py = info.get("python") or "-"
        lines.append(f"  {name:<12} {badge}  {size:<10}  {py}")
    ff = data.get("managed_ffmpeg") or {}
    ff_ok = bool(ff.get("ffmpeg") and ff.get("ffprobe"))
    lines.append(f"  {'ffmpeg':<12} {_ok_badge(ff_ok, 'OK', 'MISS')}  {'portable':<10}  {ff.get('dir') or '-'}")
    return "\n".join(lines)


def _format_models_status(data: dict[str, Any]) -> str:
    lines = [f"Model cache: {data.get('cache_dir')}"]
    if data.get("hf_endpoint"):
        lines.append(f"HF endpoint: {data.get('hf_endpoint')}")
    models = data.get("models") or {}
    for name, info in models.items():
        badge = _ok_badge(bool(info.get("cached")), "CACHED", "MISS")
        lines.append(f"  {name:<26} {badge}  {info.get('env', '-'):<11}  {info.get('repo_id', '')}")
    return "\n".join(lines)


def _format_job_block(job: dict[str, Any]) -> list[str]:
    status = str(job.get("status") or "unknown")
    if status == "succeeded":
        badge = _c(f"[{status.upper()}]", "32")
    elif status in {"failed", "crashed", "cancelled"}:
        badge = _c(f"[{status.upper()}]", "31")
    else:
        badge = _c(f"[{status.upper()}]", "33")
    desc = job.get("description") or ""
    exit_code = job.get("exit_code")
    tail_meta = f" exit={exit_code}" if exit_code is not None else ""
    out = [f"  {job.get('job_id', '?')}  {badge}{tail_meta}  {desc}".rstrip()]
    progress = job.get("progress")
    if status == "running" and isinstance(progress, dict):
        parts: list[str] = []
        idx, total = progress.get("index"), progress.get("total_fonts")
        if total:
            parts.append(f"[{idx}/{total}]")
        if progress.get("font_id"):
            parts.append(str(progress["font_id"]))
        if progress.get("phase"):
            parts.append(str(progress["phase"]))
        if progress.get("filename"):
            parts.append(str(progress["filename"]))
        if progress.get("percent") is not None:
            parts.append(f"{progress['percent']}%")
        if parts:
            out.append(f"    progress: {' '.join(parts)}")
    if status in {"failed", "crashed"}:
        if job.get("last_phase"):
            out.append(f"    last_phase: {job.get('last_phase')}")
        if job.get("error_summary"):
            out.append(f"    error: {job.get('error_summary')}")
        if job.get("log_path"):
            out.append(f"    log: {job.get('log_path')}")
    if job.get("log_tail"):
        out.append(f"    tail: {str(job.get('log_tail')).strip().splitlines()[-1]}")
    return out


def _format_status(data: dict[str, Any]) -> str:
    lines: list[str] = []
    if "job" in data:
        job = data.get("job")
        if job is None:
            return data.get("message") or "no running jobs"
        lines.append("Job:")
        lines.extend(_format_job_block(job))
        return "\n".join(lines)
    jobs = data.get("jobs") or []
    lines.append(f"Jobs ({len(jobs)}):")
    if jobs:
        for job in jobs:
            lines.extend(_format_job_block(job))
    else:
        lines.append("  (none)")
    workspaces = data.get("workspaces") or []
    if workspaces:
        lines.append(f"Workspaces ({len(workspaces)}):")
        for ws in workspaces:
            stale = ws.get("stale") or []
            stale_str = f"  stale={','.join(stale)}" if stale else ""
            lines.append(
                f"  {ws.get('video') or Path(ws.get('workspace', '')).name}  stage={ws.get('latest_stage') or '-'}{stale_str}"
            )
    return "\n".join(lines)


def _format_ws_brief(entry: dict[str, Any]) -> list[str]:
    video = (entry.get("video") or {}).get("name") or entry.get("run_name") or entry.get("workspace")
    frozen = " [FROZEN]" if entry.get("frozen") else ""
    out = [
        f"{video}{frozen}  stage={entry.get('latest_stage') or '-'}  rev={entry.get('revision')}  segments={entry.get('segments', 0)}"
    ]
    stages = entry.get("stages") or {}
    stage_parts = []
    for name, info in stages.items():
        if info.get("exists"):
            mark = f"{name}(stale)" if info.get("stale") else name
            stage_parts.append(mark)
    if stage_parts:
        out.append(f"  stages: {' -> '.join(stage_parts)}")
    next_hints = entry.get("next") or []
    if next_hints:
        out.append("  next:")
        for hint in next_hints:
            out.append(f"    - {hint}")
    return out


def _format_resume_brief(data: dict[str, Any]) -> str:
    if "runs" in data and isinstance(data["runs"], list):
        lines: list[str] = []
        for entry in data["runs"]:
            lines.extend(_format_ws_brief(entry))
        return "\n".join(lines) or "(no workspaces)"
    return "\n".join(_format_ws_brief(data))


def _format_lint(data: dict[str, Any]) -> str:
    counts = data.get("counts") or {}
    status = _ok_badge(bool(data.get("ok")), "PASS", "FAIL")
    header = (
        f"Lint {status}  stage={data.get('stage')} rev={data.get('revision')}  "
        f"errors={counts.get('error', 0)} warnings={counts.get('warning', 0)} info={counts.get('info', 0)}"
    )
    lines = [header]
    for issue in data.get("issues") or []:
        sev = str(issue.get("severity") or "info").upper()
        if sev == "ERROR":
            badge = _c(f"[{sev}]", "31")
        elif sev == "WARNING":
            badge = _c(f"[{sev}]", "33")
        else:
            badge = f"[{sev}]"
        seg = f" {issue['seg_id']}" if issue.get("seg_id") else ""
        lines.append(f"  {badge}{seg} {issue.get('code')}: {issue.get('message')}")
    return "\n".join(lines)


def _format_install_skill(data: dict[str, Any]) -> str:
    if data.get("detect_only"):
        detected = data.get("detected") or []
        lines = [
            f"Skill detect (v{data.get('version')})  default={data.get('default_dest')}",
            f"Detected ({len(detected)} of {data.get('candidate_count', len(detected))} candidates):",
        ]
        for t in detected:
            flags = []
            if t.get("already_installed"):
                flags.append("installed")
            if t.get("parent_exists"):
                flags.append("skills_dir")
            elif t.get("root_exists"):
                flags.append("root")
            lines.append(f"  {t.get('id'):<18} [{t.get('scope')}]  {t.get('dest')}  ({', '.join(flags)})")
        if not detected:
            lines.append("  (none detected)")
        if data.get("hint"):
            lines.append(f"Hint: {data['hint']}")
        return "\n".join(lines)
    if data.get("update"):
        mode = "dry-run" if data.get("dry_run") else "updated"
        lines = [
            (
                f"Skill update ({mode}, v{data.get('version')}): "
                f"changed={data.get('updated_count', 0)} "
                f"(content={data.get('content_updated_count', 0)}, version_bumped={data.get('version_bumped_count', 0)})"
            )
        ]
        for t in data.get("targets") or []:
            tag = "CHANGED" if t.get("changed") else "UP-TO-DATE"
            prev = t.get("previous_version") or "legacy"
            lines.append(
                f"  [{tag}] {t.get('dest')}  ({prev} -> {t.get('version')})  "
                f"+{len(t.get('added') or [])} ~{len(t.get('updated') or [])} -{len(t.get('removed') or [])}"
            )
        return "\n".join(lines)
    if "installed_count" in data and "targets" in data:
        lines = [f"Installed subhue skill v{data.get('version')} to {data.get('installed_count')} target(s):"]
        for t in data.get("targets") or []:
            lines.append(f"  {t.get('dest')} ({len(t.get('files') or [])} files)")
        return "\n".join(lines)
    files = data.get("files") or []
    return f"Installed subhue skill v{data.get('version')} -> {data.get('dest')} ({len(files)} files)"


def _format_fonts(data: dict[str, Any]) -> str:
    if "installed" in data and "manual_only" in data and "dry_run" not in data:
        lines = [
            (
                f"Fonts pull -> {data.get('dest_dir')} "
                f"(installed={len(data.get('installed') or [])}, "
                f"skipped={len(data.get('skipped') or [])}, "
                f"failed={len(data.get('failed') or [])}, "
                f"manual={len(data.get('manual_only') or [])})"
            )
        ]
        for item in data.get("installed") or []:
            sys_note = " [+system]" if item.get("installed_to_system") else ""
            ver_note = f" @{item['version']}" if item.get("version") else ""
            rep_note = " [updated]" if item.get("replaced") else ""
            lines.append(f"  + {item['id']}{ver_note} ({item.get('file_count', 0)} files){rep_note}{sys_note}")
        for item in data.get("skipped") or []:
            sys_note = " [+system]" if item.get("installed_to_system") else ""
            lines.append(f"  = {item['id']} (cached){sys_note}")
        for item in data.get("failed") or []:
            lines.append(f"  ! {item['id']}: {item.get('message')}")
        for item in data.get("manual_only") or []:
            lines.append(f"  ~ {item['id']} (manual): {item.get('homepage_url') or ''}")
        if data.get("system_install_available"):
            lines.append(f"  tip: run `subhue fonts install-system` to copy into {data.get('system_font_dir')}")
        return "\n".join(lines)
    if data.get("dry_run") and "direct" in data and "manual_only" in data:
        lines = [
            (
                f"Fonts pull dry-run -> {data.get('dest_dir')} "
                f"(direct={len(data.get('direct') or [])}, ~{data.get('estimated_mb', 0)} MB, "
                f"manual={len(data.get('manual_only') or [])}, "
                f"install_system={bool(data.get('install_system'))}, force={bool(data.get('force'))})"
            )
        ]
        for item in data.get("direct") or []:
            lines.append(f"  - {item['id']:<24} ~{item.get('estimated_mb', 0):>5} MB  {item.get('license')}")
        for item in data.get("manual_only") or []:
            lines.append(f"  ~ {item['id']:<24} manual     {item.get('homepage_url') or ''}")
        return "\n".join(lines)
    if "counts" in data and "managed_dir" in data and "fonts" in data:
        counts = data.get("counts") or {}
        lines = [
            (
                f"Fonts status: managed={counts.get('managed', 0)}, "
                f"system={counts.get('system_installed', 0)}, "
                f"available={counts.get('available', 0)}/{counts.get('total', 0)}"
            ),
            f"  managed_dir: {data.get('managed_dir')}",
            f"  system_dir:  {data.get('system_font_dir')}",
        ]
        for item in data.get("fonts") or []:
            if item.get("managed") or item.get("system_installed") or item.get("available"):
                flags = []
                if item.get("managed"):
                    flags.append("managed")
                if item.get("system_installed"):
                    flags.append("system")
                if item.get("available") and not flags:
                    flags.append("available")
                lines.append(f"  {_ok_badge(True, 'OK', 'NO')} {item['id']:<24} ({', '.join(flags)})")
        return "\n".join(lines)
    if "fonts" in data and "packs" in data and "count" in data:
        lines = [
            f"Catalog fonts: {data.get('count', 0)} (packs: {', '.join(sorted((data.get('packs') or {}).keys()))}, all-direct)"
        ]
        for item in data.get("fonts") or []:
            mode = "direct" if item.get("source_mode") == "direct" else "manual"
            mb = f"~{item.get('estimated_mb', 0)}MB" if mode == "direct" else "-"
            lines.append(
                f"  [{item.get('lang')}/{item.get('category'):<7}] {item['id']:<24} {mode:<6} {mb:<8} {item.get('license')}"
            )
        return "\n".join(lines)
    if "removed" in data and "not_found" in data:
        lines = [f"Fonts removed: {len(data.get('removed') or [])}"]
        for item in data.get("removed") or []:
            lines.append(
                f"  - {item['id']} (managed_dir={item.get('removed_managed_dir')}, "
                f"sys_files={len(item.get('removed_files') or [])})"
            )
        for nf in data.get("not_found") or []:
            lines.append(f"  ? {nf} (not managed)")
        return "\n".join(lines)
    if "installed" in data and "system_dir" in data and "missing_managed" in data:
        lines = [f"Installed to system font dir ({data.get('system_dir')}): {len(data.get('installed') or [])}"]
        for item in data.get("installed") or []:
            lines.append(f"  + {item['id']} ({len(item.get('files') or [])} files)")
        return "\n".join(lines)
    return json.dumps(data, ensure_ascii=False, indent=2)


def _fmt_bytes(num: float) -> str:
    val = float(max(0, num))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if val < 1024.0 or unit == "TB":
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{int(val)} B"


def _format_models_catalog(data: dict[str, Any]) -> str:
    tier = data.get("tier") or "cloud"
    provider = data.get("provider")
    scope = f"tier={tier}, provider={provider}" if provider else f"tier={tier}"
    lines = [f"Models catalog ({scope}): {data.get('count', 0)} model(s)"]
    for item in data.get("models") or []:
        prov = item.get("provider") or "?"
        model_id = item.get("model") or "?"
        status = item.get("status") or "active"
        cost = item.get("cost_tier") or "?"
        caps: list[str] = []
        if "video" in (item.get("modalities") or []):
            caps.append("video")
        if item.get("word_timestamps"):
            caps.append("word_ts")
        if item.get("diarization"):
            max_d = item.get("max_diarization_minutes")
            caps.append(f"diarize<={max_d}m" if max_d else "diarize")
        kt = item.get("keyterms_limit") or 0
        if kt:
            caps.append(f"keyterms<={kt}")
        cap_desc = f"  [{', '.join(caps)}]" if caps else ""
        replaced = f" -> {item['replaced_by']}" if item.get("replaced_by") else ""
        pricing = item.get("pricing_ref") if isinstance(item.get("pricing_ref"), dict) else None
        p_note = ""
        if pricing and pricing.get("as_of"):
            stale = " stale" if pricing.get("pricing_stale") else ""
            p_note = f" (pricing as_of={pricing['as_of']}{stale})"
        best = f" — {item['best_for']}" if item.get("best_for") else ""
        lines.append(f"  {prov}/{model_id} [{status}, {cost}]{replaced}{cap_desc}{p_note}{best}")
    return "\n".join(lines)


def _format_cleanup(data: dict[str, Any]) -> str:
    is_dry = bool(data.get("dry_run"))
    mode = "DRY-RUN" if is_dry else "CLEANED"
    size_key = "would_free_bytes" if is_dry else "freed_bytes"
    size_label = "would_free" if is_dry else "freed"
    lines = [
        f"cleanup [{data.get('level', 'scratch')}] ({mode}): {data.get('workspace')}",
        f"  {size_label}: {_fmt_bytes(data.get(size_key, 0))} | remaining: {_fmt_bytes(data.get('remaining_bytes', 0))}",
    ]
    items = data.get("targets") if is_dry else data.get("removed")
    if items:
        lines.append(f"  entries: {len(items)}")
    caps = data.get("preserved_capabilities") or []
    if caps:
        lines.append(f"  preserved: {', '.join(caps)}")
    remote = data.get("remote_removed") or []
    if remote:
        lines.append(f"  remote: {len(remote)} entry(s)")
    return "\n".join(lines)


def _format_gc(data: dict[str, Any]) -> str:
    is_dry = bool(data.get("dry_run"))
    mode = "DRY-RUN" if is_dry else "GC"
    size_key = "would_free_bytes" if is_dry else "freed_bytes"
    size_label = "would_free" if is_dry else "freed"
    policy = data.get("policy") or {}
    lines = [
        f"gc ({mode}): {data.get('runs_dir')} ({data.get('runs_scanned', 0)} run(s))",
        f"  policy: media_ttl={policy.get('media_ttl_days')}d, stems_ttl={policy.get('stems_ttl_days')}d, max_cache={policy.get('max_cache_gb')} GB",
        (
            f"  {size_label}: {_fmt_bytes(data.get(size_key, 0))}"
            f" | remaining_cache: {_fmt_bytes(data.get('remaining_cache_bytes', 0))}"
            f" | remaining_total: {_fmt_bytes(data.get('remaining_total_bytes', 0))}"
        ),
    ]
    by_tier = data.get("by_tier") or {}
    for tier, info in by_tier.items():
        lines.append(f"  - {tier}: {info.get('count', 0)} item(s), {_fmt_bytes(info.get('bytes', 0))}")
    skipped = data.get("skipped_active") or []
    if skipped:
        lines.append(f"  skipped_active: {len(skipped)}")
    return "\n".join(lines)


def format_payload(payload: Any, fmt: str | None = None, *, command: str | None = None) -> str:
    from ..core.sanitize import redact_obj

    safe = redact_obj(payload)
    mode = fmt or _current_format
    if mode == "json":
        return json.dumps(safe, ensure_ascii=False)
    if mode == "pretty":
        return json.dumps(safe, ensure_ascii=False, indent=2)
    if not isinstance(safe, dict):
        return json.dumps(safe, ensure_ascii=False, indent=2)
    if safe.get("ok") is False and isinstance(safe.get("error"), dict):
        return _format_error(safe)
    if "version" in safe and "schema_version" in safe and "ffmpeg" not in safe:
        return f"subhue {safe['version']} (schema {safe['schema_version']})"
    if "ffmpeg" in safe and "envs" in safe:
        return _format_doctor(safe)
    if "profile" in safe and "provider" in safe and "data_policy" in safe and "gate_checks" in safe:
        return _format_plan(safe)
    if "env_root" in safe and "groups" in safe:
        return _format_env_status(safe)
    if "cache_dir" in safe and "models" in safe:
        return _format_models_status(safe)
    if "models" in safe and "tier" in safe and "count" in safe and "cache_dir" not in safe:
        return _format_models_catalog(safe)
    if "jobs" in safe or "job" in safe:
        return _format_status(safe)
    if ("stages" in safe and "next" in safe) or (
        "runs" in safe
        and isinstance(data_runs := safe.get("runs"), list)
        and (not data_runs or "stages" in data_runs[0])
    ):
        return _format_resume_brief(safe)
    if "counts" in safe and "issues" in safe:
        return _format_lint(safe)
    if "level" in safe and "would_free_bytes" in safe and "preserved_capabilities" in safe:
        return _format_cleanup(safe)
    if "runs_scanned" in safe and "policy" in safe and "by_tier" in safe:
        return _format_gc(safe)
    if (
        "system_font_dir" in safe
        or ("system_dir" in safe and "missing_managed" in safe)
        or ("removed" in safe and "not_found" in safe)
    ):
        return _format_fonts(safe)
    if (
        safe.get("detect_only")
        or safe.get("update")
        or ("installed_count" in safe and "targets" in safe)
        or ("dest" in safe and "files" in safe and "source" in safe)
    ):
        return _format_install_skill(safe)
    _ = command
    return json.dumps(safe, ensure_ascii=False, indent=2)


def emit_output(payload: Any) -> None:
    text = format_payload(payload, _current_format, command=_current_command)
    sys.stdout.write(text + "\n")
    sys.stdout.flush()
