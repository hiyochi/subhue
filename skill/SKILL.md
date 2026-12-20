---
name: subcli
description: Multi-engine ASR subtitle production and burn-in pipeline. Use when creating, aligning, translating, formatting, styling, previewing, burning, or muxing subtitles for video or audio with the `subcli` CLI.
---

# subcli — Subtitle Production Playbook

`subcli` renders deterministic media work in a Python CLI. You (the Agent) own semantic decisions:
speaker reconciliation, reference lyrics adjudication, strict 1:1 translation, fx_plan authoring,
and visual/telemetry acceptance. Never hand-write ASS color codes or `\clip` coordinates.

## Hard Rules

1. **Probe first, bind explicitly.** Start every task with `subcli doctor` and `subcli probe <video>`.
   Resuming an existing task? Run `subcli resume-brief` or `subcli resume-brief --for <video>`.
   Never guess GPU, libass/zscale, fonts, API keys, rotation/SAR, or `stale` state.
   In multi-video projects, pass `--for <video>` or `-w <workdir>` on every command.
2. **Four confirmation gates (plan before execute).**
   - Dependency gate: never run `pip`/`uv pip`/`conda`/`sudo` yourself. When exit code 10 reports
     `BINARY_MISSING`/`DEPENDENCY_MISSING`/`FONT_MISSING`, show size and offer managed async install
     vs the documented degrade option, then wait for the user's choice.
   - Transcription gate: before paid cloud calls, host-agent multimodal chunks, or long local inference,
     report a 4–5 line plan card (provider/profile, chunk count, estimated tokens/time). With no cloud key,
     propose `live_concert_agent` if the host agent has native multimodal input, otherwise route to
     `live_concert_local` (offline).
   - Burn gate: before full burn, report effective display resolution, fps, HDR/VFR/audio-only status,
     encoder and quality preset. For HDR, ask `--hdr-tonemap` vs `--preserve-hdr`. For complex fx,
     recommend a `--range` trial burn first, then full `--async`.
   - Host-agent multimodal guardrails (`host_agent`): pick `video`, `audio`, or `audio+keyframes` based
     on the host's supported attachments. Never write `01_raw.json` directly — every chunk draft must pass
     `subcli transcribe ingest` before `subcli transcribe assemble`. For long videos, prefer one stateless
     sub-agent per chunk to avoid context blowup; resume via `subcli resume-brief`.
   - Cloud or host policy block (exit 25): never bypass. Fill only blocked chunks locally with
     `subcli transcribe --fill-blocked-chunks` (cloud) or `subcli transcribe ingest --chunk N --local-fallback` (host_agent).
3. **Reference lyrics and freeze order.**
   When reference lyrics/script (plain or `[color=#HEX,...]`) are provided, never skip transcription.
   Follow: `transcribe` (merge local cross-chunk speakers in `proofread`) →
   `reconcile --propose` → Agent `view --with-ref` + `patch --mode reconcile_resolve` →
   `align` → `refine-timing` (freezes `seg_id`, no more merge/split) →
   sliding-window `view --compact` → `patch --mode translate_only` with `base_revision` →
   `format-layout` → `lint` → `export`/`preview-frame`/`burn`/`mux`.
   Never reorder translations across segments; never write lookahead translations early.
4. **Declarative styling and acceptance.**
   All color markup must preserve order and become a multi-stop gradient via `fx_plan.json`.
   Declare `display_mode`, layers, `safe_zones`, `render_mode` (`char` default, `clip` fixed steps),
   translation color mode. Never put `&HBBGGRR&` or `\clip` in `fx_plan.json`.
   Before delivery: `subcli lint --strict`, then `subcli preview-frame --contact-sheet 2x2`.
   Vision agents inspect the contact sheet; **text-only agents** check `telemetry_ok` /
   `overflow_lines` / `safe_zone_violation` / `min_margin_px` and hand the contact-sheet path to
   the user for a 1-second visual confirmation.
   Stale snapshots block `export`/`burn`/`mux` (exit 2). Fix by re-running stages, not by deleting state.
5. **Self-healing loop.**
   - Batch patch failed? `subcli rollback --to-rev N` (single-step lossless) and retry.
   - Async job hung? `subcli status --job ID` probes the PID; `subcli cancel ID` kills the process tree
     and cleans `.part` files; re-run with `--resume` where supported.
   - Missing fonts block burn by default; either install/add fonts or degrade to `char` gradient.
   - Aegisub round-trip: `export --editable` → edit → `import-sub --file x.ass`. Review
     `color_spans_dirty`, `stale`, `split_created`, `deleted_segments` in the report; re-align or
     re-color only affected `seg_id`s, then re-export baked effects.

## Canonical Workflow Commands

```text
subcli doctor
subcli probe ./song.mp4
subcli transcribe --for song.mp4 --profile auto          # gate: confirm cloud/long run first
# OR host-agent native multimodal (no API key needed):
subcli transcribe prepare --for song.mp4 --provider host_agent --modality video --max-chunk-mb 12
subcli transcribe ingest --for song.mp4 --chunk 0 --input draft_000.json
subcli transcribe assemble --for song.mp4
subcli reconcile --for song.mp4 --ref lyrics.txt --propose
subcli view --for song.mp4 --with-ref
# write patch.json, then:
subcli patch --for song.mp4 --file patch.json --mode reconcile_resolve  # (mode is inside patch.json)
subcli align --for song.mp4 --aligner auto
subcli refine-timing --for song.mp4
subcli view --for song.mp4 --compact --window 0:40
subcli patch --for song.mp4 --file tr_patch.json        # mode: translate_only
subcli format-layout --for song.mp4
subcli lint --for song.mp4 --strict
subcli export --for song.mp4 --format ass --fx-plan fx_plan.json
subcli preview-frame --for song.mp4 --fx-plan fx_plan.json --scale 720p --contact-sheet 2x2
subcli burn --for song.mp4 --fx-plan fx_plan.json --range 00:40-00:55   # trial
subcli burn --for song.mp4 --fx-plan fx_plan.json --quality high --async
subcli mux --for song.mp4 --fx-plan fx_plan.json
```

## Exit Codes

`0` ok · `2` usage/schema/optimistic-lock/stale · `10` dependency/ffmpeg/model/font missing ·
`20` network retryable · `25` policy/copyright blocked · `30` hardware/disk · `40` cloud budget cap.

Every command prints exactly one JSON object on `stdout`; logs go to `stderr`.

## References

- `references/ir-and-patch.md` — IR fields, grapheme rules, patch schema, rollback, stale ledger.
- `references/providers-and-profiles.md` — profiles, providers, chunking, Gemini policy handling.
- `references/translation-and-reconcile.md` — reconcile flags, 1:N/N:1 adoption, translation window rules.
- `references/fx-and-burn.md` — fx_plan schema, gradient rules, preview telemetry, burn/mux/HDR.
