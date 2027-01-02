---
name: subhue
description: Make, align, translate, style, lint, burn, or mux video subtitles (制作字幕/双语字幕/特效字幕/歌词对齐/压制/封装)—including MV/anime lyrics from a reference .txt, karaoke/gradients, styled .ass, and soft-sub MKV. Use whenever asked about subtitles for media files (.mp4, .mkv, .webm, .mov) or .ass files, even if subhue is not mentioned, instead of hand-writing raw ffmpeg/ASS scripts. Skip for plain video editing or transcoding without subtitles.
---

# subhue

`subhue` keeps deterministic media work inside Python (isolated workspaces, snapshot hashing, VAD/shot-cut chunking, forced alignment, Oklab color math, libass rendering, HDR10 PQ overlay, `.ttc` subset muxing). **You own semantic judgment**: route selection, cross-chunk speaker merging, lyrics/color adjudication, strict 1:1 translation, `fx_plan.json` design, and acceptance.

**Protocol**: Default output format is `auto` (`human` on interactive TTY, compact JSON on pipes/non-TTY, logs on `stderr`). **Always pass `--json` (or set `SUBHUE_FORMAT=json`)** from an Agent so PTY hosts never switch to `human`, and check the exit code before proceeding.

## Task Routing (Pick Entry Command First)

| Task | Entry Command | Reference |
| --- | --- | --- |
| Known complete lyrics (MV / studio source) | `subhue align-lyrics --for <video> --ref <lyrics.txt>` (lyrics are the sole text source; skips silent intro/outro; optional `--cross-aligner ctc --energy-report --detect-adlibs --scan-unmatched auto`) | `references/providers-and-profiles.md` |
| General video / live MC / anime / podcast / essay | `subhue doctor --brief` → `subhue probe <video>` → `subhue plan --for <video> --profile <profile>` | `references/providers-and-profiles.md` |
| Existing `.srt` / `.vtt` subtitle file | `subhue import-sub --for <video> --file <sub> --init` | `references/fx-and-burn.md` |
| Standalone / custom `.ass` (no `.subwork` needed) | `subhue fonts check-ass <f.ass>`, `lint-ass <f.ass>`, `preview-ass --for <video> --ass <f.ass> --contact-sheet 2x2`, `render-ass --for <video> --ass <f.ass>` | `references/fx-and-burn.md` |
| Resume existing workspace | `subhue resume-brief --for <video>` | `references/ir-and-patch.md` |

In multi-video folders, pass `--for <video>` or `-w <workdir>` on **every** command. Never assume GPU, `libass`/`zscale`, fonts, API keys, rotation/SAR, HDR, or `stale` state.

## Prerequisites (If CLI Is Missing)

1. Ask before installing, then install the core CLI: `uv tool install subhue` (recommended), `pipx install subhue`, or `pip install subhue`. Never install `torch`, `demucs`, `faster-whisper`, or other heavy ML packages via `pip`/`uv pip`/`conda`/`sudo`.
2. Full setup guide: `https://raw.githubusercontent.com/hiyochi/subhue/master/AGENT_INSTALL.md`.
3. Verify with `subhue doctor`, and sync skill copies later with `subhue update-skill`.

## Confirmation Gates & Policy Boundaries

- **Dependency gate (exit `10`)**: Never run `pip`, `uv pip`, `conda`, or `sudo`. Report size, show the managed async install command plus degrade option, and wait.
- **Font install gate**: Check `subhue fonts status` (skip `starter` if `music_note_ready: true`). Run `subhue fonts pull --pack <pack> --dry-run` first, then ask (1) which pack (`starter`, `rounded`, `lyric`, `variety`, `complete`; never `all-direct` unprompted) and (2) whether to pass `--install-system` (never silently). Use `--async` for large packs and `subhue fonts install-system` when already downloaded locally.
- **Transcription gate**: Before paid cloud calls, `host_agent` chunks, or uncertain uploads, run `subhue plan --for <video> --profile <profile> [--offline] [--no-host-audio] [--tier cloud|host_agent|local]` and show a 4–5 line plan card (profile, tier + provider/model + `selection_reason`, `data_policy.recipient`, license notes such as `CC BY-NC 4.0` for `MMS_FA`, chunks/est. time, `display_mode`, delivery target, proposed `--keyterms`) and wait. Purely local/offline runs with a clear delivery goal may proceed after `plan` with `--decided-by agent --decision-reason "<reason>"`.
  - **Audio capability fail-safe (`host_agent`)**: `host_agent_supports_audio` defaults to `"assumed"`. Pass `--no-host-audio` (or `SUBHUE_HOST_AGENT_SUPPORTS_AUDIO=0`) unless your tools deliver **raw audio tracks** (not frame-only images). Always probe `chunk 0` first; if audio fails, re-route immediately.
  - **Profiles** (`--profile`): `live_concert`, `studio_mv`, `variety_drama`, `anime`, `commentary`, `speech` (alias `podcast`), `screencast`, `short_clip`, `fast_draft`. Never silently use `auto` on ambiguous videos; for plain speech use `speech`, for visual essays/vlogs use `commentary`. Full routing & Qwen3/Cohere/MOSS/Gemini tradeoffs live in `references/providers-and-profiles.md`.
  - **Optional cloud keys**: Mention `GEMINI_API_KEY` / `MOSS_API_KEY` briefly only when `allow_cloud_upload` is `true`, not `--offline`, and `plan.recommendations` is non-empty. Never ask for plaintext keys.
  - **Reference lyrics**: For live concerts with MC talk, `--ref` in `transcribe` never skips transcription (use `reconcile`). Use `align-lyrics` only when complete official lyrics cover the vocal track (no MC talk).
- **Display mode (`--display-mode`)**: Same language → `original_only`; target only → `translated_only`; bilingual → `bilingual`. If unspecified and source differs from user's language, ask in the gate card.
- **Delivery target (`export` | `mux` | `burn`)**: If unspecified, ask in the gate card (`mux` lossless soft-sub MKV recommended default, `export` standalone `.ass`, or `burn` hard-subbed video). Treat `.ass` as default; only use `.srt`/`.vtt` when explicitly requested. Never run both `burn` and `mux` unprompted.
- **Hotwords (`--keyterms`)**: Max 20 high-risk proper nouns only (omit common words). Only look up public entity names when content is clearly public; disclose all terms in the gate card.
- **Burn gate**: Run `subhue burn --dry-run` before full-length burn and report resolution, fps, HDR/VFR status, encoder (`--codec auto`), quality preset, and estimated bitrate/size (`source_ratio >= 1.8x` warning). For HDR, ask explicitly: `--hdr-tonemap` vs `--preserve-hdr`. Run a `--range` trial burn before `--async` on complex FX.
- **Policy block (exit `25`)**: Never retry blocked content on cloud or bypass filters. Backfill blocked chunks locally (`--fill-blocked-chunks` or `ingest --local-fallback`) unless disabled by policy.
- **Unattended mode** (`SUBHUE_NON_INTERACTIVE=1` or `policies.interaction_mode = "unattended"`): Run `plan --check` (or `batch --check-only`) first; stop on `UNATTENDED_GATE_BLOCKED`. Follow `config.toml` pre-authorizations and require `lint --strict` + `preview-frame` `telemetry_ok: true` + `verify --strict` (fall back once to conservative style if telemetry fails). Details: `references/providers-and-profiles.md`.

## Core Safety Rules

- **Never hand-edit `.subwork/`** snapshots, manifests, or patch logs (`<run_dir>/fx_plan.json` is the only user/agent-editable per-video style config). Always pass `base_revision` from `view` inside `patch.json`.
- **Completion ≠ Cleanup**: Never delete `.subwork/` or run `cleanup --level media|stems|all` silently. Default `subhue cleanup --level scratch [--include-remote]` is safe unprompted; preview destructive levels with `--dry-run` and wait. Use `subhue gc --dry-run` for cross-run reclamation.
- **Never run non-scoped `align` after `proofread`/resegmentation/translation** (`ALIGN_WOULD_OVERWRITE`). After `set_text` / `delete_segment` in `proofread` mode, use `subhue align --for <video> --scoped --only-stale --stage <active_stage>` (or pass `--realign-stale` to `patch`). Use `--compare <provider>` to cross-check ASR without overwriting `01_raw`.
- **Never put two speakers on one line**: split into separate segments; use `track: 0` (bottom) and `track: 1` (top `\an8`) for simultaneous speech.
- **Never write raw `&HBBGGRR&`, `\clip`, `\1vc`/`\3vc`, or soft `\n`** into IR or `fx_plan.json`. Always start from `subhue suggest-fx --for <video>` (writes `.subwork/runs/<run>/fx_plan.json`, auto-loaded downstream). Do **not** pass `--bilingual-order` or shift `margin_v` / `--avoid-bottom` speculatively—only for explicit user instructions or confirmed text collisions in `preview-frame`. Justify any `FX_BASELINE_DRIFT` / `FX_ELEVATED_MARGIN` in your final report or record an intentional calibration with `subhue fx-plan accept-baseline --for <video> --reason "<reason>"`.
- **QA & output naming**: Don't trust `aligned: N/N` blindly—verify proper nouns, chunk seams, and `review-clips` flags. Vision agents inspect `preview-frame --contact-sheet 2x2`; text-only agents require `telemetry_ok: true` and send the sheet path for sign-off. Final standalone exports write `{video_stem}.{tag}.{ext}` (keep full `[video_id]` for player auto-load; use `--out "{video_stem}.zh-CN.ass"` only for Plex/Jellyfin/Emby). Require `--overwrite` to replace existing outputs. Finish with `subhue verify --strict` (add `--require-ready` to fail on `needs_review`).

## Standard Pipeline

```text
# 1. Inspect & plan
subhue doctor --brief
subhue fonts status
subhue probe ./song.mp4
subhue plan --for song.mp4 --profile auto [--offline]

# (Fast-path: complete official lyrics, no MC talk)
# subhue align-lyrics --for song.mp4 --ref lyrics.txt [--language ja] [--cross-aligner ctc] [--energy-report]

# (Fast-path: existing SRT/VTT)
# subhue import-sub --for song.mp4 --file existing.srt --init --language en

# 2a. Transcribe (cloud or offline; confirm gate first)
subhue transcribe --for song.mp4 --profile auto [--prefetch-shots] [--keyterms "MyGO!!!!!"] [--ref lyrics.txt]
# 2b. Transcribe (host_agent native multimodal)
subhue transcribe prepare --for song.mp4 --provider host_agent --modality video --max-chunk-mb 12
subhue transcribe ingest  --for song.mp4 --chunk 0 --input draft_000.json
subhue transcribe assemble --for song.mp4

# 3. Reconcile reference lyrics (skip if no reference)
subhue reconcile --for song.mp4 --ref lyrics.txt --propose
subhue view      --for song.mp4 --with-ref
subhue patch     --for song.mp4 --file resolve_patch.json --dry-run
subhue patch     --for song.mp4 --file resolve_patch.json

# 4. Align, optional resegment & freeze timing
subhue align         --for song.mp4 --aligner auto [--resegment] [--auto-retry-anomalies]
# optional: subhue resegment --for song.mp4 [--style commentary] [--strategy auto|agent] [--dry-run] | subhue unfreeze --for song.mp4
subhue refine-timing --for song.mp4 [--preserve-cues] [--pause-ms 300] [--shots-fps 10] [--async]

# 5. Translate 1:1 (windowed view/patch or batch TSV/JSONL)
subhue view  --for song.mp4 --compact --untranslated-only --limit 40
subhue patch --for song.mp4 --file tr_patch.json [--rebase]
# subhue translate export --for song.mp4 -o tr.tsv [--lang zh-CN]
# subhue translate import --for song.mp4 --file tr.tsv

# 6. FX plan, pixel-aware layout & strict lint
subhue suggest-fx    --for song.mp4 [--title "Title" --subtitle "Artist"] [--preset my_theme]
subhue format-layout --for song.mp4 [--cps-relief]
subhue lint          --for song.mp4 --strict
# helpers: subhue waive | subhue drop-keyterm-echoes | subhue style list|save | subhue inspect | subhue shift

# 7. Preview & deliver (run only the chosen target)
subhue preview-frame --for song.mp4 --scale 720p --contact-sheet 2x2 [--sample-strategy even|bright]
# 7a. Standalone subtitles / contract JSON: subhue export --for song.mp4 --format ass|srt|vtt|json|jsonl
# 7b. Lossless soft-sub MKV (default):      subhue mux --for song.mp4 [--overwrite]
# 7c. Hard-subbed video (burn gate first):  subhue burn --for song.mp4 --dry-run -> --range 00:40-00:55 -> --async
subhue verify --for song.mp4 --file <output> --strict
subhue stats  --for song.mp4 --diagnose --json
```

Extra utilities (see references): `subhue serve` (persistent NDJSON session), `subhue batch`, `subhue review-clips`, `subhue sample-region`, `subhue relink`, `subhue models catalog|pull`, `subhue env install`, `subhue status` / `subhue wait --check` / `subhue cancel`.

## Exit Code Recovery

| Code | Meaning | Next Action |
| --- | --- | --- |
| `0` | Success | Read JSON payload and proceed. |
| `2` | Bad args, schema error, `REVISION_CONFLICT`, or `STALE_SNAPSHOT` | Fix field/index, refresh `base_revision` via `view`, or re-run stale upstream stages. |
| `10` | Missing FFmpeg, env, model weight, API key, or font | Trigger dependency gate (install cmd + degrade option). |
| `20` | Transient network / rate-limit error | Retry with `--resume`. |
| `25` | `CHUNK_BLOCKED_BY_POLICY` / `CLOUD_UPLOAD_DISABLED` / gate blocked | Never bypass; backfill locally or report `config_key` / `fix`. |
| `30` | Disk / VRAM / hardware constraint | Free disk (burn needs 1.2x source) or use lighter profile/encoder. |
| `40` | Cloud token budget cap exceeded | Stop cloud calls; resume cached chunks or switch local. |

## Upgrading

1. Upgrade CLI: `uv tool upgrade subhue` (or `pipx upgrade subhue` / `pip install -U subhue` / `git pull && uv sync`).
2. Sync installed skill copies: `subhue update-skill` (preview with `--dry-run`, or target `--host <id>` / `--dest <path>`).
3. Verify via `subhue doctor --brief` (`skill_all_up_to_date: true`).

## References & Built-in Style Presets

- `references/providers-and-profiles.md` — 9 scene profiles, two-layer ASR/aligner routing, `align-lyrics`, `keyterms`, `host_agent`, managed envs/models, async jobs, unattended mode.
- `references/ir-and-patch.md` — Workspace layout, IR v1.0.0 invariants, patch modes (`proofread`/`reconcile_resolve`/`translate_only`), `unfreeze`/`shift`, rollback, stale ledger, `serve`.
- `references/translation-and-reconcile.md` — Color markup, Smith-Waterman reconcile, 1:1 translation, `resegment`, `format-layout`, lint codes, `waive`, `drop-keyterm-echoes`.
- `references/fx-and-burn.md` — `suggest-fx`, `fx_plan.json` schema, standalone `.ass` commands, preview telemetry, HDR10 burn, `.ttc` mux, Aegisub round-trip.
- `templates/styles/` (13 built-ins): `anime.json`, `landscape.json`, `portrait.json`, `square.json`, `rounded_soft.json`, `rounded_rose.json`, `lyric_cinema.json`, `variety_pop.json`, `neon_flash.json`, `live_concert_multi.json`, `live_concert_amber.json`, `live_concert_starry.json`, `live_concert_kfx.json`.
