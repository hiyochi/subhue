---
name: subhue
description: Orchestrate end-to-end subtitle production with the `subhue` CLI—probing media, routing cloud/host-agent/offline transcription, reconciling colored reference lyrics, track-grouped alignment, strict 1:1 translation, declarative ASS gradients, preview telemetry, burn-in, and lossless MKV muxing.
---

# subhue

`subhue` keeps deterministic media work inside Python (isolated workspaces, snapshot hashing, VAD/shot-cut chunking, forced alignment, Oklab color math, libass rendering, HDR10 PQ overlay, `.ttc` subset muxing). **You own semantic judgment**: route selection, cross-chunk speaker merging, lyrics/color adjudication, strict 1:1 translation, `fx_plan.json` design, and acceptance.

**Protocol**: Default output format is `auto` (`human` on interactive TTY, compact single-line JSON on pipes/non-TTY, logs on `stderr`). **Always pass `--json` (or set `SUBHUE_FORMAT=json`)** from an Agent so PTY hosts never switch to `human`, and check the exit code before proceeding.

## Prerequisites (If CLI Is Missing)

1. Ask before installing, then install the lightweight core CLI: `uv tool install subhue` (recommended), `pipx install subhue`, or `pip install subhue`. Never install `torch`, `demucs`, `faster-whisper`, or other heavy ML packages with `pip`/`uv pip`/`conda`/`sudo`.
2. For full setup guidance (FFmpeg, managed envs, models, fonts, privacy), follow `https://raw.githubusercontent.com/hiyochi/subhue/master/AGENT_INSTALL.md`.
3. Once installed, run `subhue doctor` to continue. Sync this Skill copy later with `subhue update-skill` (copies without a manifest are handled safely as `legacy_install`).

## Operating Contract

### 1. Probe First, Bind Explicitly
- New task: run `subhue doctor --brief`, then `subhue probe <video>` (drop `--brief` when inspecting full env/model lists).
- Resuming: run `subhue resume-brief` (or `--for <video>`).
- **Known complete lyrics (MV fast-path)**: distinguish `--ref` in `transcribe` (ASR hotword bias only; local `qwen3-asr` skips auto-extracted `--ref` terms to avoid intro/outro prompt echoes) from **lyrics-first alignment**: use `subhue align-lyrics --for <video> --ref <lyrics.txt> [--language ja] [--cross-aligner ctc] [--energy-report] [--detect-adlibs] [--scan-unmatched auto|qwen3-asr|faster-whisper]` to use lyrics as the sole text source, skip silent intro/outro, snap boundaries with RMS energy, flag zero-duration words / truncated tails / `> 300ms` cross-aligner drift, and optionally slice unmatched vocal energy regions (filtered by Silero VAD + keyterm-free ASR) into `unmatched_candidates.json` without mutating `04_aligned` (convert chosen candidates via `subhue inspect --unmatched-emit-patch add_unm.json --unmatched-ids unm_001,...`).
- **Standalone / custom `.ass` fast-path (no `.subwork` needed)**: run `subhue fonts check-ass <file.ass> [--brief] [--strict]` (catches silent libass/DirectWrite fallbacks to Arial and suggests legacy `nameID 1` + `Bold=0`), `subhue lint-ass <file.ass> [--audio <media>] [--energy-report] [--fix-floats] [--verbose-fonts]`, `subhue preview-ass --for <video> --ass <file.ass> --contact-sheet 2x2`, and `subhue render-ass --for <video> --ass <file.ass> [--dry-run] [--strict-fonts]`.
- Multi-video folder: pass `--for <video>` or `-w <workdir>` on **every** command. Never assume GPU, `libass`/`zscale`, fonts, API keys, rotation/SAR, HDR, or `stale` state.

### 2. Confirmation Gates & Policy Boundaries
- **Dependency gate (exit `10`)**: Never run `pip`, `uv pip`, `conda`, or `sudo`. Report package size, show the managed async install command plus degrade option, and wait for user choice.
- **Font install gate**: Check `subhue fonts status` (and `doctor`'s `fonts.music_note_ready`; skip recommending `starter` if ready). Run `subhue fonts pull --pack <pack> --dry-run` to show exact download size, then ask:
  1. Which pack/fonts to fetch (`starter` default, `rounded` / `lyric` / `variety`, or `complete` all-styles bundle — never `all-direct` unprompted).
  2. Whether to also register them in the current user's OS font dir (`--install-system`, no admin required; Aegisub may need a restart).
  - Never pass `--install-system` silently. If fonts are already downloaded locally without system registration, run `subhue fonts install-system` directly without re-running `pull`.
  - Pass `--json` (no `-H`); use `--async` for large packs (`complete` / `lyric` / `genjyuu-gothic` / `all-direct`) and poll `subhue status --job <id>`. On partial failure, retry only `failed` IDs and surface `manual_only` URLs / `system_conflicts`; use `--force` only when the user asks to refresh installed fonts (`GH_TOKEN`/`GITHUB_TOKEN` avoids GitHub API `403`).
- **Transcription gate**: Before paid cloud calls, host-agent chunks, or uncertain cloud uploads, run `subhue plan --for <video> --profile <profile> [--offline] [--no-host-audio] [--tier cloud|host_agent|local]` and show a 4–5 line plan card (profile, two-layer decision from `tier_options` + `candidate_options`, recommended backend + `selected_model` + `selection_reason`, `skipped_providers` / `recommendations`, `data_policy.recipient`, license notes like `CC BY-NC 4.0` for `MMS_FA`, chunk count, est. runtime/tokens, `display_mode`, delivery target, and proposed `--keyterms`) and wait. **Local/offline fast-path**: when execution is purely local/offline (no cloud upload, no cost) and the user has already specified the delivery goal, you may proceed directly after running `plan` and record the choice via `--decided-by agent --decision-reason "<short reason>"`.
  - **Two-layer ASR decision (Agent / human owns the choice)**:
    1. **Tier** (`cloud` | `host_agent` | `local`): inspect `plan.tier_options` (privacy, readiness, cost/protocol, and `host_agent`'s `capability_source`: `"assumed"` vs `"config"`/`"env"`/`"cli"`). **Verify real audio-track capability before selecting `host_agent`**: check whether your file-read, media, or attachment tools deliver **raw audio tracks** (not just images or frame-only video — e.g. audio/video read options, dedicated audio tools, or binary attachments), verify container support (`prepare` outputs `.m4a` for `audio`/`audio+keyframes`, `.mp4` for `video`) and per-call duration/size limits, and confirm any delegated sub-agent also has audio access (hosts often downgrade sub-agents to text-only). **Fail-safe rule**: because `host_agent_supports_audio` defaults to `true` (`capability_source: "assumed"`), pass `--no-host-audio` (or set `SUBHUE_HOST_AGENT_SUPPORTS_AUDIO=0`) whenever audio-track support is absent, image-only, or **uncertain**.
    2. **Provider / Model**: lead with **1 recommended default** (from `plan.recommendation`); surface at most **1–2 concise tradeoffs** from `plan.candidate_options[tier]` (including cloud `available_models`, e.g. `gemini-helium` multimodal vs `gemini-transcribe-1` audio-only ASR, or `qwen3-asr-0.6b` vs `1.7b`). Run `subhue models catalog --tier cloud|local|all --json` only when comparing full model capabilities or reference pricing (`as_of` / `url`). When executing, pass `--tier` / `--provider` / `--model` plus `--decided-by agent|human --decision-reason "<short reason>"` so `manifest.json` records who made the choice and why.
  - **Optional cloud API key upgrade**: When `data_policy.allow_cloud_upload` is `true`, not `--offline`, and `plan.recommendations` is non-empty, briefly mention the optional key upgrade in the gate card for complex videos (`GEMINI_API_KEY` for multimodal visual cues & speaker anchoring on `live_concert` / `anime` / `variety_drama` / `commentary` / `screencast` / `short_clip`) or live/singing (`MOSS_API_KEY` with explicit `--provider moss` + `align --aligner ctc`; beta explicit-only third-party endpoint `api.mosi.cn`). Never ask for plaintext keys, and omit cloud key prompts when `--offline` or `allow_cloud_upload = false`.
  - **Host-agent Token control**: When `plan` resolves to `host_agent`, show `host_agent_estimate` (`est_chunks`, `est_video_frames`, `keyframe_sheets`) and let the user pick `--modality audio` (lowest Token), `audio+keyframes` (medium), `video` (highest), or the hybrid path (free local ASR draft → `subhue review-clips --for <video> [--range MM:SS-MM:SS --modality audio+keyframes --fps 3]` spot-check). For **image-only / `--no-host-audio` hosts**, pair local/cloud ASR with `--modality keyframes` (`review-clips --range ... --modality keyframes --fps 3`). On <=60s videos, inspect `plan.short_video_guidance` for scene-specific `host_agent` vs `local` recommendations.
  - Scene profiles: `live_concert`, `studio_mv`, `variety_drama`, `anime`, `commentary`, `speech`, `screencast`, `short_clip`, `fast_draft` (plus `extends` / local aliases `podcast`, `live_concert_agent`, `live_concert_local`, `zh_meeting_local`, `ja_speech_local`). `--profile auto` resolves to `live_concert` / `live_concert_local` (enables Demucs); **for plain audio-only speech / podcasts, pass `--profile speech` (alias `podcast`); for YouTube essays / commentary / vlogs that benefit from visual cues, pass `--profile commentary` (`0.5 FPS`, no Demucs)**; for mixed dialogue + OP/ED, use `anime`.
  - **Ambiguous video type**: Do not silently fall back to `--profile auto`—ask the user to pick a profile (and `display_mode`) in the gate card. Unknown profile names error with `UNKNOWN_PROFILE`.
  - **Offline / existing subtitles**: `--offline` fails with `NO_ELIGIBLE_PROVIDER` (exit `25`) if no local backend is eligible. `--skip-transcribe --ref` is only for pure studio sources (`studio_mv`), never live concerts with MC talk. If the user already has a subtitle file, initialize directly with `subhue import-sub --for <video> --file <sub.srt> --init`.
- **Display mode inference (`--display-mode`)**:
  - Same language as source → `original_only` (skip translation).
  - Target language only → translate, then `translated_only`.
  - Explicit bilingual → translate, then `bilingual`.
  - User only says "make subtitles": if source matches user's language, default to `original_only`; if different, **ask explicitly** in the gate card.
- **Delivery target (`export` | `mux` | `burn`)**:
  - User only says "make subtitles" (no format specified): **ask explicitly** in the gate card — `mux` (lossless soft-sub MKV with styled `.ass` + subset fonts, recommended default), `export` (standalone styled `.ass`), or `burn` (hard-subbed video). Treat `.ass` as the default subtitle format throughout the workflow; do **not** propose `.srt`/`.vtt` unless the user explicitly asks for plain-text subtitles (e.g. YouTube/platform upload, since SRT/VTT strip all styles, fonts, colors, and positioning). Never run both `burn` and `mux` unprompted. In unattended mode, follow `burn.output_action` (default `"mux"`).
- **Hotwords (`--keyterms`)**: Include only **high-risk, likely-misheard proper nouns** (unusual spellings, stylized names, brand/game/song titles, CJK/English mixes, or near-homophone acronyms — max 20; omit common/everyday words, since excess terms add decoding bias). Leave empty when nothing looks error-prone. Only brainstorm candidates or run web lookup when the topic is narrowly identified **and** the content is clearly public (released works, public URL/platform ID, or explicit user confirmation; default to non-public when unsure, and never look up private/internal/offline media). Search only public entity names/titles—never paths or transcript lines—and disclose all proposed terms in the gate card since cloud backends upload them.
- **Qwen3-ASR & offline routing** (when user leaves backend open; details in `references/providers-and-profiles.md`):
  - Choose `qwen3-asr-0.6b` (speed-first default, best for drafts) vs `qwen3-asr-1.7b` (recommended for noisy/long/multilingual singing and >=5 min or proper-noun-dense English speech/commentary) and state it in the plan card (inspect `plan`'s `model_guidance` including `qwen_1_7b_cached` and `needs_resegment`).
  - Pure Japanese dialogue/anime: `haas-ja` (or `kanaria` on CPU-only) + `align --aligner cohere` / `qwen3`.
  - Multilingual speech / commercial alignment: `cohere-asr` / `align --aligner cohere` (Apache-2.0) or `moss-local`.
  - Overlapping speakers: `--diarize-model nemotron-3-diarization`.
  - Live singing / MV: `qwen3-asr` / `moss` + `demucs` (or `audio-separator --vocal-sep-model bs-roformer`) + `align --aligner ctc` (note: default `MMS_FA` weights are `CC-BY-NC 4.0`; use `cohere`/`qwen3` for commercial use; `sofa` is experimental/unconfigured by default and requires checking model weight license).
- **Burn gate**: Before full-length burn, report effective display resolution, fps, HDR/VFR/audio-only status, encoder (`--codec auto` prefers HEVC with `hvc1` tag for HEVC/AV1/1440p+ sources; calibrated per-encoder quality offsets + automatic VBR `-maxrate`/`-bufsize` capping prevent bloat; MP4 incompatible audio transcodes to AAC 192k/256k), and quality preset. Run `subhue burn --dry-run` to inspect estimated bitrate/size and bloat warnings (`source_ratio >= 1.8x`). For HDR, ask explicitly: `--hdr-tonemap` vs `--preserve-hdr`. Run a `--range` trial burn before full `--async` on complex gradients.
- **Policy block (exit `25`)**: Never retry blocked content on the cloud or bypass filters. Backfill only the blocked chunk locally (`--fill-blocked-chunks` for Gemini, `ingest --chunk N --local-fallback` for `host_agent`) unless `policies.allow_policy_local_fallback = false`.
- **Unattended / non-interactive mode**: Activated only when the user explicitly requests unattended/batch execution, `SUBHUE_NON_INTERACTIVE=1` is set, or `policies.interaction_mode = "unattended"` in `config.toml`.
  - Run `subhue plan --for <video> --profile <profile> --check` first (or `subhue batch --manifest jobs.json --check-only` for queues): if any policy gate is blocked (exit `25`, `UNATTENDED_GATE_BLOCKED`), stop and report the exact `config_key` / `fix` entries rather than hanging for input.
  - Never wait at confirmation cards; follow `config.toml` pre-authorizations (`allow_cloud_upload`, `allow_keyterms_upload`, `allow_policy_local_fallback`, `allow_noncommercial_models`, `allow_incomplete_delivery`, `allow_overwrite`, `auto_install_policy`, `defaults.profile_fallback`, `defaults.display_mode`, `defaults.translation_language`, `defaults.style_preset`, `fonts.default_pack`, `fonts.install_system`, `burn.hdr_mode`, `burn.output_action`). In unattended mode, `auto_install_policy = "ask"` degrades to `"never"`, and `confirm_*_over_minutes` thresholds become hard blockers.
  - Replace manual visual sign-off with strict telemetry gating: require `subhue lint --strict`, `preview-frame` `telemetry_ok: true`, and `subhue verify --strict` (all auto-load `<workspace>/fx_plan.json` when present). If telemetry fails, fall back once to a conservative style (disable glow/karaoke/gradients) and re-check; if it still fails, stop at `needs_review` instead of full-length burn. Surface all `auto_decisions` and `needs_user_review` items in the final report.

### 3. Never Touch `.subwork/` or Auto-Purge Caches
- In `host_agent` mode, **probe `chunk 0` first**: if reading audio fails, returns frame-only output, or rejects the container/length, stop immediately and re-route with `--no-host-audio` to local/cloud ASR instead of processing remaining chunks. Always run `subhue transcribe ingest` before `assemble`.
- Never hand-edit snapshots, manifests, or patch logs inside `.subwork/` (`<run_dir>/fx_plan.json` is the one user/agent-editable per-video style config). Always pass `base_revision` from `view` inside `patch.json` (`mode` belongs inside `patch.json`, not as a CLI flag).
- **Completion ≠ Cleanup**: never delete `.subwork/` or run `subhue cleanup --level media|stems|all` silently after delivery. After `verify`, report the workspace path and `storage` breakdown; only run default `subhue cleanup --level scratch [--include-remote]` unprompted (cleans `burn_stage*`, `*.part`, and tracked remote Gemini files while preserving IR, `patches/`, `chunks/meta/` JSON caches, and `stems/`). Add `--include-previews` only when asked to remove `<video>.preview.*.mp4/mkv` trial-burn outputs. Before freeing `media` / `stems` / `all`, run `--dry-run`, show `would_free_bytes` and `preserved_capabilities`, and wait for user confirmation. Use `subhue gc --dry-run` for cross-run TTL/LRU reclamation.

### 4. Lyrics, Speaker Separation & Freeze Sequence
- Reference lyrics **never** skip transcription (MC talk and ad-libs live only in audio).
- **Quick status & plan**: use `subhue plan --for <video> --brief` and `subhue doctor --brief` for compact decision summaries.
- **Reference lyrics & energy QA**: `lint --energy-qa [--energy-report]` and `verify --energy-qa [--energy-report]` check `START_IN_SILENCE`, `TAIL_TRUNCATED`, and `ZERO_DURATION_WORD` against the cached vocal/audio WAV.
- **Standard order**: `transcribe` (pass `--prefetch-shots` to run CPU shot-cut detection in parallel with GPU ASR; follow structured `next_action`, which routes align/resegment before freeze) → merge `cN_spk_M` via `proofread` patch → `reconcile --propose` → `view --with-ref` + `patch` (`reconcile_resolve`) → `align` (pass `--resegment` for chunk-level or short single-utterance speech ASR, or run `resegment` afterward; automatically reuses matching `analysis_16k*.wav`) → optional `resegment --strategy auto --style commentary` (language-agnostic global DP fusing cached `punct-multilingual-small`/`base` 88-lang ONNX probabilities, 70 ms acoustic energy-valley + voiced pitch-reset prosody with SNR/BGM attenuation, and density-scaled cached shot cuts; auto-scores across contiguous segments) / `--strategy agent --prepare / --apply boundaries.json` (emits ready-to-apply `suggested_groups` + `boundary_warnings` so you do not hand-write DP scripts; supports global word index `g` and `--dry-run` preview even while frozen) or `proofread` patch (`split_before_word` preserves aligned word timestamps) → `refine-timing` (pass `--preserve-cues` / `--no-resplit` to lock hand-crafted boundaries; defaults to `--shots-fps 10` with cross-run `.subwork/cache/shots/` caching; supports `--pause-ms` and `--async`; records `split_lineage`) → windowed `view --compact` + `patch` (`translate_only`) or batch `subhue translate export/import` (TSV/JSONL, no `base_revision` needed) → `suggest-fx` (writes `.subwork/runs/<run>/fx_plan.json` by default; pass `--avoid-bottom <px>` only for confirmed native/hardcoded bottom subtitles) → `format-layout` (optional `--cps-relief [--cps-relief-max-ms 1200]` extends cue `end_ms` into trailing silence to relieve rendered `HIGH_CPS`) → `lint --strict` (translation CPS uses render-cleaned text and reports `raw_chars`/`rendered_chars`/`max_chars`; flags `KEYTERMS_ECHO` tail keyword lists — remove with `subhue drop-keyterm-echoes --dry-run` then without `--dry-run`; also reports `CROSS_CUE_BRACKET_SPLIT` / `DANGLING_PERIOD`; waive verified false positives with `subhue waive --seg <id> --code <code> --reason "<text>"`) → `preview-frame` (optional `--sample-strategy bright` picks high-luminance bottom-band frames) → chosen delivery (`export` | `mux` | `burn`) → `verify` (and `subhue stats --for <video> --diagnose --json` or `stats --all` for timing/RTF/cache/bottleneck diagnostics).
  - Never reorder, merge, or spoil translations across segments. **To fix a source mishearing or remove ASR repetition loops/keyterm echoes after `refine-timing` freezes the run**, submit `set_text` (may include inline `translation` / `lang` / `translation_color_spans`) or `delete_segment` (`seg_id` / `seg_ids`, allowed while frozen without renumbering remaining segment IDs) in `"mode": "proofread"`; `set_text` splits glued Unicode dashes (`—`/`–`), syncs `words` across exact/punctuation/hyphenation changes, and uses word-level diff remapping (reusing unchanged timestamps as `interpolated`) before falling back to `words_dirty` / `alignment_status: "stale"` (reported in `dirty_segments`). **Never run non-scoped `align` after `proofread`/resegmentation/translation** (it is blocked with `ALIGN_WOULD_OVERWRITE`); use the full `next_action` command `subhue align --for <video> --scoped --only-stale --stage <active_stage> [--aligner <name>]` (or pass `--realign-stale` directly to `subhue patch` in `proofread` mode to run scoped re-alignment in-process; for multi-command agent loops, `subhue serve` runs a persistent NDJSON stdin/stdout session reusing imports and warm worker subprocesses; scoped `align` defaults to the latest fresh active stage and writes in place without invalidating downstream; upstream edits require `--allow-invalidate-downstream`). Use `subhue patch --rebase` only for non-overlapping translation/layout ops when `base_revision` lags. To compare a second ASR provider without overwriting `01_raw`, use `subhue transcribe --for <video> --compare <provider>` (then inspect side-by-side timeline candidates with `subhue view --with-compare`; re-running `transcribe` on an existing `01_raw` requires `--overwrite` or `--run-name <name>`). **Never put two different speakers on one line**: split into separate segments first; for simultaneous speech, use `track: 0` (bottom) and `track: 1` (top `\an8`); `/` is last resort only.
- Use `subhue shift --offset-ms <N> [--section MM:SS-MM:SS]` for constant global/section delays instead of per-line `set_timing`. Always run `align --aligner ctc` after `moss` (no word timestamps).

### 5. Declarative FX & Dual-Mode Acceptance
- Never write `&HBBGGRR&`, `\clip`, `\1vc`/`\3vc`, or soft `\n` into IR or `fx_plan.json`. **Default style first — never hand-write `fx_plan.json` from scratch**: always start from `subhue suggest-fx --for <video>`, which writes `.subwork/runs/<run>/fx_plan.json` by default (preventing multi-video collisions in the project directory). Downstream commands (`format-layout`, `lint`, `preview-frame`, `export`, `mux`, `burn`, `verify`) automatically load `<run_dir>/fx_plan.json` when `--fx-plan` is omitted (precedence: explicit `--fx-plan` > `<run_dir>/fx_plan.json` > default `FxPlan()`; inspect `fx_plan_source` in JSON responses and `fx_plan` in `resume-brief`). Pass `--out <path>` (e.g. `{video_stem}.fx.json`) only when you intentionally want a copy outside the workspace. When the user has not explicitly asked for style changes, keep `suggest-fx`'s generated fonts, punctuation cleanup (`strip_trailing_punct`, `replace_inner_cjk_punct`), margins, `safe_zones`, `font_size`, and fades intact.
- **Strict HUD-avoidance & style-change gate**:
  - Do **not** shift subtitles upward (`margin_v` / `safe_zones.bottom` / `--avoid-bottom`) for speculative HUD overlap or transient health bars/UI; move them only when the user explicitly requests it or `preview-frame` confirms a hard text collision (e.g., native/hardcoded bottom subtitles).
  - Passing `lint --strict`, `preview-frame`, or `verify --strict` only confirms format and technical constraints — it does **not** authorize free aesthetic edits.
  - Whenever `FX_BASELINE_DRIFT` or `FX_ELEVATED_MARGIN` appears (or you edited any style field in `fx_plan.json`), justify each changed field in your final report with the matching user instruction or confirmed rendering defect; otherwise restore the `suggest-fx` default. After an intentional, verified calibration (e.g. margin tweak), record it with `subhue fx-plan accept-baseline --for <video> --reason "<reason>"` instead of saving a throwaway preset.
- Multi-color spans render via `libass`-native per-grapheme Oklab gradients (`.ass` files include UTF-8 BOM). Full schema & FX options (`accent_font`, `accent_bold`, `karaoke_style`, `char_transition`, `sparkle_fx`, `hook_shape`, `colored_outline_mode`, `title_card`, `calls`, `segment_roles`) live in `references/fx-and-burn.md`.
- **Preset & theme selection**: Run `subhue suggest-fx --for <video> [--preset <name>] [--title ... --subtitle ...] [--display-mode ...] [--profile ...] [--font-style ...] [--out path]`.
  - Built-in presets (13): `anime`, `landscape`, `portrait`, `square`, `rounded_soft`, `rounded_rose`, `lyric_cinema`, `variety_pop`, `neon_flash`, `live_concert_amber`, `live_concert_starry`, `live_concert_kfx`, `live_concert_multi`.
  - `suggest-fx` auto-selects language-aware fonts (weighted across all characters/durations so Latin commentary quoting brief kana stays `en`; favoring rounded `WenYuan Rounded SC` by default; `screencast` uses `sans`), scales sizes by resolution, boosts `original_only`, balances mixed scripts, and emits `review_items` (`mc_verify` / `long_cue` / `vocalization`). **Do NOT pass `--bilingual-order` unless the user explicitly specifies vertical stacking order** (keep `suggest-fx`'s preset default: `tr_top` for non-singing/Chinese-primary "中英双语", `orig_top` for concerts/MVs); pass `--match-bilingual` for `fontTools` optical balancing.
  - On anime OP/EDs, vision agents can run `subhue sample-region --for <video> --at MM:SS --box x1,y1,x2,y2` on full-res Staff-table frames for `lyric_color` / `lyric_outline_color` and include that timestamp in `preview-frame --times`.
- **Aesthetic defaults**: Keep `speech`/`mc` clean (no glow, no karaoke, no `focus`/`wipe`, no speaker colors unless requested); reserve selective FX/gradients/karaoke for `singing` (`chorus`/`hook`). Keep `karaoke: false` when word timings are unhealthy/missing, for fast mixed-language MVs, or after manual `set_timing` nudges.
- **QA & delivery safety**:
  - Don't blindly trust `aligned: N/N`—during proofreading, scan proper-noun enumerations and domain-incongruent terms (e.g., an unrelated title or name inside a series list), check vocal stems near chunk seams, and verify ambiguous MC/English hooks/calls/proper nouns or embedded foreign clips with `subhue review-clips --for <video> [--modality audio|audio+keyframes|keyframes] [--non-primary-script] [--codes proper_noun_check,LOW_CONFIDENCE] [--cross-check faster-whisper]` (use `--modality keyframes` on image-only hosts; exports compact flagged clips and word-level diffs via `subhue`'s managed workers instead of re-reading the full video or calling Whisper directly). Flag `overlapping_tracks: true` cues and recommend `--editable` Aegisub review when vocals overlap.
  - Run `subhue preview-frame --contact-sheet 2x2` before burning. Vision agents inspect the image (including top-to-bottom language stacking order vs user request); **text-only agents** require `telemetry_ok: true` (`overflow_lines: false`, `safe_zone_violation: false`, `missing_frames: 0`), confirm `bilingual_order` / `visual_order` matches user intent, and send the sheet path for user sign-off.
  - `translated_only` blocks missing translations (`INCOMPLETE_TRANSLATION`; `--allow-incomplete` for drafts only). Final standalone subtitle exports (`export --format ass|srt|vtt|all` without `--editable` or `--out`) always write `{video_stem}.{tag}.{ext}` in the project directory (same as `mux`/`burn`, and next to the source video when run from the video folder) using compact fansub suffixes—even for single-variant exports (`{video_stem}.ensc.ass`, `{video_stem}.jpsc.ass`, `{video_stem}.sc.ass`, `{video_stem}.tc.ass`, `{video_stem}.en.ass`, `{video_stem}.jp.ass`). **Always preserve the full `{video_stem}` including `[video_id]`** so `mpv`/`PotPlayer`/`VLC`/`Infuse` auto-load them. Only when the user explicitly targets Plex/Jellyfin/Emby scraping, pass `--out "{video_stem}.zh-CN.ass"` (ISO language codes). Working files (`preview/`, `review_clips/`, `json`/`jsonl`, and `--editable` round-trips) stay inside `.subwork/runs/<run>/` as `{video_stem}.{ext}`. Formal `burn` writes `{video_stem}.{tag}.{ext}`, trial `burn --range` writes `{video_stem}.preview.{rtag}.{tag}.{ext}`, and `mux` writes `{video_stem}.{tag}.mux.mkv`; `export`/`burn`/`mux` require `--overwrite` to replace existing deliverable outputs (`OUTPUT_EXISTS`).
  - Finish with `subhue verify --for <video> --file <artifact> --display-mode <mode> [--bilingual-order orig_top|tr_top] --strict` (CLI overrides do not trigger `FX_BASELINE_DRIFT`; `.ass` verification checks zero-duration and repeat-loop events; blocks `blocked`; add `--require-ready` to also fail on `needs_review`; `lint --strict` fails on errors including `ZERO_DURATION` or stale snapshots, add `--fail-on-warning` for warnings) and report `delivery_status` + `inspect` review items (`proofread_queue` consolidates `keyterms_suspects`, `keyterms_echoes`, `glossary_variant_hits`, and `LOW_CONFIDENCE` cues with neighboring context; supports `--emit-patch <out.json>` for draft `REPEAT_LOOP` cleanup). Use `subhue wait --job <id> --check` for async jobs.
  - Stale snapshots block `export`/`burn`/`mux`/`patch` (exit `2`, `STALE_SNAPSHOT`)—re-run affected stages rather than editing `manifest.json`. Moved source video: `subhue relink -w <workdir> --video <new_path>`.

## Standard Pipeline

```text
# 1. Inspect & plan
subhue doctor
subhue fonts status
subhue probe ./song.mp4
subhue plan --for song.mp4 --profile auto [--offline]

# (Alternative when user already has subtitles — no ASR needed)
# subhue import-sub --for song.mp4 --file existing.srt --init --language en

# 2a. Transcribe — cloud or offline (confirm gate first; --for auto-inits workspace)
subhue transcribe --for song.mp4 --profile auto [--prefetch-shots] [--keyterms "MyGO!!!!!,Ave Mujica"] [--ref lyrics.txt]
# 2b. Transcribe — host-agent native multimodal (no API key)
subhue transcribe prepare --for song.mp4 --provider host_agent --modality video --max-chunk-mb 12
subhue transcribe ingest  --for song.mp4 --chunk 0 --input draft_000.json
subhue transcribe assemble --for song.mp4

# 3. Reconcile reference lyrics (skip if no reference)
subhue reconcile --for song.mp4 --ref lyrics.txt --propose
subhue view      --for song.mp4 --with-ref
subhue patch     --for song.mp4 --file resolve_patch.json --dry-run
subhue patch     --for song.mp4 --file resolve_patch.json

# 4. Align & freeze structure (--center-channel for 5.1/7.1; --vocal-sep-engine demucs|audio-separator)
# optional boundary model (CPU ONNX, 88 langs, Apache-2.0): subhue models pull punct-multilingual-small [--async]  # optional: punct-multilingual-base
# optional warm NDJSON command session: subhue serve [--keepalive|--no-keepalive]
subhue align         --for song.mp4 --aligner auto [--resegment] [--auto-retry-anomalies]
# optional before freeze: subhue resegment --for song.mp4 [--style commentary] [--regroup] [--boundary-model <dir>|--no-boundary-model] [--use-prosody|--no-prosody] [--merge-short] [--from-aligned] [--dry-run] | subhue resegment --for song.mp4 --strategy agent --prepare [--only-long] | subhue unfreeze --for song.mp4
# optional parallel shot prefetch (if not passed to transcribe): subhue prefetch-shots --for song.mp4 [--fps 10] [--async]
subhue refine-timing --for song.mp4 [--preserve-cues] [--resplit] [--pause-ms 300] [--shots-fps 10] [--async]

# 5. Translate 1:1 in 30–50 segment windows (or batch TSV/JSONL via `translate export/import`)
subhue view  --for song.mp4 --compact --untranslated-only --limit 40 [--with-words]
subhue patch --for song.mp4 --file tr_patch.json [--rebase]
# subhue translate export --for song.mp4 -o tr.tsv [--lang zh-CN]
# subhue translate import --for song.mp4 --file tr.tsv [--auto-split-punct] [--ignore-source-mismatch]

# 6. FX suggestion, pixel-aware layout & strict lint (auto-uses <workspace>/fx_plan.json)
subhue suggest-fx    --for song.mp4 [--title "Song Title" --subtitle "Artist"] [--preset my_theme] [--bilingual-order orig_top|tr_top] [--avoid-bottom 100]
subhue format-layout --for song.mp4 [--cps-relief]
subhue style list
subhue style save    --name my_theme --from .subwork/runs/<run>/fx_plan.json --scope project|global
subhue lint          --for song.mp4 --strict
# waive verified false-positive warnings (e.g. natural pause or stutter):
# subhue waive --for song.mp4 --seg seg_0042 --code INTERNAL_WORD_GAP --reason "intentional pause"

# 7. Preview & deliver (run only the chosen target, not all three)
subhue preview-frame --for song.mp4 --scale 720p --contact-sheet 2x2 [--sample-strategy even|bright]
# 7a. Standalone subtitles or external renderer data contract (json/jsonl include words by default)
subhue export        --for song.mp4 --format ass [--out path] [--plain-name] [--allow-incomplete]
# subhue export      --for song.mp4 --format json|jsonl [--with-words/--no-with-words] [--compact-words] [--out path]
# 7b. Lossless soft-sub MKV (recommended default)
subhue mux           --for song.mp4 [--overwrite]
# 7c. Hard-subbed video (burn gate + dry-run estimate + trial range first)
subhue burn          --for song.mp4 --dry-run [--codec auto|h264|hevc|av1] [--quality high]
subhue burn          --for song.mp4 --range 00:40-00:55
subhue burn          --for song.mp4 --quality high --async
subhue wait          --check
# Verify the delivered artifact (and inspect workflow timing/RTF/VRAM/diagnostics with `subhue stats`)
subhue verify        --for song.mp4 --file <output> --strict
subhue stats         --for song.mp4 --diagnose --json
```

## Exit Code Recovery

| Code | Meaning | Next Action |
| --- | --- | --- |
| `0` | Success | Read JSON payload and proceed. |
| `2` | Bad args, schema/draft error, `REVISION_CONFLICT`, or `STALE_SNAPSHOT` | Fix reported field/index, re-run `view` for fresh `base_revision`, or re-run stale upstream stages. |
| `10` | Missing FFmpeg, isolated env, model weight, API key, or font | Trigger dependency gate (show install cmd + degrade option). |
| `20` | Transient network / rate-limit error | Retry later with `--resume` (respects `max_retries_per_chunk`). |
| `25` | `CHUNK_BLOCKED_BY_POLICY` / `CLOUD_UPLOAD_DISABLED` | Never bypass. Backfill blocked chunk locally (`--fill-blocked-chunks` or `ingest --local-fallback`). |
| `30` | Disk / VRAM / hardware constraint | Free disk (burn needs 1.2x source size) or drop to lighter profile/encoder. |
| `40` | Cloud token budget cap exceeded | Stop cloud calls; resume cached chunks or switch remaining work local. |

## Upgrading

1. Upgrade the CLI: `uv tool upgrade subhue` (recommended), `pipx upgrade subhue`, `pip install -U subhue`, or `git pull && uv sync`.
2. Sync installed Skill copies: `subhue update-skill` (add `--dry-run` to preview, or `--host <id>` / `--dest <path>`).
3. Run `subhue doctor` and confirm `version` matches and `skill.all_up_to_date` is `true`.

## References

- `references/providers-and-profiles.md` — 9 scene profiles, `--keyterms`, cloud/offline/host-agent protocols, 5.1 center channel, async jobs.
- `references/ir-and-patch.md` — Workspace layout, IR v1.0.0 invariants, patch modes, `unfreeze`/`shift`, rollback, stale ledger.
- `references/translation-and-reconcile.md` — Color markup, Smith-Waterman reconcile, 1:1 translation, dynamic `format-layout`, lint codes.
- `references/fx-and-burn.md` — `suggest-fx`, `fx_plan.json` schema (`accent_bold`, fonts, Oklab gradients), preview telemetry, HDR10 burn, `.ttc` mux, Aegisub round-trip.
- `templates/styles/` — `anime.json`, `landscape.json`, `portrait.json`, `square.json`, `rounded_soft.json`, `rounded_rose.json`, `lyric_cinema.json`, `variety_pop.json`, `neon_flash.json`, `live_concert_multi.json`, `live_concert_amber.json`, `live_concert_starry.json`, `live_concert_kfx.json`.
