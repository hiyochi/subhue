---
name: subhue
description: Orchestrate end-to-end subtitle production with the `subhue` CLI—probing media, routing cloud/host-agent/offline transcription, reconciling colored reference lyrics, track-grouped alignment, strict 1:1 translation, declarative ASS gradients, preview telemetry, burn-in, and lossless MKV muxing.
---

# subhue

`subhue` keeps deterministic media work inside Python (isolated workspaces, snapshot hashing, VAD/shot-cut chunking, forced alignment, Oklab color math, libass rendering, HDR10 PQ overlay, `.ttc` subset muxing). **You own semantic judgment**: route selection, cross-chunk speaker merging, lyrics/color adjudication, strict 1:1 translation, `fx_plan.json` design, and acceptance.

**Protocol**: Default output format is `auto` (`human` on interactive TTY, compact single-line JSON on pipes/non-TTY, logs on `stderr`). **Always pass `--json` (or set `SUBHUE_FORMAT=json`)** when invoking from an Agent so PTY hosts never switch output to `human`, and check the exit code before acting on the next step.

## Prerequisites (If CLI Is Missing)

If `subhue` is not on `PATH` (for example, the Skill was installed before the CLI):

1. Ask the user before installing, then install the lightweight core CLI: `uv tool install subhue` (recommended), or `pipx install subhue` / `pip install subhue`. Never install `torch`, `demucs`, `faster-whisper`, or other heavy ML packages with `pip`/`uv pip`/`conda`/`sudo`.
2. For full setup guidance (FFmpeg, managed envs, models, fonts, privacy), follow `https://raw.githubusercontent.com/hiyochi/subhue/master/AGENT_INSTALL.md`.
3. Once installed, run `subhue doctor` to continue. To sync this Skill copy later, run `subhue update-skill` (external copies without a manifest are treated safely as `legacy_install`).

## Operating Contract

1. **Probe first, bind explicitly.**
   - New task: run `subhue doctor`, then `subhue probe <video>`.
   - Resuming: run `subhue resume-brief` (or `--for <video>`).
   - Multi-video folder: pass `--for <video>` or `-w <workdir>` on **every** command. Never assume GPU, `libass`/`zscale`, fonts, API keys, rotation/SAR, HDR, or `stale` state.
2. **Stop at the confirmation gates (and policy boundary).**
   - **Dependency gate (exit 10)**: Never run `pip`, `uv pip`, `conda`, or `sudo`. Report the package size, present the managed async install command alongside the degrade option, and wait for user choice.
   - **Font install gate**: Before calling `subhue fonts pull`, check `subhue fonts status` (and `doctor`'s `fonts.music_note_ready`; skip recommending `starter` if already ready), run `--dry-run`, and ask the user: (1) which pack/fonts to fetch (`starter` ~97 MB default, `rounded` / `lyric` / `variety`, or `complete` ~258 MB all-styles bundle — never `all-direct` unprompted) and (2) whether to also install them into the current user's OS font directory (`--install-system`, no admin required, so Aegisub/VLC/editors can see them; note Aegisub may need a restart). Never pass `--install-system` silently; fonts always download to `~/.local/share/subhue/fonts/` first (`.ttf`/`.otf`/`.zip`/`.7z`). Keep default JSON output (no `-H`); use `--async` for large packs (e.g. `complete`/`lyric`/`genjyuu-gothic`/`all-direct`) and poll `subhue status --job <id>` (exposes live `progress`). On partial failure, retry only `failed` IDs and surface `manual_only` URLs and any `system_conflicts`; use `--force` only when the user explicitly asks to update installed fonts (supports `GH_TOKEN`/`GITHUB_TOKEN` on GitHub API `403`).
   - **Transcription gate**: Before paid cloud calls, host-agent multimodal chunks, or long local inference, run `subhue plan --for <video> --profile <profile> [--offline]` and print a 4–5 line plan card (selected scene profile, resolved `provider_chain` backend + `provider_tier`, `data_policy.recipient`, license notes such as `CC BY-NC 4.0` for `MMS_FA`, chunk count, estimated tokens/runtime, and intended `display_mode`) and wait. Scene profiles: `live_concert`, `studio_mv`, `variety_drama`, `anime`, `podcast`, `screencast`, `short_clip`, `fast_draft` (plus aliases `live_concert_agent`, `live_concert_local`). `--profile auto` resolves to `live_concert` / `live_concert_local` (enabling Demucs vocal separation); **for non-singing speech / video essays, pass `--profile podcast` (or `short_clip` / `variety_drama` / `screencast`, or `--no-vocal-sep`) explicitly**; for mixed dialogue + OP/ED episodes, use `--profile anime`. **If video type is ambiguous** (e.g., unclear filename, no lyrics ref, mixed speech/music, or text-only host), do not silently fall back to `--profile auto`—ask the user in this same gate card to pick a profile (together with `display_mode` if needed). Unknown profile names error with `UNKNOWN_PROFILE`. Use `--offline` to force local providers (fails with `NO_ELIGIBLE_PROVIDER`, exit `25`, if no local backend is eligible); `--skip-transcribe --ref` is only for pure studio sources (`studio_mv`)—never for live concerts with MC talk. **If the user already has a subtitle file**, initialize directly with `subhue import-sub --for <video> --file <sub.srt> --init` (no ASR or cloud credentials required).
   - **Display mode inference (`--display-mode`)**:
     - User names the **same language as the source** (e.g., English video → "add English subtitles") → `original_only` (skip `translate_only` and pass `--display-mode original_only`).
     - User names **only the target language** (e.g., English video → "Chinese-only subtitles") → translate, then pass `--display-mode translated_only`.
     - User requests **bilingual** → translate, then use `bilingual`.
     - User only says **"make subtitles"** without specifying languages: if source language matches the user's language, default to `original_only` (skip translation); if they differ, **ask explicitly** in the transcription gate card (`bilingual` vs `original_only` vs `translated_only`) instead of silently guessing.
   - **Hotwords / `--keyterms` curation**: Before running `transcribe`, extract up to 20 high-value proper nouns (speaker/artist names, group/song titles, technical terms, easily misheard acronyms; avoid common words) from the user's prompt, filename/title, or provided reference text. When the user permits web lookup and the media metadata is public (never send private/unreleased media info to search engines), you may look up official spellings, credits, setlists, or glossaries to enrich the list. Show the proposed `--keyterms` list in the transcription gate plan card (noting that cloud ASR backends upload those terms with the request) and confirm before calling `subhue transcribe`.
   - **Qwen3-ASR model choice**: If the user does not name a model, **you decide** between `qwen3-asr-0.6b` (fast, low VRAM; default) and `qwen3-asr-1.7b` (higher accuracy for noisy/long/multilingual singing or accented speech; requires `subhue models pull qwen3-asr-1.7b`). State the choice in the plan card and pass `--provider qwen3-asr --model qwen3-asr-1.7b` (or profile `qwen_asr_model`); honor any explicit user choice.
   - **Offline ASR / Aligner / Diarization routing (when user leaves backend open)**:
     - Pure Japanese speech / interviews / anime dialogue: prefer `haas-ja` (733 MB INT8 ONNX, zero NeMo, `intended` + `--word` hotwords) paired with `align --aligner cohere` (Apache-2.0, 10 ms) or `qwen3` (15 s window); on CPU-only laptops prefer `kanaria` (~275 MB INT8 ONNX, 40 ms char timestamps).
     - Multilingual speech (14 langs, excl. `ru`) or commercial-friendly forced alignment: prefer `cohere-asr` / `align --aligner cohere` (Apache-2.0), or `moss-local` (0.9B end-to-end ASR + speaker diarization).
     - Overlapping multi-speaker talk: pass `--diarize-model nemotron-3-diarization` (up to 8 speakers, reports `overlapping_turns`).
     - Live singing / MV: keep `qwen3-asr` / `moss` + `demucs` (or `audio-separator --vocal-sep-model bs-roformer`) + `align --aligner ctc` (note: default `MMS_FA` weights are `CC-BY-NC 4.0` non-commercial; use `cohere`, `qwen3`, or optional `sofa` for commercial workflows).
   - **Burn gate**: Before full-length burn, report effective display resolution, fps, HDR/VFR/audio-only status, encoder, and quality preset. For HDR, ask explicitly: `--hdr-tonemap` vs `--preserve-hdr`. For complex gradients, run a `--range` trial burn before full `--async`.
   - **Policy block (exit 25)**: Never retry blocked content on the cloud or bypass filters. Backfill only the blocked chunk locally (`--fill-blocked-chunks` for Gemini, `ingest --chunk N --local-fallback` for `host_agent`).
3. **Never touch `.subwork/` by hand or bypass `ingest`.**
   - In `host_agent` mode, match `--modality` (`video` | `audio` | `audio+keyframes`) to your host's attachment capability, run one stateless sub-agent per chunk when possible, and **always** pass drafts through `subhue transcribe ingest` before `assemble`.
   - Never hand-edit snapshots, manifests, or patch logs. Always carry `base_revision` from `view` into `patch.json` (note: `mode` lives **inside** `patch.json`, not as a CLI flag).
4. **Respect the lyrics & freeze sequence.**
   - Reference lyrics (plain or `[color=#HEX,...]`) **never** skip transcription—MC talk, ad-libs, and cuts live only in the audio.
   - Fixed order: `transcribe` → merge local `cN_spk_M` speakers via `proofread` patch → `reconcile --propose` → `view --with-ref` + `patch` (`reconcile_resolve`) → `align` → optional `resegment` / `proofread` patch (reads & writes `04_aligned` directly before freeze) → `refine-timing` (**freezes `seg_id` and segment count**) → windowed `view --compact` + `patch` (`translate_only`) → `format-layout` → `suggest-fx` → `lint --fx-plan --strict` → `preview-frame` → `burn`/`mux`.
   - Never reorder, merge, or spoil translations across segments. **Never place two different speakers on the same subtitle line**: split into separate segments first; if their speech overlaps in time, place speaker 1 on `track: 0` (bottom) and speaker 2 on `track: 1` (top `\an8`); only use `/` as a last-resort separator when splitting is impossible.
   - **Live concert quick guardrails**: never use `--skip-transcribe` on live recordings with MC talk; always run `align --aligner ctc` after `moss` (no word timestamps); if uploading to `api.mosi.cn` hits proxy TLS drops, check proxy rules or switch to `--offline` local ASR; review `suggest-fx`'s `review_items` (`mc_verify` / `long_cue` / `vocalization`) instead of manually scanning every line.
5. **Declarative FX & dual-mode acceptance.**
   - Never write `&HBBGGRR&`, `\clip`, `\1vc`/`\3vc`, or soft `\n` into IR or `fx_plan.json`. Multi-color spans preserve declaration order and render via `libass`-compatible per-grapheme Oklab gradients (`.ass` writes include UTF-8 BOM). Optional `fx_plan.json` polish & stage fields: `accent_font`, `text_blur`, `glow_blur`, `glow_outline_add`, `fade_in_ms` / `fade_out_ms`, `suppress_continuous_fade` / `continuous_gap_ms`, `bilingual_gradient_align`, `karaoke` (`\kf` with collapsed-word fallback), `karaoke_style` (`kf` / `swap` / `pop`), `karaoke_pre_color`, `char_transition` (`none` / `fade` / `wipe` / `focus`), `char_stagger_ms`, `focus_blur_max`, `sparkle_fx` / `sparkle_shape` / `sparkle_density`, `hook_shape`, `hook_split_tone`, `mc_outline_color`, `title_card`, `calls`, and `segment_roles` (`lyric` / `chorus` / `hook` / `call` / `mc`). Pass `--match-bilingual` to `suggest-fx` to optically balance `translation_style` metrics via `fontTools`.
   - **Theme & stage FX selection**: Run `subhue suggest-fx --for <video> --out fx_plan.json` (add `--title` / `--subtitle` for an opening card, or `--preset <name>` to reuse a saved theme from `./.subhue/styles/` or `~/.config/subhue/styles/`). Built-in presets cover `anime`/`landscape`/`portrait`/`square` plus concert `amber`/`starry`/`multi`/`kfx`; inspect sampled frames plus `palette.dominant_colors` / `cyan_ratio` / `crimson_ratio`—if the video's palette/mood differs (e.g. crimson-and-gold retro theater), craft a bespoke `fx_plan.json` and save it via `subhue style save`. On anime OP/EDs, vision agents may locate Staff-table text and run `subhue sample-region --for <video> --at MM:SS --box x1,y1,x2,y2` on the full-resolution frame to derive `lyric_color` / `lyric_outline_color` (never eyeball hex values from low-res thumbnails or darken them preemptively; always include a Staff-table frame in `preview-frame --times` for side-by-side verification). **Aesthetic default**: keep `speech`/`mc` dialogue clean and restrained (no glow, no karaoke, no `focus`/`wipe` transitions, and no speaker colors unless the user explicitly asks); reserve selective FX, color-markup gradients (when provided), and karaoke (when healthy/requested) for `singing` segments (`chorus`/`hook`). **Prefer rounded fonts by default** (`WenYuan Rounded SC` with sans fallback; `screencast` uses `sans`, configurable via `[fonts].preferred_style`, `[fonts.chains]`, `profile.font_candidates`, or `--font-style`) unless the video strongly calls for serif/display. Keep `karaoke: false` when word timings are unhealthy/missing, for fast mixed-language/cinematic MVs, or after manual `set_timing` nudges. Assign `mc` (`kind: "speech"`) to spoken talk so `mc_outline_color` separates it from lyrics.
   - **Coarse reference & vocal-stem QA**: `--skip-transcribe --ref` with `align --aligner auto` routes to `qwen3` (with `qwen3-asr` anchor chunking + 3 s padding). Never blindly trust `aligned: N/N`—check the isolated vocal stem (`chunks/align_16k_vocals.wav`) for long held notes/consonant closures near chunk seams and for unlisted backing chants/hooks (add verified chants as `calls` badges in `fx_plan.json`).
   - For ambiguous live MC, English hooks, or crowd calls, never trust raw ASR blindly—clip short audio snippets to verify before finalizing subtitles.
   - Highlight any segments marked `overlapping_tracks: true` (`OVERLAPPING_TRACKS` in `lint` / `inspect`) in your final report and recommend `--editable` Aegisub review when harmony/backing vocals overlap lead vocals.
   - Run `subhue preview-frame --contact-sheet 2x2` before burning (on letterboxed MVs, check that `safe_zones` keep subtitles cleanly inside the matte bars). Check `telemetry_summary` (`expected_frames`, `present_frames`, `missing_frames`, `unknown_frames`): vision agents inspect the image; **text-only agents** require `telemetry_ok: true` (`overflow_lines: false`, `safe_zone_violation: false`, `missing_frames: 0`) and hand the sheet path to the user for visual sign-off.
   - `translated_only` delivery blocks missing target-language translations by default (`INCOMPLETE_TRANSLATION` on `export`/`burn`/`mux` and error in `lint --strict`; pass `--allow-incomplete` only for explicit drafts). Before declaring final delivery, run `subhue verify --for <video> --file <artifact> --display-mode <mode> --strict` and inspect `delivery_status` (`ready` / `needs_review` / `draft` / `blocked`) and `inspect` (`needs_user_review`, `timecode`, `context`).
   - Trial burns (`--range`) write to a separate preview filename, and `burn`/`mux` refuse to overwrite existing outputs (`OUTPUT_EXISTS`) without explicit `--overwrite`. For async jobs, use `subhue wait --job <id> --check` so failures/timeouts propagate non-zero exit codes.
   - Stale downstream snapshots block `export`/`burn`/`mux`/`patch` (exit 2, `STALE_SNAPSHOT`). Re-run the affected stage rather than editing `manifest.json`. If a source video moved, run `subhue relink -w <workdir> --video <new_path>` (fingerprint-checked).

## Standard Pipeline

```text
# 1. Inspect & plan
subhue doctor
subhue fonts status
subhue probe ./song.mp4
subhue plan --for song.mp4 --profile auto [--offline]

# (Alternative when user already has subtitles — no ASR needed)
# subhue import-sub --for song.mp4 --file existing.srt --init --language en

# 2a. Transcribe — cloud or offline (confirm gate first; auto-initializes workspace when --for is given)
subhue transcribe --for song.mp4 --profile auto [--keyterms "MyGO!!!!!,Ave Mujica"] [--ref lyrics.txt]
# 2b. Transcribe — host-agent native multimodal (no API key)
subhue transcribe prepare --for song.mp4 --provider host_agent --modality video --max-chunk-mb 12
subhue transcribe ingest  --for song.mp4 --chunk 0 --input draft_000.json
subhue transcribe assemble --for song.mp4

# 3. Reconcile reference lyrics (skip if no reference)
subhue reconcile --for song.mp4 --ref lyrics.txt --propose
subhue view      --for song.mp4 --with-ref
subhue patch     --for song.mp4 --file resolve_patch.json --dry-run
subhue patch     --for song.mp4 --file resolve_patch.json

# 4. Align & freeze structure (add --center-channel for 5.1/7.1 sources;
#    optional vocal sep engine: --vocal-sep-engine demucs|audio-separator [--vocal-sep-model <file>])
subhue align         --for song.mp4 --aligner auto
# optional sentence splitting before freeze (or proofread patch on 04_aligned):
# subhue resegment   --for song.mp4
subhue refine-timing --for song.mp4

# 5. Translate 1:1 in 30–50 segment windows
subhue view  --for song.mp4 --compact --window 0:40
subhue patch --for song.mp4 --file tr_patch.json

# 6. Non-destructive layout (landscape default 24 units; override with --max-units), FX suggestion & strict lint
subhue format-layout --for song.mp4
subhue suggest-fx    --for song.mp4 --out fx_plan.json [--title "Song Title" --subtitle "Artist"] [--preset my_theme]
subhue style list
subhue style save    --name my_theme --from fx_plan.json --scope project|global
subhue lint          --for song.mp4 --fx-plan fx_plan.json --strict

# 7. Export, preview, trial burn, deliver & verify
subhue export        --for song.mp4 --format ass --fx-plan fx_plan.json [--allow-incomplete]
subhue preview-frame --for song.mp4 --fx-plan fx_plan.json --scale 720p --contact-sheet 2x2
subhue burn          --for song.mp4 --fx-plan fx_plan.json --range 00:40-00:55
subhue burn          --for song.mp4 --fx-plan fx_plan.json --quality high --async
subhue wait          --check
subhue mux           --for song.mp4 --fx-plan fx_plan.json [--overwrite]
subhue verify        --for song.mp4 --file <output> --fx-plan fx_plan.json --strict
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

When the user asks to upgrade `subhue`:

1. Upgrade the CLI according to how it was installed: `uv tool upgrade subhue` (recommended), `pipx upgrade subhue`, `pip install -U subhue`, or `git pull && uv sync` for source installs.
2. Sync all installed Skill copies: `subhue update-skill` (or `subhue install-skill --update`; add `--dry-run` to preview, or `--host <id>` / `--dest <path>` to target one copy).
3. Run `subhue doctor` and verify `version` matches and `skill.all_up_to_date` is `true` (also check `env status` / `models status` before assuming heavy envs need reinstalling).

## References

- `references/providers-and-profiles.md` — Profiles, `--keyterms` / auto-init, cloud/offline/host-agent protocols, 5.1 center channel, async jobs.
- `references/ir-and-patch.md` — Workspace layout, IR v1.0.0 invariants, patch modes (`set_timing`, `kind`), rollback, stale ledger.
- `references/translation-and-reconcile.md` — Color markup syntax, Smith-Waterman reconcile flags, 1:1 translation, layout, `lint --fx-plan`, lint codes.
- `references/fx-and-burn.md` — `suggest-fx` (`--title`, brightness, `review_items`), `fx_plan.json` schema, fonts/Oklab gradients, preview telemetry, HDR10 203-nit burn, `.ttc` mux, Aegisub round-trip.
- `templates/styles/` — Ready-to-use `FxPlan` presets: `anime.json`, `landscape.json`, `portrait.json`, `square.json`, `live_concert_multi.json`, `live_concert_amber.json`, `live_concert_starry.json`, `live_concert_kfx.json`, `rounded_soft.json`, `lyric_cinema.json`, `variety_pop.json`.
