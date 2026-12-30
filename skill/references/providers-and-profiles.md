# Providers, Profiles & Runtime Controls

Config merges in strict precedence: `CLI flags > ./config.toml > ~/.config/subhue/config.toml > built-in defaults`. API keys live only in environment variables or project `.env`—never in `config.toml`.

## Built-in Profiles (9 Orthogonal Scenes + `extends` Aliases)

Profiles support `extends` inheritance and an ordered `provider_chain` fallback list. Explicit `--provider` always wins; `--offline` skips cloud APIs and `host_agent`.

| Profile | `provider_chain` | Modality / FPS | Vocal Sep | Align | Notes |
| --- | --- | --- | --- | --- | --- |
| `live_concert` | `gemini → host_agent → qwen3-asr` | `video` (1 FPS) | `auto` | `auto` / `ctc` | Locks `singing` boundaries, `burn_quality = high` |
| `studio_mv` | `qwen3-asr → faster-whisper` | `audio` | `pre_transcribe` | `direct` / `ctc` | Allows `--skip-transcribe --ref lyrics.txt` |
| `variety_drama` | `gemini → host_agent → qwen3-asr → cohere-asr` | `video` (0.5 FPS) | off | `auto` / `qwen3` | `center_channel = auto`, `dynaudnorm`, `safe_zone_detect` |
| `anime` | `gemini → host_agent → qwen3-asr → cohere-asr` | `video` (0.5 FPS) | off | `auto` / `auto` | Dialogue + OP/ED hybrid (`aligner = auto` picks `qwen3` for dialogue-heavy episodes; optionally re-align OP/ED windows with `--aligner ctc --section MM:SS-MM:SS`) |
| `commentary` | `gemini → host_agent → qwen3-asr → cohere-asr` | `video` (0.5 FPS) | off | `auto` / `qwen3` | YouTube essays / commentary / vlogs using visual cues |
| `speech` | `qwen3-asr → faster-whisper → cohere-asr` | `audio` | off | `direct` / `qwen3` | Clean audio-only speech / interview / podcast (local-first) |
| `screencast` | `gemini → host_agent → qwen3-asr` | `video` (0.3 FPS) | off | `auto` / `qwen3` | Low FPS captures slides/code terms cheaply |
| `short_clip` | `gemini → host_agent → qwen3-asr` | `video` (0.5 FPS) | off | `auto` / `qwen3` | `safe_zone_detect`, `burn_quality = web` |
| `fast_draft` | `faster-whisper` (`small`) | `audio` | off | `dtw` | Quick rough draft |
| `podcast` | `extends = speech` | `audio` | off | `direct` / `qwen3` | Back-compatible alias for `speech` |
| `live_concert_agent` | `extends = live_concert` (`host_agent`) | `video` | `auto` | `auto` / `ctc` | `chunk_minutes = 4`, `max_chunk_mb = 12` |
| `live_concert_local` | `extends = live_concert` (`qwen3-asr → faster-whisper`) | `audio` | `pre_transcribe` | `auto` / `ctc` | Offline / `allow_cloud_upload = false` |
| `zh_meeting_local` | `moss-local → funasr → qwen3-asr` | `audio` | off | `direct` / `qwen3` | Offline Mandarin meetings / interviews with diarization |
| `ja_speech_local` | `haas-ja → kanaria → qwen3-asr` | `audio` | off | `direct` / `qwen3` | Offline Japanese dialogue / speech |

`--profile auto` resolves to `live_concert` (or `live_concert_local` when `allow_cloud_upload = false`), which enables Demucs vocal separation; for plain audio-only speech or podcasts, pass `--profile speech` (alias `podcast`), or for visual commentary / video essays / talks pass `--profile commentary` / `short_clip` / `variety_drama` / `screencast` (or `--no-vocal-sep`) explicitly.
### Two-Layer ASR & Aligner Decision Controls
- `subhue plan --for <video> --profile <profile> [--tier cloud|host_agent|local] [--language <code>] [--no-host-audio]` returns:
  - `tier_options` (`cloud`, `host_agent`, `local` with `status`, `reason`, `privacy`, `ready_providers`, `setup_providers`, `blocked_providers`, `recommended_provider`, plus `capability_source` on `host_agent`: `"assumed" | "config" | "env" | "cli"`).
  - `candidate_options` (per-tier list of all providers with `status`, `reason`, `in_profile_chain`, `default_model`, `available_models` cache flags, `capabilities`, `license`, `best_for`, and `capability_source` on `host_agent`).
  - `aligner_options` (`ctc`, `qwen3`, `cohere`, `sofa`, `dtw`, `anchor` with `status`, `reason`, `frame_ms`, `license`, `commercial_ok`, and `languages`).
  - `recommendation` (`{tier, provider, model, reason}`) plus `local_asr_ready` / `local_model_cached` preflight gates when a local backend lacks its env or weights.
- **Host audio modality (fail-safe check)**: `host_agent_supports_audio` defaults to `true` (`capability_source: "assumed"`, surfacing `host_agent_audio_assumed` in `plan.authorization_notes` whenever `host_agent` is not explicitly configured via `env`/`config`). Before selecting `host_agent`, confirm the host genuinely delivers **raw audio tracks** (not just images or muted video frames), supports `.m4a` (`audio`/`audio+keyframes`) or `.mp4` (`video`) within its duration/size limits, and grants audio access to any delegated sub-agents. When audio is unsupported, image-only, or **uncertain**, pass `--no-host-audio` (or set `SUBHUE_HOST_AGENT_SUPPORTS_AUDIO=0` / `policies.host_agent_supports_audio = false`; image-only hosts can still pair local/cloud ASR with `review-clips --modality keyframes`). `host_agent` is then skipped with `host_agent_no_audio`; if no other backend is eligible, `NO_ELIGIBLE_PROVIDER` (exit `25`) lists `alternatives` (`install_local_asr`, `provide_cloud_api_key`, `import_transcript_or_ref`).
- **Cloud allowlist & `explicit_only` boundary**: experimental third-party cloud providers (e.g. `moss`) are marked `explicit_only = true` in `PROVIDER_SPECS` and never auto-selected by fallback or `--tier cloud`. Use explicit `--provider moss`, add `"moss"` to a profile's `provider_chain`, or list it in `policies.allowed_cloud_providers` (empty list = unrestricted except `explicit_only`; non-empty list = strict allowlist for cloud selection and upload). Use `policies.cloud_provider_priority` (e.g. `["deepgram", "assemblyai", "gemini"]`) to override tie-break priority inside `--tier cloud` and `plan`'s cloud options (default follows `profile.provider_chain`, then `PROVIDER_SPECS` registration order: `gemini → deepgram → assemblyai → moss`; does not bypass `explicit_only`). All provider metadata (`stability`, `explicit_only`, `model_keys`, `languages`, `capabilities`, `license`, `best_for`) lives in `src/subhue/providers/registry.py`.
- **Decision audit**: `subhue transcribe` accepts `--tier`, `--decided-by human|agent|policy|default`, and `--decision-reason "<text>"` and records `asr_selection` inside `manifest.json` `decisions`. `subhue batch` manifests support the same per-job / `defaults` keys (`tier`, `no_host_audio`, `decided_by`, `decision_reason`).
- **Local model selection & CUDA tuning**:
  - `defaults.local_model_selection = "auto" | "minimal"` (`auto` upgrades cached `qwen3-asr-1.7b` / `faster-whisper large-v3-turbo` on CUDA >= 6 GB VRAM; CLI `--model` always overrides `defaults.qwen_asr_model`).
  - `[models]` optional runtime keys: `device`, `compute_type`, `dtype`, `attn_implementation`, `batch_size` (`qwen3-asr` chunk batching, CUDA default `4` with OOM fallback), `onnx_provider` (`cpu` default; forwarded to `kanaria`, `silero_vad`, and `haas-ja`), and `worker_keepalive` (opt-in JSONL `--serve` worker reuse, or `SUBHUE_WORKER_KEEPALIVE=1`).
  - On `cu13*` environments, `subhue env install local-asr` automatically installs `nvidia-cublas-cu12` so `faster-whisper` (`ctranslate2`) loads `cublas64_12.dll`; `subhue doctor --probe-cuda` / `subhue env status --probe-cuda` run real PyTorch/CT2/ORT CUDA checks.
Only `gemini` appears in the built-in `provider_chain` defaults; `moss`, `deepgram`, and `assemblyai` remain explicit-only (pass `--provider <name>` or add them to a custom `config.toml` profile). When `allow_cloud_upload = true` and not `--offline`, `subhue doctor` and `subhue plan` emit restrained `recommendations` when `GEMINI_API_KEY` is skipped or optional `MOSS_API_KEY` applies on singing profiles (`live_concert*` / `studio_mv`).
`vocal_sep_stage = "auto"` runs vocal separation before `transcribe` when a local ASR is selected (reusing `stems/` in `align`), or defers to `align` when a cloud/multimodal provider is selected.
`align_mode = "auto"` selects `anchor` for multimodal (`gemini`/`host_agent`) and `direct` otherwise.
`--skip-transcribe --ref <lyrics>` is allowed only for pure studio audio with complete lyrics (e.g. `studio_mv`).
Passing `--for <video>` (without `-w`) to `subhue transcribe` automatically initializes a workspace if none exists yet; explicit `-w <missing_dir>` still fails with `WORKSPACE_NOT_FOUND`.
Pass `--keyterms "Term1,Term2"` to inject ASR hotwords (up to 20 terms / 30 chars by default); when `--ref` is supplied, distinctive ASCII/mixed terms are auto-extracted and appended without duplicates.
Before calling `transcribe`, curate only **likely-misheard proper nouns** (unusual spellings, stylized/symbolized names like `MyGO!!!!!`, non-dictionary game/song/character titles, or near-homophone abbreviations) from the user's prompt, filename/title/description, visible on-screen titles, or reference text. Do **not** add common or everyday words (excess hotwords bias decoding and waste the 20-term cap); leave `--keyterms` empty if no error-prone terms exist.
Only brainstorm extra domain candidates when the video topic is already narrowly anchored by known context, and use web lookup **only** when all hold: (1) not `--offline` and `allow_keyterms_upload` permits it if using cloud ASR, (2) the media is clearly **public** (released commercial/open works, public URL or platform video ID, or explicit user confirmation — treat ambiguous, personal, internal, or unpublished media as **non-public** and do not search), and (3) exact spelling/roster cannot be confirmed locally. Query only public entity names or titles—never local paths or transcript excerpts—and list every proposed term in the transcription gate card for confirmation (cloud backends upload `--keyterms` with the request). Backend mapping:
- `moss`: `keyterms` JSON array (max 20 terms / 30 chars)
- `deepgram`: `keyterm` (`nova-3*`) or `keywords` (`nova-2*` / others)
- `assemblyai`: `word_boost`
- `faster-whisper`: `hotwords` (comma-joined)
- `funasr`: `hotword` (space-joined)
- `qwen3-asr`: `context` (comma-joined, both single-clip and chunked paths)
- `cohere-asr`: unsupported (skipped with `keyterms_ignored_reason` in `report`)
Inspect `keyterms_used` / `keyterms_applied` / `keyterms_hit` / `keyterms_missed` / `keyterms_suspects` / `keyterms_ignored_reason` in the `transcribe` JSON response to verify whether hotwords actually appeared in the transcript (`keyterms_applied` counts terms passed to the backend; `keyterms_suspects` checks both character similarity and multi-script phonetic similarity via `match_type: "char" | "phonetic"`). For high-precision spot-checking without bypassing `subhue`, run `subhue review-clips --for <video> --cross-check faster-whisper [--cross-check-model small] [--codes proper_noun_check,LOW_CONFIDENCE]` to re-transcribe flagged clips from clean 16 kHz WAVs and inspect word-level `disagreements`.

## Provider Workflows

### `gemini` (Cloud Multimodal API)
- Encodes 5–8 min silence-valley chunks (with shot-cut snapping on non-VFR long videos) and 7s overlap.
- Anchors known speakers from `palette.json`; newly seen guests receive local IDs (`cN_spk_M`) plus `visual_cue`—merge them in one `proofread` patch (`merge_speakers`).
- Stitches overlapping chunks at time midpoints with IoU + fuzzy-text deduplication.
- Tracks File API resource names in `remote_files.json`. Run `subhue cleanup --for <video> --include-remote` to delete remote files (entries that fail deletion or lack an API key stay queued for retry).
- Policy block (exit 25 `CHUNK_BLOCKED_BY_POLICY`): completed chunks remain cached in `chunks/meta/` and `chunks/meta/gemini_state.json` (legacy `chunks/gemini_state.json` still readable) records the blocked indices. Run `subhue transcribe --for <video> --fill-blocked-chunks` to backfill only those chunks locally and stitch into `01_raw.json`.

### `host_agent` (Inversion-of-Control Native Multimodal)
No API key required; reuses the exact same stitching math as `gemini`.

1. **Prepare**:
   ```text
   subhue transcribe prepare --for <video> --provider host_agent --profile live_concert_agent --modality video|audio|audio+keyframes --chunk-minutes 4 --max-chunk-mb 12
   ```
   - Supports `--profile` (defaults to `live_concert_agent`; persisted in `plan.json` for `ingest` / `assemble`). For non-singing visual videos (e.g. YouTube essays / commentary), pass `--profile commentary` instead to avoid Demucs vocal separation. Omits `--fps` to inherit the profile's `fps`. Changing `modality`, `chunk_minutes`, `max_chunk_mb`, `fps`, `center_channel`, or vocal stem state invalidates and re-encodes pending chunks.
   - Automatically reuses cached `stems/vocals_stereo.wav` when the profile enables `vocal_sep` (pass `--vocal-sep` to run separation before encoding chunks, or `--no-vocal-sep` to force the raw mix). Cleaner separated vocals improve `host_agent` recall on noisy concerts without adding extra Tokens.
   - **Hybrid low-Token alternative**: run free local ASR first (`qwen3-asr` / `haas-ja` / `cohere-asr`), then run `subhue review-clips --for <video> [--modality audio|keyframes|audio+keyframes|video]` (or pass explicit `--range MM:SS-MM:SS --fps 3` for targeted visual disambiguation of proper nouns like game bosses/titles; use `--modality keyframes` on image-only hosts) to export compact clips with `duration_ratio` telemetry and a `manifest.json` for targeted `proofread` patching.
   - Bitrate-caps video/audio chunks under `--max-chunk-mb` (10% container headroom).
   - `audio+keyframes` exports a capped `.m4a` plus a timestamp-labeled keyframe contact sheet PNG—use when the host accepts audio + images but not video containers.
   - **Quick-fail probe**: verify `chunk 0` first (and verify any delegated sub-agent's model and tool permissions also support audio). If audio reading fails, rejects `.m4a`/`.mp4`, exceeds window limits, or returns frame-only output, stop immediately and switch to `--no-host-audio` with local/cloud ASR.
   - Automatically skips already-ingested chunks (resume-safe). Returns chunk list, offsets, compact `palette`, and the 5-field flat draft schema (`start`, `end`, `spk`, `track`, `text`; optional `kind`, `language`).
2. **Ingest** (one chunk per call; prefer a stateless sub-agent per chunk on long videos):
   ```text
   subhue transcribe ingest --for <video> --chunk 0 --input draft_000.json
   ```
   - Accepts either a JSON array of segments or `{"language", "speakers", "segments"}`.
   - Strict Pydantic validation (exit 2 with line/column or segment index on malformed JSON, invalid `MM:SS.mmm`, `end <= start`, or out-of-range start).
   - Blocked chunk recovery: `subhue transcribe ingest --for <video> --chunk N --local-fallback [--fallback-provider faster-whisper|qwen3-asr]`.
3. **Assemble**:
   ```text
   subhue transcribe assemble --for <video>
   ```
   - Writes `01_raw.json` with `source.provider = "host_agent"` and `has_word_timestamps = false` (pass `--allow-partial` only when explicitly approved).
   - Progress persists across sessions and surfaces in `subhue resume-brief`.

### Local & Cloud Audio ASR
- `qwen3-asr` (`align-qwen`), `faster-whisper` (`local-asr`), `funasr` (`local-asr`), `cohere-asr` (`local-asr`, requires `transformers>=5.27.0`): run in short-lived isolated subprocesses so GPU VRAM is freed on exit. Note `faster-whisper` defaults to `small`; pass `--model large-v3` explicitly for quality offline ASR.
- **Japanese-specialized ONNX backends** (`Apache-2.0`, zero NeMo):
  - `kanaria` (`Parakeet-Inc/kanaria`, ~275 MB INT8 ONNX): fast CPU-only Japanese ASR with 40 ms frame token timestamps (`energy_valley` 25 s chunking, zero extra dependencies; no hotwords or diarization).
  - `haas-ja` (`third-intelligence/Haas-ja-v1.5-ONNX`, 733 MB INT8 ONNX): ultra-fast high-accuracy Japanese ASR via `ondevice.onnx.run` (set `SUBHUE_HAAS_ASR_DIR` or clone `third-intelligence/Haas-ASR` to `~/.local/share/subhue/repos/Haas-ASR`). Supports `haas_mode = "verbatim" | "intended"` and `--keyterms` mapped to `--word "written=reading"`. Pair with `align --aligner cohere|qwen3|ctc` for line/word timings.
- `cohere-asr` (`cohere-transcribe-2.0` / `2b` default, optional `cohere-transcribe-2.0-nano` / `nano`): Apache-2.0, 14 languages with auto-detection when `--language` is omitted (**no Russian `ru`**), returns native 10 ms word timestamps grouped into subtitle segments. Strong & fast for interviews/podcasts/anime talk (2B runs ~5× faster than `faster-whisper-large-v3` and fits in 8 GB VRAM at ~5.0 GB peak; `nano` uses ~1.6 GB). Do **not** feed raw unseparated live concert mixes (loops on heavy BGM); keep `qwen3-asr` / `moss` + Demucs + `MMS_FA` CTC for live singing.
- `funasr-nano` (`Fun-ASR-Nano-2512-hf`, 0.8B, `Apache-2.0`): multilingual (`zh`/`en`/`ja`) lightweight local ASR running in `local-asr` with 25 s `energy_valley` chunking and `repetition_penalty=1.05`. Pair with `align --aligner qwen3|ctc` when precise word timestamps are needed.
- `moss-local` (`MOSS-Transcribe-Diarize`, 0.9B, `Apache-2.0`): experimental all-in-one local transcription + diarization running in `local-asr` (zero cloud upload; no `trust_remote_code`). Outputs segment-level speakers without word timestamps, so follow with `align --aligner ctc|qwen3` for karaoke or tight cue bounds.
- **Local offline speaker diarization**: pull `wespeaker-resnet293` (`subhue models pull wespeaker-resnet293`, ~109 MB ONNX, `CC-BY-4.0`, no HF token—recommended for Japanese/multilingual dialogue), `funasr-campplus` (~28 MB, lightweight default for Chinese), or `nemotron-3-diarization` (end-to-end Sortformer supporting **overlapping speech**, up to 8 speakers), using the existing `local-asr` env. Pass `--diarize` (and optional `--diarize-model campplus|wespeaker-resnet293|nemotron-3-diarization`, `--cluster-method ward|spectral|kmeans|agglomerative`, `--num-speakers N`, `--auto-color`) to `subhue transcribe` or run standalone `subhue diarize --for <video> [...]`. Defaults to deterministic `ward` clustering with `min_cluster_ms = 1000` and prefers unseparated/center 16 kHz audio over Demucs vocal stems for better timbre separation. On `funasr`, selecting `campplus` uses native `spk_model` + `vad_segment` splitting with a short-clip fallback, while selecting `wespeaker-resnet293` (or running `qwen3-asr` / `faster-whisper`) runs the unified `diarize_campplus` post-pass. `--auto-color` assigns high-contrast default colors without overriding `palette.json` or existing custom colors.
- `qwen3-asr` models: default `qwen3-asr-0.6b` (`Qwen/Qwen3-ASR-0.6B`, speed-first and best for drafts); optional `qwen3-asr-1.7b` (`Qwen/Qwen3-ASR-1.7B`, recommended for long/noisy/live singing and >=5 min or proper-noun-dense English speech/commentary). Pull with `subhue models pull qwen3-asr-1.7b`, then choose via `subhue transcribe --for <video> --provider qwen3-asr --model qwen3-asr-1.7b`, Profile `qwen_asr_model`, or `defaults.qwen_asr_model`. Long audio (>60s) outputs 15s `energy_valley` chunk-level segments with collapse-split retry (follow with `subhue align --resegment` or `subhue resegment` for subtitle-length cues); **always pass `--language <code>`** to prevent cross-language drift/translation. If the user does not specify a model, choose per material and disclose it in the transcription gate plan card (`subhue plan` surfaces `model_guidance` including `qwen_1_7b_cached` and `needs_resegment`).
- `deepgram` (`DEEPGRAM_API_KEY`) / `assemblyai` (`ASSEMBLYAI_API_KEY`): honor `allow_cloud_upload`, `max_retries_per_chunk`, and `max_cloud_tokens_per_run`.
- `moss` (`MOSS_API_KEY`): uploads 16 kHz mono WAV (reusing `stems/vocals_stereo.wav` or center channel when enabled; 512 MB max) to `POST https://api.mosi.cn/v1/audio/transcriptions` with `model = moss-transcribe-diarize-pro` and `diarize = true` (supports `--keyterms` / `--ref` auto-extracted terms or Profile `keyterms` up to 20 terms / 30 chars, and `max_new_tokens` 1–40000; if proxy causes TLS drops, check proxy rules or use `--offline`—note retention/privacy terms are governed by the provider). Returns speaker-diarized `segments` with default pure-white `#FFFFFF` speaker colors and no word timestamps (`has_word_timestamps = false`), so follow with `subhue align --aligner ctc` for accurate karaoke `\kf`. On the author's single-machine 5:12 live concert benchmark with vocal separation (see `docs/benchmarks.md`), `moss` achieved `49/52` reconcile recall vs `qwen3-asr-1.7b` (`48/52`) and `faster-whisper-large-v3` (`27/52`).

## Audio Preprocessing & Alignment Routing

- **5.1 / 7.1 Center channel**: pass `--center-channel` on `transcribe` or `align` to extract channel `c2` into a separate `*_center.wav` cache (rejected with `CENTER_CHANNEL_UNAVAILABLE` if fewer than 3 channels).
- **Vocal separation**: `--vocal-sep` caches `stems/vocals_stereo.wav` and shares it between `transcribe` and `align`. Choose engine via `--vocal-sep-engine demucs|audio-separator` (aliases: `htdemucs`, `audio_separator`, `mdx`, `mdx-net`) and optional `--vocal-sep-model <filename|alias>` (aliases include `mdx`, `bs-roformer` -> `model_bs_roformer_ep_317_sdr_12.9755.ckpt`, `mel-band-roformer` -> `vocals_mel_band_roformer.ckpt`, `melband-roformer-bleedless` -> `mel_band_roformer_kim_ft2_bleedless_unwa.ckpt`; also supported via Profile / `defaults.vocal_sep_engine` and `vocal_sep_model`). Default is `demucs` (`htdemucs`, faster); `audio-separator` defaults to `UVR-MDX-NET-Voc_FT.onnx` cached under `SUBHUE_MODEL_CACHE/audio-separator/`. On Windows, `vocal-sep` is pinned to Python `3.13` to satisfy `diffq-fixed`.
- **VAD**: `align` and `refine-timing` prefer cached Silero VAD ONNX (`onnx-community/silero-vad` `onnx/model.onnx`, via `align-qwen`) and transparently fall back to RMS VAD.
- **Cross-check & overwrite protection**: re-running `subhue transcribe` when `01_raw` already exists fails with `STAGE_EXISTS`. Use `--compare <provider>` to cross-check without modifying `01_raw` (inherits the workspace profile and skips unneeded `vocal_sep`; returns `text_similarity`, `normalized_similarity`, `formatting_diffs` for hyphen/spacing splits like `FromSoftware` vs `From Software`, and content `diffs`), `--run-name <name>` for a separate isolated workspace, or `--overwrite` to save a `patches/transcribe_overwrite_*.before.json` backup before replacing `01_raw`.
- **Track-grouped alignment**: `align` processes each `track` independently and chunks windows (`qwen3`: 15 s max for timed segments, 120 s for coarse `reference`; `cohere`: 30 s max for timed segments, 120 s for coarse `reference`; `ctc`: 60 s max), flagging cross-track overlap with `ext.overlapping_tracks = true`.
  - **Overwrite protection & targeted re-alignment**: non-scoped `align` fails with `ALIGN_WOULD_OVERWRITE` when `04_aligned` differs from the upstream stage, has translations, or would regress `revision` (pass `--force` to rebuild with an automatic `patches/align_overwrite_*.before.json` backup). After `proofread` edits, run `subhue align --for <video> --scoped --only-stale` (or `--seg-ids seg_0014,seg_0015`) to re-align only target segments in place. Chaining `--resegment` refreshes `segment_stats` to reflect the split result.
  - `ctc` (default for `singing` segments after ASR/reconcile and `live_concert`, plus fallback outside `qwen3`'s 11 languages or ultra-fine timing; 20 ms frame Meta `MMS_FA` with automatic zero-dep romanization via `phonetic_tokens` covering `ja`/`zh`/`en`/`ko`/`ru`/`ar` and accented Latin scripts; **note: default `MMS_FA` weights are `CC-BY-NC 4.0` non-commercial**).
  - `qwen3` (Apache-2.0; default for `speech` segments in 11 supported languages: `zh`, `en`, `ja`, `ko`, `yue`, `fr`, `de`, `es`, `ru`, `ar`, `pt`, and auto-selected for `provider == "reference"` because it performs `qwen3-asr` anchor chunking with 3 s padding; coarse bounds from `reference`, `host_agent`, `gemini`, `moss`, `moss-local`, and `funasr-nano` automatically snap to aligned word spans).
  - `cohere` (Apache-2.0; standalone 10 ms encoder forced alignment via `CohereLabs/cohere-transcribe-2.0`, returning `unaligned_words` / `alignment_errors` explicitly without silent drops; verify CJK timing empirically before switching defaults).
  - `sofa` (MIT; optional singing-oriented forced alignment via external `qiuqiao/SOFA` ONNX/PyTorch runner configured with `SUBHUE_SOFA_DIR` and `SUBHUE_SOFA_MODEL`, parsing TextGrid/HTK with zero extra deps).
  - `anchor` (recommended after `gemini` / `host_agent` when `has_word_timestamps = false`).
  - `dtw` (monotonic weighted character DTW against local anchor words).
  - `--degrade`: linearly interpolates word boundaries and marks `alignment_status = "interpolated"` when the requested env is missing.

## Managed Environments, Models & Async Jobs

- **Envs** (`~/.local/share/subhue/envs/`): `align-qwen`, `align-ctc`, `local-asr`, `vocal-sep`, plus portable `ffmpeg` (SHA-256 verified when configured/published).
  - `subhue env status` · `subhue env install <extra> --cuda auto --async` · `subhue env remove <extra>`
- **Models**: `subhue models status` · `subhue models pull <name> --async` (honors `HF_ENDPOINT`).
- **Async jobs**: append `--async` to long commands to get a `job_id`.
  - `subhue status --job <id>` (probes PID liveness; dead jobs flip to `crashed`).
  - `subhue wait --job <id> --timeout <sec> [--check]` (without `--check`, query returns `ok: true` with `job_ok` / `job_status` / `job_exit_code`; with `--check`, propagates non-zero exit code on failure/timeout).
  - `subhue cancel <id>` (terminates isolated process tree safely and cleans `.part` files).
  - `subhue plan --for <video> --profile <profile> [--offline] [--check] [--non-interactive]` (inspects resolved provider, `provider_tier`, `data_policy.recipient`, `resolved_defaults`, `gate_checks`, `blockers`, licenses, and duration thresholds; `--check` exits `25` with `UNATTENDED_GATE_BLOCKED` when any enforced gate fails).
  - `subhue relink -w <workdir> --video <new_path> [--force]` (updates moved source media path with fingerprint verification).
  - `subhue resume-brief` (workspace overview including `host_agent` progress, `stale_stages`, `missing_inputs`, and `can_retry_safely`).

## Unattended / Non-Interactive Policy Mode

Enable with `policies.interaction_mode = "unattended"` in `config.toml`, environment variable `SUBHUE_NON_INTERACTIVE=1`, or `--non-interactive` on `plan`. Default precedence for `display_mode` is `CLI flag > fx_plan.json > config.toml [defaults] > FxPlan default`.

- **Pre-authorization flags (`[policies]`)**: `allow_cloud_upload`, `allow_keyterms_upload` (when `false`, cloud `transcribe` strips keyterms and logs a decision), `allow_policy_local_fallback`, `allow_noncommercial_models` (when `false`, `align` avoids `MMS_FA` `CC BY-NC 4.0`—auto-switching profile defaults to `qwen3` and rejecting explicit `--aligner ctc`), `allow_incomplete_delivery`, `allow_overwrite`, `auto_install_policy` (`ask` degrades to `never` in unattended mode), and `confirm_*_over_minutes` (enforced as `EXIT_POLICY` blockers in unattended mode and `plan --check`).
- **Defaults (`[defaults]`, `[fonts]`, `[burn]`)**: `profile_fallback`, `display_mode`, `translation_language`, `style_preset`, `fonts.default_pack`, `fonts.install_system`, `burn.hdr_mode` (`"" | "tonemap" | "preserve" | "fail"`), and `burn.output_action` (`"mux" | "burn" | "export_only"`).
- **Audit trail**: automatic policy decisions made during `transcribe`, `align`, and `burn` are returned in `auto_decisions` and appended to `manifest.json`'s `decisions` array.
- **Batch queue**: `subhue batch [VIDEOS...] [--manifest jobs.json] [--check-only] [--resume] [--continue-on-error|--fail-fast] [--action mux|burn|export_only|none] [--state .subwork/batch_report.json] [--async]` runs unattended preflight (`plan --check --non-interactive`), transcription, alignment, `refine-timing`, `format-layout`, delivery, and `verify` with per-item failure isolation and atomic state persistence.
