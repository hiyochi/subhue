# Providers, Profiles & Runtime Controls

Config merges in strict precedence: `CLI flags > ./config.toml > ~/.config/subcli/config.toml > built-in defaults`. API keys live only in environment variables or project `.env`—never in `config.toml`.

## Built-in Profiles

| Profile | Provider | Modality | Vocal Sep | Align | When to Use |
| --- | --- | --- | --- | --- | --- |
| `live_concert` | `gemini` | `video` (1 FPS) | `pre_align` | `anchor` / `qwen3` | Cloud multimodal key set; visual speaker cues matter |
| `live_concert_agent` | `host_agent` | `video` / `audio` / `audio+keyframes` | `pre_align` | `anchor` / `qwen3` | Host agent reads media natively; no cloud key needed |
| `live_concert_local` | `qwen3-asr` | `audio` | `pre_transcribe` | `direct` / `qwen3` | Offline, no multimodal input, or `allow_cloud_upload = false` |
| `podcast` | `qwen3-asr` | `audio` | off | `direct` / `qwen3` | Clean speech / interview |
| `fast_draft` | `faster-whisper` (`small`) | `audio` | off | `dtw` | Quick rough draft |

`--profile auto` falls back to `live_concert_local` when `GEMINI_API_KEY` is missing or `allow_cloud_upload = false`. Never silently enable cloud uploads.

## Provider Workflows

### `gemini` (Cloud Multimodal API)
- Encodes 5–8 min silence-valley chunks (with shot-cut snapping on non-VFR long videos) and 7s overlap.
- Anchors known speakers from `palette.json`; newly seen guests receive local IDs (`cN_spk_M`) plus `visual_cue`—merge them in one `proofread` patch (`merge_speakers`).
- Stitches overlapping chunks at time midpoints with IoU + fuzzy-text deduplication.
- Tracks File API resource names in `remote_files.json`. Run `subcli cleanup --for <video> --include-remote` to delete remote files (entries that fail deletion or lack an API key stay queued for retry).
- Policy block (exit 25 `CHUNK_BLOCKED_BY_POLICY`): completed chunks remain cached and `chunks/gemini_state.json` records the blocked indices. Run `subcli transcribe --for <video> --fill-blocked-chunks` to backfill only those chunks locally and stitch into `01_raw.json`.

### `host_agent` (Inversion-of-Control Native Multimodal)
No API key required; reuses the exact same stitching math as `gemini`.

1. **Prepare**:
   ```text
   subcli transcribe prepare --for <video> --provider host_agent --modality video|audio|audio+keyframes --chunk-minutes 4 --max-chunk-mb 12 --fps 1.0
   ```
   - Bitrate-caps video/audio chunks under `--max-chunk-mb` (10% container headroom).
   - `audio+keyframes` exports a capped `.m4a` plus a timestamp-labeled keyframe contact sheet PNG—use when the host accepts audio + images but not video containers.
   - Automatically skips already-ingested chunks (resume-safe). Returns chunk list, offsets, compact `palette`, and the 5-field flat draft schema (`start`, `end`, `spk`, `track`, `text`; optional `kind`, `language`).
2. **Ingest** (one chunk per call; prefer a stateless sub-agent per chunk on long videos):
   ```text
   subcli transcribe ingest --for <video> --chunk 0 --input draft_000.json
   ```
   - Accepts either a JSON array of segments or `{"language", "speakers", "segments"}`.
   - Strict Pydantic validation (exit 2 with line/column or segment index on malformed JSON, invalid `MM:SS.mmm`, `end <= start`, or out-of-range start).
   - Blocked chunk recovery: `subcli transcribe ingest --for <video> --chunk N --local-fallback`.
3. **Assemble**:
   ```text
   subcli transcribe assemble --for <video>
   ```
   - Writes `01_raw.json` with `source.provider = "host_agent"` and `has_word_timestamps = false` (pass `--allow-partial` only when explicitly approved).
   - Progress persists across sessions and surfaces in `subcli resume-brief`.

### Local & Cloud Audio ASR
- `qwen3-asr` (`align-qwen`), `faster-whisper` (`local-asr`), `funasr` (`local-asr`): run in short-lived isolated subprocesses so GPU VRAM is freed on exit.
- `deepgram` (`DEEPGRAM_API_KEY`) / `assemblyai` (`ASSEMBLYAI_API_KEY`): honor `allow_cloud_upload`, `max_retries_per_chunk`, and `max_cloud_tokens_per_run`.

## Audio Preprocessing & Alignment Routing

- **5.1 / 7.1 Center channel**: pass `--center-channel` on `transcribe` or `align` to extract channel `c2` into a separate `*_center.wav` cache (rejected with `CENTER_CHANNEL_UNAVAILABLE` if fewer than 3 channels).
- **Vocal separation**: `--vocal-sep` runs Demucs on stereo audio first, caches `stems/vocals_stereo.wav`, and shares it between `transcribe` and `align`.
- **VAD**: `align` and `refine-timing` prefer cached Silero VAD ONNX (`align-qwen`) and transparently fall back to RMS VAD.
- **Track-grouped alignment**: `align` processes each `track` independently and chunks windows (`qwen3`: 240s max; `ctc`: 60s max), flagging cross-track overlap with `ext.overlapping_tracks = true`.
  - `qwen3` (default for 11 supported languages: `zh`, `en`, `ja`, `ko`, `yue`, `fr`, `de`, `es`, `ru`, `ar`, `pt`).
  - `ctc` (Meta MMS-FA fallback for other languages or ultra-fine timing).
  - `anchor` (recommended after `gemini` / `host_agent` when `has_word_timestamps = false`).
  - `dtw` (monotonic weighted character DTW against local anchor words).
  - `--degrade`: linearly interpolates word boundaries and marks `alignment_status = "interpolated"` when the requested env is missing.

## Managed Environments, Models & Async Jobs

- **Envs** (`~/.local/share/subcli/envs/`): `align-qwen`, `align-ctc`, `local-asr`, `vocal-sep`, plus portable `ffmpeg` (SHA-256 verified when configured/published).
  - `subcli env status` · `subcli env install <extra> --cuda auto --async` · `subcli env remove <extra>`
- **Models**: `subcli models status` · `subcli models pull <name> --async` (honors `HF_ENDPOINT`).
- **Async jobs**: append `--async` to long commands to get a `job_id`.
  - `subcli status --job <id>` (probes PID liveness; dead jobs flip to `crashed`).
  - `subcli wait --job <id> --timeout <sec>`
  - `subcli cancel <id>` (terminates isolated process tree safely and cleans `.part` files).
  - `subcli resume-brief` (workspace overview including `host_agent` progress and stale flags).
