# Providers, Profiles and Cloud Safety

## Profiles (merged from CLI > project config.toml > user config > defaults)

| Profile | Provider | Modality | Vocal sep | Align | Use when |
| --- | --- | --- | --- | --- | --- |
| `live_concert` | gemini | video 1 FPS | pre_align | anchor | Cloud multimodal available, need visual cues/speakers |
| `live_concert_agent` | host_agent | video / audio / audio+keyframes | pre_align | anchor | Host agent has native multimodal input, no API key needed |
| `live_concert_local` | qwen3-asr | audio | pre_transcribe | direct | Offline, no multimodal key, or `allow_cloud_upload=false` |
| `podcast` | qwen3-asr | audio | off | direct | Pure speech talk |
| `fast_draft` | faster-whisper small | audio | off | dtw | Quick rough draft |

`--profile auto` routes to `live_concert_local` automatically when `allow_cloud_upload=false` or
`GEMINI_API_KEY` is missing. Never enable cloud upload without the user's transcription-gate approval.

## Provider adapters

- `gemini`: uploads compressed/proxy chunks via File API, registers URIs in
  `remote_files.json`, stitches chunks at overlap midpoints with IoU + fuzzy-text dedupe,
  supports known-role anchoring via `palette.json`. New speakers found in a chunk get local ids
  `cN_spk_M` and `visual_cue`; merge them in a single `proofread` patch with `merge_speakers`.
- `qwen3-asr` / `faster-whisper` / `funasr`: isolated envs (`align-qwen`, `local-asr`).
- `deepgram` / `assemblyai`: cloud ASR via `DEEPGRAM_API_KEY` / `ASSEMBLYAI_API_KEY`; respect
  `allow_cloud_upload` and budget caps (`max_retries_per_chunk`, `max_cloud_tokens_per_run`).
- `host_agent` three-step inversion-of-control protocol (no cloud API key):
  1. `subcli transcribe prepare --for <video> --provider host_agent --modality video|audio|audio+keyframes --max-chunk-mb 12`
     cuts silence-valley chunks with bitrate caps and optional labeled keyframe contact sheets, skips already
     ingested chunks for resume, and returns `palette` plus the 5-field flat draft schema (`start`, `end`, `spk`, `track`, `text`).
  2. `subcli transcribe ingest --for <video> --chunk N --input draft.json` validates strictly (exit 2 on bad JSON
     or timestamps) and stores chunk draft; use `--local-fallback` to backfill a blocked chunk locally.
  3. `subcli transcribe assemble --for <video>` stitches with the same midpoint overlap dedupe and local speaker
     collection as `gemini`, producing `01_raw.json` with `provider="host_agent"` and `has_word_timestamps=false`.
- Surround 5.1/7.1 sources: pass `--center-channel` on `transcribe` / `align` to extract center channel `c2`
  into a separate `*_center.wav` analysis cache (rejected on mono/stereo audio).
- Alignment runs grouped by `track` with chunked windows (`qwen3` 240s / `ctc` 60s) and flags
  cross-track overlaps via `ext.overlapping_tracks = true`.
- Video chunking uses silence valleys and snaps to shot cuts on non-VFR long videos; Silero VAD is
  used when the ONNX model is cached in `align-qwen`, falling back cleanly to RMS VAD.

## Policy block recovery (exit 25 CHUNK_BLOCKED_BY_POLICY)

Completed chunks stay cached and the chunk plan is saved in `chunks/gemini_state.json`.
Run `subcli transcribe --for <video> --fill-blocked-chunks` to transcribe only blocked chunks with
the local engine and stitch them into the same `01_raw.json`. Do not retry the blocked chunk on
the cloud provider.

## Async jobs

`--async` returns a `job_id`. Poll `subcli status --job ID` (PID liveness check flips dead jobs to
`crashed`), block with `subcli wait --job ID --timeout N`, and kill with `subcli cancel ID`
(terminates process tree and removes `.part` files). Use `--resume` for transcribe cache reuse.

## Missing dependencies

Exit 10 payload lists install command and degrade options. Available env groups:
`align-qwen`, `align-ctc`, `local-asr`, `vocal-sep`, plus `ffmpeg` (portable static build).
Models are explicit: `subcli models status` / `subcli models pull NAME --async`. Never pip install
into the core environment.
