# Canonical IR, Workspace & Patch Protocol

## Isolated Workspace Layout

Every video gets its own directory under `<workspace_root>/runs/{safe_slug}_{fingerprint8}/` (defaults to `.subwork/runs/...`; configurable via `[workspace].root` in `config.toml`; never edit files inside manually):

```text
01_raw.json       # transcribe / transcribe assemble
02_proposed.json  # reconcile --propose
03_resolved.json  # patch (mode: reconcile_resolve)
04_aligned.json   # align / resegment / pre-freeze proofread patch
05_timed.json     # refine-timing (sets manifest.frozen = true)
06_translated.json # patch (mode: translate_only)
07_formatted.json # format-layout
fx_plan.json      # per-video FX config (written by suggest-fx; user/agent-editable, preserved in L3 state)
manifest.json     # stage hashes, upstream_hash, revision, stale flags, frozen
patches/          # rev_XXXX.json (audit log) + rev_XXXX.before.json.gz (gzip rollback state; legacy .json still read)
glossary.json     # optional workspace-level glossary seeded from transcribe --keyterms (project-root glossary.json takes precedence)
stems/           # L2: vocals_stereo.wav shared across transcribe and align
chunks/meta/      # L2: reusable JSON caches (index.json, gemini_state.json, host_agent plan/ingested drafts)
chunks/media/     # L1: disposable proxy/audio slices and keyframe sheets
review_clips/     # L1: disposable spot-check clips
remote_files.json # L0: Gemini File API resources pending cleanup
burn_stage/       # L0: ASCII-only staging dir holding sub.ass and fonts/
```

**Tiered cleanup & GC**:
- `subhue cleanup --for <video> --level scratch` (default): removes only L0 (`burn_stage/`, `burn_stage_preview/`, `*.part`, `*.tmp*`); add `--include-remote` to delete tracked Gemini File API files.
- `--level media`: also removes L1 (`chunks/media/`, `review_clips/`, legacy media slices), preserving `chunks/meta/` JSON caches, `stems/`, and all IR/patch snapshots.
- `--level stems`: also removes L2 `stems/` (re-aligning will re-run vocal separation).
- `--level all`: purges the entire run directory (explicit opt-in only; blocked if a job is running).
- Add `--dry-run` to preview `would_free_bytes` and `preserved_capabilities` without deleting.
- `subhue gc [--dry-run] [--media-ttl-days N] [--stems-ttl-days N] [--max-cache-gb G]` applies `[retention]` TTL + LRU across all non-active runs (never deletes L3 IR snapshots, `patches/`, or `chunks/meta/`).

**Stale propagation**: Writing any stage marks all existing downstream stages `stale: true`. `patch`, `export`, `burn`, and `mux` reject stale inputs with exit code `2` (`STALE_SNAPSHOT`). Fix by re-running the affected downstream stages—never by editing `manifest.json`.

## IR v1.0.0 Invariants

- Timestamps are integer milliseconds: `0 <= start_ms <= end_ms <= duration_ms + 500`.
- `segments[].text` and `translations[lang]` hold **logical text only**—never insert `\n`. Soft line breaks live solely in `layout.orig_breaks` and `layout.tr_breaks[lang]` as Unicode grapheme indices.
- `color_spans` and `translation_color_spans` index Unicode grapheme clusters (`regex \X`):
  `{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE22", "#FFEE55"]}` (multiple colors define gradient stops in declaration order).
- `kind`: `speech` | `singing` | `sound_event` | `music`; `text_source`: `asr` | `reference` | `manual`.
- Every ID in `segments[].speaker_ids` must exist in top-level `speakers`.
- Status fields under `ext`: `alignment_status` (`aligned` | `interpolated` | `coarse` | `stale`), `color_spans_dirty` (`bool`), `overlapping_tracks` (`bool`).
- `media` records coded and effective display geometry (`rotation`, `sar`, `display_width`, `display_height`, `aspect_profile`), `is_vfr`, `is_hdr`, `audio_channels`, and `audio_start_offset_ms`.

## Patch Protocol

`mode` goes **inside the JSON file** (CLI command: `subhue patch --for <video> --file <patch.json|-> [--dry-run]`, pass `-` to read from stdin):

```json
{
  "base_revision": 3,
  "mode": "reconcile_resolve",
  "operations": [
    {"op": "adopt_proposal", "proposal_id": "prop_012", "fields": ["text", "color_spans", "translation"]},
    {"op": "reject_proposal", "proposal_id": "prop_013"},
    {"op": "set_text", "seg_id": "seg_0015", "text": "corrected lyric", "kind": "singing", "lang": "zh-CN", "translation": "optional inline translation", "color_spans": []},
    {"op": "set_timing", "seg_id": "seg_0015", "start_ms": 12000, "end_ms": 15800},
    {"op": "accept_review", "seg_id": "seg_0483", "codes": ["SPEECH_LONG_CUE", "STRETCHED_WORD"], "reason": "verified comedic pause"},
    {"op": "clear_review", "seg_id": "seg_0483"},
    {"op": "delete_segment", "seg_ids": ["seg_0384", "seg_0385"]},
    {"op": "add_segment", "start_ms": 42000, "end_ms": 43100, "text": "Are you ready?", "kind": "speech", "track": 1},
    {"op": "set_color_spans", "seg_id": "seg_0015", "color_spans": [{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE22"]}]},
    {"op": "set_speaker_ids", "seg_id": "seg_0015", "speaker_ids": ["spk_0", "spk_1"]},
    {"op": "set_translation", "seg_id": "seg_0015", "lang": "zh-CN", "text": "译文", "translation_color_spans": []},
    {"op": "set_translation_color_spans", "seg_id": "seg_0015", "lang": "zh-CN", "translation_color_spans": []},
    {"op": "add_speaker", "speaker_id": "spk_2", "name": "Guest", "color": "#44DDFF", "visual_cue": "blue jacket"},
    {"op": "rename_speaker", "speaker_id": "spk_0", "name": "Singer A"},
    {"op": "merge_speakers", "from_speaker_id": "c1_spk_0", "to_speaker_id": "spk_1"},
    {"op": "merge_segments", "seg_ids": ["seg_0015", "seg_0016"]},
    {"op": "split_segment", "seg_id": "seg_0015", "split_before_word": 6, "preserve_alignment": true},
    {"op": "split_segment", "seg_id": "seg_0015", "split_grapheme": 6}
  ]
}
```

- **`split_segment` timing priority**: (1) `split_before_word` or word-boundary-aligned `split_grapheme`/`parts` preserves `words`, exact `start_ms`/`end_ms`, and `alignment_status`; (2) explicit `start_ms`/`end_ms` in `parts` marks `coarse` + `align_note="manual_timing"`; (3) fallback grapheme-proportional estimate marks `coarse`. Set `preserve_alignment: false` only to force proportional splitting.
- **Language-agnostic DP & agent-guided semantic resegmentation**: `subhue resegment --strategy auto` runs an exact global DP segmenter combining universal Unicode punctuation & paired-bracket protection (`《》` / `「」` / `『』` / `()` / `“”` / `«»`), continuous inter-word pauses, pre-boundary final-word lengthening, optional cached multilingual ONNX boundary/punctuation probabilities (`punct-multilingual-small` default or `punct-multilingual-base`; `--boundary-model <dir>|--no-boundary-model`), optional acoustic prosody from cached 16 kHz WAV (70 ms sustained energy-valley + voiced pitch-reset, auto-attenuated by SNR/BGM; `--use-prosody|--no-prosody`), and density-scaled cached shot cuts (combined acoustic/visual bonuses are capped at `<= 1.5` when punctuation exists and `<= 4.0` otherwise). `--regroup` (auto-enabled by `--style commentary`, which also sets `pause_ms=700, max_duration_ms=7500, merge_short=True`) re-balances words across bad ASR chunk seams with `lineage`. `--strategy agent --prepare [--only-long]` now emits ready-to-apply `suggested_groups`, `boundary_warnings` (`CROSS_CUE_BRACKET_SPLIT` / `LOW_SCORE_BREAK`), `scorer_mode`, and `prosody_scorer` alongside word indices, so agents only adjust flagged breaks before running `--apply boundaries.json` (accepting either `{"base_revision": N, "splits": [{"seg_id": "seg_0001", "split_before_words": [6]}]}` or contiguous inclusive `{"base_revision": N, "groups": [{"from": 0, "to": 4}, {"from": 5, "to": 10}]}` / `[seg_id, word_index]` pairs). `--dry-run` previews `cues_preview` even while frozen, and `--from-aligned` / `--reset` retries from the saved pre-resegment `04_aligned` backup.
- **Keyterm-echo cleanup & cross-cue lint**: `subhue drop-keyterm-echoes --for <video> [--dry-run]` removes both `transcribe_report.keyterms_echoes` and tail keyword-list `KEYTERMS_ECHO` hits via frozen-safe `proofread` `delete_segment`. `lint` also emits info-level `CROSS_CUE_BRACKET_SPLIT` when consecutive cues split a paired delimiter across boundaries.
- **In-process stale re-alignment & warm NDJSON session**: pass `--realign-stale` to `subhue patch` (`proofread` mode) to automatically run scoped `align --only-stale` in the same process when `set_text` leaves stale segments. For batch/multi-step agent workflows, `subhue serve [--keepalive|--no-keepalive]` keeps Python imports and worker subprocesses warm over newline-delimited JSON on stdin/stdout:
  ```json
  {"id": "1", "argv": ["view", "--for", "video.webm", "--compact"]}
  {"id": "2", "argv": ["patch", "--for", "video.webm", "--file", "p.json", "--realign-stale"]}
  {"id": "3", "cmd": "quit"}
  ```
  Each response line emits `{"id": "...", "ok": true, "exit_code": 0, "duration_ms": 42, "result": {...}}`.
- **Unmatched vocal candidates to patch**: after `subhue align-lyrics --for <video> --ref <lyrics.txt> --scan-unmatched auto`, run `subhue inspect --for <video> --unmatched-emit-patch add_unm.json [--unmatched-ids unm_001,unm_003]` to generate a draft `proofread` patch using `add_segment` (preserving all existing `seg_id`s and sorting by `start_ms`).

### Mode Permissions

| Mode | Allowed Operations | Structural Freeze |
| --- | --- | --- |
| `reconcile_resolve` | `adopt_proposal`, `reject_proposal`, `set_text`, `set_color_spans`, `set_translation`, `set_translation_color_spans`, `set_speaker_ids`, `rename_speaker`, `add_speaker` | Runs on `02_proposed` → `03_resolved` |
| `translate_only` | `set_translation`, `set_translation_color_spans`, `rename_speaker` | Locked (`05_timed` / `06_translated` → `06_translated`) |
| `proofread` | All ops above plus `merge_speakers`, `merge_segments`, `split_segment`, `delete_segment`, `add_segment`, `set_timing`, `accept_review`, `clear_review` | Reads/writes latest fresh stage (`04_aligned` → `04_aligned`, `05_timed`/`06_translated` → `06_translated`, earlier → `03_resolved`); `merge_segments` / `split_segment` blocked once `manifest.frozen = true`, while `delete_segment` / `add_segment` (no existing ID renumbering), `set_timing`, and review waivers stay allowed |

### Optimistic Locking, Adoption & Rollback

- **Always dry-run first**: `subhue patch --for <video> --file patch.json --dry-run`.
- **`set_text` safety**: identical text edits are clean no-ops unless inline `translation` / `translation_color_spans` is also supplied; edits that only change punctuation, casing, or hyphenation/spacing (`Souls like` → `Souls-like`) remap existing `words` timestamps in place without marking alignment stale. Empty `color_spans` are never flagged `COLOR_SPANS_DIRTY` by `set_text`, `merge_segments`, `split_segment`, or `lint`. When `proofread` leaves stale alignments, `patch` returns `next_action` pointing to `align --scoped --only-stale` (or pass `--realign-stale` to run it immediately in-process).
- `base_revision` must match the latest `revision` returned by `view`. On `REVISION_CONFLICT` (exit 2), re-read via `view` and rebuild—never force overwrite.
- **1:N adoption** splits the source segment into proposed lines with non-overlapping placeholder times proportional to grapheme length and sets `alignment_status = "coarse"`.
- **N:1 adoption** merges fragments across the combined time span. Always follow with `align` to refine word boundaries.
- **Undo**: `subhue rollback --for <video> --to-rev N` restores `rev_(N+1).before.json` losslessly and reports `note` clarifying the affected stage and stale downstream state. Inspect changes between revisions or stages with `subhue diff --for <video> [--rev-a A --rev-b B | --stage S]`.
- **Unfreeze structure**: `subhue unfreeze --for <video>` clears `manifest.frozen` when structural `merge_segments` / `split_segment` edits are intentionally needed after `refine-timing` (downstream stages must be re-run afterward).
- **Bulk timestamp shift**: `subhue shift --for <video> --offset-ms <N> [--section MM:SS-MM:SS]` shifts all cues (or cues inside a section) by a constant non-zero millisecond offset without manually patching each segment.

## Reading Word Timestamps & External Renderer Contract

Never read `.subwork/runs/<run>/04_aligned.json` directly. Use the public CLI interfaces:

- **Windowed inspection**: `subhue view --for <video> [--stage STAGE] --with-words [--window START:END]` returns full word dicts (defaulting to the latest fresh stage including `07_formatted`); adding `--compact` returns compact `[text, start_ms, end_ms]` tuples plus `alignment_status` and `word_count` per segment.
- **Stable export contract**: `subhue export --for <video> --format json|jsonl [--with-words/--no-with-words] [--compact-words] [--out path]` exports aligned/translated cues for custom ASS or external renderers without running font checks or ASS compilation:

```json
{
  "schema_version": "1.0.0",
  "stage": "04_aligned",
  "revision": 3,
  "translation_language": "zh-CN",
  "segments": [
    {
      "id": "seg_0001",
      "start_ms": 240,
      "end_ms": 1860,
      "text": "Have you ever asked yourself",
      "translation": "你有没有问过自己",
      "translations": {"zh-CN": "你有没有问过自己"},
      "kind": "speech",
      "track": 0,
      "speaker_ids": [],
      "color_spans": [],
      "translation_color_spans": {},
      "words": [{"text": "Have", "start_ms": 240, "end_ms": 400}]
    }
  ]
}
```

Use `--format jsonl` for one segment JSON object per line, or `--compact-words` for `[text, start_ms, end_ms]` tuples.
