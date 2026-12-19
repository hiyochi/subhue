# Canonical IR, Workspace and Patch Protocol

## Workspace

- `.subwork/runs/{safe_slug}_{fingerprint8}/` isolates every video. `manifest.json` tracks
  `stages` (`sha256`, `upstream_hash`, `revision`, `stale`), `frozen`, `current_revision`.
- Stage order and files: `01_raw.json` → `02_proposed.json` → `03_resolved.json` →
  `04_aligned.json` → `05_timed.json` → `06_translated.json` → `07_formatted.json`.
- Rewriting any stage marks every existing downstream stage `stale: true`.
  `export`/`burn`/`mux`/`patch` refuse stale input stages with `STALE_SNAPSHOT` (exit 2).
- `patches/rev_XXXX.json` is the append-only audit log; `patches/rev_XXXX.before.json` stores
  the pre-patch snapshot used by `rollback --to-rev N` (N = revision to restore).
- Read-only structure: use `--for VIDEO` or `-w WORK_DIR`. Never edit `.subwork` files by hand.

## IR essentials (schema_version 1.0.0)

- All times are non-negative integer milliseconds; `0 <= start_ms <= end_ms <= duration_ms + 500`.
- `segments[].text` and `translations[lang]` store logical text only. Never include `\n` soft
  wrapping; breaks live in `layout.orig_breaks` / `layout.tr_breaks[lang]` as grapheme offsets
  where each new line begins.
- `color_spans` / `translation_color_spans` use Unicode grapheme cluster indices (`regex \X`).
  A span is `{start_grapheme, end_grapheme, colors: ["#RRGGBB", ...]}`; multiple colors are a
  gradient stop list in playback order.
- `kind`: `speech | singing | sound_event | music`; `text_source`: `asr | reference | manual`.
- `speaker_ids` must exist in top-level `speakers`; `ext.alignment_status` is one of
  `aligned | interpolated | coarse | stale`; `ext.color_spans_dirty` flags color not matching text.
- `media` keeps both coded and effective display geometry (`rotation`, `sar`, `display_width/height`,
  `aspect_profile`), VFR flag, HDR flags and `audio_start_offset_ms`.

## Patch schema

```json
{
  "base_revision": 3,
  "mode": "reconcile_resolve",
  "operations": [
    {"op": "adopt_proposal", "proposal_id": "prop_012", "fields": ["text", "color_spans", "translation"]},
    {"op": "reject_proposal", "proposal_id": "prop_013"},
    {"op": "set_text", "seg_id": "seg_0015", "text": " nuevo texto ", "color_spans": []},
    {"op": "set_color_spans", "seg_id": "seg_0015", "color_spans": [{"start_grapheme": 0, "end_grapheme": 4, "colors": ["#FFEE22"]}]},
    {"op": "set_speaker_ids", "seg_id": "seg_0015", "speaker_ids": ["spk_0", "spk_1"]},
    {"op": "set_translation", "seg_id": "seg_0015", "lang": "zh-CN", "text": "译文", "translation_color_spans": []},
    {"op": "rename_speaker", "speaker_id": "spk_0", "name": "Singer A"},
    {"op": "merge_speakers", "from_speaker_id": "c1_spk_0", "to_speaker_id": "spk_1"},
    {"op": "merge_segments", "seg_ids": ["seg_0015", "seg_0016"]},
    {"op": "split_segment", "seg_id": "seg_0015", "split_grapheme": 6}
  ]
}
```

Mode permissions:
- `reconcile_resolve` (02_proposed → 03_resolved): adopt/reject proposals, text/color/speaker/translation edits.
- `translate_only` (05_timed/06_translated → 06_translated): only `set_translation`,
  `set_translation_color_spans`, `rename_speaker`. Structure and timing are locked.
- `proofread`: everything except merge/split once `manifest.frozen` is true.

Optimistic lock: `base_revision` must equal current `revision` (from `view` output). On
`REVISION_CONFLICT` (exit 2), re-read and rebuild the patch. Always test with `--dry-run` first.

1:N adoption splits the segment into proposed lines with non-overlapping placeholder times
proportional to grapheme length and marks `alignment_status = "coarse"`; N:1 merges fragments
into one line across the full time span. Follow with `align` to refine.
