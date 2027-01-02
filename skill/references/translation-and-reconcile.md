# Reference Reconciliation, Translation, Layout & Lint

## Reference Lyric Syntax

Plain lines represent spoken/sung lines. Optional markup:

- **Single color**: `[color=#FFEE22]text[/color]`
- **Gradient**: `[color=#FFEE22,#FFEE55]text[/color]` (declaration order sets gradient direction)
- **Relay colors**: `[color=#FFEE22]A[/color][color=#FFEE55]B[/color]`
- **Paired translation**: `orig || tr`, `orig | tr`, a following `tr: ...` / `译文: ...` line, or a following `>` / `>>` line (translations accept `[color=...]` markup as well).
- **Timestamp prefix**: `[00:42.10]` or `[00:42.10-00:46.00]`
- **Comments**: lines starting with `#` or `//`
- **Format flag (`--ref-format`)**: Before running `reconcile` or `transcribe --skip-transcribe`, inspect the first lines of the reference file and pass `--ref-format` explicitly:
  - `inline` (default): explicit separators/prefixes (`||`, ` | `, `>>`, `> `, `tr:`, `译文:`). Never guesses or merges plain adjacent lines.
  - `interleaved`: strict alternating `orig` / `translation` line pairs (ignoring blank lines and comments). Errors on odd line count instead of silently shifting translations.
  - `monolingual`: every content line is an independent original line.
  - If a file mixes translated and untranslated lines irregularly, normalize it to `||` in a scratch copy before invoking the CLI.

## Reconciliation (`reconcile --propose`)

`subhue reconcile --for <video> --ref lyrics.txt --propose` writes `02_proposed.json` **without mutating segments**. Matching runs iterative masked Smith-Waterman (up to 3 rounds for repeated choruses) over phonetic tokens (pinyin, kana romaji, Hangul RR, Cyrillic/Arabic romanization, accented Latin folding, and English loanword aliases such as `ラヴ` ↔ `love`) with a time-monotonicity / span-jump penalty (`MAX_SPAN_MS = 180s`).

### Mapping Types & Flags

- `1:1` — one segment ↔ one reference line.
- `1:N` — one glued ASR segment splits into multiple reference lines.
- `N:1` — fragmented ASR segments merge into one reference line.

Inspect proposals via `subhue view --for <video> --with-ref`:

| Flag | Meaning | Action |
| --- | --- | --- |
| `low_phonetic_score` | Match score < 0.65 | Verify live lyric change vs mishearing |
| `repeated_ref_lines` | Identical line appears multiple times | Check time order against chorus repetitions |
| `color_speaker_count_mismatch` | Markup lists more colors than assigned speakers | Inspect staging with `preview-frame --at MM:SS` |
| `wide_time_span` | `N:1` spans > 180s | Likely mismatched across separate choruses; do not blind-adopt |
| `unmatched_ref_lines` (summary) | Ref lines never claimed (including conflict drops) | Expected for cut sections or unscripted ad-libs |

### Adjudication Rules

1. Phonetics and timing match → `adopt_proposal`.
2. Live lyric deviation, MC talk, or cut verse → `reject_proposal` (keep ASR or apply `set_text`).
3. Changed singer or fewer singers → adopt `text`/`color_spans`, then override via `set_speaker_ids`.
4. Wrong reference translation → limit `fields` (or adopt and override with `set_translation` in the same patch).
5. Uncertain staging → `subhue preview-frame --for <video> --at MM:SS`; text-only agents send the PNG path to the user before committing.

Run `align` on `03_resolved`, then `refine-timing` (which locks `singing` line boundaries unless `--no-lock-singing` and sets `manifest.frozen = true`).

## Strict 1:1 Translation

Skip this step when the inferred `display_mode` is `original_only` (e.g., user wants same-language subtitles such as English captions for an English video). If the user only says "make subtitles" and the source language differs from the user's language, confirm `bilingual` vs `original_only` vs `translated_only` at the transcription gate before translating.

Fetch 30–50 segments per batch:

```text
subhue view --for <video> --compact --untranslated-only --limit 40 --context 5 --lang zh-CN
```

The response includes current `revision`, up to 5 prior translated context lines (plus `unclosed_quotes_in_context` when quotes like `『` remain open across the batch boundary), 3 original lookahead lines, `total_untranslated` / `remaining_untranslated`, and merged `glossary.json` (workspace-level seeded from `transcribe --keyterms` + project-root overrides). You can still pass `--window START:END` explicitly.

- Use lookahead for pronouns/register only—**never** output translations for lookahead segments.
- Produce exactly one `translations[lang]` entry per `seg_id`. Do not reorder or merge across segments; handle inverted word order via forward-flowing phrasing and anaphora.
- **Speaker separation rule**: never combine lines spoken by different speakers into one subtitle cue. Split sequential turns into separate segments; for overlapping speakers, assign the first to `track: 0` (bottom) and the second to `track: 1` (top `\an8`); only use `/` as a fallback when splitting is truly infeasible.
- When a segment switches singers mid-line, include `translation_color_spans` aligned to the translated word order.
- Always submit with `"mode": "translate_only"` and `"base_revision": <revision from view>`.

### Semantic Quality Checklist
- **Negation & visual context**: double-check negative forms, idioms, and object gags against the video frame (e.g., verify whether a prop is present or missing rather than translating by intuition).
- **Character names & consistency**: keep proper nouns, character names, honorifics, and recurring catchphrases consistent across the whole run (prefer `glossary.json` and on-screen credits/CAST frames over phonetic ASR guesses).
- **Natural spoken register**: match tone and pacing to the speaker and genre (crisp conversational phrasing for comedy/essays; poetic/singable flow for lyrics) instead of literal word-for-word translationese.
- **Concise readability**: keep lines tight enough to read in one glance without sacrificing meaning; keep full punctuation in IR (trailing/inner punctuation cleanup happens only at render time via `FxPlan`).

```json
{
  "base_revision": 12,
  "mode": "translate_only",
  "operations": [
    {
      "op": "set_translation",
      "seg_id": "seg_0015",
      "lang": "zh-CN",
      "text": "（闪闪发光 闪闪发光）",
      "translation_color_spans": [
        {"start_grapheme": 0, "end_grapheme": 11, "colors": ["#FFEE22", "#FFEE55"]}
      ]
    }
  ]
}
```

## Non-Destructive Layout & Lint

`subhue format-layout --for <video> [--aspect landscape|portrait|square] [--fx-plan PATH] [--max-units <float>] [--orig-max-units <float>] [--tr-max-units <float>]` writes **only** `layout.orig_breaks` / `layout.tr_breaks`:
- Base limits (`LINE_LIMITS` / `SPEECH_MAX_UNITS`): `24` / `12` / `15` for singing and `30` / `16` / `20` balanced two-line caps for long `speech` cues (`landscape` / `portrait` / `square`).
- **Dynamic sizing**: scales from true aspect ratio when `display_width / display_height` deviates > 12% from the nominal ratio, or computes real per-line pixel budgets for `orig` and `tr` separately when `--fx-plan` is supplied or `<workspace>/fx_plan.json` exists (using `safe_zones`, `margin_h`, `font_size`, and `spacing`).
- Respects CJK kinsoku rules, avoids splitting Latin/katakana words or numbers, prioritizes comma/pause boundaries, absorbs flicker gaps < 200ms, and pads ultra-short cues to 600ms. It never alters `text` or `translations`.

## Timing Refinement SOP (Fast Singing / Live Choruses)

After `align`, run `subhue lint --for <video>` (or `subhue inspect --for <video>`). Prioritize reviewing any segment flagged with:

- `ALIGN_COLLAPSED` — forced aligner collapsed the span (`align_note: "collapsed_span"`).
- `ALIGN_LONG_CUE` — singing cue > 6s (often trailing crowd cheer or swallowed neighbor).
- `HIGH_CPS` / `LOW_CPS` / `FLICKER` — abnormally squeezed or stretched cue.

Cross-check suspect windows using `align --aligner ctc` (when `align-ctc` env is installed), short overlapping ASR slices, or 50ms vocal-stem RMS energy valleys. For a constant global or section-wide offset (e.g. re-encoded audio delay), prefer `subhue shift --for <video> --offset-ms <N> [--section MM:SS-MM:SS]` over per-line edits. For uncertain live MC, English hooks, or crowd calls, never trust raw ASR blindly—use `subhue review-clips --for <video> --range <start>-<end> --modality audio` (or `audio+keyframes` / `--cross-check`) to export compact verification clips and inspect them directly. Apply verified fixes through `subhue patch` (`"mode": "proofread"`, `"op": "set_timing"` with `start_ms` / `end_ms`) rather than editing stage JSON by hand, then re-run `format-layout` before `preview-frame` or `burn`.

Run `subhue lint --for <video> [--fx-plan PATH] --strict [--fail-on-warning]` (auto-loads `<workspace>/fx_plan.json` if present, or use `--font <name>` when no plan file exists; `--strict` fails on errors/stale snapshots, add `--fail-on-warning` to also fail on warnings) to validate split `font` / `translation_font` / `accent_font` glyphs without false `MISSING_FONT` warnings, and drill in with `subhue inspect --for <video> --codes CODE1,CODE2 --limit 50 [--emit-patch draft.json]` (also surfaces `keyterms_suspects` from `transcribe_report`).

| Code | Severity | Meaning |
| --- | --- | --- |
| `EMPTY_TEXT` | error | Blank segment text |
| `ZERO_DURATION` | error | Non-positive segment duration (`end_ms <= start_ms`, invisible in ASS) |
| `COLOR_SPAN_OUT_OF_RANGE` / `TRANSLATION_COLOR_SPAN_OUT_OF_RANGE` | error | Span exceeds grapheme length |
| `SAME_TRACK_OVERLAP` | error | Overlapping cues on the same `track` |
| `HALLUCINATION` / `REPEAT_LOOP` | warning | Likely ASR silence boilerplate or repetition loop |
| `KEYTERMS_ECHO` | warning | ASR keyterm prompt-echo or tail keyword-list hallucination; remove via `drop-keyterm-echoes` or waive if spoken |
| `STRETCHED_WORD` | warning | Speech word spanning ≥ 3s (≥ 65% of segment) or sparse ≥ 7s segment with ≤ 4 words (includes `suggested_command`) |
| `ZERO_DURATION_WORD` | warning | Word token with `end_ms <= start_ms`; inspect or re-align via `suggested_command` |
| `INTERNAL_WORD_GAP` | warning | Adjacent words inside a speech cue separated by ≥ 2000ms (check audio or re-align) |
| `TIMING_SQUEEZE` | warning | Short cue (`< 1200ms`, `orig_cps >= 35`) squeezed directly adjacent to a `STRETCHED_WORD` / `ALIGN_COLLAPSED` cue |
| `SPEECH_LONG_CUE` | warning | Speech cue exceeds maximum comfortable duration threshold |
| `GLOSSARY_TERM_LEAK` | info | Chinese translation retains untranslated Latin token matching a seeded `glossary.json` / keyterm root |
| `SPLIT_TR_IMBALANCE` | info | Long cue (`>= 4s`) with short translation (`<= 4` chars) followed immediately by `< 1.2s` cue at `tr_cps > 10` |
| `DANGLING_PERIOD` | info | Non-CJK speech cue ending with a dangling connector/function word and period |
| `CROSS_CUE_BRACKET_SPLIT` | info | Consecutive cues split a paired delimiter (`()` / `《》` / `「」` / `“”` etc.) across boundaries |
| `LOW_CONFIDENCE` | warning | Segment confidence `< 0.55` or word confidence `< 0.40` (when emitted by providers like `faster-whisper`, `deepgram`, `assemblyai`); verify with `review-clips` |
| `FLICKER` / `HIGH_CPS` | warning | Very short cue or reading speed over threshold |
| `MISSING_TRANSLATION` | warning | Missing target translation entry |
| `TRANSLATION_EQUALS_SOURCE` | info | Target translation matches source verbatim (confirm intentional) |
| `COLOR_SPANS_DIRTY` / `ALIGNMENT_STALE` | warning | Needs re-coloring or re-alignment (common after `import-sub`) |
| `STALE_STAGE` | warning | Downstream snapshot older than upstream |
| `MISSING_FONT` / `FONT_FALLBACK` | warning | Configured font or glyphs missing |
| `SHORT_SEGMENT` / `NO_ALIGNMENT` / `OVERLAPPING_TRACKS` / `RELAY_COLOR_NO_TR_SPANS` | info | Advisory cues for timing, multi-track review, or relay-colored lines lacking `translation_color_spans` |
| `UNBALANCED_QUOTES` | info | Mismatched typographic/CJK quote pairs (`“”`, `‘’`, `《》`, `「」`, `『』`) in original text or translation |
| `ORIG_HIGH_CPS` | info | In `bilingual` mode, source audio speech rate exceeds the threshold while `HIGH_CPS` checks the target translation |
| `FX_SPEECH_GLOW` / `FX_TRANSLATION_COLOR` / `FX_TRANSLATION_MIRROR` / `FX_SYSTEM_DEFAULT_FONT` / `FX_PUNCT_CLEANUP_OFF` | info | Advisory `lint --fx-plan` checks when an `fx_plan.json` deviates from safe speech presets (common when manually edited) |
| `FX_BASELINE_DRIFT` / `FX_ELEVATED_MARGIN` | warning | Style fields drifted from `manifest.fx_plan_baseline` (written by `suggest-fx`) or subtitle margins are unusually high; also surfaced in `verify --fx-plan` `review_items` — justify with user request or confirmed rendering defect, or restore defaults |
| `FX_ORIG_TOP_NON_SINGING` | info | Non-singing Chinese bilingual project uses `bilingual_order='orig_top'` (source above translation); confirm intentional or switch to `tr_top` |

When `--energy-qa` / `--energy-report` or `--compare-ir` is enabled (`lint`, `verify`, `align-lyrics`), additional acoustic QA codes may be emitted: `START_IN_SILENCE`, `TAIL_TRUNCATED`, `COMPRESSED_SEGMENT`, `ZERO_DURATION_WORD`, and `ALIGNER_DISAGREEMENT` (`> 300ms` boundary drift).
