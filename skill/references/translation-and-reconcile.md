# Reference Reconciliation and 1:1 Translation

## Reference lyric format

Plain lines are lyrics/script; optional features:

- Color markup: `[color=#FFEE22]text[/color]`, gradient `[color=#FFEE22,#FFEE55]text[/color]`,
  relay `[color=#FFEE22]A[/color][color=#FFEE55]B[/color]` (colors keep playback order).
- Translation pairing: `orig || translation`, `orig | translation`, a following `tr: ...` line,
  or a following line starting with `>` / `>>`. Translations may carry their own `[color=...]`.
- Optional timing prefix: `[00:42.10]` or `[00:42.10-00:46.00]`.
- Lines starting with `#` or `//` are comments.

## reconcile --propose

Outputs `02_proposed.json` with proposals only; main segments are untouched. Matching uses
phonetic normalization (pinyin, kana romaji, English loanword aliases such as ラヴ↔love) with
iterative masked Smith-Waterman so repeated choruses are matched across up to 3 rounds.

`mapping_type`:
- `1:1` — one segment ↔ one reference line.
- `N:1` — several short ASR fragments merge into one reference line.
- `1:N` — one long glued segment splits into multiple reference lines.

Flags to inspect in `view --with-ref`:
- `low_phonetic_score` (< 0.65): possible live lyric change or mishearing; check the text.
- `repeated_ref_lines`: reference line appears multiple times; proposals are paired by time order.
- `color_speaker_count_mismatch`: reference colors expect more singers than assigned speakers;
  verify staging via `preview-frame` (or hand a frame path to the user if you have no vision).
- `wide_time_span`: N:1 merge spans too much time; likely wrong repeated-chorus pairing.
- Summary also lists `unmatched_ref_lines` (ad-libs or cut lyrics).

## Adjudication rules

1. Phonetics and time both align → `adopt_proposal`.
2. Live deviation / MC / cut section → `reject_proposal` (keep ASR text, or `set_text`).
3. Singer changed or fewer singers → adopt text/color but `set_speaker_ids` to match staging.
4. Incorrect reference translation → adopt text/color, then rewrite `translation` in the same patch
   (use `fields` to limit what is adopted if needed).
5. In doubt about staging or who sang a line, export a frame with `preview-frame --at MM:SS` and
   inspect it; if you cannot see images, give the user the path to confirm before resolving.

After `reconcile_resolve`, `align` runs on `03_resolved`. `refine-timing` freezes segment count and
ids — after that, never merge/split.

## Strict 1:1 translation

- Call `view --compact --window START:END` (30–50 segments per batch). The response includes
  revision, previous 5 translated context segments, next 3 original lookahead lines, and glossary.
- Use lookahead to choose pronouns/tone; **never write translations for lookahead segments**.
- Write exactly one translation per segment (`translations["zh-CN"]`). Never reorder or merge
  across segments. For inverted word order use forward-flowing phrasing with anaphora.
- If a line is split among multiple singers inside one segment, provide
  `translation_color_spans` matching the translated word order.
- Always include `"base_revision": <revision from view>` and `"mode": "translate_only"`.
- On `REVISION_CONFLICT` re-run `view` (do not force). Use `--dry-run` for a preview.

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

## Layout and lint

`format-layout` is non-destructive: it only writes `layout.orig_breaks` / `layout.tr_breaks`
(with aspect-aware line limits and CJK kinsoku rules), absorbs flicker gaps <200ms, and pads
very short segments to 600ms. It never edits `text` or `translations`.
Then run `lint --strict`: review hallucination patterns, repeat loops, high CPS, flicker,
same-track overlap, missing translations, `color_spans_dirty`, stale alignment, and fonts.
`inspect --codes HIGH_CPS,MISSING_TRANSLATION` pulls affected segments quickly.
