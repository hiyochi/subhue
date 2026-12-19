# fx_plan, Preview Telemetry, Burn and Mux

## fx_plan.json (declarative — never write ASS tags or clip coordinates)

```json
{
  "version": "1.0.0",
  "display_mode": "bilingual",
  "render_mode": "char",
  "clip_steps": 20,
  "font": "Noto Sans CJK SC",
  "translation_font": null,
  "safe_zones": {"top": 60, "bottom": 120, "left": 80, "right": 80},
  "orig_style": {
    "alignment": 2, "margin_v": 140, "margin_h": 80, "font_size": 64,
    "outline_mode": "outline", "outline_color": "#101010",
    "outline_width": 3.0, "shadow": 1.0, "max_lines": 2, "top_margin_v": 80
  },
  "translation_style": {
    "color_mode": "mirror", "fallback_color": "#FFFFFF", "font_size": 44,
    "outline_color": "#101010", "outline_width": 2.0, "margin_v": 70, "gap": 12
  },
  "layers": {"fx": 0, "tr": 1, "orig": 2, "harmony": 3},
  "collision_avoidance": true,
  "glow_fx": true,
  "translation_language": "zh-CN"
}
```

Key rules:
- `display_mode`: `bilingual | translated_only | original_only`.
- **Gradients**: multi-color spans always become Oklab-interpolated gradients (no muddy gray).
  `render_mode: "char"` (default, per-grapheme inline colors, robust to font fallback);
  `render_mode: "clip"` uses fixed `clip_steps` vertical strips, with the first strip clamped to
  `x=0` and the last to `PlayResX` so no edge is cut. If fonts/glyphs are missing, export degrades
  clip → char and warns.
- `outline` vs `fill`: `outline` = colored text over dark outline; `fill` = colored fill with
  contrast-aware outline for very bright stage colors.
- Translation color: `mirror` uses `translation_color_spans`; if absent, it auto-degrades to a
  smooth gradient across all speaker colors (safe for inverted word order). `subtle_outline`
  keeps white fill and applies color to the outline.
- Tracks: `track == 0` is the bottom main track. `track >= 1` renders at top (`\an8`) with a
  reserved vertical slot per concurrent top line. Bilingual bottom margins reserve space for the
  translation and safe zone.
- `PlayResX/Y` comes from effective display geometry (`display_width/height`, rotation/SAR aware).

## Preview acceptance (contact sheet + telemetry)

Run `subcli preview-frame --for <video> --fx-plan fx.json --scale 720p --contact-sheet 2x2`.
The JSON returns per-frame `telemetry`: subtitle bbox pixel range (`x_min..x_max`, `y_min..y_max`),
estimated `lines`, `overflow_lines`, `safe_zone_violation`, `min_margin_px`, and `font_fallback`.
- Vision-capable Agent: open `contact_sheet` and inspect visually.
- Text-only Agent: require `telemetry_ok = true` (no overflow, no safe-zone violation), then give
  the user the contact sheet path for 1-second confirmation before burning.

## Burn

- `burn` and `preview-frame` share the same libass filter and fonts directory. Only tiny `.ass`
  and copied/hardlinked ASCII-named fonts live in `burn_stage/`; the source path goes directly to
  `-i` (no symlink, Unicode-safe, no large-file copy).
- Font check blocks by default (exit 10); fix fonts or re-run with `--allow-font-fallback`.
- Quality presets: `archival` CRF16, `high` CRF18 (default), `balanced` CRF21, `web` CRF23 + faststart.
  `--hwaccel auto|cpu|nvenc|qsv|videotoolbox|amf`.
- Audio copy and chapter/metadata passthrough by default; incompatible MP4 audio (DTS/TrueHD/PCM)
  is transcoded to AAC 320k with a warning.
- HDR sources require an explicit decision: `--hdr-tonemap` (zscale + tonemap to BT.709 SDR) or
  `--preserve-hdr` (10-bit HEVC; subtitles overlaid as a separate layer with 203-nit reference
  white adaptation, never raw SDR white on PQ).
- VFR defaults to fps passthrough (`--cfr FPS` overrides). Audio-only requires `--cover IMG`.
  Output writes `.part` then atomically renames; disk precheck needs 1.2× source size;
  source is never overwritten. Use `--range MM:SS-MM:SS` for trial burns.
- `--async` is recommended for full burns; monitor via `status`/`wait`, cancel via `cancel`.

## Mux (lossless MKV with embedded fonts)

`subcli mux --for <video> --fx-plan fx.json` subsets fonts with fonttools (including selecting
the right face from `.ttc` collections and preserving the `name` table) and remuxes original
streams + ASS subtitle + embedded font attachments into `.mkv` without re-encoding video/audio.
