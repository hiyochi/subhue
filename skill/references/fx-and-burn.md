# fx_plan, Preview Telemetry, Burn, Mux & Round-Trip

## Declarative `fx_plan.json`

Never emit raw ASS `&HBBGGRR&` colors or `\clip` coordinates.

- **Default style first — do not hand-write `fx_plan.json` from scratch**: always start from `subhue suggest-fx --for <video>`, which writes `.subwork/runs/<run>/fx_plan.json` by default so multiple videos in the same directory never collide.
- **Automatic workspace lookup**: downstream commands (`format-layout`, `lint`, `preview-frame`, `export`, `mux`, `burn`, `verify`) automatically load `<run_dir>/fx_plan.json` when `--fx-plan` is omitted (precedence: explicit `--fx-plan` > `<run_dir>/fx_plan.json` > default `FxPlan()`, reported via `fx_plan_source`). Pass `--out <path>` (e.g. `{video_stem}.fx.json`) only when you want an external copy. `<run_dir>/fx_plan.json` is safe to edit in place (unlike `manifest.json`, IR snapshots, and `patches/`).
- **Guardrails & drift checks**: when the user has not explicitly asked for style changes, preserve `suggest-fx`'s fonts, punctuation cleanup (`strip_trailing_punct`, `replace_inner_cjk_punct`), margins, `safe_zones`, `font_size`, and fades. Do **not** raise `margin_v` or `safe_zones.bottom` for speculative HUD overlap or transient UI elements; adjust them only for an explicit user request or a confirmed hard rendering collision (e.g., native/hardcoded bottom subtitles). `suggest-fx` records `manifest.fx_plan_baseline`; `lint` emits non-blocking `info` hints for `FX_SPEECH_GLOW`, `FX_TRANSLATION_COLOR`, `FX_TRANSLATION_MIRROR`, `FX_SYSTEM_DEFAULT_FONT`, and `FX_PUNCT_CLEANUP_OFF`, plus `warning` items for `FX_BASELINE_DRIFT` and `FX_ELEVATED_MARGIN` (also surfaced in `verify` `review_items`). Passing `--strict` confirms technical validity, not permission to restyle: cite the user request or observed rendering defect for every changed style field, or restore the default.
- **Preset lookup & generation**: pick a starting preset via three-tier lookup (`./.subhue/styles/` project > `~/.config/subhue/styles/` global > built-in `templates/styles/`: `anime.json`, `landscape.json`, `portrait.json`, `square.json`, `live_concert_multi.json`, `live_concert_amber.json`, `live_concert_starry.json`, `live_concert_kfx.json`, `neon_flash.json`, `rounded_soft.json`, `rounded_rose.json`, `lyric_cinema.json`, `variety_pop.json`), or generate a draft with `subhue suggest-fx --for <video> [--title "Song Title" --subtitle "Artist"] [--preset <name>] [--display-mode <mode>] [--profile <profile>] [--font-style rounded|sans|serif|display] [--out path]`:
- Samples keyframe hues (equal-weight chromatic pixel area) on landscape videos—including non-singing speech—to report `warm_ratio`, `cyan_ratio`, `starry_ratio`, `crimson_ratio`, `mean_v`, `stage_brightness`, and quantized `dominant_colors` (`#RRGGBB`), recommends `amber` / `starry` / `multi` for singing (or `landscape` when no `singing` segments exist), and adapts concert presets to stage brightness (`bright` bumps outline `+0.4`, `dark` caps `chorus_glow_blur` at `5.0`).
- **Auto font & sizing**: selects language-aware fonts (`en`/`ja`/`zh`) favoring rounded candidates by default (`WenYuan Rounded SC` with sans fallback; `screencast` profile defaults to `sans`; configurable via `[fonts].preferred_style`, `[fonts.chains]`, `profile.font_candidates`, or `--font-style`), scales preset font sizes by target resolution, slightly boosts size in `original_only` mode, and balances mixed-script font sizes.
- Auto-disables `karaoke` (recording the reason in `adjustments`) when > 25% of singing lines lack healthy word timing or on fast mixed-language singing.
- Detects repeated `chorus` lines (bridging short 1–2 line gaps), labels `speech` as `mc`, filters `lalala` vocalizations, and conservatively flags a short ending climax line as `hook`.
- Emits `review_items` (`mc_verify`, `long_cue` > 7s, `vocalization`) for targeted verification, and reports `adjustments` + `font_check` (pass `--no-sample` for IR-only mode).
- Manage reusable themes with `subhue style list`, `subhue style save --name <name> --from .subwork/runs/<run>/fx_plan.json --scope project|global` (automatically strips per-video `title_card`, `calls`, and `segment_roles`), and `subhue style import-ass <file.ass> --name <name> [--style-name Default] [--scope project|global] [--dry-run]` (parses `PlayResY`, scales metrics to 1080p, converts `&HAABBGGRR` → `#RRGGBB`, and derives `top_track_scale` if a `*_up`/`Default_up` style exists). To accept an intentional per-video calibration (e.g. a margin tweak) as the new baseline without creating a preset, run `subhue fx-plan accept-baseline --for <video> --reason "<reason>"`.

### Preset & Stage FX Selection Guide
- **Non-singing content**: choose by `aspect_profile` (`portrait` / `square` / `landscape`), keeping `tr_top`, `glow_fx: false`, `karaoke: false`, and solid white translations without speaker colors unless requested.
- **Anime / hybrid dialogue + OP/ED**: use `--preset anime` (`anime.json`)—dialogue stays crisp and restrained (`glow_fx: false`, `solid` white, no speaker colors unless requested), while OP/ED `chorus` / `hook` / `call` segments can opt into selective glow, gradients (when color markup is provided), and karaoke (when word timing is healthy or requested). Use `track: 1` (`\an8`) for OP/ED lines overlapping dialogue.
- **Stylized general themes**: `rounded_soft.json` (gentle rounded daily/vlog/music, pairs with `rounded` font pack), `rounded_rose.json` (fansub-inspired crisp rounded white fill with `#C77A77` dusty-rose outline, shadowless, no blur/fade, tight `24px` bottom margin, pairs with `rounded`), `lyric_cinema.json` (serif film/documentary/ballad, pairs with `lyric`), and `variety_pop.json` (punchy variety/commentary with `Smiley Sans` accents, pairs with `starter` / `variety`).
- **Singing / live concert / MV (landscape)**:
  - Warm amber/gold stage palette (or clean warm style) → `live_concert_amber.json` (`glow_fx: false`, `solid` white translation).
  - Cool pink/purple/magenta stage palette → `live_concert_starry.json` (`glow_fx: false`, `solid` white translation, `accent_font: "WenYuan Rounded SC"`).
  - Electro-rock / neon MV → `neon_flash.json` (`chromatic_ghost` cyan/pink split, `auto_latin_accent: true`, `accent_bar: true`, `karaoke: false`, `Source Han Sans JP/CN` + `Smiley Sans`).
  - Crisp blue KFX karaoke with `swap` highlight → `live_concert_kfx.json` (`glow_fx: false`, `solid` white translation, `accent_font: "Smiley Sans"`).
  - Heavy multi-singer switching with global outer glow and mirrored translation colors → `live_concert_multi.json` (`glow_fx: true`, `color_mode: "mirror"` — the only built-in preset that enables global glow/mirror by default).
  - **Custom video-matched theme**: when sampled frames show a distinct aesthetic not covered by those presets (e.g. crimson-and-gold retro theater or cyan/chrome), build a tailored `fx_plan.json` and save it with `subhue style save`.
- **Karaoke `\kf` guidance**: enable only on clear solo slow/mid-tempo tracks with healthy word timing; turn off (`karaoke: false`) for fast English-mixed MVs, cinematic/retro styles, choral overlaps, multi-color lyrics with bright fixed Staff-table outlines (where `\kf` half-wipes clash with the border—prefer `karaoke: false` or `karaoke_style: "pop"`), or lines whose bounds were manually adjusted with `set_timing`.
- **Stage FX opt-in**:
  - Keep normal `lyric` lines crisp (`glow_fx: false`, or `segment_roles[id] = "lyric"`).
  - Reserve soft glow + slight size bump for `chorus` and `hook`.
  - Leave `title_card` and `calls` off unless you have verified timestamps and text (do not guess crowd calls).
- **CJK + `♪` font check**: `msyh.ttc` lacks `♪`; prefer full-coverage fonts such as `Source Han Sans JP` + `Source Han Sans CN` (or `./fonts/SourceHanSansCN-Bold.otf`). Built-in presets reference only `SIL OFL 1.1` fonts from the catalog (`starter` covers `source-han-sans-cn`, `source-han-sans-jp`, `wenyuan-rounded`, `m-plus-rounded-1c`, `nunito`, `smiley-sans`, and `poppins`; `rounded_soft` / `rounded_rose` pair with `rounded`; `lyric_cinema` pairs with `lyric`; `complete` bundles all 23 curated fonts). To install recommended open-source fonts (never bundled in the repo; supports `.ttf`/`.otf`/`.zip`/`.7z` into `~/.local/share/subhue/fonts/`), run `subhue fonts status` and `subhue fonts pull --pack starter --dry-run` (shows exact download size), then ask the user both which pack to fetch (`starter` / `rounded` / `lyric` / `variety` / `complete`) and whether to pass `--install-system` (copies into the current user's OS font dir without admin rights). If fonts are already downloaded locally without system registration, run `subhue fonts install-system` directly without re-running `pull`. Pass `--force` to refresh installed fonts to the latest upstream release (honors `GH_TOKEN`/`GITHUB_TOKEN` on GitHub API `403`). Browse the full curated catalog via `subhue fonts list --human` or `https://github.com/hiyochi/subhue/blob/master/docs/fonts.md`.

```json
{
  "version": "1.0.0",
  "display_mode": "bilingual",
  "bilingual_order": "tr_top",
  "render_mode": "char",
  "clip_steps": 20,
  "font": "Source Han Sans JP",
  "translation_font": "Source Han Sans CN",
  "accent_font": null,
  "accent_bold": null,
  "bold": true,
  "translation_bold": true,
  "safe_zones": {"top": 36, "bottom": 32, "left": 40, "right": 40},
  "orig_style": {
    "alignment": 2,
    "margin_v": 62,
    "margin_h": 40,
    "font_size": 46,
    "spacing": 1.2,
    "outline_mode": "outline",
    "outline_color": "#480634",
    "outline_width": 3.2,
    "shadow": 1.2,
    "max_lines": 2,
    "top_margin_v": 44
  },
  "translation_style": {
    "color_mode": "solid",
    "fallback_color": "#FFFFFF",
    "font_size": 52,
    "spacing": 1.5,
    "outline_color": "#480634",
    "outline_width": 3.4,
    "shadow": 1.2,
    "margin_v": 0,
    "gap": 0
  },
  "layers": {"fx": 0, "tr": 1, "orig": 2, "harmony": 3},
  "collision_avoidance": true,
  "glow_fx": false,
  "glow_blur": 6.0,
  "glow_outline_add": 4.3,
  "chorus_glow_blur": 6.0,
  "hook_stars": true,
  "text_blur": 0.8,
  "fade_in_ms": 160,
  "fade_out_ms": 160,
  "karaoke": true,
  "karaoke_pre_color": "#FFFFFF",
  "mc_outline_color": "#144672",
  "translation_language": "zh-CN"
}
```

### Rendering Rules
- **Display mode & order**: `display_mode` (`bilingual` | `translated_only` | `original_only`), `bilingual_order` (`tr_top` default for non-singing/Chinese-primary dialogue, essays, and anime — "中英双语" means **translation above source** | `orig_top` for live concerts/MVs only; **do NOT pass `--bilingual-order` unless the user explicitly requests a specific vertical stacking order**, since `suggest-fx` picks the right default per preset), and `singing_layout` (`inherit` default | `split_orig_top` puts `singing` original lyrics at top `\an8` and translation at bottom `\an2` | `split_tr_top` inverse; `anime.json` sets `tr_top` + `split_orig_top`, automatically avoiding overlapping top `CALL` badges and bottom dialogue).
- **External subtitle naming**: standalone `export` (`ass`/`srt`/`vtt`/`all`, non-`--editable`, without `--out`) always writes `{video_stem}.{tag}.{ext}` using compact fansub suffixes—even for single-variant exports: `sc`/`tc` (`translated_only`), `jpsc`/`jptc`/`ensc`/`entc` or `{orig}-{tr}` (`bilingual`), and `jp`/`en`/etc. (`original_only`). Always keep the full `{video_stem}` prefix for player auto-loading; use ISO codes via `--out "{video_stem}.zh-CN.ass"` only when targeting Plex/Jellyfin/Emby. (`json`/`jsonl` and `--editable` round-trips stay `{video_stem}.{ext}` inside the run dir.)
- **Render-time punctuation cleanup**: `strip_trailing_punct` (strips trailing `，、。；：,.;:` while preserving `？?！!…`) and `replace_inner_cjk_punct` (replaces inner CJK `，、；` pauses with a single space while preserving English inner commas). Optional lightweight preset `punctuation` (`clean` | `preserve_commas` | `preserve_all`, also via `suggest-fx --punctuation`) sets both flags together (`preserve_commas` keeps inline Chinese commas instead of replacing them with spaces; `suggest-fx` applies `preserve_commas` by default for non-singing `commentary` / `speech` / `podcast` profiles when no explicit `--preset` is given). Both keep IR untouched and are bypassed on `--editable` exports for safe Aegisub round-trips.
- **Oklab gradients**: multi-color spans interpolate in Oklab (no muddy gray midpoints).
  - `render_mode: "char"` (default): per-grapheme standard `\c` / `\3c` tags; renders reliably in `libass` (`mpv`, `VLC`, `ffmpeg`, `MPC-BE` / `XySubFilter with libass`), unlike VSFilterMod-only `\1vc` / `\3vc` which `libass` ignores.
  - `render_mode: "clip"`: fixed `clip_steps` vertical strips with outer edges clamped to `x = 0` and `x = PlayResX`. Missing fonts/glyphs degrade `clip` → `char` with a warning.
- **Soft outer glow**: `glow_fx: true` renders a matching wrapped layer with transparent fill (`\1a&HFF&`), soft alpha (`\3a&H50&`), border `orig_style.outline_width + glow_outline_add`, Gaussian blur (`\blur<glow_blur>`, default `6.0`), and per-grapheme `\3c` matching singer colors.
- **Fade, Blur, Spacing, Karaoke & MC distinction** (special tags stripped in `--editable` exports):
  - `orig_style.spacing` / `translation_style.spacing` / `translation_style.shadow`: direct ASS typography controls.
  - `translation_style.color_mode: "solid"`: renders crisp single-color (`fallback_color`) translations for maximum readability on concerts.
  - `text_blur`: adds soft anti-aliasing `\blur<val>` (e.g. `0.8`) on `orig` and `tr` lines.
  - `fade_in_ms` / `fade_out_ms`: prepends `\fad(in,out)` on `orig`, `fx`, and `tr` lines.
  - `karaoke: true` (`char` mode, non-`speech`/`mc` lines): emits `\2c&H<karaoke_pre_color>&` (6-hex BGR, default `#FFFFFF`, e.g. `#FFE8B8` warm pre-sweep) and `\kf<cs>` sweeps using aligned `words` timestamps when healthy (automatically falling back to smooth proportional durations if any word is `< 20ms` or a gap exceeds `max(350ms, 25% × line_duration)`), or when `words` are romanized/absent.
  - `karaoke_style`: `"kf"` (default smooth sweep) | `"swap"` (3-phase `start2syl` → `syl` → `syl2end` primary ↔ outline color swap) | `"pop"` (3-phase active-syllable glow + `124%` scale bounce). Both `"swap"` and `"pop"` stay strictly inside `[seg.start_ms, seg.end_ms]` to avoid colliding with adjacent lines and use exact `libass` WinMetrics font advance widths when resolved (falling back to heuristics otherwise).
  - `suppress_continuous_fade` / `continuous_gap_ms` (default `true` / `80`): automatically suppresses fade-in/fade-out on back-to-back segments on the same track so rapid lyric/MC transitions stay crisp without breathing flicker.
  - `bilingual_gradient_align` (default `true`): aligns whole-line multi-color Oklab gradients between `orig` and `tr` by mapping the shorter line onto the centered sub-range of `max(orig_width, tr_width)`.
  - `char_transition` / `char_stagger_ms` / `focus_blur_max` (default `"none"` / `30` / `24.0`): `"fade"` staggers per-character fade-in/out across non-karaoke lines; `"wipe"` applies a horizontal animated `\clip` reveal (single line); `"focus"` applies a single-line bokeh focus-in/out blur ramp (`focus_blur_max` → `text_blur` → `focus_blur_max`, respecting continuous-boundary suppression).
  - `sparkle_fx` / `sparkle_shape` / `sparkle_density`: emits deterministic seeded (`crc32(seg.id)`) stratified twinkling vector particles on `chorus`/`hook` lines (`"star5" | "sparkle4" | "bezier_star4" | "diamond" | "note8" | "snowflake"`).
  - `hook_shape` / `hook_split_tone`: selects the vector decoration for `hook` flanks and `title_card` accent (`"star5"` default; `note8` uses an upright gentle sway instead of 360° spin), and optionally adds a midline `\clip` dual-tone bright highlight on the upper half of `hook` lines.
  - `chromatic_ghost` / `auto_latin_accent` / `accent_bar` / `accent_bar_color` (used in `neon_flash.json`): optional neon cyan/pink split chromatic ghost layer on `lyric`/`chorus`/`hook` (automatically yields under `karaoke_style: "swap"/"pop"` and `render_mode: "clip"`), automatic accent tinting for embedded ASCII/English words inside CJK lines (without overriding explicit `color_spans`), and centered expanding hairline-diamond bar under `chorus`/`hook`.
  - **Optical bilingual style matching** (`suggest-fx --match-bilingual [--match-area-ratio 1.0]`): measures real glyph ink boxes via `fontTools` to compute balanced `translation_style` `font_size`, `outline_width` / `shadow` ($S^{1/6}$ stroke scaling), and sidebearing-aware `spacing`.
  - **100% `libass`-native rule**: never emit VSFilterMod-only tags such as `\1vc`/`\3vc`, `\1img`, or Lua automation blocks; all effects render identically in `libass` (`ffmpeg`, `mpv`, `VLC`) and are stripped cleanly in `--editable` exports.
  - `mc_outline_color`: tints `speech`/`mc` line outlines (both `orig` and `tr`) so spoken MC visually separates from sung lyrics.
  - `lyric_color` / `lyric_outline_color` / `lyric_font` / `lyric_translation_font` / `lyric_font_size` / `lyric_spacing` / `lyric_translation_spacing` / `lyric_outline_width` / `lyric_shadow`: theme defaults for `singing` segments (never overrides `[color=#HEX,...]` markup or dialogue; `lyric_font` / `lyric_translation_font` let anime episodes switch from rounded dialogue to serif OP/ED lyrics when those fonts are installed, `lyric_spacing` / `lyric_translation_spacing` set letter tracking, `lyric_color` applies to unmarked `orig` and `tr` fills, and `lyric_outline_color` / `lyric_outline_width` / `lyric_shadow` apply to both `orig` and `tr` lyrics so OP/ED lyrics match on-screen credits / Staff-table weight, color, and clean shadow-free feel). Vision agents processing anime OP/EDs should run `subhue sample-region --for <video> --at MM:SS --box x1,y1,x2,y2` (normalized `0..1` or pixels) on the full-res frame instead of eyeballing hex values from thumbnails, keep sampled colors faithful unless contrast actually fails, and include at least one credits / Staff-table timestamp in `preview-frame --times` to verify side by side.
  - `top_track_scale` (default `1.0`): optional size multiplier for secondary top-track lines (`track >= 1`, e.g. `0.89` in `anime.json` and `rounded_rose.json` to keep overlapping secondary dialogue slightly smaller without shrinking `split_orig_top` OP/ED lyrics).
  - `colored_outline_mode`: `"fixed"` (default, keeps `outline_color` / `lyric_outline_color`) | `"tint"` (recommended for multi-color `[color=#HEX]` lyrics—derives a same-hue darkened/softened Oklab outline per grapheme so rainbow fills never clash with a fixed Staff-table border, keeping karaoke `\kf` clean) | `"match"` (outline matches fill color exactly). Unmarked graphemes always stay on the fixed theme outline.
- **Declarative concert stage FX** (optional, all stripped in `--editable` exports):
  - `accent_font` / `accent_bold` / `accent_color` / `accent_outline_color`: optional display font (defaults to `null`; falls back to main font) and colors for `title_card`, `hook`, and `call` badges (font check routes only those texts to `accent_font`). `accent_bold` (`bool | null`, default `null`) defaults to `Bold=0` for single-weight display fonts (e.g. `Smiley Sans`, `Anton`, `ChillRoundM`) and follows `plan.bold` for multi-weight fonts (e.g. `WenYuan Rounded SC`); set explicitly to override. Extra style outlines, shadows, spacings, and `CardVector` sizes scale by `PlayResY / 1080`.
  - `segment_roles`: maps `seg_id` → `"lyric" | "chorus" | "hook" | "call" | "mc" | "comment"` (or per-segment `fx.role`):
    - `lyric`: crisp line with **no** outer glow halo even when global `glow_fx: true`.
    - `chorus`: slightly larger font (`+2px` at 1080p), `chorus_outline_color`, selective soft glow (`chorus_glow_blur`), `\fad(180,180)`, keeps `\kf`.
    - `hook`: `accent_font` (`+8px`), bounce pop (`\fscx108\fscy108`), glow halo, no `\kf`, and optional twin flanking rotating 5-pointed vector stars (`hook_stars: true`).
    - `call`: top-center `\an8` badge with fast fade (`\fad(80,90)`) and `114%` beat bounce (renders compact translation underneath in `bilingual` mode or translated badge in `translated_only` mode).
    - `mc`: spoken styling with `mc_outline_color`, no `\kf`, no glow.
    - `comment`: top-left `\an7` corner note (~78% font size, neutral thin `#000000` outline, `spacing: 0`, `shadow: 0`, tight `10px` margin at 1080p) for on-screen text or translator notes.
  - `title_card`: `{"start_ms", "end_ms", "title", "subtitle", ...}` renders a top-left animated accent bar, spinning vector star, and slide-in title/subtitle.
  - `calls`: `[{"start_ms", "end_ms", "text", "accent"}]` adds independent top-center crowd-call badges (concurrent `calls` / `call` segments auto-stack vertically into non-overlapping lanes, and overlapping `track >= 1` top lines shift below them when `collision_avoidance: true`).
- **Encoding**: all exported/staged `.ass` files are written with **UTF-8 BOM (`utf-8-sig`)** for reliable CJK decoding in Windows players.
- **Outline vs fill**: `outline` keeps crisp contrast for neon stage colors; `fill` uses colored fill with luminance-aware outline.
- **Translation color**: `mirror` uses `translation_color_spans` when present, or auto-degrades to a smooth whole-line gradient derived from `seg.color_spans` (ordered unique colors) or speaker colors (safe for inverted word order). `subtle_outline` uses white fill with tinted outline using the same fallback order.
- **Multi-track collision avoidance**: `track == 0` sits at bottom with `tr_margin_v = safe_zones.bottom + translation_style.margin_v` and per-segment `orig_margin_v = max(safe_zones.bottom + orig_style.margin_v, tr_margin_v + tr_lines * int(translation_style.font_size * max(1.15, font_lh_mult)) + translation_style.gap)` (where `font_lh_mult` is measured from the resolved font's line-height metrics, falling back to `1.25`; 1-line lyrics stay tight, only 2-line cues lift higher; keep `orig_style.margin_v: 0` when you want automatic tight stacking). `track >= 1` renders at top (`\an8`) with reserved vertical slots per concurrent line.
- **Avoiding intermittent native/hardcoded bottom subtitles**: automatic safe-zone detection targets persistent overlays (letterbox bars, static HUDs), so transient in-game/movie NPC captions are filtered out by cross-frame minimums. Pass `subhue suggest-fx --avoid-bottom <px>` (or raise `safe_zones.bottom` in `fx_plan.json`) to lift both original and translation lines cleanly above that band and have `preview-frame` enforce it in `safe_zone_violation`.
- **Geometry**: `PlayResX`/`PlayResY` derive from effective display size (`display_width`/`display_height`, rotation and SAR aware).

- **Standalone / custom `.ass` QA & font preflight**:
  - `subhue fonts check-ass <file.ass> [--fonts-dir <dir>] [--brief] [--no-libass] [--strict]` parses Styles & inline `\fn`, probes real FFmpeg `libass` `fontselect:` output, catches silent Arial/variable-font fallbacks, and suggests legacy `nameID 1` + `Bold=0` or static TTF pulls; `--brief` deduplicates by `(font, bold, italic)`.
  - `subhue lint-ass <file.ass> [--audio <media>] [--energy-qa] [--energy-report] [--fonts/--no-fonts] [--verbose-fonts] [--fix-floats [--out <path>]] [--fail-on-warning]` checks braces, undefined styles, duration, width overflow, `fx_budget` (`ASS_EXTREME_SCALE`, `ASS_FLASH_DENSITY`, `ASS_FLOAT_BLOAT`, `ASS_CONCURRENCY_SPIKE`), and optional RMS energy QA; embeds deduplicated brief `font_check` by default (`--verbose-fonts` for full per-style entries), and `--fix-floats` writes a slimmed copy rounding 4+ decimal override floats to 2 decimals.
  - `subhue preview-ass --for <video> --ass <file.ass> [--at/--times] [--scale 720p] [--contact-sheet 2x2] [--strict-fonts]` retimes events before fast `-ss` seeking and reports `letterbox` bars (also surfaced in `suggest-fx` and `preview-frame` via FFmpeg `cropdetect`).
  - `subhue render-ass --for <video> --ass <file.ass> [--range] [--quality] [--codec] [--dry-run] [--strict-fonts]` runs font preflight and bitrate-capped size estimation without creating a `.subwork` workspace.

## Preview & Telemetry Acceptance

```text
subhue preview-frame --for <video> --scale 720p --contact-sheet 2x2
# or single frame / explicit timestamps:
subhue preview-frame --for <video> --at 00:45
subhue preview-frame --for <video> --times 00:10,00:45,01:20 --contact-sheet 3x1
```

Returned `telemetry` per frame: `overflow_lines`, `safe_zone_violation` (includes a small `safe_zone_tolerance_px` anti-aliasing/descender margin: 2–3 px depending on scale), `min_margin_px`, `font_fallback`, `bilingual_order`, `visual_order` (e.g. `["translation", "orig"]` vs `["orig", "translation"]`), `visual_lines` (per-frame detected script/language, e.g. `["translation (zh-CN)", "orig (ja)"]`), `bg_mean_luma`, `bg_p90_luma`, `low_contrast`, and bbox coordinates; top-level `telemetry_ok` summarizes pass/fail alongside `bilingual_order`, `visual_order`, and `sample_times_ms` (explicit `ms` suffix supported, e.g. `--times 12500ms,45000ms`; bare numbers are seconds). Frames and `contact_sheet.png` are written under `.subwork/runs/<run>/preview/` unless `--out` is passed. If running ad-hoc `ffmpeg` frame checks outside `preview-frame`, always pass `-copyts -ss <T>` **before** `-i` so frame timestamps match the ASS timeline instead of resetting to `0:00`.
- **Vision agent**: inspect `contact_sheet` directly for legibility, color contrast, collisions, **and top-to-bottom language stacking order** (`visual_order` matches user intent).
- **Text-only agent**: confirm `telemetry_ok: true` and verify `bilingual_order` / `visual_order` match user intent first, then send the `contact_sheet` path to the user for quick visual sign-off before burning.

## Burn (`subhue burn`)

Flags: `--fx-plan`, `--quality archival|high|balanced|web`, `--codec auto|h264|hevc|av1`, `--crf N`, `--maxrate RATE`, `--max-size-ratio R`, `--rate-cap/--no-rate-cap`, `--hwaccel auto|cpu|nvenc|qsv|videotoolbox|amf`, `--range MM:SS-MM:SS`, `--hdr-tonemap` | `--preserve-hdr`, `--allow-font-fallback`, `--cover IMG`, `--cfr FPS`, `--container mp4|mkv`, `--display-mode`, `--bilingual-order`, `--allow-incomplete`, `--editable`, `--out PATH`, `--overwrite`, `--dry-run`, `--async`.

- **Path & symlink safety**: source media goes straight to FFmpeg `-i` (Unicode/spaces safe, zero large copy). Only tiny `sub.ass` and hardlinked/copied ASCII-named fonts live in `burn_stage/`.
- **Quality presets & bitrate control**: base `QUALITY_CRF` values are `archival` CRF 17 · `high` CRF 20 (default) · `balanced` CRF 22 · `web` CRF 24 + `+faststart`, adjusted by per-encoder quality offsets; `--codec auto` prefers HEVC (`hvc1` tag) for HEVC/AV1/1440p+ sources, and automatic VBR `-maxrate`/`-bufsize` capping prevents bloat (`--dry-run` estimates bitrate/size and flags `source_ratio >= 1.8x`).
- **HDR10 / HLG** (requires explicit choice):
  - `--hdr-tonemap`: `zscale` + Hable tonemap to BT.709 SDR.
  - `--preserve-hdr`: 10-bit HEVC (uses available `hevc_*` hardware encoder or falls back to `libx265`) preserving source transfer (`smpte2084` PQ or `arib-std-b67` HLG) with explicit BT.2020 metadata; subtitles render on a separate `alpha=1` transparent layer, attenuate SDR white to `hdr_reference_white_nits` (default 203 nits) via `zscale`, and `alphamerge` + `overlay` onto the untouched HDR video.
- **Audio & container**: `-c:a copy`, `-map_chapters 0`, `-map_metadata 0` by default. Incompatible MP4 codecs (DTS/TrueHD/PCM) auto-transcode to AAC 192k (`256k` for high-bitrate sources) with a warning.
- **VFR / audio-only / safety**: VFR defaults to `-fps_mode passthrough` (override with `--cfr`). Audio-only requires `--cover`. Writes `.part` first, checks output duration, requires 1.2× source disk space, and refuses to overwrite the source file.
- **Recommended flow**: `--range` 15s trial burn → inspect → full burn with `--async`.

## Lossless Mux (`subhue mux`)

```text
subhue mux --for <video> [--fx-plan PATH] [--editable] [--out out.mkv] [--allow-incomplete] [--overwrite]
```

Subsets referenced fonts via `fonttools` (resolving exact face index in `.ttc` collections while preserving `name` tables for `libass`), copies all existing video/audio/subtitle tracks verbatim (`-c copy`), and encodes & tags only the newly appended ASS subtitle track (`-c:s:<idx> ass`, reporting `existing_subtitle_streams`, `added_subtitle_streams`, `subtitle_streams`, and `tracks`). Without `--out`, writes `{video_stem}.{tag}.mux.mkv` in the project directory. Existing outputs are protected (`OUTPUT_EXISTS` unless `--overwrite`).

## Delivery Safety & Verification

- **Default output locations**:
  - Final standalone subtitles (`export --format ass|srt|vtt|all` without `--editable`): written to the project directory (`ws.project_dir`) as `{video_stem}.{tag}.{ext}` (consistent with `burn`/`mux`, and next to the source video when run from the video folder; protected by `OUTPUT_EXISTS` unless `--overwrite` is passed).
  - Working/intermediate outputs (`preview/`, `review_clips/`, `json`/`jsonl` exports, and `--editable` Aegisub round-trips): written inside `.subwork/runs/<run>/` (e.g. `exports/`).
  - `mux` / formal `burn` / trial `burn --range`: written in the project directory (`ws.project_dir`) as `{video_stem}.{tag}.mux.mkv`, `{video_stem}.{tag}.{ext}`, and `{video_stem}.preview.{rtag}.{tag}.{ext}` respectively.
- **Trial vs formal burn paths**: `burn --range START-END` without `--out` writes to `{video_stem}.preview.{rtag}.{tag}.{ext}` so it never replaces a full-length output. Existing outputs fail with `OUTPUT_EXISTS` unless `--overwrite` is passed.
- **`translated_only` completeness**: `export`, `burn`, and `mux` block missing target-language translations (`INCOMPLETE_TRANSLATION`; pass `--allow-incomplete` only for explicit drafts), `lint --strict` treats them as errors, and `preview-frame` marks `telemetry_ok: false` when expected subtitles are missing (`telemetry_summary.missing_frames > 0`).
- **Final read-back**: `subhue verify --for <video> --file <artifact> --display-mode <mode> --strict [--require-ready]` checks container duration/tracks, SRT/VTT packet counts, ASS Dialogue count, lint/stale state, and returns `delivery_status` (`ready` / `needs_review` / `draft` / `blocked`), `bilingual_order`, and a compact `qa_summary` (`max_orig_cps`, `max_tr_cps`, `stretched_word_count`, `collapsed_span_count`, `internal_gap_count`, `timing_squeeze_count`, `glossary_leak_count`, `split_tr_imbalance_count`, `loose_bound_count`, `adjacent_dup_count`). `--strict` exits non-zero only on `blocked`; add `--require-ready` to also fail on `needs_review` / `draft`. Pass `export --plain-name` (`--auto-load-name`) when you need `{video_stem}.{ext}` without the compact fansub suffix.

## Aegisub Round-Trip & Standalone Subtitle Init (`export --editable` ↔ `import-sub`)

Compound ASS `Effect` protocol: `seg_XXXX#orig` (source line), `seg_XXXX#tr:<lang>` (translation line), `seg_XXXX#fx` (derived glow/clip lines, ignored on import). Editable ASS exports embed `; Subhue-Base-Revision`, `; Subhue-Source-Fingerprint`, display mode, and segment count in `[Script Info]`, and also write a `<file>.subhue.meta.json` sidecar.

```text
# Standalone project init from an external subtitle (no ASR / cloud keys needed):
subhue probe <video>
subhue import-sub --for <video> --file existing.srt --init --language en

# Round-trip editing in Aegisub:
subhue export     --for <video> --format ass [--fx-plan PATH] --editable
# edit in Aegisub, then preview diff & conflicts before applying:
subhue import-sub --for <video> --file edited.ass --dry-run
subhue import-sub --for <video> --file edited.ass [--base-revision N] [--allow-conflicts]
```

Import reconciliation contract:
- **3-way concurrency protection**: When `base_revision` differs from current IR and a base snapshot exists, segments untouched by the external file preserve concurrent Agent edits (`preserved_concurrent`); true overlapping edits trigger `IMPORT_CONFLICT` and mismatched video fingerprints trigger `IMPORT_SOURCE_MISMATCH` unless `--allow-conflicts` is passed.
- **Time-only edits**: shift/scale internal `words` timestamps; `color_spans` stay valid.
- **Text edits**: migrate `color_spans` via char diff; if an edit crosses a color boundary, flags `ext.color_spans_dirty = true` and `ext.alignment_status = "stale"`.
- **Splits / new lines**: assign new `seg_id`s (preserving IDs like `seg_0002b` and inheriting `kind`, `speaker_ids`, `language`, and `track` from the parent/nearest segment), write back to `06_translated` when imported from `07_formatted` (so a follow-up `format-layout` preserves your edits), and report them for alignment review.
- **Deletions**: record deleted IDs and mark downstream snapshots `stale`.
