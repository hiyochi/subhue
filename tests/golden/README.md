# Golden Regression Suite

This folder holds end-to-end golden-style regression checks that run against real
FFmpeg/libass pipelines. All media fixtures are generated synthetically at test time so
the repository stays small and contains no copyrighted material.

## Coverage map

| Scenario ([initial design](../../subhue.md)) | Test location |
| --- | --- |
| 1. Pure speech / audio-only (cover burn) | `tests/unit/test_integration_ffmpeg.py::test_audio_only_burn_requires_cover_and_cover_burn` |
| 2. Live concert: color markup, reconcile, repeated chorus, gradient ASS/preview | `tests/unit/test_extra_features.py::test_reconcile_stage_align_degrade_refine_format_cli`, `tests/unit/test_extra_features.py::test_clip_preview_and_range_burn_subtitle_visible` |
| 3. Multi-track overlap and top/bottom collision avoidance | `tests/unit/test_postprocess.py`, `tests/unit/test_export_render.py` |
| 4. Mixed-language / rotation / SAR / non-destructive layout | `tests/golden/test_golden_media.py::test_real_rotation_and_sar_probe`, `tests/unit/test_export_render.py` |
| 5. VFR / PTS / HDR / 5.1 / `.ttc` subset mux | `tests/unit/test_infra.py::test_parse_probe_rotation_sar_vfr_hdr_offset_and_audio_only`, `tests/golden/test_golden_media.py::test_real_hdr10_preserve_burn_overlay`, `tests/golden/test_golden_media.py::test_real_surround_center_channel_and_shot_detect`, `tests/unit/test_extra_features.py::test_burn_command_hdr_and_audio_paths`, `tests/unit/test_extra_features.py::test_ttc_subset_font_keeps_name_table` |
| 6. Aegisub round-trip (editable export -> import-sub) | `tests/unit/test_export_render.py::test_import_time_text_split_new_delete_contract`, `tests/unit/test_cli.py::test_cli_probe_view_patch_export_lint_roundtrip` |
| 7. Concurrency, locking, async jobs, sanitization, cloud caps | `tests/unit/test_improvements.py`, `tests/unit/test_infra.py`, `tests/golden/test_golden_media.py::test_async_burn_job_cli` |
| 8. Evaluation metrics (WER / CER / boundary MAE), shot-cut chunking, DTW | `tests/golden/test_golden_metrics.py` |
| 9. E2E `host_agent` three-stage flow, `studio_mv` `--skip-transcribe --ref` color markup flow, `safe_zone_detect` | `tests/golden/test_end_to_end_flows.py` |

Run only the golden checks:

```bash
uv run pytest -q tests/golden
```
