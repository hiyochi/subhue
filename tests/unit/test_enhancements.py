from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import pytest

from subhue.cli import edit_cmd, pipeline_cmd
from subhue.cli.pipeline_stages import parse_keyterms, workspace_for_transcribe
from subhue.core.workspace import Workspace
from subhue.export.fx_suggest import analyze_palette, build_fx_suggestion, collect_review_items
from subhue.providers.cloud_asr import MOSS_MAX_KEYTERMS, extract_keyterms_from_ref
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR
from subhue.schema.response import SubhueError


def _ir(
    segments: list[Segment], *, duration_ms: int = 60000, aspect: Literal["landscape"] = "landscape"
) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            file_name="demo.mp4",
            duration_ms=duration_ms,
            coded_width=1920,
            coded_height=1080,
            display_width=1920,
            display_height=1080,
            aspect_profile=aspect,
        ),
        source=SourceInfo(provider="moss", model="test", modality="audio"),
        segments=segments,
    )


def _seg(idx: int, start_ms: int, end_ms: int, text: str, kind: Literal["speech", "singing"] = "singing") -> Segment:
    return Segment(id=f"seg_{idx:04d}", start_ms=start_ms, end_ms=end_ms, text=text, kind=kind)


def test_extract_and_parse_keyterms(tmp_path: Path):
    lyrics = (
        "[color=#FF5522,#AA66DD]毎日世界中が CiRCLE THANKS MUSiC[/color]\n"
        "MyGO!!!!! Ave Mujica Sing a song Lalala......\n"
        "the and for you with CiRCLE"
    )
    extracted = extract_keyterms_from_ref(lyrics)
    assert "CiRCLE" in extracted
    assert "THANKS" in extracted
    assert "MUSiC" in extracted
    assert "MyGO!!!!!" in extracted
    assert "Ave" in extracted
    assert "Mujica" in extracted
    assert "the" not in [t.lower() for t in extracted]
    assert "lalala" not in [t.lower() for t in extracted]
    assert len(extracted) <= MOSS_MAX_KEYTERMS

    ref_file = tmp_path / "ref.txt"
    ref_file.write_text(lyrics, encoding="utf-8")
    merged = parse_keyterms("夢限大みゅーたいぷ, MyGO!!!!!, custom", str(ref_file))
    assert merged[0] == "夢限大みゅーたいぷ"
    assert merged[1] == "MyGO!!!!!"
    assert merged[2] == "custom"
    assert sum(1 for t in merged if t.lower() == "mygo!!!!!") == 1
    assert len(merged) <= MOSS_MAX_KEYTERMS


def test_workspace_for_transcribe_auto_creates_only_for_video(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "live.mp4"
    video.write_bytes(b"fake")
    ws = workspace_for_transcribe(str(video), None)
    assert ws.run_dir.is_dir()
    assert (ws.run_dir / "manifest.json").is_file()

    missing_ws = tmp_path / "no_such_ws"
    with pytest.raises(SubhueError) as exc:
        workspace_for_transcribe(str(video), str(missing_ws))
    assert exc.value.error_code == "WORKSPACE_NOT_FOUND"


def test_lint_with_fx_plan_checks_split_fonts(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "live.mp4"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video)
    ir = _ir(
        [
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=3000,
                text="世界はひとつ",
                kind="singing",
                translations={"zh-CN": "世界是一体"},
            )
        ]
    )
    ws.write_stage("07_formatted", ir)
    fx_path = tmp_path / "fx.json"
    fx_path.write_text(
        json.dumps(
            {
                "font": "JPFont",
                "translation_font": "CNFont",
                "accent_font": "AccentFont",
                "segment_roles": {"seg_0001": "hook"},
            }
        ),
        encoding="utf-8",
    )

    seen_families: list[str] = []

    def fake_check_fonts(families, _text, _dirs):
        seen_families.extend(families)
        return {"ok": True, "resolved": {f: f for f in families}, "missing_fonts": [], "missing_glyphs": []}

    monkeypatch.setattr("subhue.export.fonts.check_fonts", fake_check_fonts)
    res = edit_cmd._impl_lint(str(video), str(ws.run_dir), fx_plan=str(fx_path))
    assert res["ok"] is True
    assert "AccentFont" in seen_families
    assert "CNFont" in seen_families
    assert not any(i["code"] == "MISSING_FONT" for i in res["issues"])


def test_suggest_fx_brightness_reviews_and_title_card(tmp_path: Path):
    bright_palette = [(235, 190, 80)] * 50
    bright_info = analyze_palette(bright_palette)
    assert bright_info["stage_brightness"] == "bright"

    dark_palette = [(50, 15, 60)] * 50
    dark_info = analyze_palette(dark_palette)
    assert dark_info["stage_brightness"] == "dark"

    ir = _ir(
        [
            _seg(1, 0, 2500, "それでは聴いてください！", kind="speech"),
            _seg(2, 6000, 14500, "とても長い歌のフレーズ"),
            _seg(3, 15000, 22000, "Lalala......"),
        ],
        duration_ms=25000,
    )
    items = collect_review_items(ir)
    reasons = {it["seg_id"]: it["reason"] for it in items}
    assert reasons == {"seg_0001": "mc_verify", "seg_0002": "long_cue", "seg_0003": "vocalization"}

    res = build_fx_suggestion(ir, {}, tmp_path / "missing.mp4", sample_frames=False, title="My Live", subtitle="2026")
    assert res["fx_plan"]["title_card"]["title"] == "My Live"
    assert res["fx_plan"]["title_card"]["subtitle"] == "2026"
    assert res["fx_plan"]["title_card"]["start_ms"] == 500
    assert res["fx_plan"]["title_card"]["end_ms"] == 4500
    assert len(res["review_items"]) == 3

    speech_only_ir = _ir([_seg(1, 0, 3000, "Why are Souls games so addictive?", kind="speech")], duration_ms=5000)
    assert collect_review_items(speech_only_ir) == []
    enum_ir = _ir(
        [_seg(1, 0, 4000, "I played Sekiro, Dark Souls III, Demon's Souls, Elden Ring.", kind="speech")],
        duration_ms=5000,
    )
    enum_items = collect_review_items(enum_ir)
    assert [it["reason"] for it in enum_items] == ["proper_noun_check"]


def test_transcribe_next_hint_recommends_ctc_when_no_word_timestamps(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "song.mp4"
    video.write_bytes(b"fake")
    ref = tmp_path / "lyrics.txt"
    ref.write_text("CiRCLE THANKS MUSiC\n", encoding="utf-8")

    captured: dict[str, object] = {}

    class DummyNoWordProvider:
        def __init__(self) -> None:
            self.capabilities = {"has_word_timestamps": False, "has_diarization": True, "has_confidence": False}

        def transcribe(self, ctx):
            from subhue.providers.base import ProviderOutput, ProviderSegment

            captured["keyterms"] = ctx.extra.get("keyterms")
            return ProviderOutput(
                provider="moss",
                model="moss-transcribe-diarize-pro",
                modality="audio",
                segments=[ProviderSegment(start_ms=0, end_ms=2000, text="hello", speaker_ids=["S01"])],
                speakers={"S01": {"name": "S01", "style": {"color": "#FFFFFF"}}},
                capabilities=self.capabilities,
            )

    monkeypatch.setattr(
        pipeline_cmd,
        "_ensure_media",
        lambda _ws, _cfg: {"file_name": "song.mp4", "duration_ms": 2000, "audio_channels": 2},
    )
    monkeypatch.setattr(
        pipeline_cmd,
        "_resolve_profile_cfg",
        lambda *_a, **_kw: ("live_concert", {"provider": "moss", "vocal_sep": False}, []),
    )
    monkeypatch.setattr(pipeline_cmd, "_provider_for", lambda *_a, **_kw: DummyNoWordProvider())
    res = pipeline_cmd._impl_transcribe(
        str(video),
        None,
        ref=str(ref),
        keyterms="MyGO!!!!!",
    )
    assert res["ok"] is True
    assert "align --aligner ctc" in res["next"]
    assert captured["keyterms"] == ["MyGO!!!!!", "CiRCLE", "THANKS", "MUSiC"]
    assert res["keyterms_used"] == 4
