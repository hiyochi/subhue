from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from subhue.cli import pipeline_stages
from subhue.core.runner import MODEL_REGISTRY
from subhue.core.worker import TASKS
from subhue.core.workers.common import _MODEL_PULL_NAMES
from subhue.core.workers.sbd import (
    _join_cleaned_words,
    _resolve_special_token_id,
    _score_text_char_ends,
)
from subhue.core.workspace import Workspace
from subhue.postprocess.linter import lint_ir
from subhue.postprocess.resegment import (
    _compute_bracket_depths,
    apply_agent_resegment,
    prepare_agent_resegment,
    resegment_ir,
    solve_dp_word_groups,
)
from subhue.postprocess.sbd import is_boundary_model_dir, resolve_boundary_model_dir, score_word_streams
from subhue.schema.ir import MediaInfo, Segment, SourceInfo, TranscriptIR, Word
from subhue.schema.response import SubhueError


def _make_ir(segments: list[Segment], *, language: str = "en", duration_ms: int = 30_000) -> TranscriptIR:
    return TranscriptIR(
        media=MediaInfo(
            path="demo.webm",
            file_name="demo.webm",
            duration_ms=duration_ms,
            display_width=1920,
            display_height=1080,
        ),
        source=SourceInfo(primary_language=language),
        segments=segments,
    )


def _words(pairs: list[tuple[str, int, int]]) -> list[Word]:
    return [Word(text=t, start_ms=s, end_ms=e) for t, s, e in pairs]


def test_boundary_model_registered_and_worker_task_exposed() -> None:
    spec = MODEL_REGISTRY["punct-multilingual-small"]
    assert spec["repo_id"] == "Horizon-Labs/punctuation-restoration-small"
    assert spec["env"] == "align-qwen"
    assert spec["kind"] == "sbd"
    patterns = spec["allow_patterns"]
    assert "onnx/model_quantized.onnx" in patterns
    assert "tokenizer.json" in patterns
    assert "config.json" in patterns
    assert _MODEL_PULL_NAMES[spec["repo_id"]] == "punct-multilingual-small"

    base_spec = MODEL_REGISTRY["punct-multilingual-base"]
    assert base_spec["repo_id"] == "Horizon-Labs/punctuation-restoration-base"
    assert base_spec["env"] == "align-qwen"
    assert base_spec["kind"] == "sbd"
    assert "onnx/model_quantized.onnx" in base_spec["allow_patterns"]
    assert _MODEL_PULL_NAMES[base_spec["repo_id"]] == "punct-multilingual-base"
    assert "score_boundaries" in TASKS


def test_worker_sbd_helpers_preserve_decimals_and_pick_bos_over_config_cls() -> None:
    joined_en, ends_en = _join_cleaned_words(["version", "3.14,", "really?", "—", "ok."], cjk=False)
    assert joined_en == "version 3.14 really ok"
    assert ends_en == [7, 12, 19, None, 22]

    joined_zh, ends_zh = _join_cleaned_words(["今天，", "天气", "真好！"], cjk=True)
    assert joined_zh == "今天天气真好"
    assert ends_zh == [2, 4, 6]

    class _FakeTok:
        def token_to_id(self, content: str) -> int | None:
            return {"<bos>": 2, "<eos>": 1, "<pad>": 0}.get(content)

    # mmBERT tokenizer_config.json defines cls_token=<bos> (2) while config.json has cls_token_id=1.
    cls_id = _resolve_special_token_id(
        _FakeTok(),
        {"cls_token": "<bos>", "sep_token": "<eos>"},
        {"bos_token_id": 2, "eos_token_id": 1, "cls_token_id": 1, "sep_token_id": 1},
        role_keys=("cls_token", "bos_token"),
        cfg_id_keys=("bos_token_id", "cls_token_id"),
        fallback=2,
    )
    sep_id = _resolve_special_token_id(
        _FakeTok(),
        {"cls_token": "<bos>", "sep_token": "<eos>"},
        {"bos_token_id": 2, "eos_token_id": 1, "cls_token_id": 1, "sep_token_id": 1},
        role_keys=("sep_token", "eos_token"),
        cfg_id_keys=("eos_token_id", "sep_token_id"),
        fallback=1,
    )
    assert cls_id == 2
    assert sep_id == 1


def test_worker_score_text_char_ends_handles_offsets_and_overlap() -> None:
    np = pytest.importorskip("numpy")

    text = "alpha beta gamma delta"
    toks = [("alpha", (0, 5)), (" beta", (5, 10)), (" gamma ", (10, 17)), ("delta", (17, 22))]

    class _FakeTok:
        def encode(self, _s: str, add_special_tokens: bool = False) -> Any:
            assert add_special_tokens is False
            return SimpleNamespace(ids=[10, 11, 12, 13], offsets=[off for _, off in toks])

    seen_seqs: list[list[int]] = []

    class _FakeSession:
        def run(self, _out_names: list[str], feeds: dict[str, Any]) -> list[Any]:
            seq = feeds["input_ids"][0].tolist()
            seen_seqs.append(seq)
            n = len(seq)
            logits = np.zeros((1, n, 6), dtype=np.float32)
            # Token id 11 (" beta") gets strong comma (class 2); token id 13 ("delta") gets strong period (class 1).
            for pos, tid in enumerate(seq):
                if tid == 11:
                    logits[0, pos, 2] = 6.0
                elif tid == 13:
                    logits[0, pos, 1] = 6.0
                else:
                    logits[0, pos, 0] = 6.0
            return [logits]

    meta = {
        "cls_id": 2,
        "sep_id": 1,
        "hard_ids": [1, 3],
        "soft_ids": [2, 4, 5],
        "inputs": [("input_ids", "tensor(int64)"), ("attention_mask", "tensor(int64)")],
        "output_name": "logits",
    }
    probs = _score_text_char_ends(
        text,
        tokenizer=_FakeTok(),
        session=_FakeSession(),
        meta=meta,
        np_mod=np,
        chunk_tokens=3,
        overlap_tokens=1,
    )
    # Chunked with overlap -> wrapped in [cls=2, ..., sep=1].
    assert seen_seqs[0][0] == 2
    assert seen_seqs[0][-1] == 1
    assert len(seen_seqs) >= 2
    assert probs[10][1] > 0.95  # " beta" ends at 10
    assert probs[16][0] < 0.05 and probs[16][1] < 0.05  # " gamma " rstrip() -> 16
    assert probs[22][0] > 0.95  # "delta" ends at 22


def test_dp_regroup_fixes_japanese_beginners_with_full_cross_segment_context() -> None:
    seg1_words = _words(
        [
            ("slice", 483050, 483300),
            ("of", 483300, 483420),
            ("life", 483420, 483650),
            ("shows", 483650, 483950),
            ("are", 483950, 484150),
            ("also", 484150, 484400),
            ("useful", 484400, 484800),
            ("for", 484800, 484970),
            ("Japanese", 484970, 485450),
        ]
    )
    # 0 ms (actually 133 ms natural) seam before "beginners" in seg2, matching the real essay video.
    seg2_words = _words(
        [
            ("beginners", 485450, 486010),
            ("because", 486010, 486400),
            ("their", 486400, 486650),
            ("laid-back", 486650, 487200),
            ("pace", 487200, 487550),
            ("leads", 487790, 488100),
            ("to", 488100, 488250),
            ("less", 488250, 488550),
            ("dialogue", 488550, 489210),
            ("that", 489210, 489450),
            ("tends", 489450, 489800),
            ("to", 489800, 489960),
            ("be", 489960, 490120),
            ("simpler.", 490120, 490700),
        ]
    )
    ir = _make_ir(
        [
            Segment(
                id="seg_0282",
                start_ms=483050,
                end_ms=485450,
                text="slice of life shows are also useful for Japanese",
                words=seg1_words,
            ),
            Segment(
                id="seg_0283",
                start_ms=485450,
                end_ms=490700,
                text="beginners because their laid-back pace leads to less dialogue that tends to be simpler.",
                words=seg2_words,
            ),
        ],
        duration_ms=500_000,
    )

    seen_streams: list[list[str]] = []

    def fake_scorer(tokens: list[str], cjk: bool) -> list[tuple[float, float]]:
        assert cjk is False
        seen_streams.append(list(tokens))
        out: list[tuple[float, float]] = []
        for tok in tokens:
            low = tok.lower().rstrip(".,")
            if low == "beginners":
                out.append((0.05, 0.82))
            elif low == "dialogue":
                out.append((0.02, 0.50))
            elif low == "simpler":
                out.append((0.95, 0.02))
            else:
                out.append((0.0, 0.0))
        return out

    rep = resegment_ir(
        ir,
        max_duration_ms=5500,
        pause_ms=450,
        max_chars=68,
        regroup=True,
        boundary_scorer=fake_scorer,
    )
    assert rep["boundary_scorer"] == "neural:custom"
    assert rep["regrouped_runs"] == 1
    # Full contiguous discourse was passed in a single scorer call across seg_0282 + seg_0283.
    assert len(seen_streams) == 1
    assert "Japanese" in seen_streams[0] and "beginners" in seen_streams[0]
    assert ir.segments[0].text == "slice of life shows are also useful for Japanese beginners"
    assert ir.segments[1].text.startswith("because their laid-back pace")
    assert all("tends" not in s.text.split()[-1:] for s in ir.segments[:-1])


def test_dp_prosodic_lengthening_and_gap_work_without_any_wordlists() -> None:
    # Nonsense tokens impossible to match any hardcoded language wordlist.
    words = _words(
        [
            ("aaa", 0, 180),
            ("bbb", 190, 370),
            ("ccc", 380, 560),
            ("ddd", 570, 1180),  # Strong pre-boundary final-word lengthening (610 ms vs ~180 ms median)
            ("eee", 1420, 1600),  # + 240 ms silence gap
            ("fff", 1610, 1790),
            ("ggg", 1800, 1980),
            ("hhh", 1990, 2170),
        ]
    )
    tokens = [w.text for w in words]
    ranges, scores, _reasons = solve_dp_word_groups(
        words,
        tokens,
        max_duration_ms=1300,
        pause_ms=500,
        min_duration_ms=400,
        max_chars=24,
        cjk=False,
        neural_probs=None,
    )
    assert ranges == [(0, 4), (4, 8)]
    assert scores[4] > scores[3] and scores[4] > scores[5]


def test_log_scaled_neural_continuation_and_short_opener_preservation() -> None:
    words = _words(
        [
            ("w1", 0, 200),
            ("w2", 200, 400),
            ("w3", 400, 600),
            ("w4", 600, 800),
        ]
    )
    tokens = [w.text for w in words]
    # p=0.036 (weak clause boundary) should cleanly beat p=0.0001 (tight intra-phrase bond).
    _ranges, scores, _reasons = solve_dp_word_groups(
        words,
        tokens,
        max_duration_ms=5500,
        pause_ms=450,
        min_duration_ms=600,
        max_chars=68,
        cjk=False,
        neural_probs=[(0.0, 0.0001), (0.0, 0.036), (0.0, 0.0001), (0.0, 0.0)],
    )
    assert scores[2] - scores[1] > 4.0

    # Short discourse opener with comma should not shatter into an 8-char orphan cue.
    opener_words = _words(
        [
            ("Overall,", 0, 640),
            ("the", 800, 960),
            ("genre", 960, 1300),
            ("is", 1300, 1450),
            ("almost", 1450, 1850),
            ("scientifically", 1850, 2600),
            ("crafted.", 2600, 3280),
        ]
    )
    opener_ranges, _o_scores, _o_reasons = solve_dp_word_groups(
        opener_words,
        [w.text for w in opener_words],
        max_duration_ms=5500,
        pause_ms=450,
        min_duration_ms=600,
        max_chars=68,
        cjk=False,
        neural_probs=None,
    )
    assert opener_ranges == [(0, len(opener_words))]


def test_bracket_protection_keeps_cjk_and_french_titles_intact() -> None:
    cjk_text = "我觉得《尖帽子的魔法工坊》是一部非常治愈的奇幻作品。"
    cjk_words = _words([(ch, i * 180, (i + 1) * 180) for i, ch in enumerate(cjk_text)])
    ir = _make_ir(
        [Segment(id="seg_0001", start_ms=0, end_ms=len(cjk_text) * 180, text=cjk_text, language="zh", words=cjk_words)],
        language="zh",
    )
    resegment_ir(ir, max_duration_ms=4000, max_chars=18, use_boundary_model=False)
    # No cue should split inside 《尖帽子的魔法工坊》.
    assert any("《尖帽子的魔法工坊》" in s.text for s in ir.segments)

    fr_depths = _compute_bracket_depths(["«", "bonjour", "tout", "le", "monde", "»", "merci"])
    assert fr_depths[2] > 0 and fr_depths[4] > 0
    assert fr_depths[6] == 0

    # Stray unclosed quote beyond max_span_tokens must not poison later text.
    stray = ["“hello", *["word"] * 45]
    depths = _compute_bracket_depths(stray, max_span_tokens=10)
    assert all(d == 0 for d in depths)


def test_prepare_agent_resegment_emits_applicable_suggestions_and_warnings() -> None:
    seg_words = _words(
        [
            ("one", 0, 400),
            ("two", 400, 800),
            ("three", 800, 1200),
            ("four", 1200, 1600),
            ("five", 1600, 2000),
            ("six", 2000, 2400),
        ]
    )
    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=1200, text="one two three", words=seg_words[:3]),
            Segment(id="seg_0002", start_ms=1200, end_ms=2400, text="four five six", words=seg_words[3:]),
        ]
    )
    # Force a break on a low-score region (all neutral/continuation neural probs, tight max_duration_ms).
    prep = prepare_agent_resegment(
        ir,
        max_duration_ms=1200,
        pause_ms=450,
        min_duration_ms=400,
        max_chars=20,
        boundary_scorer=lambda tokens, _cjk: [(0.0, 0.0) for _ in tokens],
    )
    assert prep["scorer_mode"] == "neural:custom"
    assert len(prep["suggested_groups"]) >= 2
    assert any(w["code"] == "LOW_SCORE_BREAK" for w in prep["boundary_warnings"])

    # Suggested groups must apply verbatim via apply_agent_resegment.
    groups_payload = {
        "base_revision": prep["base_revision"],
        "groups": [{"from": g["from"], "to": g["to"]} for g in prep["suggested_groups"]],
    }
    applied = apply_agent_resegment(ir, groups_payload)
    assert applied["after_segments"] == len(prep["suggested_groups"])


def test_lint_detects_cross_cue_bracket_split_across_languages() -> None:
    ir = _make_ir(
        [
            Segment(id="seg_0001", start_ms=0, end_ms=1500, text="我觉得《尖帽子", language="zh"),
            Segment(id="seg_0002", start_ms=1500, end_ms=3000, text="的魔法工坊》很好看", language="zh"),
            Segment(id="seg_0003", start_ms=3200, end_ms=4500, text="还有《水星领航员》", language="zh"),
        ],
        language="zh",
    )
    lint = lint_ir(ir)
    cross = [i for i in lint["issues"] if i["code"] == "CROSS_CUE_BRACKET_SPLIT"]
    assert len(cross) == 1
    assert cross[0]["seg_id"] == "seg_0002"
    assert cross[0]["prev_seg_id"] == "seg_0001"
    assert cross[0]["pair"] == "《》"


def test_boundary_model_fallback_and_explicit_missing_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    empty_cache = tmp_path / "empty_hf_cache"
    empty_cache.mkdir()
    for env_k in ("SUBHUE_SBD_MODEL", "SUBHUE_MODEL_CACHE", "HF_HUB_CACHE", "HF_HOME"):
        monkeypatch.delenv(env_k, raising=False)
    monkeypatch.setenv("SUBHUE_MODEL_CACHE", str(empty_cache))

    assert resolve_boundary_model_dir(cfg={"models": {"cache_dir": str(empty_cache)}}) is None
    probs, mode = score_word_streams([(["hello", "world"], False)], cfg={"models": {"cache_dir": str(empty_cache)}})
    assert probs == [None]
    assert mode == "acoustic_prosodic_fallback"

    # Valid directory layout is recognized.
    fake_dir = tmp_path / "models--Horizon-Labs--punctuation-restoration-small" / "snapshots" / "abc123"
    (fake_dir / "onnx").mkdir(parents=True)
    (fake_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (fake_dir / "config.json").write_text("{}", encoding="utf-8")
    (fake_dir / "onnx" / "model_quantized.onnx").write_bytes(b"fake")
    assert is_boundary_model_dir(fake_dir) is True
    monkeypatch.delenv("SUBHUE_MODEL_CACHE", raising=False)
    assert resolve_boundary_model_dir(cfg={"models": {"cache_dir": str(tmp_path)}}) == fake_dir

    # Explicit invalid --boundary-model raises MODEL_NOT_FOUND instead of silently degrading.
    monkeypatch.chdir(tmp_path)
    video = tmp_path / "demo.webm"
    video.write_bytes(b"fake")
    ws = Workspace.create(tmp_path, video)
    ws.write_stage("04_aligned", _make_ir([Segment(id="seg_0001", start_ms=0, end_ms=1000, text="hi")]))
    bad_dir = str(tmp_path / "does_not_exist" / "model")
    with pytest.raises(SubhueError) as exc:
        pipeline_stages.impl_resegment(str(video), None, boundary_model=bad_dir)
    assert exc.value.error_code == "MODEL_NOT_FOUND"
