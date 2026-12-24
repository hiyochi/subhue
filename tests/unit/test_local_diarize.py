from __future__ import annotations

from pathlib import Path
from typing import Any

from subhue.cli.pipeline_stages import impl_diarize
from subhue.core import worker
from subhue.core.config import DEFAULTS
from subhue.core.runner import MODEL_REGISTRY
from subhue.core.workers.diarize import (
    _is_wespeaker_model,
    _resolve_wespeaker_onnx,
    _spectral_or_fallback_cluster,
    aggregate_segment_speaker,
    assign_speaker_for_word,
    cluster_embeddings,
    merge_speaker_turns,
    normalize_diarize_model,
    reindex_speakers_by_order,
    split_segment_windows,
)
from subhue.core.workspace import Workspace
from subhue.providers.base import ProviderContext
from subhue.providers.diarize import (
    DEFAULT_SPEAKER_PALETTE,
    assign_default_speaker_colors,
    resolve_diarize_audio,
)
from subhue.providers.funasr import FunAsrProvider
from subhue.providers.qwen_asr import QwenAsrProvider
from subhue.providers.whisper import WhisperProvider
from subhue.schema.ir import (
    MediaInfo,
    Segment,
    SourceCapabilities,
    SourceInfo,
    Speaker,
    SpeakerStyle,
    TranscriptIR,
    Word,
)


def _make_ctx(
    tmp_path: Path, video: Path, *, extra: dict[str, Any] | None = None, profile: dict[str, Any] | None = None
) -> ProviderContext:
    ws_dir = tmp_path / "run"
    chunks = ws_dir / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    (chunks / "analysis_16k.wav").write_bytes(b"RIFF")
    return ProviderContext(
        cfg=DEFAULTS,
        profile=profile or {},
        workspace_dir=ws_dir,
        media_path=video,
        media={"duration_ms": 10_000, "audio_stream_index": 0, "audio_start_offset_ms": 0},
        profile_name="podcast",
        project_dir=tmp_path,
        extra=extra or {},
    )


def test_campplus_registered_in_model_registry_and_pull_names(tmp_path, monkeypatch):
    spec = MODEL_REGISTRY["funasr-campplus"]
    assert spec["repo_id"] == "funasr/campplus"
    assert spec["env"] == "local-asr"
    assert spec["kind"] == "diarize"
    assert worker._MODEL_PULL_NAMES["funasr/campplus"] == "funasr-campplus"

    cache = tmp_path / "cache"
    snap = cache / "models--funasr--campplus" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "campplus_cn_common.bin").write_bytes(b"ok")
    monkeypatch.setenv("SUBHUE_MODEL_CACHE", str(cache))
    assert worker._resolve_funasr_model("cam++") == str(snap)


def test_cluster_embeddings_separates_speakers_on_short_clips():
    assert cluster_embeddings([]) == []
    assert cluster_embeddings([[1.0, 0.0]]) == [0]

    # Only 4 embeddings (< 20 where FunASR ClusterBackend would collapse to all zeros).
    embs = [
        [1.0, 0.05, 0.0],
        [0.0, 1.0, 0.05],
        [0.98, 0.02, 0.0],
        [0.02, 0.99, 0.0],
    ]
    labels = cluster_embeddings(embs, similarity_threshold=0.55)
    assert labels == [0, 1, 0, 1]


def test_cluster_embeddings_num_speakers_max_speakers_and_zero_norm():
    embs = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.99, 0.05, 0.0],
    ]
    assert cluster_embeddings(embs, num_speakers=2) == reindex_speakers_by_order(
        cluster_embeddings(embs, num_speakers=2)
    )
    assert len(set(cluster_embeddings(embs, num_speakers=2))) == 2
    assert len(set(cluster_embeddings(embs, num_speakers=1))) == 1
    assert len(set(cluster_embeddings(embs, similarity_threshold=0.99, max_speakers=2))) == 2

    # Zero-norm vectors must not crash or produce NaN.
    zero_labels = cluster_embeddings([[0.0, 0.0], [1.0, 0.0]])
    assert len(zero_labels) == 2


def test_windowing_turns_and_word_speaker_helpers():
    assert split_segment_windows(100, 1500) == [(100, 1500)]
    long_wins = split_segment_windows(0, 5000, window_ms=1500, hop_ms=750, max_split_ms=3000)
    assert len(long_wins) >= 4
    assert long_wins[0][0] == 0
    assert long_wins[-1][1] == 5000

    # Overlap-weighted majority vote.
    assert aggregate_segment_speaker([(0, 1500, 1), (1000, 2500, 0), (2000, 3000, 0)], 0, 3000) == 0

    turns = merge_speaker_turns([(0, 1500, 0), (1400, 2800, 0), (3000, 4500, 1)])
    assert turns == [
        {"start_ms": 0, "end_ms": 2800, "speaker_id": "spk_0"},
        {"start_ms": 3000, "end_ms": 4500, "speaker_id": "spk_1"},
    ]
    assert assign_speaker_for_word(500, 900, turns, "spk_1") == "spk_0"
    assert assign_speaker_for_word(3200, 3600, turns, "spk_0") == "spk_1"
    # Gap between turns falls back to nearest turn boundary (50 ms from spk_0 vs 50 ms from spk_1 -> tie picks first).
    assert assign_speaker_for_word(2810, 2860, turns, "spk_1") == "spk_0"
    assert assign_speaker_for_word(2940, 2990, turns, "spk_0") == "spk_1"


def test_funasr_native_diarization_and_short_clip_fallback(tmp_path, monkeypatch):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"v")

    # 1) Multi-speaker sentence_info returned natively by FunASR.
    ctx = _make_ctx(tmp_path, video, extra={"diarize": True, "num_speakers": 2})
    seen_payloads: list[dict[str, Any]] = []

    def fake_funasr_worker(extra, task, payload, cfg, *, timeout=3600.0):
        seen_payloads.append({"task": task, **payload})
        assert task == "asr_funasr"
        assert payload["diarize"] is True
        assert payload["num_speakers"] == 2
        return {
            "raw": [
                {
                    "text": "你好 啊 很 好",
                    "sentence_info": [
                        {"start": 0, "end": 800, "text": "你 好", "spk": 0, "timestamp": [[0, 300], [300, 800]]},
                        {
                            "start": 900,
                            "end": 1800,
                            "text": "很 好",
                            "spk": 1,
                            "timestamp": [[900, 1300], [1300, 1800]],
                        },
                    ],
                }
            ],
            "diarized": True,
        }

    monkeypatch.setattr("subhue.providers.funasr.run_worker", fake_funasr_worker)
    out = FunAsrProvider().transcribe(ctx)
    assert out.capabilities["has_diarization"] is True
    assert [(s.text, s.speaker_ids) for s in out.segments] == [("你好", ["spk_0"]), ("很好", ["spk_1"])]
    assert out.segments[0].words[0]["speaker_id"] == "spk_0"
    assert out.segments[1].words[0]["speaker_id"] == "spk_1"
    assert set(out.speakers) == {"spk_0", "spk_1"}
    assert out.report["diarization"]["speakers"] == 2

    # 2) Short-clip fallback when FunASR returns all spk=0 and num_speakers is None.
    ctx_auto = _make_ctx(tmp_path, video, extra={"diarize": True})
    diarize_called: list[str] = []

    def fake_funasr_all_zero(extra, task, payload, cfg, *, timeout=3600.0):
        return {
            "raw": [
                {
                    "sentence_info": [
                        {"start": 0, "end": 1000, "text": "甲说的话", "spk": 0},
                        {"start": 1200, "end": 2200, "text": "乙说的话", "spk": 0},
                    ]
                }
            ],
            "diarized": True,
        }

    def fake_diarize_worker(extra, task, payload, cfg, *, timeout=3600.0):
        diarize_called.append(task)
        return {
            "segment_speakers": [
                {"index": 0, "start_ms": 0, "end_ms": 1000, "speaker_id": "spk_0"},
                {"index": 1, "start_ms": 1200, "end_ms": 2200, "speaker_id": "spk_1"},
            ],
            "turns": [
                {"start_ms": 0, "end_ms": 1000, "speaker_id": "spk_0"},
                {"start_ms": 1200, "end_ms": 2200, "speaker_id": "spk_1"},
            ],
            "speakers": {
                "spk_0": {"name": "Speaker 0", "style": {"color": "#FFFFFF"}},
                "spk_1": {"name": "Speaker 1", "style": {"color": "#FFFFFF"}},
            },
            "engine": "campplus",
            "model": "cam++",
        }

    monkeypatch.setattr("subhue.providers.funasr.run_worker", fake_funasr_all_zero)
    monkeypatch.setattr("subhue.providers.diarize.run_worker", fake_diarize_worker)
    out_fb = FunAsrProvider().transcribe(ctx_auto)
    assert diarize_called == ["diarize_campplus"]
    assert [(s.speaker_ids) for s in out_fb.segments] == [["spk_0"], ["spk_1"]]
    assert out_fb.capabilities["has_diarization"] is True


def test_whisper_and_qwen_diarization_opt_in(tmp_path, monkeypatch):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"v")
    ctx_off = _make_ctx(tmp_path, video, extra={"diarize": False})
    ctx_on = _make_ctx(tmp_path, video, extra={"diarize": True, "num_speakers": 2})

    diarize_calls: list[dict[str, Any]] = []

    def fake_whisper_worker(extra, task, payload, cfg, *, timeout=3600.0):
        return {
            "language": "en",
            "segments": [
                {
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "hello world",
                    "words": [
                        {"text": "hello", "start_ms": 0, "end_ms": 700, "confidence": 0.9},
                        {"text": "world", "start_ms": 800, "end_ms": 1500, "confidence": 0.9},
                    ],
                },
                {"start_ms": 1800, "end_ms": 3000, "text": "hi there", "words": []},
            ],
        }

    def fake_qwen_worker(extra, task, payload, cfg, *, timeout=3600.0):
        return {
            "raw": {
                "language": "en",
                "segments": [
                    {"start_ms": 0, "end_ms": 1500, "text": "hello"},
                    {"start_ms": 1800, "end_ms": 3000, "text": "hi"},
                ],
            }
        }

    def fake_diarize_worker(extra, task, payload, cfg, *, timeout=3600.0):
        diarize_calls.append({"extra": extra, "task": task, **payload})
        return {
            "segment_speakers": [
                {"index": 0, "start_ms": 0, "end_ms": 1500, "speaker_id": "spk_0"},
                {"index": 1, "start_ms": 1800, "end_ms": 3000, "speaker_id": "spk_1"},
            ],
            "turns": [
                {"start_ms": 0, "end_ms": 750, "speaker_id": "spk_0"},
                {"start_ms": 760, "end_ms": 3000, "speaker_id": "spk_1"},
            ],
            "speakers": {
                "spk_0": {"name": "Speaker 0", "style": {"color": "#FFFFFF"}},
                "spk_1": {"name": "Speaker 1", "style": {"color": "#FFFFFF"}},
            },
            "engine": "campplus",
            "model": "cam++",
        }

    monkeypatch.setattr("subhue.providers.whisper.run_worker", fake_whisper_worker)
    monkeypatch.setattr("subhue.providers.qwen_asr.run_worker", fake_qwen_worker)
    monkeypatch.setattr("subhue.providers.diarize.run_worker", fake_diarize_worker)

    # Disabled by default / explicit False.
    out_off = WhisperProvider().transcribe(ctx_off)
    assert out_off.capabilities["has_diarization"] is False
    assert diarize_calls == []

    # Enabled for faster-whisper (per-word speaker turns applied).
    out_w = WhisperProvider().transcribe(ctx_on)
    assert len(diarize_calls) == 1
    assert diarize_calls[0]["extra"] == "local-asr"
    assert diarize_calls[0]["num_speakers"] == 2
    assert out_w.capabilities["has_diarization"] is True
    assert out_w.segments[0].speaker_ids == ["spk_0"]
    assert out_w.segments[0].words[0]["speaker_id"] == "spk_0"
    assert out_w.segments[0].words[1]["speaker_id"] == "spk_1"
    assert out_w.segments[1].speaker_ids == ["spk_1"]

    # Enabled for qwen3-asr.
    out_q = QwenAsrProvider().transcribe(ctx_on)
    assert len(diarize_calls) == 2
    assert out_q.capabilities["has_diarization"] is True
    assert [s.speaker_ids for s in out_q.segments] == [["spk_0"], ["spk_1"]]


def test_impl_diarize_updates_latest_stage_and_preserves_custom_styles(tmp_path, monkeypatch):
    video = tmp_path / "dialog.mp4"
    video.write_bytes(b"video")
    ws = Workspace.create(tmp_path, video)
    media = {
        "file_name": "dialog.mp4",
        "duration_ms": 5000,
        "has_video": True,
        "has_audio": True,
        "audio_stream_index": 0,
        "audio_start_offset_ms": 0,
        "fingerprint": ws.manifest["video"]["fingerprint"],
    }
    ws.set_media(media)
    chunks = ws.run_dir / "chunks"
    chunks.mkdir(parents=True, exist_ok=True)
    (chunks / "analysis_16k.wav").write_bytes(b"RIFF")

    ir = TranscriptIR(
        media=MediaInfo.model_validate(media),
        source=SourceInfo(
            provider="qwen3-asr",
            model="Qwen/Qwen3-ASR-0.6B",
            capabilities=SourceCapabilities(has_diarization=False),
        ),
        speakers={"spk_0": Speaker(name="Host", style=SpeakerStyle(color="#44DDFF"))},
        segments=[
            Segment(
                id="seg_0001",
                start_ms=0,
                end_ms=2000,
                text="Welcome back",
                words=[Word(text="Welcome", start_ms=0, end_ms=900)],
            ),
            Segment(id="seg_0002", start_ms=2200, end_ms=4200, text="Thanks for having me"),
        ],
    )
    ws.write_stage("01_raw", ir)

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        "subhue.providers.diarize.run_worker",
        lambda *_a, **_kw: {
            "segment_speakers": [
                {"index": 0, "start_ms": 0, "end_ms": 2000, "speaker_id": "spk_0"},
                {"index": 1, "start_ms": 2200, "end_ms": 4200, "speaker_id": "spk_1"},
            ],
            "turns": [
                {"start_ms": 0, "end_ms": 2000, "speaker_id": "spk_0"},
                {"start_ms": 2200, "end_ms": 4200, "speaker_id": "spk_1"},
            ],
            "speakers": {
                "spk_0": {"name": "Speaker 0", "style": {"color": "#FFFFFF"}},
                "spk_1": {"name": "Speaker 1", "style": {"color": "#FFFFFF"}},
            },
            "engine": "campplus",
            "model": "cam++",
        },
    )

    res = impl_diarize(str(video), None, num_speakers=2, auto_color=True)
    assert res["ok"] is True
    assert res["num_speakers"] == 2
    assert res["stage"] == "01_raw"
    assert res["speaker_colors"]["spk_0"] == "#44DDFF"
    assert res["speaker_colors"]["spk_1"] != "#FFFFFF"
    assert res["speaker_colors"]["spk_1"] != "#44DDFF"
    assert res["speaker_colors"]["spk_1"] in DEFAULT_SPEAKER_PALETTE

    updated = ws.load_stage("01_raw")
    assert updated.source.capabilities.has_diarization is True
    assert updated.speakers["spk_0"].name == "Host"
    assert updated.speakers["spk_0"].style.color == "#44DDFF"
    assert updated.speakers["spk_1"].name == "Speaker 1"
    assert updated.speakers["spk_1"].style.color == res["speaker_colors"]["spk_1"]
    assert [s.speaker_ids for s in updated.segments] == [["spk_0"], ["spk_1"]]
    assert updated.segments[0].words[0].speaker_id == "spk_0"


def test_spectral_or_fallback_cluster_modes_and_auto_color():
    import sys
    import types

    embs = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.95, 0.05, 0.0],
        [0.05, 0.95, 0.0],
        [0.98, 0.0, 0.0],
        [0.0, 0.98, 0.0],
    ]
    assert _spectral_or_fallback_cluster([], num_speakers=2) == ([], "none")
    assert _spectral_or_fallback_cluster([[1.0, 0.0]], num_speakers=2) == ([0], "trivial")
    assert _spectral_or_fallback_cluster(embs, num_speakers=1) == ([0] * len(embs), "trivial")

    labels_agg, method_agg = _spectral_or_fallback_cluster(embs, num_speakers=2, method="agglomerative")
    assert method_agg == "agglomerative"
    assert len(set(labels_agg)) == 2

    # Simulate SpectralCluster installed in local-asr without requiring sklearn/funasr in main venv.
    fake_np: Any = types.ModuleType("numpy")
    fake_np.float32 = "float32"
    fake_np.asarray = lambda data, dtype=None: data
    fake_cb: Any = types.ModuleType("funasr.models.campplus.cluster_backend")

    class _FakeSpectral:
        def __init__(self, min_num_spks=1, max_num_spks=12):
            self.max_num_spks = max_num_spks

        def __call__(self, x, oracle_num=None):
            assert oracle_num == 2
            return [2, 5, 2, 5, 2, 5]

    fake_cb.SpectralCluster = _FakeSpectral
    fake_km_mod: Any = types.ModuleType("sklearn.cluster")

    class _FakeKMeans:
        def __init__(self, n_clusters, n_init=20, random_state=0):
            self.n_clusters = n_clusters

        def fit_predict(self, x):
            return [i % self.n_clusters for i in range(len(x))]

    fake_km_mod.KMeans = _FakeKMeans

    saved = {k: sys.modules.get(k) for k in ("numpy", "funasr.models.campplus.cluster_backend", "sklearn.cluster")}
    try:
        sys.modules["numpy"] = fake_np
        sys.modules["funasr.models.campplus.cluster_backend"] = fake_cb
        sys.modules["sklearn.cluster"] = fake_km_mod

        sp_labels, sp_method = _spectral_or_fallback_cluster(embs, num_speakers=2, method="spectral")
        assert sp_method == "spectral"
        assert sp_labels == [0, 1, 0, 1, 0, 1]

        km_labels, km_method = _spectral_or_fallback_cluster(embs, num_speakers=2, method="kmeans")
        assert km_method == "kmeans"
        assert km_labels == [0, 1, 0, 1, 0, 1]
    finally:
        for k, mod in saved.items():
            if mod is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = mod

    # Auto-color preserves custom non-white colors and avoids palette collisions.
    speakers = {
        "spk_0": {"name": "A", "style": {"color": DEFAULT_SPEAKER_PALETTE[0]}},
        "spk_1": {"name": "B", "style": {"color": "#FFFFFF"}},
        "spk_2": {"name": "C", "style": {}},
    }
    assign_default_speaker_colors(speakers, preserve_existing=True)
    assert speakers["spk_0"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[0]
    assert speakers["spk_1"]["style"]["color"] != DEFAULT_SPEAKER_PALETTE[0]
    assert speakers["spk_1"]["style"]["color"] != speakers["spk_2"]["style"]["color"]

    # Overwriting when there are more speakers than palette entries wraps cleanly.
    many: dict[str, dict[str, Any]] = {
        f"spk_{i}": {"name": f"S{i}", "style": {"color": "#FFFFFF"}} for i in range(len(DEFAULT_SPEAKER_PALETTE) + 2)
    }
    assign_default_speaker_colors(many, preserve_existing=True)
    assert many["spk_0"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[0]
    assert many[f"spk_{len(DEFAULT_SPEAKER_PALETTE)}"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[0]


def test_resolve_diarize_audio_prefers_raw_and_center_over_vocals(tmp_path):
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    vocals = chunks / "analysis_16k_vocals.wav"
    raw = chunks / "analysis_16k.wav"
    center = chunks / "analysis_16k_center.wav"
    video = tmp_path / "v.mp4"
    vocals.write_bytes(b"voc")
    raw.write_bytes(b"raw")
    assert resolve_diarize_audio(chunks, video, {}, DEFAULTS, fallback=vocals) == raw

    center.write_bytes(b"ctr")
    assert resolve_diarize_audio(chunks, video, {}, DEFAULTS, fallback=vocals) == center


def test_funasr_and_whisper_auto_color(tmp_path, monkeypatch):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"v")
    ctx_color = _make_ctx(tmp_path, video, extra={"diarize": True, "auto_color": True})

    monkeypatch.setattr(
        "subhue.providers.funasr.run_worker",
        lambda *_a, **_kw: {
            "raw": [
                {
                    "sentence_info": [
                        {"start": 0, "end": 1000, "text": "你好", "spk": 0},
                        {"start": 1100, "end": 2200, "text": "你好啊", "spk": 1},
                    ]
                }
            ],
            "diarized": True,
        },
    )
    out_fun = FunAsrProvider().transcribe(ctx_color)
    assert out_fun.speakers["spk_0"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[0]
    assert out_fun.speakers["spk_1"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[1]

    monkeypatch.setattr(
        "subhue.providers.whisper.run_worker",
        lambda *_a, **_kw: {
            "language": "ja",
            "segments": [
                {"start_ms": 0, "end_ms": 1200, "text": "こんにちは", "words": []},
                {"start_ms": 1300, "end_ms": 2600, "text": "こんばんは", "words": []},
            ],
        },
    )
    monkeypatch.setattr(
        "subhue.providers.diarize.run_worker",
        lambda *_a, **_kw: {
            "segment_speakers": [
                {"index": 0, "start_ms": 0, "end_ms": 1200, "speaker_id": "spk_0"},
                {"index": 1, "start_ms": 1300, "end_ms": 2600, "speaker_id": "spk_1"},
            ],
            "turns": [
                {"start_ms": 0, "end_ms": 1200, "speaker_id": "spk_0"},
                {"start_ms": 1300, "end_ms": 2600, "speaker_id": "spk_1"},
            ],
            "speakers": {
                "spk_0": {"name": "Speaker 0", "style": {"color": "#FFFFFF"}},
                "spk_1": {"name": "Speaker 1", "style": {"color": "#FFFFFF"}},
            },
            "cluster_method": "spectral",
            "engine": "campplus",
            "model": "cam++",
        },
    )
    out_w = WhisperProvider().transcribe(ctx_color)
    assert out_w.speakers["spk_0"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[0]
    assert out_w.speakers["spk_1"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[1]
    assert out_w.report["diarization"]["cluster_method"] == "spectral"


def test_wespeaker_registry_aliases_onnx_resolution_and_ward_mode(tmp_path, monkeypatch):
    spec = MODEL_REGISTRY["wespeaker-resnet293"]
    assert spec["repo_id"] == "Wespeaker/wespeaker-voxceleb-resnet293-LM"
    assert spec["env"] == "local-asr"
    assert spec["kind"] == "diarize"
    assert "voxceleb_resnet293_LM.onnx" in spec["allow_patterns"]
    assert worker._MODEL_PULL_NAMES["Wespeaker/wespeaker-voxceleb-resnet293-LM"] == "wespeaker-resnet293"

    assert normalize_diarize_model(None) == "cam++"
    assert normalize_diarize_model("campplus") == "cam++"
    assert normalize_diarize_model("wespeaker-resnet293") == "wespeaker-resnet293"
    assert normalize_diarize_model("resnet293") == "wespeaker-resnet293"
    assert _is_wespeaker_model("wespeaker-resnet293") is True
    assert _is_wespeaker_model("cam++") is False

    cache = tmp_path / "cache"
    snap = cache / "models--Wespeaker--wespeaker-voxceleb-resnet293-LM" / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    onnx_file = snap / "voxceleb_resnet293_LM.onnx"
    onnx_file.write_bytes(b"onnx")
    monkeypatch.setenv("SUBHUE_MODEL_CACHE", str(cache))
    assert _resolve_wespeaker_onnx("wespeaker-resnet293") == onnx_file

    # Simulate sklearn AgglomerativeClustering (ward) with explicit k and silhouette auto-k.
    import sys
    import types

    class _FakeArray:
        def __init__(self, rows):
            self._rows = rows
            self.T = _FakeTranspose(rows)

        def __len__(self):
            return len(self._rows)

        def __getitem__(self, idx):
            if isinstance(idx, list):
                return [self._rows[i][j] for i, j in idx]
            return self._rows[idx]

        def __matmul__(self, other):
            return _FakeArray([[sum(a * b for a, b in zip(r, col)) for col in other._cols] for r in self._rows])

    class _FakeTranspose:
        def __init__(self, rows):
            self._cols = rows

    fake_np: Any = types.ModuleType("numpy")
    fake_np.float32 = "float32"
    fake_np.asarray = lambda data, dtype=None: _FakeArray(data)
    fake_np.triu_indices = lambda n, k=1: [(i, j) for i in range(n) for j in range(i + k, n)]
    fake_np.median = lambda vals: sorted(vals)[len(vals) // 2]
    fake_agg_mod: Any = types.ModuleType("sklearn.cluster")
    fake_metrics_mod: Any = types.ModuleType("sklearn.metrics")
    seen_kwargs: list[dict[str, Any]] = []

    class _FakeAgg:
        def __init__(self, **kwargs):
            seen_kwargs.append(kwargs)
            self.n_clusters = kwargs.get("n_clusters")

        def fit_predict(self, x):
            if self.n_clusters is not None:
                return [i % self.n_clusters for i in range(len(x))]
            return [i for i in range(len(x))]

    fake_agg_mod.AgglomerativeClustering = _FakeAgg
    # Fake silhouette picks k=2 cleanly (higher than k=3).
    fake_metrics_mod.silhouette_score = lambda x, labels, metric="cosine": 0.25 if len(set(labels)) == 2 else 0.08
    saved = {k: sys.modules.get(k) for k in ("numpy", "sklearn.cluster", "sklearn.metrics")}
    embs = [[1.0, 0.0], [0.0, 1.0], [0.9, 0.1], [0.1, 0.9], [0.95, 0.05], [0.05, 0.95]]
    try:
        sys.modules["numpy"] = fake_np
        sys.modules["sklearn.cluster"] = fake_agg_mod
        sys.modules["sklearn.metrics"] = fake_metrics_mod

        labels_k, method_k = _spectral_or_fallback_cluster(embs, num_speakers=2, method="ward")
        assert method_k == "ward"
        assert labels_k == [0, 1, 0, 1, 0, 1]
        assert seen_kwargs[-1]["linkage"] == "ward"
        assert seen_kwargs[-1]["n_clusters"] == 2

        labels_auto, method_auto = _spectral_or_fallback_cluster(embs, num_speakers=None, max_speakers=4, method="ward")
        assert method_auto == "ward"
        assert len(set(labels_auto)) == 2
    finally:
        for k, mod in saved.items():
            if mod is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = mod


def test_funasr_with_wespeaker_uses_post_pass_instead_of_native_campplus(tmp_path, monkeypatch):
    video = tmp_path / "talk.mp4"
    video.write_bytes(b"v")
    ctx = _make_ctx(
        tmp_path,
        video,
        extra={"diarize": True, "diarize_model": "wespeaker-resnet293", "cluster_method": "ward", "auto_color": True},
    )
    asr_payloads: list[dict[str, Any]] = []
    diar_payloads: list[dict[str, Any]] = []

    def fake_funasr(extra, task, payload, cfg, *, timeout=3600.0):
        asr_payloads.append(payload)
        return {
            "raw": [
                {"text": "你 好", "timestamp": [[0, 500], [500, 1000]]},
                {"text": "很 好", "timestamp": [[1200, 1700], [1700, 2200]]},
            ]
        }

    def fake_diarize(extra, task, payload, cfg, *, timeout=3600.0):
        diar_payloads.append(payload)
        return {
            "segment_speakers": [
                {"index": 0, "start_ms": 0, "end_ms": 1000, "speaker_id": "spk_0"},
                {"index": 1, "start_ms": 1200, "end_ms": 2200, "speaker_id": "spk_1"},
            ],
            "turns": [
                {"start_ms": 0, "end_ms": 1000, "speaker_id": "spk_0"},
                {"start_ms": 1200, "end_ms": 2200, "speaker_id": "spk_1"},
            ],
            "speakers": {
                "spk_0": {"name": "Speaker 0", "style": {"color": "#FFFFFF"}},
                "spk_1": {"name": "Speaker 1", "style": {"color": "#FFFFFF"}},
            },
            "engine": "wespeaker",
            "model": "wespeaker-resnet293",
            "cluster_method": "ward",
        }

    monkeypatch.setattr("subhue.providers.funasr.run_worker", fake_funasr)
    monkeypatch.setattr("subhue.providers.diarize.run_worker", fake_diarize)
    out = FunAsrProvider().transcribe(ctx)
    assert "diarize" not in asr_payloads[0]
    assert len(diar_payloads) == 1
    assert diar_payloads[0]["model"] == "wespeaker-resnet293"
    assert diar_payloads[0]["cluster_method"] == "ward"
    assert out.report["diarization"]["engine"] == "wespeaker"
    assert out.speakers["spk_0"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[0]
    assert out.speakers["spk_1"]["style"]["color"] == DEFAULT_SPEAKER_PALETTE[1]
