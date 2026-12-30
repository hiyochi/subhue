from __future__ import annotations

import hashlib
import json
import runpy
import tarfile
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
MANIFEST = SCRIPTS_DIR / "fixtures_manifest.json"
FETCH_SCRIPT = SCRIPTS_DIR / "fetch_fixtures.py"


def test_fixtures_manifest_is_valid():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    assert data["model"]
    assert data["license"]
    assert data["sample_rate"] == 16000
    fixtures = data["fixtures"]
    assert len(fixtures) >= 3
    ids = set()
    files = set()
    for item in fixtures:
        assert item["id"] not in ids
        assert item["file"] not in files
        ids.add(item["id"])
        files.add(item["file"])
        assert item["file"].endswith(".wav")
        assert item["language"]
        assert item["tts_language"]
        assert item["turns"]
        for turn in item["turns"]:
            assert turn["speaker"]
            assert turn["text"].strip()


def test_fetch_fixtures_verify_only_and_mismatch(tmp_path: Path):
    entry = runpy.run_path(str(FETCH_SCRIPT))
    wav = tmp_path / "en_smoke.wav"
    wav.write_bytes(b"fake-wav")
    digest = hashlib.sha256(b"fake-wav").hexdigest()
    meta = {
        "model": "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice",
        "files": [{"id": "en_smoke", "file": "en_smoke.wav", "sha256": digest}],
    }
    (tmp_path / "manifest.generated.json").write_text(json.dumps(meta), encoding="utf-8")

    ok = entry["_verify_dir"](tmp_path)
    assert ok["ok"] is True
    assert ok["count"] == 1

    wav.write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="mismatched"):
        entry["_verify_dir"](tmp_path)


def test_fetch_fixtures_rejects_path_traversal(tmp_path: Path):
    entry = runpy.run_path(str(FETCH_SCRIPT))
    archive = tmp_path / "evil.tar.gz"
    payload = tmp_path / "payload.txt"
    payload.write_text("bad", encoding="utf-8")
    with tarfile.open(archive, "w:gz") as tf:
        tf.add(payload, arcname="../escape.txt")

    with pytest.raises(ValueError, match="path traversal"):
        entry["_safe_extract_tar"](archive, tmp_path / "dest")
