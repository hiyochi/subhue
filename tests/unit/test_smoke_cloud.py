from __future__ import annotations

import runpy
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from subhue.core.config import DEFAULTS
from subhue.providers.base import ProviderContext, ProviderSegment
from subhue.schema.response import SubhueError

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "smoke_cloud.py"


@pytest.mark.parametrize("provider", ["gemini", "moss"])
def test_cloud_smoke_without_upload_checks_credentials_only(monkeypatch, capsys, provider):
    entry = runpy.run_path(str(SCRIPT))
    monkeypatch.setattr("sys.argv", [str(SCRIPT), "--provider", provider])
    monkeypatch.setitem(entry["main"].__globals__, "get_secret", lambda *_: "fixture-key")
    assert entry["main"]() == 0
    assert capsys.readouterr().out.strip() == f'{{"credentials_configured": {{"{provider}": true}}}}'


@pytest.mark.parametrize("resume_sends_request, status", [(False, 404), (True, 404), (False, 200)])
def test_gemini_cloud_smoke_checks_resume_and_remote_deletion(monkeypatch, tmp_path, resume_sends_request, status):
    entry = runpy.run_path(str(SCRIPT))
    smoke = entry["_smoke_provider"]
    client_class = httpx.Client

    def client(**kwargs):
        return client_class(transport=httpx.MockTransport(lambda _: httpx.Response(status)), **kwargs)

    class Provider:
        def __init__(self, api_key, client):
            self.client = client

        def transcribe(self, ctx):
            if not ctx.resume or resume_sends_request:
                self.client.post("https://fixture.invalid/transcribe")
            return SimpleNamespace(segments=[ProviderSegment(start_ms=100, end_ms=500, text="sample")])

    monkeypatch.setitem(smoke.__globals__, "GeminiProvider", Provider)
    monkeypatch.setattr(httpx, "Client", client)
    ctx = ProviderContext(DEFAULTS, {}, tmp_path, tmp_path / "fixture.wav", {}, "test", tmp_path)
    (tmp_path / "remote_files.json").write_text('[{"name": "files/fixture"}]', encoding="utf-8")
    if resume_sends_request or status != 404:
        with pytest.raises(SubhueError) as exc:
            smoke("gemini", ctx, "fixture-key")
        expected = "SMOKE_CACHE_MISS" if resume_sends_request else "SMOKE_REMOTE_CLEANUP_UNVERIFIED"
        assert exc.value.error_code == expected
    else:
        assert smoke("gemini", ctx, "fixture-key") == {
            "segments": 1,
            "requests": 1,
            "resume_requests": 0,
            "deleted_files": 1,
        }
