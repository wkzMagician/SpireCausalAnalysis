import gzip
import json
from dataclasses import replace

import httpx
import pandas as pd
import pytest

from spire_balance.config import Config
from spire_balance.demo import make_demo
from spire_balance.download import paged_export, static_download, stream_export
from spire_balance.io import read_records
from spire_balance.pipeline import estimate
from spire_balance.prepare import audit_native, prepare


def test_paginated_gzip_export_resume_recovers_uncommitted_append(tmp_path):
    def handler(request):
        if request.url.params.get("cursor") == "next":
            return httpx.Response(200, content=gzip.compress(b'{"run_id":"b"}\n'))
        return httpx.Response(
            200,
            content=gzip.compress(b'{"run_id":"a"}\n'),
            headers={"X-Next-Cursor": "next"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    output = tmp_path / "runs.jsonl"
    paged_export(client, output, "v0.113.1", pages=1, delay=0)
    with output.open("ab") as stream:
        stream.write(b"uncommitted garbage")
    final = paged_export(client, output, "v0.113.1", pages=1, delay=0)
    assert final["complete"]
    assert [r["run_id"] for r in read_records(output)] == ["a", "b"]


def test_static_download_validates_hash_and_range(tmp_path):
    content = gzip.compress(b'{"run_id":"a"}\n')
    destination = tmp_path / "runs.gz"
    partial = destination.with_suffix(".gz.part")
    partial.write_bytes(content[:5])

    def handler(request):
        assert request.headers["Range"] == "bytes=5-"
        return httpx.Response(
            206,
            stream=httpx.ByteStream(content[5:]),
            headers={"Content-Range": f"bytes 5-{len(content) - 1}/{len(content)}"},
        )

    import hashlib

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        static_download(
            client,
            "/exports/example.gz",
            destination,
            hashlib.sha256(content).hexdigest(),
        )
    assert destination.read_bytes() == content
    with pytest.raises(ValueError, match="must belong"):
        static_download(client, "https://invalid.example/run.gz", destination)


def test_native_audit_reports_no_certified_snapshots(tmp_path):
    source = tmp_path / "native.run"
    source.write_text(
        json.dumps(
            dict(players=[dict(character="CHARACTER.FOOL", deck=[])], player_token="p")
        )
    )
    audit = audit_native(source, tmp_path / "audit.json")
    assert audit["missing"]["initial_state"] == 1
    assert audit["characters"] == {"CHARACTER.FOOL": 1}


def test_streaming_fallback_commits_complete_gzip_pages_and_resumes(tmp_path):
    def handler(request):
        if request.url.params.get("cursor") == "next":
            return httpx.Response(
                200, stream=httpx.ByteStream(gzip.compress(b'{"run_id":"b"}\n'))
            )
        return httpx.Response(
            200,
            stream=httpx.ByteStream(gzip.compress(b'{"run_id":"a"}\n')),
            headers={"X-Next-Cursor": "next"},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        first = stream_export(
            client, tmp_path, "v0.113.1", limit=1, max_pages=1, delay=0
        )
        assert not first["complete"]
        final = stream_export(client, tmp_path, "v0.113.1", limit=1, delay=0)
    assert final["complete"] and final["runs"] == 2
    assert [r["run_id"] for r in read_records(tmp_path)] == ["a", "b"]


def test_entire_pipeline_writes_auditable_synthetic_outputs(tmp_path):
    source = make_demo(tmp_path / "source", 240)
    config = replace(Config(), min_cell_n=10)
    prepared = tmp_path / "prepared"
    prepare(
        source / "history.jsonl",
        source / "runs.jsonl",
        source / "cards.json",
        prepared,
        config,
        history_complete=True,
    )
    output = tmp_path / "analysis"
    result = estimate(prepared, output, config)
    assert result["n_cards"] == 8
    assert result["prepare_audit"]["synthetic"]
    assert "模拟数据演示" in (output / "report.md").read_text(encoding="utf-8")
    effects = pd.read_csv(output / "effects.csv")
    assert effects.n_runs.le(effects.n).all()
    predictions = pd.read_parquet(output / "nuisance_oof.parquet")
    assert predictions.groupby("run_id").fold.nunique().eq(1).all()
    assert predictions.e.between(config.propensity_clip, 1 - config.propensity_clip).all()
    with pytest.raises(ValueError, match="mismatch"):
        estimate(prepared, tmp_path / "bad", replace(config, character="SILENT"))
    with pytest.raises(ValueError, match="exogenous_whitelist"):
        estimate(
            prepared,
            tmp_path / "bad_wl",
            replace(config, exogenous_whitelist=not config.exogenous_whitelist),
        )


def test_incomplete_history_suppresses_formal_recommendations(tmp_path):
    source = make_demo(tmp_path / "source", 100)
    config = replace(Config(), min_cell_n=5)
    prepared = tmp_path / "prepared"
    prepare(
        source / "history.jsonl",
        source / "runs.jsonl",
        source / "cards.json",
        prepared,
        config,
    )
    result = estimate(prepared, tmp_path / "output", config)
    assert not result["population_ready"]
    recommendations = pd.read_csv(tmp_path / "output" / "recommendations.csv")
    assert recommendations.recommendation.eq("insufficient_evidence").all()


def test_stream_export_handles_non_numeric_retry_after(tmp_path, monkeypatch):
    monkeypatch.setattr("spire_balance.download.time.sleep", lambda _: None)
    attempts = 0

    def handler(_request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(
                429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}
            )
        return httpx.Response(
            200, stream=httpx.ByteStream(gzip.compress(b'{"run_id":"ok"}\n'))
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        state = stream_export(client, tmp_path, "v0.113.1", limit=1, delay=0)
    assert attempts == 2
    assert state["complete"] and state["runs"] == 1
