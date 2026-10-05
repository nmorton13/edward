"""Unavailable pages retain sources; transient failures retry without duplicate short-link jobs."""

import datetime
import json
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from edward.cli import app
from edward.models import CaptureInput
from edward.services import processor
from edward.services.capture import capture_item
from edward.services.network import (
    FetchResult,
    HTTPFetchError,
    NetworkError,
    ResponseTooLargeError,
    SSRFError,
    safe_fetch_url,
)
from edward.services.resource import get_or_create_url_resource
from edward.services.shortlinks import saved_link_destination
from edward.services.source_adapters import _tweet_urls


def seed(db, *, status="pending", error=None, attempts=0):
    with db.transaction() as conn:
        rid, _ = get_or_create_url_resource(conn, "https://t.co/test")
        now = datetime.datetime.now(datetime.UTC).isoformat()
        conn.execute(
            """INSERT INTO processing_jobs
            (id,job_key,resource_id,stage,status,attempts,max_attempts,available_at,created_at,updated_at,last_error)
            VALUES ('linkjob','fetch:test',?,'resource-fetch',?,?,3,?,?,?,?)""",
            (rid, status, attempts, now, now, now, error),
        )
    return rid


def job(db):
    with db.connection() as conn:
        return dict(conn.execute("SELECT * FROM processing_jobs WHERE id='linkjob'").fetchone())


@pytest.mark.parametrize(
    "error,reason",
    [
        (HTTPFetchError(401), "access-denied"),
        (HTTPFetchError(403), "access-denied"),
        (HTTPFetchError(404), "not-found"),
        (HTTPFetchError(410), "not-found"),
        (HTTPFetchError(400), "http-error"),
        (HTTPFetchError(501), "http-error"),
        (ResponseTooLargeError("Response size exceeds limit"), "response-too-large"),
        (SSRFError("Blocked unsafe IP literal"), "unsafe-url"),
        (NetworkError("HTTP request failed: certificate verify failed"), "certificate-error"),
        (NetworkError("Exceeded maximum redirect limit of 5"), "redirect-error"),
    ],
)
def test_unavailable_page_stops_after_one_attempt(
    test_db, test_blob_store, monkeypatch, error, reason
):
    rid = seed(test_db)
    calls = []

    def fetch(url):
        calls.append(url)
        raise error

    monkeypatch.setattr(processor, "safe_fetch_url", fetch)
    processor.process_pending_jobs(test_db, test_blob_store, stage="resource-fetch", limit=10)
    processor.process_pending_jobs(test_db, test_blob_store, stage="resource-fetch", limit=10)
    assert len(calls) == 1
    assert job(test_db)["status"] == "failed"
    assert job(test_db)["attempts"] == 1
    with test_db.transaction() as conn:
        assert processor.retry_failed_jobs(conn) == 0
        assert conn.execute("SELECT id FROM resources WHERE id=?", (rid,)).fetchone()
        assert conn.execute("SELECT COUNT(*) FROM source_snapshots").fetchone()[0] == 0
        assert processor.get_processing_status(conn)["link_failures"] == {"failed": {reason: 1}}
        assert processor.retry_failed_jobs(conn, include_unavailable_links=True) == 1


@pytest.mark.parametrize(
    "error",
    [
        HTTPFetchError(408),
        HTTPFetchError(425),
        HTTPFetchError(503),
        NetworkError("HTTP request failed: connection reset by peer"),
        SSRFError("Failed to resolve hostname 'example.com'"),
    ],
)
def test_temporary_failure_has_bounded_retry_budget(test_db, test_blob_store, monkeypatch, error):
    seed(test_db)

    def fetch(url):
        raise error

    monkeypatch.setattr(processor, "safe_fetch_url", fetch)
    for attempt in range(1, 4):
        with test_db.transaction() as conn:
            conn.execute("UPDATE processing_jobs SET available_at='2000-01-01' WHERE id='linkjob'")
        processor.process_pending_jobs(test_db, test_blob_store, stage="resource-fetch", limit=1)
        assert job(test_db)["attempts"] == attempt
        assert job(test_db)["status"] == ("failed" if attempt == 3 else "pending")


@pytest.mark.parametrize("status,expected_attempts", [(429, 0), (503, 1)])
def test_http_retry_after_is_honored(
    test_db, test_blob_store, monkeypatch, status, expected_attempts
):
    seed(test_db)
    monkeypatch.setattr(
        processor,
        "safe_fetch_url",
        lambda url: FetchResult(url, url, status, {}, b"", "", 0, retry_after="1800"),
    )
    result = processor.process_pending_jobs(
        test_db, test_blob_store, stage="resource-fetch", limit=10
    )
    row = job(test_db)
    assert row["status"] == "pending" and row["attempts"] == expected_attempts
    delay = (
        datetime.datetime.fromisoformat(row["available_at"]) - datetime.datetime.now(datetime.UTC)
    ).total_seconds()
    assert 1790 < delay <= 1800
    assert result["rate_limited"] == (1 if status == 429 else 0)


def test_retry_after_metadata_does_not_enter_snapshot_headers():
    response = httpx.Response(
        429,
        headers={"Retry-After": "120", "Set-Cookie": "secret"},
        content=b"busy",
        request=httpx.Request("GET", "https://example.com"),
    )
    with (
        patch("edward.services.network.validate_url_for_ssrf"),
        patch("httpx.Client.send", return_value=response),
    ):
        result = safe_fetch_url("https://example.com")
    assert result.retry_after == "120"
    assert "retry-after" not in result.headers and "set-cookie" not in result.headers


def test_saved_destination_fetch_preserves_resource_identity_and_note(
    test_db, test_blob_store, monkeypatch
):
    rid = seed(
        test_db,
        status="failed",
        error="HTTP fetch returned error status 404 for 'https://t.co/test'",
        attempts=3,
    )
    payload = {
        "reader": {
            "data": {
                "entities": {
                    "urls": [
                        {"url": "https://t.co/test", "expanded_url": "https://example.com/article"}
                    ]
                }
            }
        }
    }
    h, _ = test_blob_store.store_bytes(json.dumps(payload).encode())
    with test_db.transaction() as conn:
        captured = capture_item(
            conn, CaptureInput(url="https://x.com/i/status/123", note="Keep my note")
        )
        conn.execute(
            "INSERT INTO capture_resources(capture_id,resource_id,relationship_type,created_at) VALUES (?,?,'linked',?)",
            (captured["capture_id"], rid, datetime.datetime.now(datetime.UTC).isoformat()),
        )
        conn.execute(
            "INSERT INTO source_snapshots(id,resource_id,content_hash,blob_path,size_bytes,created_at) VALUES ('saved',?,?,?,?,?)",
            (
                captured["resource_id"],
                h,
                f"{h[:2]}/{h}",
                len(json.dumps(payload)),
                datetime.datetime.now(datetime.UTC).isoformat(),
            ),
        )
        preview = processor.reconcile_link_jobs(conn, test_blob_store, dry_run=True)
        assert preview["saved_destination_requeued"] == 1
        assert (
            conn.execute("SELECT status FROM processing_jobs WHERE id='linkjob'").fetchone()[0]
            == "failed"
        )
        processor.reconcile_link_jobs(conn, test_blob_store)
        conn.execute(
            "UPDATE processing_jobs SET status='completed' WHERE stage='resource-fetch' AND resource_id=?",
            (captured["resource_id"],),
        )
    calls = []

    def fetch(url):
        calls.append(url)
        return FetchResult(
            url, url, 200, {"content-type": "text/html"}, b"<p>Article text</p>", "hash", 0
        )

    monkeypatch.setattr(processor, "safe_fetch_url", fetch)
    processor.process_pending_jobs(test_db, test_blob_store, stage="resource-fetch", limit=1)
    assert "https://example.com/article" in calls
    assert job(test_db)["status"] == "completed"
    with test_db.connection() as conn:
        assert (
            conn.execute("SELECT canonical_url FROM resources WHERE id=?", (rid,)).fetchone()[0]
            == "https://t.co/test"
        )
        assert (
            conn.execute(
                "SELECT user_note FROM captures WHERE id=?", (captured["capture_id"],)
            ).fetchone()[0]
            == "Keep my note"
        )
        assert conn.execute(
            "SELECT body FROM search_documents WHERE object_id=?", (captured["capture_id"],)
        ).fetchone()


def test_saved_expansion_requires_exact_unambiguous_http_url():
    assert (
        saved_link_destination(
            {"urls": [{"url": "https://t.co/test", "expanded_url": "https://example.com"}]},
            "https://t.co/test",
        )
        == "https://example.com"
    )
    assert (
        saved_link_destination(
            {"text": "https://t.co/test -> https://example.com"}, "https://t.co/test"
        )
        is None
    )
    assert (
        saved_link_destination(
            {"url": "https://t.co/test", "expanded_url": "file:///etc/passwd"}, "https://t.co/test"
        )
        is None
    )
    assert (
        saved_link_destination(
            [
                {"url": "https://t.co/test", "expanded_url": u}
                for u in ["https://example.com/a", "https://example.com/b"]
            ],
            "https://t.co/test",
        )
        is None
    )


def test_saved_destination_is_still_ssrf_guarded(test_db, test_blob_store, monkeypatch):
    seed(test_db)
    h, _ = test_blob_store.store_bytes(
        json.dumps(
            {"url": "https://t.co/test", "expanded_url": "http://127.0.0.1/private"}
        ).encode()
    )
    with pytest.raises(SSRFError):
        processor._perform_job_work(
            test_blob_store,
            {"stage": "resource-fetch"},
            {"canonical_url": "https://t.co/test", "saved_snapshot_hashes": [h]},
        )


def test_future_import_does_not_queue_shortlink_and_expanded_duplicate():
    entities = {
        "urls": [{"url": "https://t.co/test", "expanded_url": "https://example.com/article"}]
    }
    assert _tweet_urls(entities, "Read https://t.co/test. Also https://example.com/article") == [
        "https://example.com/article"
    ]
    assert _tweet_urls({}, "Read https://t.co/unknown") == ["https://t.co/unknown"]
    assert _tweet_urls(
        {"urls": [{"url": "https://t.co/test", "expanded_url": "file:///etc/passwd"}]},
        "https://t.co/test",
    ) == ["https://t.co/test"]


def test_repair_cli_is_scoped_previewable_and_idempotent(test_db, test_blob_store, monkeypatch):
    monkeypatch.setattr("edward.cli.get_services", lambda: (test_db, test_blob_store))
    seed(test_db, error="HTTP fetch returned error status 403")
    runner = CliRunner()
    preview = runner.invoke(app, ["repair-link-jobs", "--dry-run", "--json"])
    assert preview.exit_code == 0 and json.loads(preview.stdout)["unavailable_marked_failed"] == 1
    assert job(test_db)["status"] == "pending"
    result = runner.invoke(app, ["repair-link-jobs", "--json"])
    assert result.exit_code == 0 and json.loads(result.stdout)["unavailable_marked_failed"] == 1
    assert job(test_db)["attempts"] == 0
    again = runner.invoke(app, ["repair-link-jobs", "--json"])
    assert json.loads(again.stdout)["unavailable_marked_failed"] == 0


def test_terminal_failure_cannot_complete_another_workers_lease(test_db, test_blob_store):
    seed(test_db)
    with test_db.transaction() as conn:
        stale = processor.claim_job(conn, "old-worker", stage="resource-fetch")
    with test_db.transaction() as conn:
        conn.execute("UPDATE processing_jobs SET lease_owner='new-worker' WHERE id='linkjob'")
    with test_db.transaction() as conn:
        outcome = processor._persist_job_result(
            conn, test_blob_store, stale, None, HTTPFetchError(403), worker_id="old-worker"
        )
    assert outcome == "lost-lease"
    assert job(test_db)["status"] == "running" and job(test_db)["lease_owner"] == "new-worker"


def test_repair_does_not_touch_other_stages_leases_or_unknown_errors(test_db):
    seed(test_db, status="failed", error="HTTP fetch returned error status 503", attempts=3)
    now = datetime.datetime.now(datetime.UTC).isoformat()
    with test_db.transaction() as conn:
        for ident, stage, status, error, owner in [
            ("other", "classify", "failed", "HTTP fetch returned error status 503", None),
            (
                "leased",
                "resource-fetch",
                "pending",
                "HTTP fetch returned error status 403",
                "worker",
            ),
            ("unknown", "resource-fetch", "failed", "Unexpected internal bug", None),
        ]:
            conn.execute(
                """INSERT INTO processing_jobs(id,job_key,stage,status,last_error,lease_owner,available_at,created_at,updated_at)
            VALUES (?,?,?,?,?,?,?,?,?)""",
                (ident, ident, stage, status, error, owner, now, now, now),
            )
        before = [
            tuple(row)
            for row in conn.execute(
                "SELECT * FROM processing_jobs WHERE id != 'linkjob' ORDER BY id"
            )
        ]
        preview = processor.reconcile_link_jobs(conn, dry_run=True)
        assert preview["temporary_failures_requeued"] == 1
        assert (
            conn.execute("SELECT attempts FROM processing_jobs WHERE id='linkjob'").fetchone()[0]
            == 3
        )
        processor.reconcile_link_jobs(conn)
        assert before == [
            tuple(row)
            for row in conn.execute(
                "SELECT * FROM processing_jobs WHERE id != 'linkjob' ORDER BY id"
            )
        ]
        assert processor.reconcile_link_jobs(conn)["temporary_failures_requeued"] == 0
    assert job(test_db)["status"] == "pending" and job(test_db)["attempts"] == 0
