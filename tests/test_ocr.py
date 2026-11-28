"""Image attachments: media URLs belong to the post, and their text is OCR'd.

Two invariants govern this module:

1. An image URL inside a post's entities is not a source. It must never become
   its own resource.
2. Text read out of an image must never be presented as the author's words.
"""

import pytest

from edward.services.ocr import (
    MIN_USABLE_CHARS,
    OCR_PROVENANCE_PREFIX,
    OcrExtractionError,
    _normalize_ocr_text,
    enqueue_ocr_extraction,
    format_ocr_passage,
    is_image_attachment,
)
from edward.services.source_adapters import (
    _tweet_media_urls,
    is_twitter_media_url,
)

# --------------------------------------------------------------------------
# Media URL recognition
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "https://pbs.twimg.com/media/HSwAPAfbMAAa1fq.jpg",
        "https://pbs.twimg.com/amplify_video_thumb/2102352673911578624/img/VjMhTnGQZ1M78fhV.jpg",
        "https://pbs.twimg.com/ext_tw_video_thumb/123/pu/img/abc.jpg",
        "https://pbs.twimg.com/tweet_video_thumb/abc.jpg",
        "https://video.twimg.com/ext_tw_video/123/pu/vid/720x720/abc.mp4",
    ],
)
def test_twitter_media_urls_are_recognized(url):
    assert is_twitter_media_url(url) is True


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/article-about-data-centers",
        "https://arxiv.org/abs/2401.00001",
        "https://x.com/someone/status/12345",
        "https://pbs.twimg.com/profile_images/123/avatar.jpg",
        "https://news.ycombinator.com/item?id=1",
    ],
)
def test_real_pages_are_not_media(url):
    """A linked article must survive; only the image asset is demoted."""
    assert is_twitter_media_url(url) is False


def test_media_urls_are_found_inside_entities():
    """birdclaw hides the media URL in entities_json.urls — the original bug."""
    entities = {
        "urls": [
            {
                "url": "https://pbs.twimg.com/media/HSwAPAfbMAAa1fq.jpg",
                "expandedUrl": "https://pbs.twimg.com/media/HSwAPAfbMAAa1fq.jpg",
            }
        ]
    }
    media = [{"url": "https://pbs.twimg.com/media/HSwAPAfbMAAa1fq.jpg", "type": "image"}]

    found = _tweet_media_urls(media, entities, "built a malware scanner https://t.co/x")

    assert found == ["https://pbs.twimg.com/media/HSwAPAfbMAAa1fq.jpg"]


def test_video_variants_are_collected():
    media = [
        {
            "url": "https://pbs.twimg.com/amplify_video_thumb/1/img/t.jpg",
            "type": "video",
            "variants": [{"url": "https://video.twimg.com/ext_tw_video/1/pu/vid/720x720/a.mp4"}],
        }
    ]

    found = _tweet_media_urls(media, {}, "")

    assert "https://video.twimg.com/ext_tw_video/1/pu/vid/720x720/a.mp4" in found


def test_a_post_with_no_media_yields_nothing():
    assert _tweet_media_urls([], {}, "just text, no links") == []


# --------------------------------------------------------------------------
# Image detection
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,mime",
    [
        ("photo.jpg", ""),
        ("photo.jpeg", ""),
        ("scan.png", ""),
        ("shot.webp", ""),
        ("image.heic", ""),
        ("whatever", "image/png"),
        ("unknown", "image/jpeg"),
    ],
)
def test_images_are_detected(name, mime):
    assert is_image_attachment(name, mime) is True


@pytest.mark.parametrize(
    "name,mime",
    [("paper.pdf", "application/pdf"), ("notes.txt", "text/plain"), ("clip.mp4", "video/mp4")],
)
def test_non_images_are_not_detected(name, mime):
    assert is_image_attachment(name, mime) is False


# --------------------------------------------------------------------------
# OCR text normalization
# --------------------------------------------------------------------------


def test_ocr_text_is_tidied_but_not_altered():
    raw = "PHOTON 2.4 — SPEECH RECOGNITION\r\n\r\n\r\n115% realtime on eight x86 CPU cores\t178 MB\r\n"

    text = _normalize_ocr_text(raw)

    assert "115% realtime on eight x86 CPU cores" in text
    assert "\r" not in text
    assert "\n\n\n" not in text
    # Numbers and punctuation are the payload — they must survive intact.
    assert "%" in text and "—" in text


def test_control_characters_are_stripped():
    assert "\x00" not in _normalize_ocr_text("clean\x00text\x07")


def test_ocr_of_an_image_without_text_is_reported_not_invented(tmp_path):
    """A photo of a dog yields nothing — that is an outcome, not a failure."""
    from edward.services import ocr as ocr_module

    class _Result:
        exit_code = 0
        stdout = "   \n\n  \t \n"
        stderr = ""

    original_available = ocr_module.is_tool_available
    original_run = ocr_module.run_tool
    ocr_module.is_tool_available = lambda name: True
    ocr_module.run_tool = lambda *a, **k: _Result()
    try:
        assert ocr_module.ocr_image_bytes(b"\xff\xd8fakejpeg") == ""
    finally:
        ocr_module.is_tool_available = original_available
        ocr_module.run_tool = original_run


def test_missing_tesseract_is_a_clear_error_not_a_crash():
    from edward.services import ocr as ocr_module

    original_available = ocr_module.is_tool_available
    ocr_module.is_tool_available = lambda name: False
    try:
        with pytest.raises(OcrExtractionError, match="tesseract is not installed"):
            ocr_module.ocr_image_bytes(b"\xff\xd8fakejpeg")
    finally:
        ocr_module.is_tool_available = original_available


def test_oversized_image_is_refused_before_ocr_runs():
    from edward.services import ocr as ocr_module

    with pytest.raises(OcrExtractionError, match="exceeds"):
        ocr_module.ocr_image_bytes(b"x" * (ocr_module.MAX_IMAGE_BYTES + 1))


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def test_ocr_passage_is_marked_as_machine_read():
    """Image text must be distinguishable from what the author typed."""
    passage = format_ocr_passage("bench.png", "Kev-4B 79.0%")

    assert passage.startswith(OCR_PROVENANCE_PREFIX)
    assert "bench.png" in passage
    assert "Kev-4B 79.0%" in passage


def test_ocr_passage_can_name_its_post():
    passage = format_ocr_passage("bench.png", "text", tweet_url="https://x.com/i/status/1")

    assert "https://x.com/i/status/1" in passage


def test_min_usable_chars_is_not_zero():
    """Guards against indexing JPEG artifact noise as content."""
    assert MIN_USABLE_CHARS >= 8


# --------------------------------------------------------------------------
# Job queuing
# --------------------------------------------------------------------------


def _seed_capture(conn, capture_id: str = "cap-1") -> str:
    conn.execute(
        """
        INSERT OR IGNORE INTO captures (
            id, origin_namespace, origin_id, collection_channel, collector,
            acquisition_method, retrieved_at, raw_content, created_at, updated_at
        ) VALUES (?, 'x', 'tweet-1', 'birdclaw', 'edward-birdclaw-adapter',
                  'birdclaw-sqlite', '2026-01-01', 'post text', '2026-01-01', '2026-01-01');
        """,
        (capture_id,),
    )
    return capture_id


def test_ocr_job_is_queued_once(test_db):
    """Re-running ingest must not queue duplicate OCR work."""
    with test_db.transaction() as conn:
        _seed_capture(conn, "cap-1")
        enqueue_ocr_extraction(conn, "cap-1", "att-1")
        enqueue_ocr_extraction(conn, "cap-1", "att-1")

    with test_db.connection() as conn:
        rows = conn.execute(
            "SELECT job_key, stage, status FROM processing_jobs WHERE stage = 'attachment-ocr';"
        ).fetchall()

    assert len(rows) == 1
    assert rows[0]["stage"] == "attachment-ocr"
    assert rows[0]["status"] == "pending"


def test_ocr_job_key_names_the_attachment(test_db):
    with test_db.transaction() as conn:
        _seed_capture(conn, "cap-1")
        enqueue_ocr_extraction(conn, "cap-1", "att-42")

    with test_db.connection() as conn:
        key = conn.execute(
            "SELECT job_key FROM processing_jobs WHERE stage = 'attachment-ocr';"
        ).fetchone()["job_key"]

    assert "att-42" in key


# --------------------------------------------------------------------------
# No-text outcomes must leave the queue without changing saved evidence.
# --------------------------------------------------------------------------


def _seed_image_job(db, blobs):
    from edward.services.resource import store_resource_content

    image = b"saved image bytes"
    digest, _ = blobs.store_bytes(image)
    with db.transaction() as conn:
        _seed_capture(conn)
        conn.execute("UPDATE captures SET user_note = 'My own note' WHERE id = 'cap-1';")
        conn.execute(
            """
            INSERT INTO resources (id, identity_key, canonical_url, created_at, updated_at)
            VALUES ('res-1', 'url:post-1', 'https://example.com/post-1', '2026-01-01', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO capture_resources (capture_id, resource_id, created_at)
            VALUES ('cap-1', 'res-1', '2026-01-01');
            """
        )
        store_resource_content(conn, "res-1", "Original post text", capture_id="cap-1")
        conn.execute(
            """
            INSERT INTO attachments (
                id, object_type, object_id, file_name, mime_type,
                content_hash, size_bytes, blob_path, created_at
            ) VALUES ('att-1', 'resource', 'res-1', 'image.jpg', 'image/jpeg', ?, ?, ?, '2026-01-01');
            """,
            (digest, len(image), f"{digest[:2]}/{digest}"),
        )
        enqueue_ocr_extraction(conn, "cap-1", "att-1")
    return digest, image


def test_no_text_ocr_completes_once_without_appending_content(
    test_db, test_blob_store, monkeypatch
):
    from edward.services import ocr as ocr_module
    from edward.services.processor import get_processing_status, process_pending_jobs
    from edward.services.subprocess_runner import SubprocessResult

    digest, image = _seed_image_job(test_db, test_blob_store)
    with test_db.connection() as conn:
        before_contents = [tuple(row) for row in conn.execute("SELECT * FROM resource_contents")]
        before_search = [tuple(row) for row in conn.execute("SELECT * FROM search_documents")]
        before_jobs = conn.execute("SELECT COUNT(*) FROM processing_jobs").fetchone()[0]
    calls = []
    monkeypatch.setattr(ocr_module, "is_tool_available", lambda name: True)

    def run_empty_ocr(*args, **kwargs):
        calls.append(args)
        return SubprocessResult(0, "   \n", "", 0.01)

    monkeypatch.setattr(ocr_module, "run_tool", run_empty_ocr)
    result = process_pending_jobs(test_db, test_blob_store, stage="attachment-ocr")
    assert result["completed"] == 1
    assert result["failed"] == 0
    assert result["skipped"] == {"ocr-no-text": 1}
    assert process_pending_jobs(test_db, test_blob_store, stage="attachment-ocr")["completed"] == 0
    assert len(calls) == 1
    with test_db.connection() as conn:
        job = conn.execute("SELECT * FROM processing_jobs WHERE stage='attachment-ocr'").fetchone()
        assert job["status"] == "completed"
        assert job["attempts"] == 0
        assert job["input_hash"] == digest
        assert job["lease_owner"] is None
        assert job["completed_at"] is not None
        assert get_processing_status(conn)["skipped"] == {"attachment-ocr": 1}
        assert conn.execute("SELECT COUNT(*) FROM processing_jobs").fetchone()[0] == before_jobs
        assert [
            tuple(row) for row in conn.execute("SELECT * FROM resource_contents")
        ] == before_contents
        assert [
            tuple(row) for row in conn.execute("SELECT * FROM search_documents")
        ] == before_search
        assert (
            conn.execute("SELECT user_note FROM captures WHERE id='cap-1'").fetchone()[0]
            == "My own note"
        )
        assert conn.execute("SELECT COUNT(*) FROM attachments").fetchone()[0] == 1
    assert test_blob_store.read_bytes(digest) == image


@pytest.mark.parametrize("failure", ["missing-tool", "tool-error", "timeout"])
def test_real_ocr_tool_failures_still_retry(test_db, test_blob_store, monkeypatch, failure):
    from edward.services import ocr as ocr_module
    from edward.services.processor import get_processing_status, process_pending_jobs
    from edward.services.subprocess_runner import SubprocessResult, SubprocessTimeoutError

    _seed_image_job(test_db, test_blob_store)
    monkeypatch.setattr(ocr_module, "is_tool_available", lambda name: failure != "missing-tool")

    def fail_ocr(*args, **kwargs):
        if failure == "timeout":
            raise SubprocessTimeoutError("OCR timed out")
        return SubprocessResult(1, "", "Cannot decode image", 0.01)

    monkeypatch.setattr(ocr_module, "run_tool", fail_ocr)
    result = process_pending_jobs(test_db, test_blob_store, stage="attachment-ocr", limit=1)
    assert result["failed"] == 1
    assert result["skipped"] == {}
    with test_db.connection() as conn:
        job = conn.execute("SELECT * FROM processing_jobs WHERE stage='attachment-ocr'").fetchone()
        assert job["status"] == "pending"
        assert job["attempts"] == 1
        assert job["last_error"]
        assert get_processing_status(conn)["skipped"] == {"attachment-ocr": 0}


def test_successful_ocr_still_appends_marked_text(test_db, test_blob_store, monkeypatch):
    from edward.services import ocr as ocr_module
    from edward.services.processor import get_processing_status, process_pending_jobs
    from edward.services.subprocess_runner import SubprocessResult

    _seed_image_job(test_db, test_blob_store)
    monkeypatch.setattr(ocr_module, "is_tool_available", lambda name: True)
    monkeypatch.setattr(
        ocr_module,
        "run_tool",
        lambda *a, **kw: SubprocessResult(0, "Image benchmark: 79.0%", "", 0.01),
    )
    result = process_pending_jobs(test_db, test_blob_store, stage="attachment-ocr")
    assert result["completed"] == 1
    assert result["skipped"] == {}
    with test_db.connection() as conn:
        texts = [row[0] for row in conn.execute("SELECT clean_text FROM resource_contents")]
        assert any(
            "Image benchmark: 79.0%" in text and OCR_PROVENANCE_PREFIX in text for text in texts
        )
        assert get_processing_status(conn)["skipped"] == {"attachment-ocr": 0}
        assert (
            conn.execute("SELECT user_note FROM captures WHERE id='cap-1'").fetchone()[0]
            == "My own note"
        )


def test_no_text_skip_respects_worker_lease(test_db, test_blob_store):
    from edward.services.ocr import NO_USABLE_TEXT_MESSAGE
    from edward.services.processor import _persist_job_result

    digest, _ = _seed_image_job(test_db, test_blob_store)
    with test_db.transaction() as conn:
        conn.execute(
            """
            UPDATE processing_jobs SET status='running', lease_owner='worker-new',
                lease_expires_at='2099-01-01' WHERE stage='attachment-ocr';
            """
        )
    with test_db.transaction() as conn:
        job = dict(
            conn.execute("SELECT * FROM processing_jobs WHERE stage='attachment-ocr'").fetchone()
        )
        outcome = _persist_job_result(
            conn,
            test_blob_store,
            job,
            {"input_hash": digest, "skipped": "ocr-no-text"},
            None,
            worker_id="worker-old",
        )
        assert outcome == "lost-lease"
    with test_db.connection() as conn:
        row = conn.execute("SELECT * FROM processing_jobs WHERE stage='attachment-ocr'").fetchone()
        assert row["status"] == "running"
        assert row["lease_owner"] == "worker-new"
        assert row["last_error"] != NO_USABLE_TEXT_MESSAGE


def _seed_historical_ocr_jobs(db):
    from edward.services.ocr import NO_USABLE_TEXT_MESSAGE

    rows = [
        ("pending-photo", "attachment-ocr", "pending", NO_USABLE_TEXT_MESSAGE, None),
        ("failed-photo", "attachment-ocr", "failed", NO_USABLE_TEXT_MESSAGE, None),
        ("missing-tool", "attachment-ocr", "pending", "tesseract is not installed", None),
        ("tool-failure", "attachment-ocr", "failed", "tesseract exited with code 1", None),
        ("other-stage", "resource-fetch", "pending", NO_USABLE_TEXT_MESSAGE, None),
        ("running-photo", "attachment-ocr", "running", NO_USABLE_TEXT_MESSAGE, "active-worker"),
        ("leased-photo", "attachment-ocr", "pending", NO_USABLE_TEXT_MESSAGE, "active-worker"),
        ("finished-photo", "attachment-ocr", "completed", NO_USABLE_TEXT_MESSAGE, None),
    ]
    with db.transaction() as conn:
        for job_id, stage, status, error, owner in rows:
            conn.execute(
                """
                INSERT INTO processing_jobs (
                    id,job_key,stage,status,last_error,lease_owner,attempts,
                    available_at,created_at,updated_at
                ) VALUES (?,?,?,?,?,?,2,'2026-01-01','2026-01-01','2026-01-01');
                """,
                (job_id, f"{stage}:{job_id}", stage, status, error, owner),
            )


def test_repair_no_text_ocr_is_exact_dry_run_safe_and_idempotent(test_db):
    from edward.services.processor import get_processing_status, reconcile_no_text_ocr_jobs

    _seed_historical_ocr_jobs(test_db)
    with test_db.transaction() as conn:
        before = {row["id"]: tuple(row) for row in conn.execute("SELECT * FROM processing_jobs")}
        preview = reconcile_no_text_ocr_jobs(conn, dry_run=True)
        assert preview == {
            "matched": 2,
            "repaired": 0,
            "by_previous_status": {"failed": 1, "pending": 1},
            "dry_run": True,
        }
        assert {
            row["id"]: tuple(row) for row in conn.execute("SELECT * FROM processing_jobs")
        } == before
        result = reconcile_no_text_ocr_jobs(conn)
        assert result["repaired"] == 2
        after = {row["id"]: tuple(row) for row in conn.execute("SELECT * FROM processing_jobs")}
        assert len(after) == len(before)
        for job_id in before.keys() - {"pending-photo", "failed-photo"}:
            assert after[job_id] == before[job_id]
        for job_id in ("pending-photo", "failed-photo"):
            row = conn.execute("SELECT * FROM processing_jobs WHERE id=?", (job_id,)).fetchone()
            assert row["status"] == "completed"
            assert row["attempts"] == 2  # Keep the retry history.
            assert row["completed_at"] is not None
        assert get_processing_status(conn)["skipped"] == {"attachment-ocr": 3}
        assert reconcile_no_text_ocr_jobs(conn)["matched"] == 0


def test_repair_ocr_cli_reports_preview_and_skipped_counts(test_db, cli_runner, monkeypatch):
    import json

    from edward import cli

    _seed_historical_ocr_jobs(test_db)
    monkeypatch.setattr(cli, "get_services", lambda: (test_db, None))
    preview = cli_runner.invoke(cli.app, ["repair-ocr-jobs", "--dry-run", "--json"])
    assert preview.exit_code == 0
    assert json.loads(preview.stdout)["matched"] == 2
    assert json.loads(preview.stdout)["repaired"] == 0
    repaired = cli_runner.invoke(cli.app, ["repair-ocr-jobs", "--json"])
    assert repaired.exit_code == 0
    assert json.loads(repaired.stdout)["repaired"] == 2
    status = cli_runner.invoke(cli.app, ["status", "--json"])
    assert status.exit_code == 0
    assert json.loads(status.stdout)["processing_jobs"]["skipped"]["attachment-ocr"] == 3
