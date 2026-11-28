"""One long page must not fill every search result slot."""

import json

from typer.testing import CliRunner

from edward.cli import app
from edward.db import Database
from edward.services.lifecycle import reindex_object_document
from edward.services.search import search_lexical


def _page(conn, rid: str, title: str, chunks: list[str]) -> None:
    conn.execute(
        """
        INSERT INTO resources (id, identity_key, canonical_url, title, review_state,
                               is_deleted, created_at, updated_at)
        VALUES (?, ?, ?, ?, 'unreviewed', 0, '2026-01-01', '2026-01-01');
        """,
        (rid, f"url:{rid}", f"https://example.com/{rid}", title),
    )
    conn.execute(
        """
        INSERT INTO resource_contents (id, resource_id, content_hash, clean_text,
                                       extractor, extractor_version, char_count, created_at)
        VALUES (?, ?, ?, ?, 'test', '1', 10, '2026-01-01');
        """,
        (f"rc_{rid}", rid, f"hash_{rid}", " ".join(chunks)),
    )
    reindex_object_document(conn, "resource", rid)
    for i, text in enumerate(chunks):
        cid = f"chk_{rid}_{i}"
        conn.execute(
            """
            INSERT INTO resource_chunks (id, resource_content_id, resource_id, chunk_index,
                                         text, locator_json, token_count, created_at)
            VALUES (?, ?, ?, ?, ?, NULL, 5, '2026-01-01');
            """,
            (cid, f"rc_{rid}", rid, i, text),
        )
        reindex_object_document(conn, "chunk", cid)


def _library(db: Database) -> None:
    with db.transaction() as conn:
        # One long page matching in many chunks, and two short ones.
        _page(
            conn,
            "res_long",
            "Omarchy workspace layout",
            [f"Omarchy workspace section {i}" for i in range(15)],
        )
        _page(conn, "res_context", "Project context layer", ["An Omarchy workspace context layer"])
        _page(conn, "res_plugin", "Workspace plugin", ["Per workspace ratios on Omarchy"])


def test_grouped_search_returns_each_page_once(test_db: Database):
    _library(test_db)
    with test_db.connection() as conn:
        raw = search_lexical(conn, "omarchy workspace", limit=10)
        grouped = search_lexical(conn, "omarchy workspace", limit=10, group_by_resource=True)

    assert len({r.resource_id for r in raw.results}) < len(raw.results)  # the flood
    pages = [r.resource_id for r in grouped.results]
    assert sorted(pages) == ["res_context", "res_long", "res_plugin"]
    assert len(pages) == len(set(pages))
    long_hit = next(r for r in grouped.results if r.resource_id == "res_long")
    assert long_hit.hits >= 15


def test_grouped_limit_and_offset_count_pages(test_db: Database):
    _library(test_db)
    with test_db.connection() as conn:
        first = search_lexical(conn, "omarchy workspace", limit=2, group_by_resource=True)
        rest = search_lexical(conn, "omarchy workspace", limit=2, offset=2, group_by_resource=True)
    assert len(first.results) == 2 and len(rest.results) == 1
    seen = [r.resource_id for r in first.results + rest.results]
    assert len(set(seen)) == 3


def test_cli_search_groups_by_default(test_db: Database, monkeypatch):
    monkeypatch.setenv("EDWARD_DB_PATH", str(test_db.db_path))
    _library(test_db)
    runner = CliRunner()
    grouped = json.loads(runner.invoke(app, ["search", "omarchy workspace", "--json"]).stdout)
    assert grouped["count"] == 3
    chunks = json.loads(
        runner.invoke(app, ["search", "omarchy workspace", "--all-chunks", "--json"]).stdout
    )
    assert chunks["count"] > 3
