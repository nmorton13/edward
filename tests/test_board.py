"""Board layout: stable positions for theme regions and capture cards."""

import itertools
import json

import numpy as np
from typer.testing import CliRunner

from edward.cli import app
from edward.db import Database
from edward.models import generate_id
from edward.services.board import (
    CARD_HEIGHT,
    CARD_WIDTH,
    board_payload,
    ensure_layout,
    slot_offset,
)
from edward.services.embed import get_configured_embedding_model, serialize_vector
from edward.services.themes import rebuild_themes

DIM = 24
AXES = {"garden": 0, "chips": 1, "sailing": 2}
NOW = "2026-09-20T12:00:00+00:00"


def _add(conn, capture_id: str, axis: str | None, jitter: int = 0) -> None:
    conn.execute(
        """
        INSERT INTO captures (id, origin_namespace, collection_channel, collector, acquisition_method,
                              retrieved_at, is_deleted, created_at, updated_at)
        VALUES (?, 'web', 'test', 'test', 'manual', ?, 0, ?, ?);
        """,
        (capture_id, NOW, NOW, NOW),
    )
    rid = f"res_{capture_id}"
    conn.execute(
        """
        INSERT INTO resources (id, identity_key, canonical_url, title, primary_form, review_state, is_deleted, created_at, updated_at)
        VALUES (?, ?, ?, ?, 'article', 'unreviewed', 0, ?, ?);
        """,
        (rid, f"url:{rid}", f"https://example.com/{rid}", f"Story {capture_id}", NOW, NOW),
    )
    conn.execute(
        "INSERT INTO capture_resources (capture_id, resource_id, relationship_type, created_at) VALUES (?, ?, 'primary', ?);",
        (capture_id, rid, NOW),
    )
    if axis is None:
        return
    rng = np.random.default_rng(jitter)
    v = rng.normal(0, 0.05, DIM)
    v[AXES[axis]] += 1.0
    conn.execute(
        """
        INSERT INTO embeddings (id, object_type, object_id, model, dimensions, embedding_blob, input_hash, created_at)
        VALUES (?, 'resource', ?, ?, ?, ?, ?, ?);
        """,
        (
            generate_id("emb"),
            rid,
            get_configured_embedding_model(),
            DIM,
            serialize_vector((v / np.linalg.norm(v)).tolist()),
            rid,
            NOW,
        ),
    )


def _library(db: Database, per_group: int = 12) -> None:
    with db.transaction() as conn:
        for axis in AXES:
            for i in range(per_group):
                _add(conn, f"cap_{axis}_{i}", axis, jitter=hash((axis, i)) % 997)
        rebuild_themes(conn, k=3)


def _positions(db: Database) -> dict[str, tuple[float, float]]:
    with db.connection() as conn:
        return {
            r["capture_id"]: (r["x"], r["y"]) for r in conn.execute("SELECT * FROM board_cards;")
        }


def test_first_layout_places_every_card_without_overlap(test_db: Database):
    _library(test_db)
    with test_db.transaction() as conn:
        result = ensure_layout(conn)
        payload = board_payload(conn)

    assert result["mode"] == "relayout" and result["cards"] == 36
    assert len(payload["regions"]) == 3 and len(payload["cards"]) == 36
    cards = payload["cards"]
    for a, b in itertools.combinations(cards, 2):
        assert abs(a["x"] - b["x"]) >= CARD_WIDTH or abs(a["y"] - b["y"]) >= CARD_HEIGHT
    # regions do not overlap either
    for a, b in itertools.combinations(payload["regions"], 2):
        assert np.hypot(a["x"] - b["x"], a["y"] - b["y"]) > a["radius"] + b["radius"]


def test_cards_of_a_theme_cluster_around_its_region(test_db: Database):
    _library(test_db)
    with test_db.transaction() as conn:
        ensure_layout(conn)
        payload = board_payload(conn)
    regions = {r["theme_id"]: r for r in payload["regions"]}
    for card in payload["cards"]:
        region = regions[card["theme_id"]]
        assert np.hypot(card["x"] - region["x"], card["y"] - region["y"]) <= region["radius"]


def test_new_capture_takes_next_slot_and_nothing_moves(test_db: Database):
    _library(test_db)
    with test_db.transaction() as conn:
        ensure_layout(conn)
    before = _positions(test_db)
    with test_db.transaction() as conn:
        _add(conn, "cap_new", "sailing", jitter=4242)
        result = ensure_layout(conn)
    after = _positions(test_db)

    assert result == {"mode": "incremental", "placed": 1}
    assert {k: v for k, v in after.items() if k != "cap_new"} == before
    assert after["cap_new"] not in before.values()


def test_relayout_keeps_pinned_cards(test_db: Database):
    _library(test_db)
    with test_db.transaction() as conn:
        ensure_layout(conn)
        conn.execute(
            "UPDATE board_cards SET x = 99999, y = 88888, pinned = 1 WHERE capture_id = 'cap_chips_3';"
        )
        ensure_layout(conn, relayout=True)
    assert _positions(test_db)["cap_chips_3"] == (99999, 88888)


def test_layout_is_deterministic(test_db: Database, tmp_path):
    _library(test_db)
    with test_db.transaction() as conn:
        ensure_layout(conn)
    first = _positions(test_db)
    with test_db.transaction() as conn:
        ensure_layout(conn, relayout=True)
    assert _positions(test_db) == first


def test_unembedded_captures_go_to_unsorted(test_db: Database):
    _library(test_db)
    with test_db.transaction() as conn:
        _add(conn, "cap_bare", None)
        ensure_layout(conn)
        payload = board_payload(conn)
    bare = next(c for c in payload["cards"] if c["capture_id"] == "cap_bare")
    assert bare["theme_id"] is None
    assert any(r["name"] == "Unsorted" and r["count"] == 1 for r in payload["regions"])


def test_related_items_are_nearest_by_meaning_and_skip_the_same_page(test_db: Database):
    _library(test_db)
    with test_db.transaction() as conn:
        # A second capture of cap_garden_0's page: the same thing saved twice.
        conn.execute(
            """
            INSERT INTO captures (id, origin_namespace, collection_channel, collector, acquisition_method,
                                  retrieved_at, is_deleted, created_at, updated_at)
            VALUES ('cap_garden_dup', 'web', 'test', 'test', 'manual', ?, 0, ?, ?);
            """,
            (NOW, NOW, NOW),
        )
        conn.execute(
            "INSERT INTO capture_resources (capture_id, resource_id, relationship_type, created_at) VALUES ('cap_garden_dup', 'res_cap_garden_0', 'primary', ?);",
            (NOW,),
        )
        ensure_layout(conn)
        payload = board_payload(conn)
    card = next(c for c in payload["cards"] if c["capture_id"] == "cap_garden_0")
    ids = [r["capture_id"] for r in card["related"]]
    assert len(ids) == 8
    assert "cap_garden_0" not in ids and "cap_garden_dup" not in ids
    assert all(i.startswith("cap_garden_") for i in ids)  # nearest are the same subject
    scores = [r["score"] for r in card["related"]]
    assert scores == sorted(scores, reverse=True)
    assert isinstance(card["rank"], int)
    theme_of = {c["capture_id"]: c["theme_id"] for c in payload["cards"]}
    away = [r["capture_id"] for r in card["elsewhere"]]
    assert len(away) == 3
    assert all(theme_of[i] != card["theme_id"] for i in away)


def test_slot_order_is_stable_regardless_of_cache_size():
    first = [slot_offset(i) for i in range(20)]
    assert slot_offset(3000) != slot_offset(0)
    assert [slot_offset(i) for i in range(20)] == first
    assert first[0] == (0.0, 0.0)


def test_cli_board_json(test_db: Database, monkeypatch):
    monkeypatch.setenv("EDWARD_DB_PATH", str(test_db.db_path))
    _library(test_db)
    result = CliRunner().invoke(app, ["board", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["card_size"] == {"width": CARD_WIDTH, "height": CARD_HEIGHT}
    card = data["cards"][0]
    for key in (
        "capture_id",
        "resource_ids",
        "theme_id",
        "x",
        "y",
        "title",
        "summary",
        "url",
        "date",
        "date_basis",
        "badges",
        "projects",
    ):
        assert key in card
    assert data["layout"]["mode"] == "relayout"
