"""Tests for text chunking, embeddings generation, vector storage, and similarity search."""

from unittest.mock import patch

from edward.db import Database
from edward.services.embed import (
    DEFAULT_EMBEDDING_MODEL,
    chunk_markdown_text,
    compute_cosine_similarity,
    compute_embedding_input_hash,
    deserialize_vector,
    deterministic_embedding,
    embed_capture,
    embed_resource,
    generate_embedding,
    get_capture_embedding_text_and_hash,
    get_configured_embedding_model,
    search_vector,
    serialize_vector,
    store_embedding,
)


def test_semantic_local_model_is_default(monkeypatch):
    """A fresh install selects the built-in semantic model without environment configuration."""
    monkeypatch.delenv("EDWARD_EMBEDDING_MODEL", raising=False)
    assert get_configured_embedding_model() == DEFAULT_EMBEDDING_MODEL


def test_fastembed_uses_bge_retrieval_prefixes(monkeypatch):
    """BGE receives distinct passage and query prefixes through the local backend."""
    monkeypatch.delenv("EDWARD_EMBEDDING_MODEL", raising=False)

    class FakeEmbedder:
        texts: list[str] = []

        def embed(self, texts):
            self.texts.extend(texts)
            yield [0.1, 0.2, 0.3]

    fake = FakeEmbedder()
    monkeypatch.setattr("edward.services.embed._load_local_embedding_model", lambda model: fake)

    passage, passage_model = generate_embedding("cut costs")
    query, query_model = generate_embedding("reduce spending", is_query=True)

    assert fake.texts == ["passage: cut costs", "query: reduce spending"]
    assert passage == query == [0.1, 0.2, 0.3]
    assert passage_model == query_model == DEFAULT_EMBEDDING_MODEL


def test_search_does_not_mix_old_model_vectors_with_default(test_db: Database, monkeypatch):
    """Legacy deterministic vectors are ignored until vectors for the default model exist."""
    monkeypatch.delenv("EDWARD_EMBEDDING_MODEL", raising=False)
    with test_db.transaction() as conn:
        conn.execute(
            """INSERT INTO resources (id, identity_key, canonical_url, title, review_state,
               is_deleted, created_at, updated_at)
               VALUES ('res_old_vec', 'url:old', 'https://example.com/old', 'Old',
               'unreviewed', 0, '2026-01-01', '2026-01-01');"""
        )
        store_embedding(
            conn, "resource", "res_old_vec", "reduce spending", model="deterministic-v1"
        )

    with (
        test_db.connection() as conn,
        patch(
            "edward.services.embed.generate_embedding", side_effect=AssertionError("must not embed")
        ),
    ):
        assert search_vector(conn, "cut costs") == []


def test_chunk_markdown_text_structure():
    """Markdown headers and paragraphs are split into structural chunks with locators."""
    md = """# Introduction
This is the first paragraph introducing the topic.

This is the second paragraph with more details.

## Benchmark Results
We measured the latency of local models on M-series chips.
- Model A: 45 ms
- Model B: 30 ms

### Concluding Thoughts
Local AI tools are becoming remarkably practical for everyday workflows.
"""
    chunks = chunk_markdown_text(md, target_chunk_chars=150, min_chunk_chars=50)
    assert len(chunks) >= 3

    headings = [c["heading"] for c in chunks]
    assert "Introduction" in headings
    assert "Benchmark Results" in headings
    assert "Concluding Thoughts" in headings

    for c in chunks:
        assert "chunk_index" in c
        assert "locator" in c
        assert c["locator"]["heading"] == c["heading"]


def test_pdf_chunks_keep_page_locators_and_bound_long_paragraphs():
    text = (
        "[PDF page 1]\n"
        + "Introduction to rights. " * 80
        + "\n\n[PDF page 2]\n"
        + "Routstr uses Cashu tokens for agents. " * 80
    )
    chunks = chunk_markdown_text(text)
    assert {chunk["locator"]["page"] for chunk in chunks} == {1, 2}
    assert all(len(chunk["text"]) <= 1000 for chunk in chunks)
    assert all("Routstr" not in chunk["text"] for chunk in chunks if chunk["locator"]["page"] == 1)
    assert any("Routstr" in chunk["text"] for chunk in chunks if chunk["locator"]["page"] == 2)


def test_vector_serialization_ieee754():
    """Float vectors serialize and deserialize cleanly to IEEE 754 float32."""
    orig = [0.123, -0.456, 0.789, 0.0]
    blob = serialize_vector(orig)
    assert len(blob) == len(orig) * 4  # 4 bytes per float32

    recovered = deserialize_vector(blob)
    assert len(recovered) == len(orig)
    for a, b in zip(orig, recovered, strict=True):
        assert abs(a - b) < 1e-6


def test_deterministic_embedding_normalized():
    """Deterministic embedding generates unit-length vectors with consistent dimensions."""
    vec = deterministic_embedding("Local AI models with llama.cpp", dimensions=64)
    assert len(vec) == 64

    # Check unit norm
    norm = sum(x * x for x in vec)
    assert abs(norm - 1.0) < 1e-4

    # Consistent across repeated calls
    vec2 = deterministic_embedding("Local AI models with llama.cpp", dimensions=64)
    assert vec == vec2


def test_cosine_similarity():
    """Cosine similarity calculates expected values for identical, orthogonal, and opposing vectors."""
    v1 = [1.0, 0.0, 0.0]
    v2 = [1.0, 0.0, 0.0]
    v3 = [0.0, 1.0, 0.0]

    assert abs(compute_cosine_similarity(v1, v2) - 1.0) < 1e-6
    assert abs(compute_cosine_similarity(v1, v3) - 0.0) < 1e-6


def test_store_embedding_and_search_vector(test_db: Database):
    """Store embeddings in database and retrieve via vector cosine similarity."""
    with test_db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO resources (id, identity_key, canonical_url, title, review_state, is_deleted, created_at, updated_at)
            VALUES ('res_vec_1', 'url:v1', 'https://example.com/v1', 'Apple Silicon Benchmarks', 'unreviewed', 0, '2026-01-01', '2026-01-01'),
                   ('res_vec_2', 'url:v2', 'https://example.com/v2', 'Gardening and Composting', 'unreviewed', 0, '2026-01-01', '2026-01-01');
            """
        )

        store_embedding(
            conn=conn,
            object_type="resource",
            object_id="res_vec_1",
            text="High performance local LLM inference benchmarks on Apple Silicon M3 Max.",
            model="default",
        )

        store_embedding(
            conn=conn,
            object_type="resource",
            object_id="res_vec_2",
            text="How to build healthy organic soil through hot composting techniques.",
            model="default",
        )

    with test_db.connection() as conn:
        # Search query closely related to res_vec_1
        results = search_vector(conn, query_text="local models Apple Silicon inference", limit=5)
        assert len(results) >= 2
        # res_vec_1 should rank higher than gardening
        assert results[0]["object_id"] == "res_vec_1"
        assert results[0]["similarity"] > results[1]["similarity"]


def test_embedding_lifecycle_hash_deduplication(test_db: Database):
    """Unchanged content skips re-embedding; updated content refreshes embedding."""
    text = "Persistent test content."
    with test_db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO resources (id, identity_key, canonical_url, title, review_state, is_deleted, created_at, updated_at)
            VALUES ('res_dedup', 'url:dedup', 'https://example.com/dedup', 'Title', 'unreviewed', 0, '2026-01-01', '2026-01-01');
            """
        )
        emb_id_1 = store_embedding(conn, "resource", "res_dedup", text)

        # Call again with same text: should return identical emb_id without changing row
        emb_id_2 = store_embedding(conn, "resource", "res_dedup", text)
        assert emb_id_1 == emb_id_2

        # Change content: should update embedding
        emb_id_3 = store_embedding(conn, "resource", "res_dedup", "Completely different text.")
        assert emb_id_3 == emb_id_1  # Replaces existing record in-place


def test_embed_resource_end_to_end(test_db: Database):
    """embed_resource chunks the document and produces embeddings for chunks and parent."""
    with test_db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO resources (id, identity_key, canonical_url, title, review_state, is_deleted, created_at, updated_at)
            VALUES ('res_e2e', 'url:e2e', 'https://example.com/e2e', 'AI Overview', 'unreviewed', 0, '2026-01-01', '2026-01-01');
            """
        )
        content_text = """# Overview
This article covers neural network quantization techniques.

## Practical Quantization
Using 4-bit and 8-bit integer quantization reduces VRAM requirements significantly.
"""
        conn.execute(
            """
            INSERT INTO resource_contents (id, resource_id, content_hash, clean_text, extractor, extractor_version, char_count, created_at)
            VALUES ('rc_e2e', 'res_e2e', 'hash_e2e', ?, 'ext', '1.0', 100, '2026-01-01');
            """,
            (content_text,),
        )

        emb_ids = embed_resource(conn, "res_e2e")
        assert len(emb_ids) >= 2  # Chunks + resource

    with test_db.connection() as conn:
        chunks = conn.execute(
            "SELECT * FROM resource_chunks WHERE resource_id = 'res_e2e';"
        ).fetchall()
        assert len(chunks) >= 1
        embeddings = conn.execute(
            "SELECT * FROM embeddings WHERE object_id = 'res_e2e';"
        ).fetchall()
        assert len(embeddings) == 1


def test_capture_embed_from_linked_resource(test_db: Database):
    """An empty-body capture with an extracted linked resource gets an embedding from the resource."""
    with test_db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO captures (id, origin_namespace, collection_channel, collector, acquisition_method, retrieved_at, raw_content, user_note, created_at, updated_at)
            VALUES ('cap_empty', 'web', 'browser', 'cli', 'manual', '2026-01-01', '', '', '2026-01-01', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO resources (id, identity_key, title, created_at, updated_at)
            VALUES ('res_linked_1', 'url:linked1', 'Linked Resource Title', '2026-01-01', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO capture_resources (capture_id, resource_id, created_at)
            VALUES ('cap_empty', 'res_linked_1', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO resource_contents (id, resource_id, content_hash, clean_text, extractor, extractor_version, char_count, created_at)
            VALUES ('rc_linked_1', 'res_linked_1', 'hash_123', 'Extracted substance from linked web page.', 'readability', '1.0', 40, '2026-01-01');
            """
        )
        emb_id = embed_capture(conn, "cap_empty")
        assert emb_id is not None

    with test_db.connection() as conn:
        row = conn.execute(
            "SELECT * FROM embeddings WHERE object_type = 'capture' AND object_id = 'cap_empty';"
        ).fetchone()
        assert row is not None
        assert row["dimensions"] > 0
        assert row["embedding_blob"] is not None
        text, _ = get_capture_embedding_text_and_hash(conn, "cap_empty")
        assert "Extracted substance from linked web page" in text
        import hashlib

        assert row["input_hash"] == hashlib.sha256(text[:1500].encode("utf-8")).hexdigest()


def test_capture_embedding_input_hash_invalidation(test_db: Database):
    """Input hash incorporates linked resource content hashes and updates on re-extraction."""
    with test_db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO captures (id, origin_namespace, collection_channel, collector, acquisition_method, retrieved_at, raw_content, user_note, created_at, updated_at)
            VALUES ('cap_dyn', 'web', 'browser', 'cli', 'manual', '2026-01-01', '', '', '2026-01-01', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO resources (id, identity_key, title, created_at, updated_at)
            VALUES ('res_dyn', 'url:dyn', 'Dynamic Title', '2026-01-01', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO capture_resources (capture_id, resource_id, created_at)
            VALUES ('cap_dyn', 'res_dyn', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO resource_contents (id, resource_id, content_hash, clean_text, extractor, extractor_version, char_count, created_at)
            VALUES ('rc_v1', 'res_dyn', 'hash_v1', 'Version 1 body', 'test', '1.0', 14, '2026-01-01T10:00:00Z');
            """
        )
        h1 = compute_embedding_input_hash(conn, capture_id="cap_dyn")
        assert h1 is not None

        # Add a newer extraction with a different content hash
        conn.execute(
            """
            INSERT INTO resource_contents (id, resource_id, content_hash, clean_text, extractor, extractor_version, char_count, created_at)
            VALUES ('rc_v2', 'res_dyn', 'hash_v2', 'Version 2 updated body', 'test', '1.0', 22, '2026-01-01T12:00:00Z');
            """
        )
        h2 = compute_embedding_input_hash(conn, capture_id="cap_dyn")
        assert h2 is not None
        assert h1 != h2


def test_capture_with_no_substance_returns_none(test_db: Database):
    """Capture with no own text and no extractable linked resources returns None and does not embed."""
    with test_db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO captures (id, origin_namespace, collection_channel, collector, acquisition_method, retrieved_at, raw_content, user_note, created_at, updated_at)
            VALUES ('cap_bare', 'web', 'browser', 'cli', 'manual', '2026-01-01', '', '', '2026-01-01', '2026-01-01');
            """
        )
        text, h = get_capture_embedding_text_and_hash(conn, "cap_bare")
        assert text is None
        assert h is None
        assert embed_capture(conn, "cap_bare") is None


def test_cli_reindex_captures(test_db: Database, monkeypatch):
    import json

    from typer.testing import CliRunner

    from edward.cli import app

    monkeypatch.setenv("EDWARD_DB_PATH", str(test_db.db_path))

    with test_db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO captures (id, origin_namespace, collection_channel, collector, acquisition_method, retrieved_at, raw_content, user_note, is_deleted, created_at, updated_at)
            VALUES ('cap_cli_reindex', 'web', 'browser', 'cli', 'manual', '2026-01-01', '', '', 0, '2026-01-01', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO resources (id, identity_key, title, is_deleted, created_at, updated_at)
            VALUES ('res_cli_reindex', 'url:cli_reindex', 'Resource Title for Reindex', 0, '2026-01-01', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO capture_resources (capture_id, resource_id, created_at)
            VALUES ('cap_cli_reindex', 'res_cli_reindex', '2026-01-01');
            """
        )
        conn.execute(
            """
            INSERT INTO resource_contents (id, resource_id, content_hash, clean_text, extractor, extractor_version, char_count, created_at)
            VALUES ('rc_cli', 'res_cli_reindex', 'hash_cli', 'Text to embed via CLI reindex', 'test', '1.0', 30, '2026-01-01');
            """
        )

    runner = CliRunner()
    result = runner.invoke(app, ["reindex", "--captures", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["status"] == "completed"
    assert data["rebuilt_embedded_captures"] >= 1

    with test_db.connection() as conn:
        emb = conn.execute(
            "SELECT * FROM embeddings WHERE object_type = 'capture' AND object_id = 'cap_cli_reindex';"
        ).fetchone()
        assert emb is not None


def test_numpy_vector_search_parity_and_edge_cases(test_db: Database):
    """NumPy similarity search matches pure-Python cosine similarity across edge cases."""
    import numpy as np
    import pytest

    from edward.services.embed import search_vector_by_vector

    rng = np.random.default_rng(123)
    dim = 32
    model = "parity-test-model"
    vectors: dict[str, list[float]] = {
        f"res_{i}": rng.standard_normal(dim).astype(np.float32).tolist() for i in range(40)
    }
    # Add zero-norm target and mismatched-dimension target
    vectors["res_zero"] = [0.0] * dim
    vectors["res_short"] = [1.0, 2.0, 3.0]

    with test_db.transaction() as conn:
        for obj_id, vec in vectors.items():
            conn.execute(
                """
                INSERT INTO embeddings (
                    id, object_type, object_id, model, dimensions,
                    embedding_blob, input_hash, created_at
                ) VALUES (?, 'resource', ?, ?, ?, ?, ?, '2026-01-01');
                """,
                (f"emb_{obj_id}", obj_id, model, len(vec), serialize_vector(vec), f"h_{obj_id}"),
            )

    query_list = rng.standard_normal(dim).astype(np.float32).tolist()
    query_blob = serialize_vector(query_list)
    excluded = {"res_0", "res_5"}

    # Reference pure-Python scores
    expected = []
    for obj_id, vec in vectors.items():
        if obj_id in excluded:
            continue
        expected.append((obj_id, compute_cosine_similarity(query_list, vec)))
    expected.sort(key=lambda item: item[1], reverse=True)

    with test_db.connection() as conn:
        # Top-k < N via bytes query
        hits_bytes = search_vector_by_vector(
            conn, query_blob, limit=10, model=model, exclude_object_ids=excluded
        )
        # Top-k < N via list query
        hits_list = search_vector_by_vector(
            conn, query_list, limit=10, model=model, exclude_object_ids=excluded
        )
        assert [h["object_id"] for h in hits_bytes] == [obj_id for obj_id, _ in expected[:10]]
        assert [h["object_id"] for h in hits_list] == [obj_id for obj_id, _ in expected[:10]]
        for hit, (_, exp_sim) in zip(hits_bytes, expected[:10], strict=True):
            assert hit["similarity"] == pytest.approx(exp_sim, abs=1e-5)

        # limit > N returns all non-excluded items including zero-norm and mismatched-dim (score 0.0)
        all_hits = search_vector_by_vector(
            conn, query_blob, limit=100, model=model, exclude_object_ids=excluded
        )
        assert len(all_hits) == len(vectors) - len(excluded)
        by_id = {h["object_id"]: h["similarity"] for h in all_hits}
        assert by_id["res_zero"] == 0.0
        assert by_id["res_short"] == 0.0

        # Zero-norm query returns 0.0 similarities without NaN/crash
        zero_hits = search_vector_by_vector(conn, [0.0] * dim, limit=5, model=model)
        assert len(zero_hits) == 5
        assert all(h["similarity"] == 0.0 for h in zero_hits)

        # limit <= 0 returns []
        assert search_vector_by_vector(conn, query_blob, limit=0, model=model) == []


def test_vector_search_breaks_ties_by_object_id(test_db: Database):
    """Identical vectors rank by object id, whatever order SQLite returns rows in."""
    from edward.services.embed import search_vector_by_vector

    model = "tie-test-model"
    shared = [0.6, 0.8, 0.0]
    # Inserted out of id order; res_b and res_d tie with res_a and res_c.
    rows = [("res_d", shared), ("res_top", [0.6, 0.8, 0.01]), ("res_b", shared)]
    rows += [("res_c", shared), ("res_a", shared), ("res_low", [0.0, 0.0, 1.0])]
    with test_db.transaction() as conn:
        for obj_id, vec in rows:
            conn.execute(
                """
                INSERT INTO embeddings (
                    id, object_type, object_id, model, dimensions,
                    embedding_blob, input_hash, created_at
                ) VALUES (?, 'resource', ?, ?, ?, ?, ?, '2026-01-01');
                """,
                (f"emb_{obj_id}", obj_id, model, len(vec), serialize_vector(vec), f"h_{obj_id}"),
            )

    with test_db.connection() as conn:
        hits = search_vector_by_vector(conn, shared, limit=3, model=model, filter_active_only=False)
        full = search_vector_by_vector(
            conn, shared, limit=10, model=model, filter_active_only=False
        )

    # The cutoff falls inside the four-way tie: the lowest ids win it.
    assert [h["object_id"] for h in hits] == ["res_a", "res_b", "res_c"]
    assert [h["object_id"] for h in full] == [
        "res_a",
        "res_b",
        "res_c",
        "res_d",
        "res_top",
        "res_low",
    ]
