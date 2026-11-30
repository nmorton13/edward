"""`edward project export --format markdown`: local, size-capped files for notebook upload."""

import json

import pytest

from edward.models import CaptureInput
from edward.services.capture import capture_item
from edward.services.project_export import (
    ExportError,
    _pack,
    _split_oversized,
    export_project_markdown,
)
from edward.services.projects import add_project_note, add_project_object, create_project


def _capture(conn, text, namespace="manual"):
    return capture_item(
        conn,
        CaptureInput(
            text=text,
            origin_namespace=namespace,
            collection_channel="cli",
            collector="test",
            acquisition_method="manual",
        ),
    )["capture_id"]


def _project(db, *, accepted=("Accepted evidence body",), candidates=(), gmail=()):
    with db.transaction() as conn:
        project = create_project(conn, "Export Project", "Does export work?")
        add_project_note(conn, project.id, "Remember the counter case", kind="question")
        for text in accepted:
            add_project_object(conn, project.id, _capture(conn, text), membership_status="accepted")
        for text in candidates:
            add_project_object(
                conn, project.id, _capture(conn, text), membership_status="candidate"
            )
        for text in gmail:
            add_project_object(
                conn, project.id, _capture(conn, text, "gmail"), membership_status="accepted"
            )
    return project.id


def _read_all(out_dir):
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(out_dir.iterdir())}


def test_export_writes_overview_and_sources_with_full_text(test_db, tmp_path):
    project_id = _project(test_db, accepted=("The full accepted evidence text",))
    with test_db.connection() as conn:
        result = export_project_markdown(conn, project_id, tmp_path / "out")

    files = _read_all(tmp_path / "out")
    assert list(files) == ["export-project-00-overview.md", "export-project-01-sources.md"]
    overview = files["export-project-00-overview.md"]
    assert "Does export work?" in overview
    assert "Remember the counter case" in overview
    assert "export-project-01-sources.md" in overview
    assert "The full accepted evidence text" in files["export-project-01-sources.md"]
    assert result["items_exported"] == 1
    assert [f["file"] for f in result["files"]] == list(files)


def test_candidates_are_excluded_unless_requested(test_db, tmp_path):
    project_id = _project(test_db, accepted=("Kept text",), candidates=("Candidate text",))
    with test_db.connection() as conn:
        default = export_project_markdown(conn, project_id, tmp_path / "a")
        wide = export_project_markdown(conn, project_id, tmp_path / "b", include_candidates=True)

    assert "Candidate text" not in "".join(_read_all(tmp_path / "a").values())
    assert "Candidate text" in "".join(_read_all(tmp_path / "b").values())
    assert (default["items_exported"], wide["items_exported"]) == (1, 2)


def test_private_items_are_reported_and_can_be_skipped(test_db, tmp_path):
    project_id = _project(test_db, accepted=("Public text",), gmail=("Private email body",))
    with test_db.connection() as conn:
        kept = export_project_markdown(conn, project_id, tmp_path / "kept")
        skipped = export_project_markdown(conn, project_id, tmp_path / "skip", skip_private=True)

    assert [i["data_classes"] for i in kept["private_items_included"]] == [["gmail"]]
    assert "Private email body" in "".join(_read_all(tmp_path / "kept").values())
    assert len(skipped["private_items_skipped"]) == 1
    assert "Private email body" not in "".join(_read_all(tmp_path / "skip").values())


def test_files_stay_under_the_byte_limit_and_lose_no_text(test_db, tmp_path):
    bodies = [f"item{i} " + ("word " * 4000) for i in range(6)]  # ~20 KB each
    bodies.append("huge " + ("x" * 60_000))  # one paragraph larger than a whole file
    project_id = _project(test_db, accepted=bodies)
    with test_db.connection() as conn:
        result = export_project_markdown(conn, project_id, tmp_path / "out", max_bytes=25_000)

    assert len(result["files"]) > 3
    assert all(f["bytes"] <= 25_000 for f in result["files"])
    combined = "".join(_read_all(tmp_path / "out").values())
    for i in range(6):
        assert f"item{i}" in combined
    assert combined.count("x") >= 60_000


def test_refuses_a_non_empty_output_directory(test_db, tmp_path):
    project_id = _project(test_db)
    out = tmp_path / "out"
    out.mkdir()
    (out / "keep.txt").write_text("mine")
    with test_db.connection() as conn, pytest.raises(ExportError):
        export_project_markdown(conn, project_id, out)
    assert (out / "keep.txt").read_text() == "mine"


def test_split_and_pack_respect_budget_with_multibyte_text():
    section = "## Title\n\n" + "\n\n".join(["é" * 3000] * 10)
    pieces = _split_oversized(section, 8000)
    assert all(len(p.encode()) <= 8000 for p in pieces)
    assert sum(p.count("é") for p in pieces) == 30_000
    groups = _pack(pieces, 8000)
    assert all(sum(len(p.encode()) + 2 for p in g) <= 8000 for g in groups)


def test_cli_export_json_and_errors(test_db, cli_runner, monkeypatch, tmp_path):
    from edward import cli

    monkeypatch.setattr(cli, "get_services", lambda: (test_db, None))
    project_id = _project(test_db)

    ok = cli_runner.invoke(
        cli.app, ["project", "export", project_id, "--out", str(tmp_path / "o"), "--json"]
    )
    assert ok.exit_code == 0, ok.output
    assert json.loads(ok.stdout)["items_exported"] == 1

    again = cli_runner.invoke(
        cli.app, ["project", "export", project_id, "--out", str(tmp_path / "o"), "--json"]
    )
    assert again.exit_code == 3

    bad = cli_runner.invoke(
        cli.app, ["project", "export", project_id, "--format", "pdf", "--out", str(tmp_path / "p")]
    )
    assert bad.exit_code == 2

    missing = cli_runner.invoke(
        cli.app, ["project", "export", "prj_nope", "--out", str(tmp_path / "q"), "--json"]
    )
    assert missing.exit_code == 1


def test_continued_headings_do_not_push_pieces_over_budget():
    title = "## " + "Long title " * 20
    section = title + "\n\n" + "\n\n".join(["y" * 1900] * 12)
    pieces = _split_oversized(section, 4000)
    assert len(pieces) > 1
    assert all(len(p.encode()) <= 4000 for p in pieces)
