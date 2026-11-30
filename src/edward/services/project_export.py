"""Export a project workspace as Markdown files sized for notebook tools.

The export is local and read-only: it writes files to a directory and never sends
anything over the network. It is shaped for upload into a notebook tool such as
Gemini Notebook / NotebookLM, which accepts Markdown sources of up to 1 MB each:

- ``<slug>-00-overview.md``: brief, notes, gaps, latest outline, and an index of sources.
- ``<slug>-NN-sources.md``: the full extracted text of each piece of evidence, packed
  into as few files as fit under ``max_bytes`` (so a 100-item project needs a handful
  of uploads, not 100).
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any

from edward.services.projects import (
    _slugify,
    collect_project_context_data_classes,
    get_project_context,
)

# Notebook text sources are capped at 1,000,000 bytes and 500,000 words; leave headroom.
DEFAULT_MAX_BYTES = 900_000
MAX_WORDS = 450_000
PRIVATE_CLASSES = frozenset({"gmail", "documents"})
SUPPORTED_FORMATS = ("markdown",)


class ExportError(Exception):
    """Export could not be produced (bad input or an unusable output directory)."""


def _size(text: str) -> int:
    return len(text.encode("utf-8"))


def _words(text: str) -> int:
    return len(text.split())


def _resource_text(conn: sqlite3.Connection, resource_id: str) -> tuple[str, str]:
    """Return (clean_text, summary) from the resource's latest extracted content."""
    row = conn.execute(
        """
        SELECT clean_text, summary FROM resource_contents
        WHERE resource_id = ? ORDER BY created_at DESC LIMIT 1;
        """,
        (resource_id,),
    ).fetchone()
    if not row:
        return "", ""
    return (row["clean_text"] or "").strip(), (row["summary"] or "").strip()


def _resource_meta(conn: sqlite3.Connection, resource_id: str) -> sqlite3.Row | None:
    return conn.execute(
        """
        SELECT id, title, canonical_url, author, published_at FROM resources
        WHERE id = ? AND is_deleted = 0;
        """,
        (resource_id,),
    ).fetchone()


def _meta_lines(pairs: list[tuple[str, Any]]) -> str:
    return "\n".join(f"- **{label}:** {value}" for label, value in pairs if value)


def _resource_parts(
    conn: sqlite3.Connection, resource_id: str
) -> tuple[list[tuple[str, Any]], str]:
    """Return (metadata pairs, rendered summary + full text) for a resource."""
    meta = _resource_meta(conn, resource_id)
    clean_text, summary = _resource_text(conn, resource_id)
    pairs: list[tuple[str, Any]] = []
    if meta is not None:
        pairs = [
            ("URL", meta["canonical_url"]),
            ("Author", meta["author"]),
            ("Published", meta["published_at"]),
        ]
    parts: list[str] = []
    if summary and clean_text and summary != clean_text:
        parts.append(f"**Summary:** {summary}")
    body = clean_text or summary
    parts.append(f"**Full text:**\n\n{body}" if body else "_No extracted text is stored._")
    return pairs, "\n\n".join(parts)


def _render_membership(
    conn: sqlite3.Connection, membership: dict[str, Any], exported_resources: set[str]
) -> tuple[str, str]:
    """Return (title, markdown section) for one project membership."""
    item = membership["item"]
    source = item.get("source") or {}
    kind = item.get("kind")
    object_id = item["id"]

    common = [
        ("Edward ID", f"`{object_id}`"),
        ("Project status", membership.get("status")),
        ("Relationship", membership.get("relationship")),
        ("Why it matters", membership.get("relevance_note")),
    ]
    notes = [n for n in item.get("user_notes") or [] if n]

    if kind == "resource":
        title = source.get("title") or source.get("url") or object_id
        exported_resources.add(object_id)
        pairs, body = _resource_parts(conn, object_id)
        common += pairs
    elif kind == "finding":
        title = f"Finding: {item.get('text', '')[:80]}"
        lines = [
            f"> {item.get('text', '')}",
            _meta_lines(
                [
                    ("Role", item.get("assertion_role")),
                    ("Review", item.get("review_state")),
                    ("Source", source.get("title")),
                    ("Source URL", source.get("url")),
                ]
            ),
        ]
        for p in item.get("supporting_passages") or []:
            if p.get("passage"):
                lines.append("Supporting passage:\n\n> " + p["passage"].replace("\n", "\n> "))
        body = "\n\n".join(x for x in lines if x)
    else:  # capture or note
        row = conn.execute(
            "SELECT raw_content, user_note, origin_namespace, retrieved_at FROM captures WHERE id = ?;",
            (object_id,),
        ).fetchone()
        raw = ((row["raw_content"] if row else None) or "").strip()
        first_line = (raw or (row["user_note"] if row else "") or "").strip().split("\n", 1)[0]
        title = first_line[:80] or object_id
        common += [
            ("Origin", row["origin_namespace"] if row else None),
            ("Captured", row["retrieved_at"] if row else None),
        ]
        sections = [f"### Captured text\n\n{raw}"] if raw else []
        linked = conn.execute(
            """
            SELECT r.id, r.title, r.canonical_url FROM capture_resources cr
            JOIN resources r ON r.id = cr.resource_id
            WHERE cr.capture_id = ? AND r.is_deleted = 0 ORDER BY cr.created_at, r.id;
            """,
            (object_id,),
        ).fetchall()
        for r in linked:
            label = r["title"] or r["canonical_url"] or r["id"]
            if r["id"] in exported_resources:
                sections.append(
                    f"### Linked: {label}\n\n_Full text appears elsewhere in this export._"
                )
                continue
            exported_resources.add(r["id"])
            pairs, text = _resource_parts(conn, r["id"])
            meta = _meta_lines(pairs)
            sections.append(f"### Linked: {label}\n\n" + (f"{meta}\n\n" if meta else "") + text)
        body = "\n\n".join(sections) or "_No text stored._"

    head = _meta_lines(common)
    if notes:
        head += "\n\n**Your notes:**\n\n" + "\n".join(f"- {n}" for n in notes)
    return title, f"## {title}\n\n{head}\n\n{body}\n"


def _split_oversized(section: str, budget: int) -> list[str]:
    """Split one section into pieces under ``budget`` bytes, preferring paragraph breaks."""
    if _size(section) <= budget and _words(section) <= MAX_WORDS:
        return [section]
    title = section.split("\n", 1)[0]
    # Leave room for the "(continued, part N)" heading added to later pieces.
    budget -= _size(title) + 40
    pieces: list[str] = []
    current = ""
    for para in section.split("\n\n"):
        # A single paragraph larger than the budget is cut on character boundaries.
        while _size(para) > budget // 2:
            cut = len(para.encode("utf-8")[: budget // 2].decode("utf-8", errors="ignore"))
            if current:
                pieces.append(current)
                current = ""
            pieces.append(para[:cut])
            para = para[cut:]
        candidate = f"{current}\n\n{para}" if current else para
        if _size(candidate) > budget or _words(candidate) > MAX_WORDS:
            pieces.append(current)
            current = para
        else:
            current = candidate
    if current:
        pieces.append(current)
    return [
        p if i == 0 else f"{title} (continued, part {i + 1})\n\n{p}" for i, p in enumerate(pieces)
    ]


def _pack(sections: list[str], budget: int) -> list[list[str]]:
    """Greedily pack sections, in order, into groups under ``budget`` bytes and MAX_WORDS."""
    groups: list[list[str]] = []
    size = words = 0
    for s in sections:
        s_size, s_words = _size(s) + 2, _words(s)
        if groups and size + s_size <= budget and words + s_words <= MAX_WORDS:
            groups[-1].append(s)
            size += s_size
            words += s_words
        else:
            groups.append([s])
            size, words = s_size, s_words
    return groups


def _overview(context: dict[str, Any], index: list[dict[str, Any]], files: list[str]) -> str:
    project = context["project"]
    out = [f"# {project['title']}", ""]
    if project.get("brief"):
        out += ["## Brief", "", project["brief"], ""]
    notes = [n for n in context.get("notes") or [] if n.get("annotation_type") == "note"]
    if notes:
        out += ["## Notes", ""] + [f"- {n['content']}" for n in notes] + [""]
    gaps = context.get("gaps_and_counterarguments") or []
    if gaps:
        out += ["## Open questions, gaps and counterarguments", ""]
        out += [f"- **{g['kind']}:** {g['description']}" for g in gaps] + [""]
    outline = context.get("latest_outline")
    if outline:
        out += [f"## Latest outline (version {outline['version']}, {outline['status']})", ""]
        if outline.get("premise"):
            out += [outline["premise"], ""]
        for s in outline.get("sections") or []:
            out.append(
                f"{s['order']}. **{s['heading']}**" + (f": {s['claim']}" if s.get("claim") else "")
            )
        out.append("")
    out += ["## Sources in this export", ""]
    if not index:
        out.append("_No evidence was exported._")
    for entry in index:
        out.append(
            f"- {entry['title']} ({entry['status']}, `{entry['object_id']}`) in `{entry['file']}`"
        )
    out += ["", f"Files: {', '.join(f'`{f}`' for f in files)}", ""]
    return "\n".join(out)


def export_project_markdown(
    conn: sqlite3.Connection,
    project_id: str,
    out_dir: Path,
    *,
    include_candidates: bool = False,
    skip_private: bool = False,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> dict[str, Any]:
    """Write the project to ``out_dir`` as Markdown files; return a summary of what was written."""
    if max_bytes < 10_000:
        raise ExportError("--max-bytes must be at least 10000")
    out_dir = Path(out_dir)
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ExportError(f"Output directory {out_dir} already exists and is not empty")

    context = get_project_context(conn, project_id)
    wanted = {"accepted", "candidate"} if include_candidates else {"accepted"}
    memberships = [m for m in context["memberships"] if m["status"] in wanted]

    skipped_private: list[dict[str, Any]] = []
    private_included: list[dict[str, Any]] = []
    rendered: list[tuple[dict[str, Any], str, str]] = []
    exported_resources: set[str] = set()
    for m in memberships:
        classes = collect_project_context_data_classes({"memberships": [m]}) & PRIVATE_CLASSES
        info = {"object_id": m["item"]["id"], "data_classes": sorted(classes)}
        if classes and skip_private:
            skipped_private.append(info)
            continue
        if classes:
            private_included.append(info)
        title, section = _render_membership(conn, m, exported_resources)
        rendered.append((m, title, section))

    slug = context["project"].get("slug") or _slugify(context["project"]["title"])
    # Reserve room for each file's title line.
    budget = max_bytes - 500
    pieces: list[tuple[int, str]] = []  # (rendered index, piece)
    for i, (_, _, section) in enumerate(rendered):
        pieces += [(i, p) for p in _split_oversized(section, budget)]
    groups = _pack([p for _, p in pieces], budget)

    source_files = [f"{slug}-{n:02d}-sources.md" for n in range(1, len(groups) + 1)]
    file_of: dict[int, str] = {}
    cursor = 0
    for g, group in enumerate(groups):
        for _ in group:
            file_of.setdefault(pieces[cursor][0], source_files[g])
            cursor += 1

    index = [
        {
            "object_id": m["item"]["id"],
            "title": title,
            "status": m["status"],
            "file": file_of[i],
        }
        for i, (m, title, _) in enumerate(rendered)
    ]
    overview_name = f"{slug}-00-overview.md"
    all_files = [overview_name, *source_files]
    title = context["project"]["title"]
    contents = {overview_name: _overview(context, index, all_files)}
    for n, (name, group) in enumerate(zip(source_files, groups, strict=True), start=1):
        header = f"# {title}: sources, part {n} of {len(groups)}\n\n"
        contents[name] = header + "\n\n".join(group)

    if _size(contents[overview_name]) > max_bytes:
        raise ExportError("The overview alone exceeds --max-bytes; raise the limit")

    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, text in contents.items():
        path = out_dir / name
        path.write_text(text, encoding="utf-8")
        written.append(
            {"file": name, "path": str(path), "bytes": _size(text), "words": _words(text)}
        )

    return {
        "project_id": project_id,
        "format": "markdown",
        "out_dir": str(out_dir),
        "included_statuses": sorted(wanted),
        "items_exported": len(rendered),
        "files": written,
        "sources": index,
        "private_items_included": private_included,
        "private_items_skipped": skipped_private,
    }
