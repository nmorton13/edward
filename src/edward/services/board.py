"""Board layout: a stable 2D map of the library for the board app.

Edward decides what goes where; the board app only draws it.

- Regions: one per theme, placed so similar themes sit near each other (classical
  MDS on theme centroids), then pushed apart until no two regions overlap.
- Cards: one per capture, on a grid of card-sized cells around its region's
  centre. The most central captures take the innermost cells, so a region reads
  from its core outwards and neighbours on the grid are real keyboard neighbours.
- Stability: positions are stored. A new capture takes the next free cell in its
  theme and nothing else moves. A relayout (explicit, or when the set of themes
  changed) recomputes everything except cards a person placed (``pinned``).
"""

from __future__ import annotations

import datetime
import math
import sqlite3
from collections import defaultdict
from typing import Any

import numpy as np

from edward.db import is_test_namespace
from edward.services.themes import (
    _capture_summary,
    _vector,
    capture_dates,
    capture_title,
    load_capture_vectors,
    refresh_themes,
)

LAYOUT_VERSION = 1
CARD_WIDTH = 280
CARD_HEIGHT = 150
CELL_WIDTH = 320
CELL_HEIGHT = 190
REGION_GAP = 560
UNSORTED = "unsorted"

# Jev signals worth a badge, and their short labels.
BADGE_QUESTIONS = {
    "signal-first-hand-experience": "first-hand",
    "signal-benchmark": "benchmark",
    "signal-tutorial": "tutorial",
    "signal-warning": "warning",
    "signal-announcement": "announcement",
    "signal-argument": "argument",
    "signal-cool-project": "cool project",
    "signal-field-report": "field report",
    "signal-data-source": "data",
    "claim-support": "backs a claim",
}
BADGE_THRESHOLD = 0.6
MAX_BADGES = 3
RELATED_LIMIT = 8
ELSEWHERE_LIMIT = 3

_GRID_CACHE: list[tuple[int, int]] = []


def _now_iso() -> str:
    return datetime.datetime.now(datetime.UTC).isoformat()


# --- Geometry --------------------------------------------------------------------


def _grid_cells(n: int) -> list[tuple[int, int]]:
    """The first n grid cells ordered outward from the centre, as a near-round blob."""
    global _GRID_CACHE
    if len(_GRID_CACHE) < n:
        # Every cell nearer than the n-th lies inside this reach, so the order of the
        # first n cells never depends on how large the cache was built.
        reach = int(math.sqrt(max(n, 4096))) + 3
        cells = [
            (cx, cy) for cx in range(-reach, reach + 1) for cy in range(-reach * 2, reach * 2 + 1)
        ]
        cells.sort(
            key=lambda c: (
                (c[0] * CELL_WIDTH) ** 2 + (c[1] * CELL_HEIGHT) ** 2,
                math.atan2(c[1], c[0]),
            )
        )
        _GRID_CACHE = cells
    return _GRID_CACHE[:n]


def slot_offset(slot: int) -> tuple[float, float]:
    cx, cy = _grid_cells(slot + 1)[slot]
    return float(cx * CELL_WIDTH), float(cy * CELL_HEIGHT)


def region_radius(count: int) -> float:
    """Radius of the blob holding ``count`` cards."""
    if count <= 0:
        return CELL_WIDTH / 2
    cx, cy = _grid_cells(count)[-1]
    return math.hypot(cx * CELL_WIDTH, cy * CELL_HEIGHT) + CELL_WIDTH / 2


def _mds_2d(centroids: np.ndarray) -> np.ndarray:
    """Classical MDS of unit vectors (cosine distance) into 2D, deterministic in sign."""
    n = len(centroids)
    if n == 1:
        return np.zeros((1, 2))
    dist = np.clip(1.0 - centroids @ centroids.T, 0.0, None)
    j = np.eye(n) - np.ones((n, n)) / n
    b = -0.5 * j @ (dist**2) @ j
    vals, vecs = np.linalg.eigh(b)
    order = np.argsort(vals)[::-1][:2]
    coords = vecs[:, order] * np.sqrt(np.clip(vals[order], 1e-12, None))
    for k in range(coords.shape[1]):  # fix sign so reruns agree
        if coords[np.argmax(np.abs(coords[:, k])), k] < 0:
            coords[:, k] *= -1
    return coords


def _separate(points: np.ndarray, radii: np.ndarray, iterations: int = 400) -> np.ndarray:
    """Push circles apart until none overlap (plus a gap), keeping their layout's shape."""
    pts = points.copy()
    for _ in range(iterations):
        moved = False
        for i in range(len(pts)):
            for k in range(i + 1, len(pts)):
                delta = pts[k] - pts[i]
                dist = float(np.hypot(*delta))
                need = radii[i] + radii[k] + REGION_GAP
                if dist < need:
                    direction = delta / dist if dist > 1e-6 else np.array([1.0, 0.0])
                    push = (need - dist) / 2 * direction
                    pts[i] -= push
                    pts[k] += push
                    moved = True
        if not moved:
            break
    return pts - pts.mean(axis=0)


# --- Layout ----------------------------------------------------------------------


def _live_captures(conn: sqlite3.Connection) -> list[str]:
    return [
        r["id"]
        for r in conn.execute(
            "SELECT id, origin_namespace FROM captures WHERE is_deleted = 0 ORDER BY id;"
        )
        if not is_test_namespace(r["origin_namespace"])
    ]


def _members_by_theme(conn: sqlite3.Connection, live: set[str]) -> dict[str, list[str]]:
    """Theme -> captures ordered most-central first. Captures with no theme go to UNSORTED."""
    groups: dict[str, list[str]] = defaultdict(list)
    themed = set()
    for r in conn.execute(
        "SELECT theme_id, capture_id FROM theme_members ORDER BY theme_id, similarity DESC, capture_id;"
    ):
        if r["capture_id"] in live:
            groups[r["theme_id"]].append(r["capture_id"])
            themed.add(r["capture_id"])
    unsorted = sorted(live - themed)
    if unsorted:
        groups[UNSORTED] = unsorted
    return dict(groups)


def _place_regions(
    conn: sqlite3.Connection, groups: dict[str, list[str]]
) -> dict[str, tuple[float, float]]:
    themes = [t for t in groups if t != UNSORTED]
    centroids = {
        r["id"]: _vector(r["centroid_blob"])
        for r in conn.execute("SELECT id, centroid_blob FROM themes;")
    }
    themes = [t for t in themes if t in centroids]
    placed: dict[str, tuple[float, float]] = {}
    if themes:
        matrix = np.array([centroids[t] / np.linalg.norm(centroids[t]) for t in themes])
        coords = _mds_2d(matrix)
        radii = np.array([region_radius(len(groups[t])) for t in themes])
        spread = np.max(np.abs(coords)) or 1.0
        # Start from the similarity map at roughly final scale, then remove overlaps.
        start = coords / spread * (radii.sum() + REGION_GAP * len(themes)) / 2
        final = _separate(start, radii)
        placed = {t: (float(x), float(y)) for t, (x, y) in zip(themes, final, strict=True)}
    if UNSORTED in groups:
        right = max(
            (x + region_radius(len(groups[t])) for t, (x, _) in placed.items()), default=0.0
        )
        placed[UNSORTED] = (right + REGION_GAP + region_radius(len(groups[UNSORTED])), 0.0)
    return placed


def _relayout(conn: sqlite3.Connection, groups: dict[str, list[str]]) -> dict[str, int]:
    now = _now_iso()
    regions = _place_regions(conn, groups)
    pinned = {
        r["capture_id"]
        for r in conn.execute("SELECT capture_id FROM board_cards WHERE pinned = 1;")
    }
    conn.execute("DELETE FROM board_regions;")
    conn.execute("DELETE FROM board_cards WHERE pinned = 0;")
    for theme_id, (x, y) in regions.items():
        if theme_id != UNSORTED:
            conn.execute(
                "INSERT INTO board_regions (theme_id, x, y, placed_at) VALUES (?, ?, ?, ?);",
                (theme_id, x, y, now),
            )
    cards = 0
    for theme_id, members in groups.items():
        rx, ry = regions[theme_id]
        slot = 0
        for capture_id in members:
            if capture_id in pinned:
                continue
            dx, dy = slot_offset(slot)
            conn.execute(
                "INSERT INTO board_cards (capture_id, theme_id, slot, x, y, pinned, placed_at) VALUES (?, ?, ?, ?, ?, 0, ?);",
                (
                    capture_id,
                    None if theme_id == UNSORTED else theme_id,
                    slot,
                    rx + dx,
                    ry + dy,
                    now,
                ),
            )
            slot += 1
            cards += 1
    return {"regions": len(regions), "cards": cards}


def _place_new(
    conn: sqlite3.Connection, groups: dict[str, list[str]], regions: dict[str, tuple[float, float]]
) -> int:
    placed = {r["capture_id"] for r in conn.execute("SELECT capture_id FROM board_cards;")}
    now = _now_iso()
    added = 0
    for theme_id, members in groups.items():
        new = [c for c in members if c not in placed]
        if not new:
            continue
        key = None if theme_id == UNSORTED else theme_id
        rx, ry = regions[theme_id]
        row = conn.execute(
            "SELECT MAX(slot) AS s FROM board_cards WHERE theme_id IS ?;", (key,)
        ).fetchone()
        slot = (row["s"] + 1) if row and row["s"] is not None else 0
        for capture_id in new:
            dx, dy = slot_offset(slot)
            conn.execute(
                "INSERT INTO board_cards (capture_id, theme_id, slot, x, y, pinned, placed_at) VALUES (?, ?, ?, ?, ?, 0, ?);",
                (capture_id, key, slot, rx + dx, ry + dy, now),
            )
            slot += 1
            added += 1
    return added


def ensure_layout(conn: sqlite3.Connection, relayout: bool = False) -> dict[str, Any]:
    """Make sure every live capture has a position. Relayout only when asked or themes changed."""
    refresh_themes(conn)
    live = _live_captures(conn)
    groups = _members_by_theme(conn, set(live))
    stored_regions = {
        r["theme_id"]: (r["x"], r["y"])
        for r in conn.execute("SELECT theme_id, x, y FROM board_regions;")
    }
    themed = {t for t in groups if t != UNSORTED}
    moved_theme = conn.execute(
        """
        SELECT 1 FROM board_cards bc JOIN theme_members tm ON tm.capture_id = bc.capture_id
        WHERE bc.pinned = 0 AND bc.theme_id IS NOT tm.theme_id LIMIT 1;
        """
    ).fetchone()
    if relayout or themed != set(stored_regions) or moved_theme:
        result = _relayout(conn, groups)
        result["mode"] = "relayout"
        return result
    regions = dict(stored_regions)
    if UNSORTED in groups:
        right = max(
            (x + region_radius(len(groups[t])) for t, (x, _) in regions.items()), default=0.0
        )
        regions[UNSORTED] = (right + REGION_GAP + region_radius(len(groups[UNSORTED])), 0.0)
    return {"mode": "incremental", "placed": _place_new(conn, groups, regions)}


# --- Payload ---------------------------------------------------------------------


def _badges(conn: sqlite3.Connection) -> dict[str, list[str]]:
    """Capture -> up to three signal badges, rarest first, from its best-judged page."""
    latest: dict[tuple[str, str], float] = {}
    for r in conn.execute(
        """
        SELECT object_id, label_or_question_id AS q, probability, created_at FROM judgments
        WHERE object_type = 'resource' AND status = 'completed' ORDER BY created_at;
        """
    ):
        if r["q"] in BADGE_QUESTIONS and r["probability"] is not None:
            latest[(r["object_id"], r["q"])] = float(r["probability"])
    rate: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)
    for (_, q), p in latest.items():
        counts[q] += 1
        rate[q] += 1.0 if p >= BADGE_THRESHOLD else 0.0
    base = {q: rate[q] / counts[q] for q in counts}

    by_resource: dict[str, list[str]] = defaultdict(list)
    for (rid, q), p in latest.items():
        if p >= BADGE_THRESHOLD:
            by_resource[rid].append(q)
    badges: dict[str, list[str]] = {}
    for r in conn.execute(
        """
        SELECT cr.capture_id, cr.resource_id FROM capture_resources cr
        ORDER BY cr.capture_id, cr.created_at;
        """
    ):
        if r["capture_id"] in badges or not by_resource.get(r["resource_id"]):
            continue
        fired = sorted(by_resource[r["resource_id"]], key=lambda q: (base.get(q, 1.0), q))
        badges[r["capture_id"]] = [BADGE_QUESTIONS[q] for q in fired[:MAX_BADGES]]
    return badges


def related_captures(
    conn: sqlite3.Connection, limit: int = RELATED_LIMIT, elsewhere: int = ELSEWHERE_LIMIT
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Each capture's nearest captures by meaning: overall, and from other themes.

    ``near`` are the closest captures anywhere (mostly its own theme, since themes are
    groups of near neighbours). ``elsewhere`` are the closest from *other* themes: the
    cross-links worth following. Other captures of the same page are skipped: they are
    the same thing saved twice, not a related idea.
    """
    ids, matrix = load_capture_vectors(conn)
    if not ids:
        return {}
    pages: dict[str, set[str]] = defaultdict(set)
    for r in conn.execute("SELECT capture_id, resource_id FROM capture_resources;"):
        pages[r["capture_id"]].add(r["resource_id"])
    theme_of = {
        r["capture_id"]: r["theme_id"]
        for r in conn.execute("SELECT capture_id, theme_id FROM theme_members;")
    }
    sims = matrix @ matrix.T
    related: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for i, cid in enumerate(ids):
        near: list[dict[str, Any]] = []
        away: list[dict[str, Any]] = []
        for j in np.argsort(-sims[i]):
            other = ids[j]
            if other == cid or pages[cid] & pages[other]:
                continue
            hit = {"capture_id": other, "score": round(float(sims[i, j]), 4)}
            if len(near) < limit:
                near.append(hit)
            if len(away) < elsewhere and theme_of.get(other) != theme_of.get(cid):
                away.append(hit)
            if len(near) == limit and len(away) == elsewhere:
                break
        related[cid] = {"near": near, "elsewhere": away}
    return related


def board_payload(conn: sqlite3.Connection) -> dict[str, Any]:
    """Everything the board app draws, in canvas units at zoom 1."""
    dates = capture_dates(conn)
    badges = _badges(conn)
    primary: dict[str, sqlite3.Row] = {}
    pages: dict[str, list[str]] = defaultdict(list)
    for r in conn.execute(
        """
        SELECT cr.capture_id, r.id, r.canonical_url, r.primary_form FROM capture_resources cr
        JOIN resources r ON r.id = cr.resource_id AND r.is_deleted = 0
        ORDER BY cr.capture_id, cr.created_at;
        """
    ):
        primary.setdefault(r["capture_id"], r)
        pages[r["capture_id"]].append(r["id"])
    memberships: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in conn.execute(
        """
        SELECT DISTINCT cr.capture_id, po.project_id, po.membership_status
        FROM project_objects po
        JOIN projects p ON p.id = po.project_id AND p.is_deleted = 0
        JOIN capture_resources cr ON cr.resource_id = po.object_id OR cr.capture_id = po.object_id;
        """
    ):
        memberships[r["capture_id"]].append(
            {"project_id": r["project_id"], "status": r["membership_status"]}
        )

    names = {
        r["id"]: r for r in conn.execute("SELECT id, name, description, member_count FROM themes;")
    }
    regions = []
    for r in conn.execute("SELECT theme_id, x, y FROM board_regions;"):
        theme = names.get(r["theme_id"])
        count = theme["member_count"] if theme else 0
        regions.append(
            {
                "theme_id": r["theme_id"],
                "name": (theme["name"] if theme else None) or "Unnamed theme",
                "description": theme["description"] if theme else None,
                "count": count,
                "x": round(r["x"], 1),
                "y": round(r["y"], 1),
                "radius": round(region_radius(count), 1),
            }
        )

    related = related_captures(conn)
    cards = []
    for r in conn.execute(
        """
        SELECT bc.capture_id, bc.theme_id, bc.slot, bc.x, bc.y, bc.pinned FROM board_cards bc
        JOIN captures c ON c.id = bc.capture_id AND c.is_deleted = 0 ORDER BY bc.capture_id;
        """
    ):
        cid = r["capture_id"]
        when, basis = dates.get(cid, (None, "saved"))
        prim = primary.get(cid)
        cards.append(
            {
                "capture_id": cid,
                "theme_id": r["theme_id"],
                "rank": r["slot"],
                "x": round(r["x"], 1),
                "y": round(r["y"], 1),
                "pinned": bool(r["pinned"]),
                "related": related.get(cid, {}).get("near", []),
                "elsewhere": related.get(cid, {}).get("elsewhere", []),
                "title": capture_title(conn, cid),
                "summary": _capture_summary(conn, cid),
                "url": prim["canonical_url"] if prim else None,
                "resource_ids": pages.get(cid, []),
                "form": prim["primary_form"] if prim else None,
                "date": when.isoformat() if when else None,
                "date_basis": basis,
                "badges": badges.get(cid, []),
                "projects": memberships.get(cid, []),
            }
        )

    unsorted = [c for c in cards if c["theme_id"] is None]
    if unsorted:
        xs = [c["x"] for c in unsorted]
        ys = [c["y"] for c in unsorted]
        regions.append(
            {
                "theme_id": None,
                "name": "Unsorted",
                "description": "Captures Edward cannot place by meaning yet.",
                "count": len(unsorted),
                "x": round(sum(xs) / len(xs), 1),
                "y": round(sum(ys) / len(ys), 1),
                "radius": round(region_radius(len(unsorted)), 1),
            }
        )

    projects = [
        {"project_id": r["id"], "title": r["title"]}
        for r in conn.execute(
            "SELECT id, title FROM projects WHERE is_deleted = 0 AND status = 'active' ORDER BY created_at;"
        )
    ]
    return {
        "layout_version": LAYOUT_VERSION,
        "generated_at": _now_iso(),
        "card_size": {"width": CARD_WIDTH, "height": CARD_HEIGHT},
        "regions": regions,
        "cards": cards,
        "projects": projects,
    }
