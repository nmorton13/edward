-- Board layout: where each theme region and capture card sits on the canvas.
--
-- Positions are stored so the map stays put: new captures take the next free
-- slot in their theme's region and nothing else moves. A full relayout
-- recomputes everything except positions a person placed (pinned = 1).

CREATE TABLE board_regions (
    theme_id TEXT PRIMARY KEY REFERENCES themes(id) ON DELETE CASCADE,
    x REAL NOT NULL,
    y REAL NOT NULL,
    placed_at TIMESTAMP NOT NULL
);

CREATE TABLE board_cards (
    capture_id TEXT PRIMARY KEY REFERENCES captures(id) ON DELETE CASCADE,
    theme_id TEXT REFERENCES themes(id) ON DELETE SET NULL,
    slot INTEGER NOT NULL,
    x REAL NOT NULL,
    y REAL NOT NULL,
    pinned INTEGER NOT NULL DEFAULT 0,
    placed_at TIMESTAMP NOT NULL
);

CREATE INDEX idx_board_cards_theme ON board_cards(theme_id);
