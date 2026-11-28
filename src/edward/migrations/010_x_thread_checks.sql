-- Which X posts have been looked up with `bird thread`, and what the lookup found.
--
-- A row means the lookup succeeded: 'single' (not a self-reply thread) or 'thread'.
-- Failed or rate-limited lookups write nothing, so those posts stay eligible.
-- repair-threads skips 'single' posts unless --force, so each run moves on to
-- posts it has not checked instead of spending X's rate limit on the same ones.

CREATE TABLE x_thread_checks (
    tweet_id TEXT PRIMARY KEY,
    outcome TEXT NOT NULL CHECK (outcome IN ('single', 'thread')),
    checked_at TIMESTAMP NOT NULL
);
