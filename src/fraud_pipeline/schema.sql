CREATE TABLE IF NOT EXISTS scored_events (
    event_id      TEXT PRIMARY KEY,
    card_id       TEXT             NOT NULL,
    event_ts      TIMESTAMPTZ      NOT NULL,
    amount        NUMERIC(12, 2)   NOT NULL,
    merchant_id   TEXT             NOT NULL,
    country       CHAR(2)          NOT NULL,
    score         DOUBLE PRECISION NOT NULL,
    flagged       BOOLEAN          NOT NULL,
    model_version TEXT             NOT NULL,
    features      JSONB            NOT NULL,
    scored_at     TIMESTAMPTZ      NOT NULL
);

CREATE INDEX IF NOT EXISTS scored_events_scored_at_idx ON scored_events (scored_at);

-- Alerts are a small fraction of all rows, so index only those.
CREATE INDEX IF NOT EXISTS scored_events_alerts_idx ON scored_events (scored_at DESC) WHERE flagged;
