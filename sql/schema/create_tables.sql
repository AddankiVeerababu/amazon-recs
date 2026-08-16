-- Fact table: one row per rating event (matches the natural grain of
-- the source data). Foreign keys reference dim_movie and dim_user.
CREATE TABLE IF NOT EXISTS fact_ratings (
    rating_id       BIGSERIAL PRIMARY KEY,
    user_id         VARCHAR(64) NOT NULL,
    parent_asin     VARCHAR(32) NOT NULL,
    rating          NUMERIC(2,1) NOT NULL CHECK (rating BETWEEN 1.0 AND 5.0),
    rated_at        TIMESTAMP NOT NULL,
    date_key        DATE NOT NULL
);

-- Dimension: movie/item metadata. Type 1 (overwrite on change) --
-- metadata is effectively static once released, no need to track history.
CREATE TABLE IF NOT EXISTS dim_movie (
    parent_asin     VARCHAR(32) PRIMARY KEY,
    title           TEXT,
    main_category   VARCHAR(64),
    average_rating  NUMERIC(3,2),
    rating_number   INTEGER,
    price           NUMERIC(10,2),
    num_genres      SMALLINT,
    genres          TEXT[]   -- Postgres native array type -- a clean fit
                              -- for our already-cleaned genre whitelist
                              -- list, unlike the raw nested `details` field
);

-- Dimension: user profile, SCD TYPE 2. A new row is inserted (not an
-- UPDATE) whenever a user's derived profile changes -- preserves full
-- history of how taste/activity evolved over time, which the metadata
-- dimension above deliberately does not need.
CREATE TABLE IF NOT EXISTS dim_user (
    user_key            BIGSERIAL PRIMARY KEY,
    user_id             VARCHAR(64) NOT NULL,
    num_ratings         INTEGER NOT NULL,
    avg_rating_given    NUMERIC(3,2),
    activity_tier       VARCHAR(16),  -- 'new' | 'casual' | 'active' | 'power_user'
    favorite_genre      VARCHAR(64),
    valid_from          TIMESTAMP NOT NULL DEFAULT now(),
    valid_to            TIMESTAMP,           -- NULL means "still current"
    is_current          BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE INDEX IF NOT EXISTS idx_fact_ratings_user ON fact_ratings (user_id);
CREATE INDEX IF NOT EXISTS idx_fact_ratings_movie ON fact_ratings (parent_asin);
CREATE INDEX IF NOT EXISTS idx_fact_ratings_date ON fact_ratings (date_key);
CREATE INDEX IF NOT EXISTS idx_dim_user_current ON dim_user (user_id) WHERE is_current = TRUE;
