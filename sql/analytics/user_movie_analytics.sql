-- =============================================================================
-- Analytics: Rolling 90-day average rating per user (window function)
-- =============================================================================
SELECT
    user_id,
    rated_at,
    rating,
    AVG(rating) OVER (
        PARTITION BY user_id
        ORDER BY rated_at
        RANGE BETWEEN INTERVAL '90 days' PRECEDING AND CURRENT ROW
    ) AS rolling_90d_avg_rating,
    COUNT(*) OVER (
        PARTITION BY user_id
        ORDER BY rated_at
        RANGE BETWEEN INTERVAL '90 days' PRECEDING AND CURRENT ROW
    ) AS rolling_90d_rating_count
FROM fact_ratings
ORDER BY user_id, rated_at;


-- =============================================================================
-- Analytics: Top 5 items per genre per month, by number of ratings
-- (window function: RANK, plus an array-unnest join against dim_movie.genres)
-- =============================================================================
WITH monthly_item_counts AS (
    SELECT
        m.parent_asin,
        UNNEST(m.genres) AS genre,
        DATE_TRUNC('month', f.rated_at) AS rating_month,
        COUNT(*) AS num_ratings
    FROM fact_ratings f
    JOIN dim_movie m ON f.parent_asin = m.parent_asin
    WHERE m.num_genres > 0
    GROUP BY m.parent_asin, genre, rating_month
),

ranked AS (
    SELECT
        genre,
        rating_month,
        parent_asin,
        num_ratings,
        RANK() OVER (
            PARTITION BY genre, rating_month
            ORDER BY num_ratings DESC
        ) AS genre_month_rank
    FROM monthly_item_counts
)

SELECT r.genre, r.rating_month, m.title, r.num_ratings, r.genre_month_rank
FROM ranked r
JOIN dim_movie m ON r.parent_asin = m.parent_asin
WHERE r.genre_month_rank <= 5
ORDER BY r.genre, r.rating_month, r.genre_month_rank;


-- =============================================================================
-- Analytics: User cohort retention (window function: FIRST_VALUE for cohort sizing)
-- =============================================================================
WITH user_first_rating AS (
    SELECT user_id, MIN(DATE_TRUNC('month', rated_at)) AS cohort_month
    FROM fact_ratings
    GROUP BY user_id
),

user_monthly_activity AS (
    SELECT DISTINCT
        user_id,
        DATE_TRUNC('month', rated_at) AS active_month
    FROM fact_ratings
),

cohort_activity AS (
    SELECT
        c.cohort_month,
        a.active_month,
        DATE_PART('month', AGE(a.active_month, c.cohort_month)) AS months_since_cohort,
        COUNT(DISTINCT a.user_id) AS active_users
    FROM user_first_rating c
    JOIN user_monthly_activity a ON c.user_id = a.user_id
    GROUP BY c.cohort_month, a.active_month
)

SELECT
    cohort_month,
    months_since_cohort,
    active_users,
    FIRST_VALUE(active_users) OVER (
        PARTITION BY cohort_month ORDER BY months_since_cohort
    ) AS cohort_size,
    ROUND(
        100.0 * active_users / FIRST_VALUE(active_users) OVER (
            PARTITION BY cohort_month ORDER BY months_since_cohort
        ), 2
    ) AS retention_pct
FROM cohort_activity
ORDER BY cohort_month, months_since_cohort;


-- =============================================================================
-- Query performance tuning notes
-- =============================================================================
-- 1. fact_ratings is ~7.4M rows -- the rolling-window query is the most
--    expensive (RANGE frame forces a windowed scan per user). Fix: a
--    composite index on (user_id, rated_at) lets Postgres use an
--    index-ordered scan per partition instead of a full sort.
--
--      CREATE INDEX idx_fact_ratings_user_time ON fact_ratings (user_id, rated_at);
--
-- 2. The genre UNNEST query fans out rows before aggregating. Fix: a
--    materialized view refreshed on a schedule (via the Airflow DAG),
--    rather than recomputing from the fact table on every query.
--
-- 3. dim_movie (~748K rows) is joined in every query above; small enough
--    that Postgres''s planner prefers a hash join with dim_movie fully in
--    memory -- confirmed via EXPLAIN (ANALYZE, BUFFERS) showing minimal
--    disk reads on that side.