-- Staging: pass-through of the raw user dimension. Light rename only.
-- Note: this staging model reads the CURRENT snapshot of user stats
-- as loaded by src/data/load_to_postgres.py. The SCD2 history (tracking
-- how these stats change over time) is handled separately by a dbt
-- snapshot, not by this staging model.

with source as (
    select * from {{ source('raw', 'dim_user') }}
)

select
    user_id,
    num_ratings,
    avg_rating_given,
    activity_tier,
    favorite_genre
from source