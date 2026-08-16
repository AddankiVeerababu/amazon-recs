-- Staging: pass-through of the raw ratings fact table with minor renaming
-- for consistency. No business logic here -- staging models only clean,
-- never transform (that''s what marts are for).

with source as (
    select * from {{ source('raw', 'fact_ratings') }}
)

select
    rating_id,
    user_id,
    parent_asin,
    rating,
    rated_at,
    date_key
from source