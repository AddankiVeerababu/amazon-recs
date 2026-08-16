-- Fact table: one row per rating event. This is the real, business-
-- logic-bearing fact model (vs. the pass-through staging layer) --
-- adds a surrogate key and casts rating to a consistent numeric type.

with ratings as (
    select * from {{ ref('stg_ratings') }}
)

select
    rating_id,
    user_id,
    parent_asin,
    cast(rating as numeric(2,1)) as rating,
    rated_at,
    date_key
from ratings