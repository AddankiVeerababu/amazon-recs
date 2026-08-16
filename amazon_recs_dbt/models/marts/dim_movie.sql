-- Dimension: movie/item metadata. Type 1 (overwrite on change) --
-- consistent with the raw table design, metadata is treated as
-- effectively static once released.

with movies as (
    select * from {{ ref('stg_movies') }}
)

select
    parent_asin,
    title,
    main_category,
    average_rating,
    rating_number,
    price,
    num_genres,
    genres,
    (num_genres > 0) as has_recognized_genre
from movies