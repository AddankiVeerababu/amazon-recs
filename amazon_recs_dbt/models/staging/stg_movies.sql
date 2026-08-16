-- Staging: pass-through of the raw movie dimension. Light rename only.

with source as (
    select * from {{ source('raw', 'dim_movie') }}
)

select
    parent_asin,
    title,
    main_category,
    average_rating,
    rating_number,
    price,
    num_genres,
    genres
from source