{#
  SCD Type 2 snapshot: user profile history.

  Why SCD2 specifically here: a user''s activity_tier, avg_rating_given,
  and favorite_genre genuinely change over time as they rate more items.
  Unlike dim_movie (Type 1 -- metadata is static), we want to preserve
  the history of how a user''s profile evolved, not just their current
  state -- e.g. to eventually evaluate whether a recommender adapts to
  a user''s drifting taste over time.

  dbt implements this automatically: dbt_valid_from / dbt_valid_to
  columns get added, and a NEW row is inserted (not an UPDATE) whenever
  any of the check_cols values change for a given user_id.
#}

{% snapshot dim_user_snapshot %}

{{
    config(
      target_schema='dbt_dev',
      unique_key='user_id',
      strategy='check',
      check_cols=['activity_tier', 'avg_rating_given', 'favorite_genre', 'num_ratings'],
    )
}}

select * from {{ ref('stg_users') }}

{% endsnapshot %}