"""
Download the Amazon Reviews 2023 (Movies_and_TV, 5-core) ratings dataset
AND the corresponding item metadata from Hugging Face, saving both
locally as Parquet.

Usage:
    python -m src.data.ingest
"""
from datasets import load_dataset

def ingest_ratings():
    print("Downloading Movies_and_TV 5-core ratings-only dataset...")
    dataset = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        "5core_rating_only_Movies_and_TV",
        trust_remote_code=True,
    )
    df = dataset["full"].to_pandas()
    print(f"Loaded {len(df)} rating rows")
    df.to_parquet("data/raw/movies_tv_ratings.parquet", index=False)
    print("Saved to data/raw/movies_tv_ratings.parquet")

def ingest_metadata():
    print("Downloading Movies_and_TV item metadata...")
    dataset = load_dataset(
        "McAuley-Lab/Amazon-Reviews-2023",
        "raw_meta_Movies_and_TV",
        trust_remote_code=True,
    )
    df = dataset["full"].to_pandas()
    print(f"Loaded {len(df)} metadata rows")
    print(df.columns.tolist())
    df.to_parquet("data/raw/movies_tv_metadata.parquet", index=False)
    print("Saved to data/raw/movies_tv_metadata.parquet")

def run():
    ingest_ratings()
    ingest_metadata()

if __name__ == "__main__":
    run()
