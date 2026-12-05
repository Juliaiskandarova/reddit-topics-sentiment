import pandas as pd

df = pd.read_parquet("data/processed/posts_sentiment.parquet",
                     columns=["id", "subreddit", "created", "year", "title"])
df.to_parquet("data/processed/titles_for_colab.parquet", index=False)
print("rows:", len(df))