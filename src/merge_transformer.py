import pandas as pd

s = pd.read_parquet("data/processed/posts_sentiment.parquet")
b = pd.read_parquet("data/processed/sentiment_transformer.parquet")
s = s.drop(columns=[c for c in b.columns if c != "id" and c in s.columns])
s = s.merge(b, on="id", how="left")
print("missing predictions:", s["bert_label"].isna().sum())
s.to_parquet("data/processed/posts_sentiment.parquet", index=False)

print("\n=== Share of titles by label, transformer, % ===")
print((s.groupby("subreddit")["bert_label"].value_counts(normalize=True)
       .unstack() * 100).round(1))