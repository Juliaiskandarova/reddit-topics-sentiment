from pathlib import Path

import pandas as pd

N_PER_SUB = 100
OUT = Path("data/annotation/labeling_sentiment.xlsx")
if OUT.exists():
    raise SystemExit(f"{OUT} уже существует, не перезаписываю.")

df = pd.read_parquet("data/processed/posts_sentiment.parquet",
                     columns=["id", "subreddit", "title"])
parts = [g.sample(N_PER_SUB, random_state=5) for _, g in df.groupby("subreddit")]
s = pd.concat(parts).sample(frac=1, random_state=3)[["id", "subreddit", "title"]].copy()
s["true_sentiment"] = ""
s.to_excel(OUT, index=False)
print("saved", OUT, "rows:", len(s))