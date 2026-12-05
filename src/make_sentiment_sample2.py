from pathlib import Path

import pandas as pd

OUT = Path("data/annotation/labeling_sentiment2.xlsx")
if OUT.exists():
    raise SystemExit(f"{OUT} уже существует, не перезаписываю.")

df = pd.read_parquet("data/processed/posts_sentiment.parquet",
                     columns=["id", "subreddit", "title", "bert_label"])
used = set(pd.read_excel("data/annotation/labeling_sentiment.xlsx", dtype=str)["id"])
df = df[~df["id"].isin(used)]

parts = [df[df.bert_label == lab].sample(n, random_state=21)
         for lab, n in [("negative", 60), ("positive", 40), ("neutral", 50)]]
s = pd.concat(parts).sample(frac=1, random_state=4)[["id", "subreddit", "title"]].copy()
s["true_sentiment"] = ""
s.to_excel(OUT, index=False)
print("saved", OUT, "rows:", len(s))