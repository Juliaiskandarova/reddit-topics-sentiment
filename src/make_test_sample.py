from pathlib import Path

import pandas as pd

N_PER_SUB = 50          
OUT = Path("data/annotation/labeling_test.xlsx")

if OUT.exists():
    raise SystemExit(f"{OUT} уже существует, не перезаписываю.")

old = pd.read_csv("data/annotation/labeling_sample.csv",
                  encoding="utf-8-sig", dtype=str)
df = pd.read_parquet("data/processed/posts_tech.parquet",
                     columns=["id", "subreddit", "title"])
df = df[~df["id"].isin(old["id"])]

parts = [g.sample(N_PER_SUB, random_state=7) for _, g in df.groupby("subreddit")]
sample = pd.concat(parts).sample(frac=1, random_state=1)   # перемешать
sample = sample[["id", "subreddit", "title"]].copy()
sample["true_labels"] = ""
sample.to_excel(OUT, index=False)
print("saved", OUT, "rows:", len(sample))