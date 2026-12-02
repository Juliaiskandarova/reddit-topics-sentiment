from pathlib import Path

import pandas as pd

N_PER_SUB = 50
OUT = Path("data/annotation/labeling_test2.xlsx")
if OUT.exists():
    raise SystemExit(f"{OUT} уже существует, не перезаписываю.")

used = set(pd.read_csv("data/annotation/labeling_sample.csv",
                       encoding="utf-8-sig", dtype=str)["id"])
used |= set(pd.read_excel("data/annotation/labeling_test_original.xlsx",
                          dtype=str)["id"])

df = pd.read_parquet("data/processed/posts_tech.parquet",
                     columns=["id", "subreddit", "title"])
df = df[~df["id"].isin(used)]

parts = [g.sample(N_PER_SUB, random_state=11) for _, g in df.groupby("subreddit")]
s = pd.concat(parts).sample(frac=1, random_state=2)[["id", "subreddit", "title"]].copy()
s["true_labels"] = ""
s.to_excel(OUT, index=False)
print("saved", OUT, "rows:", len(s))