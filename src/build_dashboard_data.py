from pathlib import Path

import pandas as pd

CODES = ["python", "js_ts", "java", "c_cpp", "csharp", "rust", "go", "r", "sql_db",
         "web", "mobile", "gamedev", "ml", "data_bi", "ai_llm", "devops", "algo",
         "other_lang"]
Path("dashboard").mkdir(exist_ok=True)

df = pd.read_parquet("data/processed/posts_sentiment.parquet")
df["quarter"] = df["created"].dt.tz_localize(None).dt.to_period("Q").astype(str)
df["neg"] = df["bert_label"] == "negative"
df["pos"] = df["bert_label"] == "positive"

parts = []
for c in ["all"] + CODES:
    sub = df if c == "all" else df[df[c]]
    g = sub.groupby(["subreddit", "quarter"]).agg(
        n=("id", "count"), neg=("neg", "sum"), pos=("pos", "sum")).reset_index()
    g["tech"] = c
    parts.append(g)
out = pd.concat(parts)
total = df.groupby(["subreddit", "quarter"]).size().rename("total").reset_index()
out = out.merge(total, on=["subreddit", "quarter"])
out.to_csv("dashboard/agg.csv", index=False)
print("rows:", len(out))