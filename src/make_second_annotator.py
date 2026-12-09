from pathlib import Path

import pandas as pd

OUT = Path("data/annotation/labeling_second_annotator.xlsx")
if OUT.exists():
    raise SystemExit("уже существует")
a = pd.read_excel("data/annotation/labeling_sentiment2.xlsx", dtype=str).sample(40, random_state=1)
b = pd.read_excel("data/annotation/labeling_sentiment.xlsx", dtype=str).sample(40, random_state=1)
a["src"], b["src"] = "s2", "s1"
m = pd.concat([a, b]).rename(columns={"true_sentiment": "label_author"})
m[["id", "src", "title", "label_author"]].to_csv(
    "data/annotation/second_annotator_key.csv", index=False, encoding="utf-8-sig")
m.sample(frac=1, random_state=9)[["id", "title"]].assign(label_friend="").to_excel(OUT, index=False)
print("saved", OUT)