import pandas as pd

p = "data/annotation/labeling_sample.csv"
a = pd.read_csv(p, encoding="utf-8-sig", dtype=str).fillna("")

fix = {
    "Website hosting on aws": "web;devops",
    "Help needed in starting Machine Learning from DSA": "ml;algo",
}
for key, val in fix.items():
    m = a["title"].str.contains(key, regex=False)
    print(f"{key!r}: found {m.sum()}")
    a.loc[m, "true_labels"] = val

a.to_csv(p, index=False, encoding="utf-8-sig")
print("rows:", len(a), "| filled:", (a["true_labels"].str.strip() != "").sum())