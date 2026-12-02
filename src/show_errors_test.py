import pandas as pd

e = pd.read_csv("data/annotation/errors_test.csv",
                encoding="utf-8-sig", dtype=str).fillna("")
for _, r in e.iterrows():
    print(f"- {r['title'][:110]}")
    print(f"    yours: {r['true_labels'] or '-'} | dictionary: {r['labels']}")