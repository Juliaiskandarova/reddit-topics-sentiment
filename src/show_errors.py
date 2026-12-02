import sys
import pandas as pd

e = pd.read_csv("data/annotation/errors.csv", encoding="utf-8-sig", dtype=str).fillna("")


def to_set(x):
    return {t for t in x.split(";") if t and t != "other"}


e["t"] = e["true_labels"].map(to_set)
e["p"] = e["labels"].map(to_set)

for tech in sys.argv[1:]:
    missed = e[e["t"].map(lambda s: tech in s) & e["p"].map(lambda s: tech not in s)]
    false = e[e["p"].map(lambda s: tech in s) & e["t"].map(lambda s: tech not in s)]
    print(f"\n##### {tech}: MISSED (you labeled it, dictionary did not)")
    for _, r in missed.iterrows():
        print(f"  - {r['title'][:110]}   [yours: {r['true_labels']}]")
    print(f"\n##### {tech}: FALSE (dictionary labeled it, you did not)")
    for _, r in false.iterrows():
        print(f"  - {r['title'][:110]}   [dictionary: {r['labels']}]")