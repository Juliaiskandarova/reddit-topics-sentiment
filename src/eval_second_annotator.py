import pandas as pd

key = pd.read_csv("data/annotation/second_annotator_key.csv", encoding="utf-8-sig", dtype=str)
fr = pd.read_excel("data/annotation/labeling_second_annotator.xlsx", dtype=str).fillna("")
fr["label_friend"] = fr["label_friend"].str.strip().str.lower()
m = key.merge(fr[["id", "label_friend"]], on="id")
print("rows:", len(m))


def kappa(x, y):
    labs = sorted(set(x) | set(y))
    po = (x == y).mean()
    pe = sum((x == l).mean() * (y == l).mean() for l in labs)
    return (po - pe) / (1 - pe)


print(f"\nAgreement: {(m.label_author == m.label_friend).mean():.2f}   "
      f"Cohen's kappa: {kappa(m.label_author, m.label_friend):.2f}")
for src, g in m.groupby("src"):
    print(f"  {src}: agreement {(g.label_author == g.label_friend).mean():.2f}, "
          f"negative: you {(g.label_author == 'negative').mean() * 100:.0f}% / "
          f"friend {(g.label_friend == 'negative').mean() * 100:.0f}%")