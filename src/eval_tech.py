import pandas as pd

ann = pd.read_csv("data/annotation/labeling_sample.csv",
                  encoding="utf-8-sig", dtype=str).fillna("")
pred = pd.read_parquet("data/processed/posts_tech.parquet",
                       columns=["id", "labels"])
m = ann.merge(pred, on="id", how="left")

missing = m["labels"].isna()
if missing.any():
    print(f"WARNING: {missing.sum()} ids from the sample are not in posts_tech.parquet:")
    print(m.loc[missing, ["id", "title"]].to_string())
    m = m[~missing].copy()
    print(f"Evaluating on the remaining {len(m)} rows\n")

empty = (m["true_labels"].str.strip() == "").sum()
if empty:
    raise SystemExit(f"Не заполнено строк: {empty}. Впишите коды или 'other'.")


def to_set(s):
    s = s if isinstance(s, str) else ""
    return {x.strip().lower() for x in s.split(";") if x.strip() and x.strip().lower() != "other"}

m["true_set"] = m["true_labels"].map(to_set)
m["pred_set"] = m["labels"].map(to_set)

codes = sorted(set().union(*m["true_set"], *m["pred_set"]))
rows = []
for c in codes:
    tp = sum(c in t and c in p for t, p in zip(m.true_set, m.pred_set))
    fp = sum(c not in t and c in p for t, p in zip(m.true_set, m.pred_set))
    fn = sum(c in t and c not in p for t, p in zip(m.true_set, m.pred_set))
    prec = tp / (tp + fp) if tp + fp else float("nan")
    rec = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if tp else float("nan")
    rows.append((c, tp + fn, tp, fp, fn, prec, rec, f1))

res = pd.DataFrame(rows, columns=["tech", "support", "TP", "FP", "FN",
                                  "precision", "recall", "f1"]).round(2)
print(res.to_string(index=False))

TP, FP, FN = res["TP"].sum(), res["FP"].sum(), res["FN"].sum()
p, r = TP / (TP + FP), TP / (TP + FN)
print(f"\nMicro precision={p:.2f} recall={r:.2f} f1={2*p*r/(p+r):.2f}")

has_t, has_p = m["true_set"].map(bool), m["pred_set"].map(bool)
print(f"Detection 'any technology vs other' accuracy: {(has_t == has_p).mean():.2f}")

res.to_csv("data/annotation/metrics.csv", index=False)
err = m[m["true_set"] != m["pred_set"]][["id", "title", "true_labels", "labels"]]
err.to_csv("data/annotation/errors.csv", index=False, encoding="utf-8-sig")
print("Errors saved:", len(err))