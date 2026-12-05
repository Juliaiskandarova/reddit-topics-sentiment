import numpy as np
import pandas as pd

LABELS = ["negative", "neutral", "positive"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


ann = pd.read_excel("data/annotation/labeling_sentiment2.xlsx", dtype=str).fillna("")
ann["true_sentiment"] = ann["true_sentiment"].str.strip().str.lower()
bad = ann[~ann["true_sentiment"].isin(LABELS)]
if len(bad):
    print(bad[["id", "title", "true_sentiment"]].head(10).to_string())
    raise SystemExit(f"Строк с пустой или неверной меткой: {len(bad)}")

allp = pd.read_parquet("data/processed/posts_sentiment.parquet",
                       columns=["id", "subreddit", "bert_label"])
m = ann.merge(allp[["id", "bert_label"]], on="id", how="left").dropna(subset=["bert_label"])
print("Rows evaluated:", len(m))

print("\n=== Confusion matrix (rows = transformer, columns = yours) ===")
print(pd.crosstab(m["bert_label"], m["true_sentiment"]).reindex(
    index=LABELS, columns=LABELS, fill_value=0))

print("\n=== Precision of each predicted class (95% Wilson interval) ===")
for lab in LABELS:
    g = m[m.bert_label == lab]
    k, n = int((g.true_sentiment == lab).sum()), len(g)
    lo, hi = wilson(k, n)
    print(f"{lab:9s} {k}/{n} = {k / n:.2f}   [{lo:.2f}; {hi:.2f}]")

# оценка настоящих долей
pop = allp["bert_label"].value_counts(normalize=True).reindex(LABELS)
strata = {lab: m.loc[m.bert_label == lab, "true_sentiment"]
          .map({l: i for i, l in enumerate(LABELS)}).to_numpy() for lab in LABELS}


def estimate(rng=None):
    est = np.zeros(3)
    joint = np.zeros(3)
    for lab in LABELS:
        arr = strata[lab]
        if rng is not None:
            arr = arr[rng.integers(0, len(arr), len(arr))]
        frac = np.bincount(arr, minlength=3) / len(arr)
        est += pop[lab] * frac
        joint[LABELS.index(lab)] = pop[lab] * frac[LABELS.index(lab)]
    return est, joint / est


est, rec = estimate()
rng = np.random.default_rng(0)
boots = [estimate(rng) for _ in range(2000)]
e_lo = np.percentile([b[0] for b in boots], 2.5, axis=0)
e_hi = np.percentile([b[0] for b in boots], 97.5, axis=0)
r_lo = np.nanpercentile([b[1] for b in boots], 2.5, axis=0)
r_hi = np.nanpercentile([b[1] for b in boots], 97.5, axis=0)

print("\n=== Share of titles by label: transformer vs estimated true share ===")
print("(estimate = stratified correction; interval = bootstrap, 95%)")
for i, lab in enumerate(LABELS):
    print(f"{lab:9s} transformer {pop[lab] * 100:5.1f}%   "
          f"estimated true {est[i] * 100:5.1f}%  [{e_lo[i] * 100:.1f}; {e_hi[i] * 100:.1f}]")

print("\n=== Estimated recall of the transformer ===")
for i, lab in enumerate(LABELS):
    print(f"{lab:9s} {rec[i]:.2f}  [{r_lo[i]:.2f}; {r_hi[i]:.2f}]")

# для сравнения первая выборка (случайная)
a1 = pd.read_excel("data/annotation/labeling_sentiment.xlsx", dtype=str).fillna("")
a1["true_sentiment"] = a1["true_sentiment"].str.strip().str.lower()
print("\n=== For comparison: first random sample (200), your labels, % ===")
print((a1["true_sentiment"].value_counts(normalize=True) * 100).round(1))

m.to_csv("data/annotation/sentiment2_with_predictions.csv", index=False,
         encoding="utf-8-sig")