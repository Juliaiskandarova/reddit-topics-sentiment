import pandas as pd

LABELS = ["negative", "neutral", "positive"]

ann = pd.read_excel("data/annotation/labeling_sentiment.xlsx", dtype=str).fillna("")
ann["true_sentiment"] = ann["true_sentiment"].str.strip().str.lower()

bad = ann[~ann["true_sentiment"].isin(LABELS)]
if len(bad):
    print(f"Строк с пустой или неверной меткой: {len(bad)}")
    print(bad[["id", "title", "true_sentiment"]].head(10).to_string())
    raise SystemExit("Исправьте метки (допустимо: negative / neutral / positive).")

pred = pd.read_parquet("data/processed/posts_sentiment.parquet",
                       columns=["id", "vader", "vader_label"])
m = ann.merge(pred, on="id", how="left")
if m["vader"].isna().any():
    print("WARNING: потеряно строк:", m["vader"].isna().sum())
    m = m.dropna(subset=["vader"])

print("Rows evaluated:", len(m))
print("\n=== Your label distribution ===")
print(m["true_sentiment"].value_counts())

print("\n=== Confusion matrix (rows = yours, columns = VADER) ===")
print(pd.crosstab(m["true_sentiment"], m["vader_label"]).reindex(
    index=LABELS, columns=LABELS, fill_value=0))

print(f"\nAccuracy: {(m['true_sentiment'] == m['vader_label']).mean():.2f}")
f1s = []
for c in LABELS:
    tp = ((m.true_sentiment == c) & (m.vader_label == c)).sum()
    fp = ((m.true_sentiment != c) & (m.vader_label == c)).sum()
    fn = ((m.true_sentiment == c) & (m.vader_label != c)).sum()
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * p * r / (p + r) if tp else float("nan")
    f1s.append(f1)
    print(f"{c:9s} precision={p:.2f} recall={r:.2f} f1={f1:.2f}")
print(f"Macro F1: {pd.Series(f1s).mean():.2f}")

print("\n=== Accuracy by subreddit ===")
print(m.groupby("subreddit").apply(
    lambda g: (g.true_sentiment == g.vader_label).mean()).round(2))

print("\n=== Reference only: accuracy with other neutral thresholds ===")
for th in [0.05, 0.2, 0.35, 0.5]:
    lab = pd.cut(m["vader"], [-1.01, -th, th, 1.01], labels=LABELS).astype(str)
    print(f"  threshold +-{th}: {(lab == m['true_sentiment']).mean():.2f}")

m[m.true_sentiment != m.vader_label][["title", "true_sentiment", "vader_label", "vader"]] \
    .to_csv("data/annotation/errors_sentiment.csv", index=False, encoding="utf-8-sig")