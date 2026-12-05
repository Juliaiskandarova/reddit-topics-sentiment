import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

from sent_utils import LABELS, report

# cлова, которые в заголовках не выражают эмоцию 
NEUTRAL_WORDS = ["help", "best", "good", "like", "want", "please", "create",
                 "creating", "free", "better", "worth", "value", "recommend",
                 "number", "top", "no", "problem", "problems", "error",
                 "discord", "noob", "low"]

sia = SentimentIntensityAnalyzer()
for w in NEUTRAL_WORDS:
    sia.lexicon.pop(w, None)

df = pd.read_parquet("data/processed/posts_sentiment.parquet")
df["vader2"] = df["title"].map(lambda t: sia.polarity_scores(t)["compound"])
df["vader2_label"] = pd.cut(df["vader2"], [-1.01, -0.05, 0.05, 1.01],
                            labels=LABELS).astype(str)
df.to_parquet("data/processed/posts_sentiment.parquet", index=False)

print("=== Share of titles by label, VADER-2, % ===")
print((df.groupby("subreddit")["vader2_label"].value_counts(normalize=True)
       .unstack() * 100).round(1))

ann = pd.read_excel("data/annotation/labeling_sentiment.xlsx", dtype=str).fillna("")
ann["true_sentiment"] = ann["true_sentiment"].str.strip().str.lower()
m = ann.merge(df[["id", "vader2_label"]], on="id", how="left").dropna(
    subset=["vader2_label"])
print("\n=== VADER-2 vs your labels (the same 200 titles; list built from them, optimistic) ===")
report(m, "true_sentiment", "vader2_label")