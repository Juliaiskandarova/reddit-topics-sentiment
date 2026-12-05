from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet("data/processed/posts_tech.parquet")
sia = SentimentIntensityAnalyzer()
df["vader"] = df["title"].map(lambda t: sia.polarity_scores(t)["compound"])
df["vader_label"] = pd.cut(df["vader"], [-1.01, -0.05, 0.05, 1.01],
                           labels=["negative", "neutral", "positive"]).astype(str)
df.to_parquet("data/processed/posts_sentiment.parquet", index=False)

skip = {"id", "subreddit", "created", "year", "title", "n_techs", "other",
        "labels", "vader", "vader_label"}
codes = [c for c in df.columns if c not in skip]

print("=== Share of titles by sentiment label, % ===")
print((df.groupby("subreddit")["vader_label"].value_counts(normalize=True)
       .unstack() * 100).round(1))

print("\n=== Mean VADER score by subreddit and year ===")
print(df.groupby(["subreddit", "year"])["vader"].mean().unstack().round(3))

print("\n=== Mean VADER score by technology (n >= 100) ===")
rows = []
for c in codes:
    for s, g in df[df[c]].groupby("subreddit"):
        if len(g) >= 100:
            rows.append((c, s, len(g), round(g["vader"].mean(), 3)))
print(pd.DataFrame(rows, columns=["tech", "subreddit", "n", "mean_vader"])
      .sort_values(["subreddit", "mean_vader"]).to_string(index=False))

df["quarter"] = df["created"].dt.tz_localize(None).dt.to_period("Q")
q = df.groupby(["subreddit", "quarter"])["vader"].mean().unstack(0)
fig, ax = plt.subplots(figsize=(10, 5))
for s in q.columns:
    ax.plot(q.index.to_timestamp(), q[s], label=s)
ax.axvline(pd.Timestamp("2022-11-30"), color="gray", linestyle=":")
ax.set_title("Mean VADER score of titles by quarter (dotted: ChatGPT release)")
ax.set_ylabel("mean compound score")
ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "10_vader_trend.png")
print("\nSaved", FIG / "10_vader_trend.png")