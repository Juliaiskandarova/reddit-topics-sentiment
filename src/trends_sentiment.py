from math import erfc, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

CODES = ["python", "js_ts", "java", "c_cpp", "csharp", "rust", "go", "r", "sql_db",
         "web", "mobile", "gamedev", "ml", "data_bi", "ai_llm", "devops", "algo",
         "other_lang"]
MIN_N = 200
CHATGPT = pd.Timestamp("2022-12-01", tz="UTC")


def wilson(k, n, z=1.96):
    k, n = np.asarray(k, float), np.asarray(n, float)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def ztest(k1, n1, k2, n2):
    p = (k1 + k2) / (n1 + n2)
    se = sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = (k2 / n2 - k1 / n1) / se
    return erfc(abs(z) / sqrt(2))


df = pd.read_parquet("data/processed/posts_sentiment.parquet")
df["neg"] = df["bert_label"] == "negative"
df["pos"] = df["bert_label"] == "positive"
df["quarter"] = df["created"].dt.tz_localize(None).dt.to_period("Q")
subs = sorted(df["subreddit"].unique())

# тренды по кварталам
q = df.groupby(["subreddit", "quarter"]).agg(n=("id", "count"), neg=("neg", "sum"),
                                             pos=("pos", "sum")).reset_index()
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for ax, col, title in zip(axes, ["neg", "pos"], ["negative", "positive"]):
    for s in subs:
        g = q[q.subreddit == s]
        x = g["quarter"].dt.to_timestamp()
        lo, hi = wilson(g[col], g["n"])
        ax.plot(x, g[col] / g["n"] * 100, label=s)
        ax.fill_between(x, lo * 100, hi * 100, alpha=0.2)
    ax.axvline(pd.Timestamp("2022-11-30"), color="gray", linestyle=":")
    ax.set_title(f"Share of {title} titles (transformer), % with 95% CI")
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.3)
    ax.legend()
fig.tight_layout()
fig.savefig(FIG / "11_sentiment_trend.png")
plt.close(fig)

# до и после ChatGPT
print("=== Before vs after Dec 2022: share of titles, % ===")
rows = []
for s in subs:
    g = df[df.subreddit == s]
    b, a = g[g.created < CHATGPT], g[g.created >= CHATGPT]
    for col in ["neg", "pos"]:
        k1, n1, k2, n2 = b[col].sum(), len(b), a[col].sum(), len(a)
        rows.append((s, col, round(k1 / n1 * 100, 2), round(k2 / n2 * 100, 2),
                     round((k2 / n2 - k1 / n1) * 100, 2), f"{ztest(k1, n1, k2, n2):.3g}"))
print(pd.DataFrame(rows, columns=["subreddit", "label", "before_%", "after_%",
                                  "diff_pp", "p_value"]).to_string(index=False))
print("(p-value: two-proportion z-test; with ~100k titles even tiny differences are "
      "'significant', so look at diff_pp, not only p)")

# по технологиям
rows = []
for s in subs:
    g = df[df.subreddit == s]
    for c in CODES:
        t = g[g[c]]
        if len(t) >= MIN_N:
            lo, hi = wilson(t["neg"].sum(), len(t))
            rows.append((c, s, len(t), t["neg"].mean() * 100, lo * 100, hi * 100,
                         t["pos"].mean() * 100))
tech = pd.DataFrame(rows, columns=["tech", "subreddit", "n", "neg_%", "neg_lo",
                                   "neg_hi", "pos_%"]).round(2)
print(f"\n=== Share of negative / positive titles by technology (n >= {MIN_N}) ===")
print(tech.sort_values(["subreddit", "neg_%"]).to_string(index=False))
tech.to_csv("reports/sentiment_by_tech.csv", index=False)

fig, axes = plt.subplots(1, len(subs), figsize=(14, 7), sharex=True)
for ax, s in zip(axes, subs):
    t = tech[tech.subreddit == s].sort_values("neg_%")
    ax.barh(t["tech"], t["neg_%"],
            xerr=[t["neg_%"] - t["neg_lo"], t["neg_hi"] - t["neg_%"]], capsize=3)
    ax.set_title(f"{s}: share of negative titles, %")
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(FIG / "12_negative_by_tech.png")
plt.close(fig)


y = df.groupby(["subreddit", "year"])[["neg", "pos"]].mean().mul(100).round(2)
print("\n=== Share of negative / positive titles by year, % ===")
print(y.unstack(0))
y.to_csv("reports/sentiment_by_year.csv")
print("\nFigures saved to", FIG)