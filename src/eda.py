import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd


FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.grid": True, "grid.alpha": 0.3})

df = pd.read_parquet("data/processed/posts_clean.parquet")
subs = sorted(df["subreddit"].unique())


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name)
    plt.close(fig)


summary = df.groupby("subreddit").agg(
    posts=("id", "count"),
    with_body_pct=("has_body", lambda s: round(s.mean() * 100, 1)),
    removed_pct=("was_removed", lambda s: round(s.mean() * 100, 1)),
    median_title_words=("n_title_words", "median"),
    median_score=("score", "median"),
    median_comments=("num_comments", "median"),
)
print("=== Summary ===")
print(summary)
summary.to_csv(FIG.parent / "summary_table.csv")

# посты по месяцам
m = df.groupby(["month", "subreddit"]).size().unstack(fill_value=0)
m.index = pd.to_datetime(m.index)
fig, ax = plt.subplots(figsize=(11, 5))
m.plot(ax=ax)
ax.set_title("Posts per month")
ax.set_xlabel("")
ax.set_ylabel("posts")
save(fig, "01_posts_per_month.png")

# доля постов с текстом тела по годам
b = (df.groupby(["year", "subreddit"])["has_body"].mean() * 100).unstack()
fig, ax = plt.subplots(figsize=(8, 5))
b.plot.bar(ax=ax, rot=0)
ax.set_title("Share of posts with body text, %")
ax.set_xlabel("")
save(fig, "02_share_with_body.png")

# длина заголовка
fig, ax = plt.subplots(figsize=(9, 5))
for s in subs:
    ax.hist(df.loc[df.subreddit == s, "n_title_words"].clip(upper=40),
            bins=40, alpha=0.5, label=s, density=True)
ax.set_title("Title length (words, capped at 40)")
ax.legend()
save(fig, "03_title_length.png")


fig, ax = plt.subplots(figsize=(9, 5))
for s in subs:
    x = df.loc[df.subreddit == s, "score"].clip(lower=0)
    ax.hist(pd.Series(x).add(1).apply("log10"), bins=40, alpha=0.5,
            label=s, density=True)
ax.set_title("Post score")
ax.legend()
save(fig, "04_score_distribution.png")

# частые слова в заголовках
STOP = set("""the a an to of and in for is it i my on with how do can what this that
be are as at or from have has not but if you your me we should any get using use way
best need help want new does just anyone would like some there so am was were will
about into out up when which who why am im ive dont cant should been being their them
than then too very more most also only over after before again its other such own same
learn learning learned start starting started""".split())
tok = re.compile(r"[a-z][a-z0-9+#]*")
fig, axes = plt.subplots(1, len(subs), figsize=(12, 6))
for ax, s in zip(axes, subs):
    c = Counter()
    for t in df.loc[df.subreddit == s, "title"].str.lower():
        c.update(w for w in tok.findall(t) if len(w) > 1 and w not in STOP)
    words, counts = zip(*c.most_common(20))
    ax.barh(words[::-1], counts[::-1])
    ax.set_title(f"Top words in titles: {s}")
save(fig, "05_top_words.png")

# доля заголовков с ключевыми словами
KW = ["ai", "chatgpt", "python", "javascript", "sql", "rust", "react",
      "llm", "gpt", "copilot", "claude", "gemini"]
d = df.copy()
d["quarter"] = d["created"].dt.tz_localize(None).dt.to_period("Q")
fig, axes = plt.subplots(1, len(subs), figsize=(14, 6), sharey=True)
table = {}
for ax, s in zip(axes, subs):
    g = d[d.subreddit == s]
    for i, kw in enumerate(KW):
        mask = g["title"].str.contains(rf"\b{re.escape(kw)}\b", case=False, regex=True)
        share = mask.groupby(g["quarter"]).mean() * 100
        share.index = share.index.to_timestamp()      # кварталы -> даты
        ax.plot(share.index, share.values, label=kw,
                color=plt.cm.tab20(i), linestyle="-" if i < 6 else "--")
        table[(s, kw)] = mask.groupby(g["year"]).mean() * 100
    ax.set_title(s)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[0].set_ylabel("share of titles, %")
fig.suptitle("Share of titles mentioning a keyword, by quarter")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False)
fig.tight_layout(rect=[0, 0.1, 1, 0.95])
fig.savefig(FIG / "06_keyword_trends.png")
plt.close(fig)

print("\n=== Keyword share of titles by year, % ===")
print(pd.DataFrame(table).round(2).T)
print("\nFigures saved to", FIG)