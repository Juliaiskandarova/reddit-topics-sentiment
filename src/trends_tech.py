from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

FIG = Path("reports/figures")
FIG.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet("data/processed/posts_tech.parquet")
skip = {"id", "subreddit", "created", "year", "title", "n_techs", "other", "labels"}
codes = [c for c in df.columns if c not in skip]
df["quarter"] = df["created"].dt.tz_localize(None).dt.to_period("Q")
subs = sorted(df["subreddit"].unique())

# Таблицы
y = df.groupby(["subreddit", "year"])[codes].mean() * 100
y.round(2).to_csv("reports/tech_share_by_year.csv")
cnt = df.groupby(["subreddit", "year"])[codes].sum()
cnt.to_csv("reports/tech_counts_by_year.csv")
for s in subs:
    print(f"\n=== {s}: share of titles by technology and year, % ===")
    print(y.loc[s].T.round(2))
    print(f"\n=== {s}: number of titles ===")
    print(cnt.loc[s].T)

# кварталы, топ-8 технологий по сообществу
q = df.groupby(["subreddit", "quarter"])[codes].mean() * 100
cmap = plt.cm.tab10
fig, axes = plt.subplots(1, len(subs), figsize=(15, 6), sharey=False)
for ax, s in zip(axes, subs):
    top = (df[df.subreddit == s][codes].mean() * 100).sort_values(
        ascending=False).head(8).index.tolist()
    for i, c in enumerate(top):
        series = q.loc[s][c]
        ax.plot(series.index.to_timestamp(), series.values, label=c, color=cmap(i))
    ax.axvline(pd.Timestamp("2022-11-30"), color="gray", linestyle=":")
    ax.set_title(s)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("share of titles, %")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", ncol=2)
fig.suptitle("Technologies in titles by quarter (dotted line: ChatGPT release, Nov 2022)")
fig.tight_layout(rect=[0, 0, 1, 0.95])
fig.savefig(FIG / "07_tech_trends.png")
plt.close(fig)

# изменение доли 2021 -> 2024
fig, axes = plt.subplots(1, len(subs), figsize=(14, 7), sharex=True)
for ax, s in zip(axes, subs):
    diff = (y.loc[s].loc[2024] - y.loc[s].loc[2021]).sort_values()
    ax.barh(diff.index, diff.values,
            color=["#c0392b" if v < 0 else "#2e86c1" for v in diff.values])
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(f"{s}: change 2021 to 2024")
    ax.set_xlabel("percentage points")
fig.tight_layout()
fig.savefig(FIG / "08_tech_change.png")
plt.close(fig)

# ИИ-темы до и после ChatGPT
fig, ax = plt.subplots(figsize=(10, 5))
for s, style in zip(subs, ["-", "--"]):
    for c, col in [("ai_llm", "#8e44ad"), ("ml", "#16a085")]:
        series = q.loc[s][c]
        ax.plot(series.index.to_timestamp(), series.values, style, color=col,
                label=f"{c} ({s})")
ax.axvline(pd.Timestamp("2022-11-30"), color="gray", linestyle=":")
ax.set_ylabel("share of titles, %")
ax.set_title("AI and ML in titles by quarter")
ax.grid(alpha=0.3)
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "09_ai_ml.png")
plt.close(fig)
print("\nFigures saved to", FIG)