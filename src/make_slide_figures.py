from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path("reports/figures_ru")
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 16, "axes.grid": True, "grid.alpha": 0.3})
NAMES = {"datascience": "r/datascience", "learnprogramming": "r/learnprogramming"}
COL = {"datascience": "#2f5fd0", "learnprogramming": "#d9822b"}

df = pd.read_parquet("data/processed/posts_clean.parquet",
                     columns=["subreddit", "month", "year", "has_body"])

# активность по месяцам
m = df.groupby(["month", "subreddit"]).size().unstack(fill_value=0)
m.index = pd.to_datetime(m.index)
fig, ax = plt.subplots(figsize=(11, 5.5))
for s in m.columns:
    ax.plot(m.index, m[s], label=NAMES[s], color=COL[s], lw=2.5)
ax.set_xlabel("Месяц")
ax.set_ylabel("Число постов в месяц")
ax.set_title("Активность сообществ по месяцам")
ax.legend()
fig.tight_layout()
fig.savefig(OUT / "01_posts_per_month_ru.png", dpi=150)
plt.close(fig)

# доля постов с текстом
b = (df.groupby(["year", "subreddit"])["has_body"].mean() * 100).unstack()
fig, ax = plt.subplots(figsize=(9, 5.5))
b.plot.bar(ax=ax, rot=0, color=[COL[c] for c in b.columns])
ax.legend([NAMES[c] for c in b.columns])
ax.set_xlabel("Год")
ax.set_ylabel("Доля постов с текстом, %")
ax.set_title("Сохранность текста поста")
fig.tight_layout()
fig.savefig(OUT / "02_share_with_body_ru.png", dpi=150)
plt.close(fig)

# масштабирование
sc = pd.read_csv("reports/scaling_workers.csv")
fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
ax[0].plot(sc.workers, sc.seconds, "o-", lw=2.5, color="#2f5fd0")
ax[0].set_xlabel("Число процессов")
ax[0].set_ylabel("Время классификации, с")
ax[0].set_title("Время выполнения")
ax[1].plot(sc.workers, sc.speedup, "o-", lw=2.5, color="#2f5fd0", label="Измеренное")
ax[1].plot(sc.workers, sc.workers, "--", color="gray", label="Идеальное")
ax[1].set_xlabel("Число процессов")
ax[1].set_ylabel("Ускорение, раз")
ax[1].set_title("Ускорение")
ax[1].legend()
fig.tight_layout()
fig.savefig(OUT / "13_scaling_ru.png", dpi=150)
plt.close(fig)

# время этапов
t = pd.read_csv("reports/timings.csv")[["stage", "seconds"]]
t = pd.concat([t, pd.DataFrame([{"stage": "Трансформер (Colab, GPU T4)", "seconds": 255.0}])])
t = t.sort_values("seconds")
fig, ax = plt.subplots(figsize=(11, 6))
ax.barh(t["stage"], t["seconds"], color="#2f5fd0")
for y, v in enumerate(t["seconds"]):
    ax.text(v + 3, y, f"{v:.1f} с", va="center")
ax.set_xlabel("Время, с")
ax.set_title("Время выполнения этапов")
ax.set_xlim(0, t["seconds"].max() * 1.15)
fig.tight_layout()
fig.savefig(OUT / "15_timings_ru.png", dpi=150)
plt.close(fig)
print("saved to", OUT)