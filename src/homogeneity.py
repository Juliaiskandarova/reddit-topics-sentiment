import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, chisquare

df = pd.read_parquet("data/processed/posts_clean.parquet",
                     columns=["id", "subreddit", "year", "month", "has_body",
                              "was_removed", "link_flair_text"])


def cramers_v(ct, chi2):
    return float(np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))))


def test(ct, title):
    chi2, p, dof, _ = chi2_contingency(ct)
    print(f"{title}: chi2={chi2:,.1f} df={dof} p={p:.3g} Cramer's V={cramers_v(ct, chi2):.3f}")


print("=== 1. Completeness ===")
m = df.groupby(["subreddit", "month"]).size().groupby("subreddit")
print(pd.DataFrame({"months_with_posts (of 48)": m.size(), "min_per_month": m.min(),
                    "median_per_month": m.median(), "max_per_month": m.max()}))
print((df.groupby("subreddit")[["has_body", "was_removed"]].mean() * 100).round(1)
      .rename(columns={"has_body": "has_body_%", "was_removed": "removed_%"}))
print("posts with flair, %:",
      (df.groupby("subreddit")["link_flair_text"].apply(lambda s: s.notna().mean()) * 100).round(1).to_dict())

print("\n=== 2. Homogeneity (chi-square test of independence) ===")
test(pd.crosstab(df["subreddit"], df["year"]), "Year distribution differs between communities")
for s, g in df.groupby("subreddit"):
    test(pd.crosstab(g["year"], g["has_body"]), f"{s}: share of posts with text differs across years")
    test(pd.crosstab(g["year"], g["was_removed"]), f"{s}: share of removed posts differs across years")

print("\n=== 3. Representativeness of manually labeled samples "
      "(year distribution vs population, chi-square goodness of fit) ===")
samples = {
    "tech dev (249)": pd.read_csv("data/annotation/labeling_sample.csv",
                                  encoding="utf-8-sig", dtype=str)["id"],
    "tech test 1 (100)": pd.read_excel("data/annotation/labeling_test.xlsx", dtype=str)["id"],
    "tech test 2 (100)": pd.read_excel("data/annotation/labeling_test2.xlsx", dtype=str)["id"],
    "sentiment random (200)": pd.read_excel("data/annotation/labeling_sentiment.xlsx",
                                            dtype=str)["id"],
}
years = sorted(df["year"].unique())
for name, ids in samples.items():
    sm = df[df["id"].isin(set(ids))]
    for s, g in sm.groupby("subreddit"):
        pop = df[df.subreddit == s]["year"].value_counts(normalize=True).reindex(years)
        obs = g["year"].value_counts().reindex(years, fill_value=0)
        chi2, p = chisquare(obs, pop * len(g))
        print(f"{name:24s} {s:17s} n={len(g):3d} chi2={chi2:5.2f} p={p:.2f}")
print("p > 0.05: no evidence that the sample's year structure differs from the population")