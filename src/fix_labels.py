import pandas as pd

p = "data/annotation/labeling_sample.csv"
a = pd.read_csv(p, encoding="utf-8-sig", dtype=str).fillna("")

fix = {
    "pass prams from studentcourses": "js_ts;web",
    "setup PyTorch 1.4": "ml;python",
    "To be a machine learning engineer": "ml",
    "Completed Full stack bootcamp": "web",
    "Free Symbols & Icons for desktop apps": "other",
    "Using OOP Instead of Conditional Statements": "other",
    "If else statement - Groovy": "other_lang",
}
for key, val in fix.items():
    m = a["title"].str.contains(key, regex=False)
    print(f"{key!r}: found {m.sum()}")
    a.loc[m, "true_labels"] = val

a.to_csv(p, index=False, encoding="utf-8-sig")