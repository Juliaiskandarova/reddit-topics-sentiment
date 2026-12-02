import pandas as pd

p = "data/annotation/labeling_test.xlsx"
a = pd.read_excel(p, dtype=str).fillna("")


fix = {
    "Best books/ways to learn algorithms": "algo",
    "Starting GitHub": "devops",
    "Unity or Godot": "gamedev",
    "Python reference playlist": "python",
    "PDF tables to excel tables": "data_bi",
    "create a web page but transfer": "web",
    "undersampling vs oversampling": "ml",
    "ROI on Data Science": "other",
    "trying to make an Android app": "python;java;mobile",
    "best library to work with an image in pygame": "python;gamedev",
    "career change into the AI/ML field": "ai_llm;ml",
    "create method for object creation": "other",
    "no options available in an app": "other",
    "find whether each element in a list": "other",
    "How to filter 1 lakh url data": "other",
}

log = []
for key, val in fix.items():
    m = a["title"].str.contains(key, regex=False)
    print(f"{key!r}: found {m.sum()}")
    for i in a.index[m]:
        log.append((a.at[i, "title"], a.at[i, "true_labels"], val))
        a.at[i, "true_labels"] = val

pd.DataFrame(log, columns=["title", "old", "new"]).to_csv(
    "data/annotation/label_review_log.csv", index=False, encoding="utf-8-sig")
a.to_excel(p, index=False)
print("changed:", len(log))