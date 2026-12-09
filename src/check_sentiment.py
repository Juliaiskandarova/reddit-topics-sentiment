import re

import pandas as pd

df = pd.read_parquet("data/processed/posts_sentiment.parquet")
df["neg"] = df["bert_label"] == "negative"
df["pos"] = df["bert_label"] == "positive"

PROBLEM = re.compile(r"\b(?:errors?|bugs?|buggy|problems?|issues?|fail\w*|crash\w*|"
                     r"exceptions?|not working|doesn'?t work|won'?t work|broken)\b", re.I)
df["tech_problem"] = df["title"].str.contains(PROBLEM)

print("=== Titles with technical-problem words (error, bug, problem, issue, fail...), % ===")
print((df.groupby("subreddit")["tech_problem"].mean() * 100).round(1))
print("\n=== Share of NEGATIVE titles that contain such words, % ===")
print((df[df.neg].groupby("subreddit")["tech_problem"].mean() * 100).round(1))
print("\n=== Negative share: all titles vs titles without such words, % ===")
print(pd.DataFrame({"all": df.groupby("subreddit")["neg"].mean() * 100,
                    "without_words": df[~df.tech_problem].groupby("subreddit")["neg"].mean() * 100}).round(2))

codes = ["python", "js_ts", "java", "c_cpp", "csharp", "rust", "go", "r", "sql_db",
         "web", "mobile", "gamedev", "ml", "data_bi", "ai_llm", "devops", "algo", "other_lang"]
rows = []
for s, g in df.groupby("subreddit"):
    for c in codes:
        t = g[g[c]]
        w = t[~t.tech_problem]
        if len(t) >= 200 and len(w) >= 150:
            rows.append((s, c, len(t), round(t.neg.mean() * 100, 2),
                         len(w), round(w.neg.mean() * 100, 2)))
print("\n=== Negative share by technology: all vs without problem words ===")
print(pd.DataFrame(rows, columns=["subreddit", "tech", "n", "neg_all_%", "n_wo",
                                  "neg_wo_%"]).sort_values(["subreddit", "neg_wo_%"]).to_string(index=False))

y_all = df.groupby(["subreddit", "year"])["pos"].mean() * 100
y_wo = df[~df.ai_llm].groupby(["subreddit", "year"])["pos"].mean() * 100
print("\n=== Positive share by year: all titles vs titles WITHOUT ai_llm, % ===")
print(pd.DataFrame({"all": y_all, "without_ai_llm": y_wo}).round(2).unstack(0))


def show(mask, n, title):
    print(f"\n=== {title} ===")
    for t in df[mask]["title"].sample(n, random_state=1):
        print("  -", t[:110])


lp = df.subreddit == "learnprogramming"
show(lp & df.c_cpp & df.neg, 12, "Random NEGATIVE titles: learnprogramming + c_cpp")
show(lp & df.ml & df.neg, 12, "Random NEGATIVE titles: learnprogramming + ml")
show(df.ai_llm & df.pos, 12, "Random POSITIVE titles with ai_llm")