import re
from collections import Counter

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

df = pd.read_parquet("data/processed/posts_sentiment.parquet", columns=["title"])
lex = SentimentIntensityAnalyzer().lexicon
tok = re.compile(r"[a-z']+")

pos, neg = Counter(), Counter()
for t in df["title"].str.lower():
    for w in set(tok.findall(t)):
        v = lex.get(w)
        if v is None:
            continue
        (pos if v > 0 else neg)[w] += 1

n = len(df)
print("=== Most frequent POSITIVE words from the VADER lexicon (% of titles) ===")
for w, c in pos.most_common(15):
    print(f"  {w:12s} {c / n * 100:5.2f}%   valence {lex[w]}")
print("\n=== Most frequent NEGATIVE words from the VADER lexicon (% of titles) ===")
for w, c in neg.most_common(15):
    print(f"  {w:12s} {c / n * 100:5.2f}%   valence {lex[w]}")