import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

cnt = Counter()
cats = Counter()

for path in sorted(Path("data/raw").glob("*.jsonl")):
    print("reading", path.name)
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            sub = p.get("subreddit")
            year = datetime.fromtimestamp(int(p["created_utc"]), tz=timezone.utc).year
            cat = p.get("removed_by_category")
            text_gone = (p.get("selftext") or "") in ("[removed]", "[deleted]")

            cnt[sub, year, "total"] += 1
            if cat:
                cnt[sub, year, "flagged"] += 1
                cats[sub, cat] += 1
            if text_gone:
                cnt[sub, year, "text_gone"] += 1
            if cat and not text_gone:
                cnt[sub, year, "flagged_text_ok"] += 1

table = pd.Series(cnt).unstack(level=2).fillna(0).astype(int)
print("\n=== Counts by subreddit and year ===")
print(table[["total", "flagged", "text_gone", "flagged_text_ok"]])

print("\n=== removed_by_category values ===")
for (sub, cat), n in sorted(cats.items()):
    print(f"{sub:18s} {cat:22s} {n:>8,}")