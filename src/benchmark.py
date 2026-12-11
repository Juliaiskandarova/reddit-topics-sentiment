import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

STAGES = [
    ("Очистка данных", "src/clean_data.py"),
    ("Разведочный анализ", "src/eda.py"),
    ("Классификация по технологиям", "src/classify_tech.py"),
    ("Тренды по технологиям", "src/trends_tech.py"),
    ("Тональность VADER", "src/sentiment_vader.py"),
    ("Тональность VADER-2", "src/sentiment_vader2.py"),
    ("Слияние с трансформером", "src/merge_transformer.py"),
    ("Тренды тональности", "src/trends_sentiment.py"),
]


def mb(paths):
    return sum(p.stat().st_size for p in paths) / 1e6


print("OS:", platform.platform())
print("CPU cores:", os.cpu_count(), "| Python:", sys.version.split()[0])
print(f"raw JSONL: {mb(Path('data/raw').glob('*.jsonl')):.0f} MB")

rows = []
for name, script in STAGES:
    t0 = time.perf_counter()
    r = subprocess.run([sys.executable, script], capture_output=True, text=True)
    sec = time.perf_counter() - t0
    print(f"{name:34s} {sec:7.1f} s   {'ok' if r.returncode == 0 else 'ERROR'}")
    rows.append((name, script, round(sec, 1)))
    if r.returncode != 0:
        print(r.stderr[-1500:])
        break

pd.DataFrame(rows, columns=["stage", "script", "seconds"]).to_csv(
    "reports/timings.csv", index=False)
for f in ["posts_clean", "posts_tech", "posts_sentiment"]:
    p = Path(f"data/processed/{f}.parquet")
    if p.exists():
        print(f"{p.name}: {mb([p]):.0f} MB")