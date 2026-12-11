import os
import time
from multiprocessing import Pool

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# словарь из classify_tech.py, не запуская сам скрипт
_src = open("src/classify_tech.py", encoding="utf-8").read()
_ns = {}
exec("TECH = {" + _src.split("TECH = {", 1)[1].split("codes = list(TECH)", 1)[0], _ns)
TECH = _ns["TECH"]


def work(titles):
    s = pd.Series(titles)
    out = {}
    for code, (pi, ps) in TECH.items():
        m = s.str.contains(pi, case=False, regex=True)
        if ps:
            m = m | s.str.contains(ps, case=True, regex=True)
        out[code] = int(m.sum())
    return out


def total(parts):
    t = {}
    for p in parts:
        for k, v in p.items():
            t[k] = t.get(k, 0) + v
    return t


def run(workers, chunks, repeats=2):
    with Pool(workers) as pool:
        pool.map(work, chunks[:workers])          # прогрев: запуск процессов
        best, res = None, None
        for _ in range(repeats):
            t0 = time.perf_counter()
            res = total(pool.map(work, chunks))
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
    return best, res


if __name__ == "__main__":
    titles = pd.read_parquet("data/processed/posts_clean.parquet",
                             columns=["title"])["title"].tolist()
    cores = os.cpu_count()
    print(f"CPU cores: {cores}, titles: {len(titles):,}")
    size = 5000
    chunks = [titles[i:i + size] for i in range(0, len(titles), size)]

    # одинаковый объём, разное число процессов
    ws = sorted({w for w in [1, 2, 4, 8, cores] if w <= cores})
    rows, base, ref = [], None, None
    for w in ws:
        dt, res = run(w, chunks)
        if base is None:
            base, ref = dt, res
        assert res == ref, "результаты разных запусков не совпали"
        rows.append((w, round(dt, 1), round(base / dt, 2), round(base / dt / w, 2)))
        print(f"workers={w:2d}  time={dt:6.1f} s  speedup={base / dt:4.2f}  "
              f"efficiency={base / dt / w:4.2f}")
    sc = pd.DataFrame(rows, columns=["workers", "seconds", "speedup", "efficiency"])
    sc.to_csv("reports/scaling_workers.csv", index=False)

    # разный объём данных, 1 процесс и максимум процессов
    vol = []
    for frac in [0.25, 0.5, 1.0]:
        part = chunks[: max(1, int(len(chunks) * frac))]
        n = sum(len(c) for c in part)
        for w in sorted({1, ws[-1]}):
            dt, _ = run(w, part, repeats=1)
            vol.append((n, w, round(dt, 1)))
            print(f"titles={n:>7,}  workers={w:2d}  time={dt:6.1f} s")
    pd.DataFrame(vol, columns=["titles", "workers", "seconds"]).to_csv(
        "reports/scaling_volume.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    ax[0].plot(sc.workers, sc.seconds, "o-")
    ax[0].set_xlabel("processes")
    ax[0].set_ylabel("time, s")
    ax[0].set_title("Classification time vs processes")
    ax[1].plot(sc.workers, sc.speedup, "o-", label="measured")
    ax[1].plot(sc.workers, sc.workers, "--", label="ideal")
    ax[1].set_xlabel("processes")
    ax[1].set_ylabel("speedup")
    ax[1].set_title("Speedup")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("reports/figures/13_scaling.png")
    print("saved reports/figures/13_scaling.png")