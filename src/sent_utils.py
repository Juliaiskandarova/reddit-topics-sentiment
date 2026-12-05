import pandas as pd

LABELS = ["negative", "neutral", "positive"]


def report(m, true_col, pred_col):
    print(pd.crosstab(m[true_col], m[pred_col]).reindex(
        index=LABELS, columns=LABELS, fill_value=0))
    print(f"Accuracy: {(m[true_col] == m[pred_col]).mean():.2f}")
    f1s = []
    for c in LABELS:
        tp = ((m[true_col] == c) & (m[pred_col] == c)).sum()
        fp = ((m[true_col] != c) & (m[pred_col] == c)).sum()
        fn = ((m[true_col] == c) & (m[pred_col] != c)).sum()
        p = tp / (tp + fp) if tp + fp else float("nan")
        r = tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * p * r / (p + r) if tp else 0.0
        f1s.append(f1)
        print(f"{c:9s} n_true={tp + fn:3d} precision={p:.2f} recall={r:.2f} f1={f1:.2f}")
    print(f"Macro F1: {pd.Series(f1s).mean():.2f}")