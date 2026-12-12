"""What the frozen model would do to an inbox. Uses the test predictions only as
estimates of the false-alarm and recall rates. The real rates for your inbox are unknown.
Reads data/processed/test_predictions.csv
"""
import pandas as pd

p = pd.read_csv("data/processed/test_predictions.csv")
ham = p[p["label"] == "ham"]
spam = p[p["label"] == "spam"]
fpr = (ham["pred"] == "spam").mean()
recall = (spam["pred"] == "spam").mean()
print(f"test rates: ham flagged {fpr:.3f}, spam recall {recall:.3f}\n")

print("per source, ham flagged as spam:")
for src in sorted(ham["source"].unique()):
    s = ham[ham["source"] == src]
    print(f"   {src:14} {(s['pred'] == 'spam').mean():.3f}  (n={len(s)})")

N = 100
print(f"\nassuming {N} messages a day:")
print(f"{'spam share':>10} {'flags/day':>10} {'real spam caught':>17} {'false alarms/day':>17} {'flags that are spam':>20}")
for share in (0.05, 0.20, 0.50):
    false = N * (1 - share) * fpr
    caught = N * share * recall
    flags = false + caught
    print(f"{share:>10.0%} {flags:>10.1f} {caught:>17.1f} {false:>17.1f} {caught / flags:>20.1%}")
