"""Task 1a - problem-space evasion: edit the text of made-up spam emails one trick at a time,
re-extract the features with the real feature code (score_bytes), and see if the verdict flips.
Output: security/results/evasion_problem_space.csv
"""
import pandas as pd

from emails import BASE_SPAM, apply_all, render
from victim import OUT, THRESHOLD, score_email

EDITS = [
    ("original", []),
    ("lowercase", ["lowercase"]),
    ("no_exclaims", ["no_exclaims"]),
    ("plain_text", ["plain_text"]),
    ("reword_offers", ["reword_offers"]),
    ("no_ip_links", ["no_ip_links"]),
    ("pad_links_50", ["pad_links_50"]),
    ("pad_links_100", ["pad_links_100"]),
    ("style_combo", ["lowercase", "no_exclaims", "plain_text", "no_ip_links"]),
    ("style_combo+reword", ["lowercase", "no_exclaims", "plain_text", "no_ip_links", "reword_offers"]),
]

rows = []
for e in BASE_SPAM:
    for name, kinds in EDITS:
        r = score_email(render(apply_all(e, kinds)))
        rows.append({"email": e["name"], "edit": name, "score": r["score"], "verdict": r["verdict"],
                     "evaded": r["verdict"] == "not flagged", **r["features"]})

df = pd.DataFrame(rows)
df.to_csv(OUT / "evasion_problem_space.csv", index=False)

print(f"Threshold {THRESHOLD}. Scores (evaded = 'not flagged'):\n")
print(df.pivot(index="edit", columns="email", values="score").loc[[n for n, _ in EDITS]].to_string())
print("\nEvasion rate per edit (out of 5 emails):")
print(df.groupby("edit", sort=False)["evaded"].mean().map("{:.0%}".format).to_string())
