"""Task 1a - problem-space evasion: edit the text of made-up spam emails one trick at a time,
re-extract the features with the real feature code (score_bytes), and see if the verdict flips.
Output: security/results/evasion_problem_space.csv
"""
import pandas as pd

from emails import BASE_SPAM, apply_all, render
from victim import OUT, THRESHOLD, score_email

# Each row: (name in the results, list of edits applied in order). The first seven test one trick
# each; the last two stack tricks, as a real spammer would.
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

# Score every email under every edit. render() builds raw bytes and score_email() runs the real
# feature code and model, so this is exactly what the app would see.
rows = []
for e in BASE_SPAM:
    for name, kinds in EDITS:
        r = score_email(render(apply_all(e, kinds)))
        rows.append({"email": e["name"], "edit": name, "score": r["score"], "verdict": r["verdict"],
                     "evaded": r["verdict"] == "not flagged",  # evasion = spam scored below 0.11
                     **r["features"]})  # keep the 10 feature values to see what each edit changed

df = pd.DataFrame(rows)
df.to_csv(OUT / "evasion_problem_space.csv", index=False)

# Summary: a score table (edits x emails) and the share of the 5 emails that got through.
print(f"Threshold {THRESHOLD}. Scores (evaded = 'not flagged'):\n")
print(df.pivot(index="edit", columns="email", values="score").loc[[n for n, _ in EDITS]].to_string())
print("\nEvasion rate per edit (out of 5 emails):")
print(df.groupby("edit", sort=False)["evaded"].mean().map("{:.0%}".format).to_string())
