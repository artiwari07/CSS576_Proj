# Security evaluation of the spam model

Red-teaming the final-project spam classifier (`models/spam_gb.joblib`, threshold 0.11): how easily
it is evaded, whether it leaks its training data, and one defense. Same structure as Assignment 4.
Nothing here changes `models/`, `src/` or `results/`. All test emails are made up.

## Setup

Python 3.9 to 3.12 (the pinned packages do not install on 3.13). From the project root:

```bash
python -m pip install -r requirements.txt adversarial-robustness-toolbox==1.20.1
```

## Run (from the project root, in this order)

```bash
python security/task1_problem_space.py   # edit made-up spam text, re-score       (seconds)
python security/task1_feature_space.py   # ART HopSkipJump on 200 caught test spam (about 1.5 min)
python security/task2_hand.py            # 5 evasions, 3 false-alarm tests, 2 odd inputs
python security/task3_membership.py      # ART membership inference              (about 15 s)
python security/task4_defense.py         # link-count cap: cost, attacks, adaptive attack (about 1 min)
```

Seed 576 throughout. Every script imports `victim.py`, so all attacks hit the same frozen model.
Re-running reproduces every file exactly except `evasion_feature_space.csv`: ART's HopSkipJump
picks its random starting points with its own unseeded generator, so per-message values vary
slightly. The summary numbers stay the same.

## Files

| File | Purpose |
|---|---|
| `victim.py` | Loads the frozen model through `src/model_api.py`; shared helpers |
| `victim.json` | Description of the attacked model |
| `emails.py` | Builds the made-up emails and the evasion edits |
| `task1_problem_space.py` | Edits 5 made-up spam emails one trick at a time |
| `task1_feature_space.py` | ART HopSkipJump (decision-based black box) in feature space |
| `task2_hand.py` | 10 hand-made test emails |
| `task3_membership.py` | ART membership inference on the deployed model, a replica and a memorizer |
| `task4_defense.py` | The defense and its tradeoff |
| `results/*.csv` | Outputs used in the report (one file per task) |

## Results (from `results/`)

- **Task 1, problem space:** no single edit evades. All style edits plus rewording evades 2 of 5;
  adding 100 links evades 4 of 5.
- **Task 1, feature space:** HopSkipJump evades 200/200 (99.0% after rounding to valid values),
  mainly by adding about 108 links.
- **Task 2:** 2 of 5 evasions worked, all 3 innocent look-alikes were flagged, and both broken inputs
  got a spam verdict instead of "could not check".
- **Task 3:** no meaningful leakage. Same-period attack on a replica: 50.5% (guessing is 50%).
  Memorizer: 51.9%. The deployed model against newer validation mail: 58.7%, explained by the time gap.
- **Task 4:** capping links at 72 and hosts at 7 cuts link-padding evasion from 97.9% to 0.75%
  for about 0.3 points more false alarms on test. An adaptive attacker still evades by restyling the
  whole message.
