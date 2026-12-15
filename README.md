# Spam Checker

Checks your recent Gmail messages for spam, on your own computer. It only reads: nothing is moved, deleted, or marked as read.

**Team:** Kanishka Joshi, Arni Tiwari and Ketsia
**Who did what:** Arni did data collection, cleaning, preprocessing, model training, testing, and this README. Kanishka evaluated the security of the model. Ketsia built the IMAP application.

## Run the app

You need Python 3.9 to 3.12. In a terminal, from the project root:

```bash
./run.sh
```

The first run installs the packages, which takes a few minutes. The app then opens in your browser (if it does not, open http://localhost:8501). Press Ctrl+C in the terminal to stop it.

Tested on macOS. On Windows:

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r src\app\requirements.txt
.venv\Scripts\python -m streamlit run src\app\main.py
```

### Set up an app password (to check your own Gmail)

The app asks for an **app password, not your Gmail password**. It is a 16-letter code that Google makes for one app ([Google's explanation](https://support.google.com/accounts/answer/185833)).

1. Turn on [2-Step Verification](https://myaccount.google.com/signinoptions/two-step-verification).
2. Open [App passwords](https://myaccount.google.com/apppasswords), name it "Spam Checker", and copy the code.
3. In the app, open **My Gmail**, enter your address and the code, and press **Check mail**.
4. To check another folder or label (All Mail, Spam, your own labels), only unread mail, a time period, or more messages (up to 200), change them above the results and press **Check again**. **Sign out** makes the app forget your password.
5. When you are done, delete the app password on the same Google page.

Some school and work accounts do not allow app passwords; use a personal Gmail account. Other mail providers are not supported.

### Try it without signing in

Open **Demo** to run 3 made-up emails, or **Upload mail files** to check saved mail. The newest 200 emails are checked, from files of up to 200 MB each:

- One email (`.eml`): in Gmail, open it, then ⋮ > Download message.
- Many emails (`.mbox`): export with [Google Takeout](https://takeout.google.com) (select only Mail, then unzip), or in Apple Mail use Mailbox > Export Mailbox and pick the file named `mbox` inside the exported folder.

### Reading the results

- The **strictness slider** changes what gets flagged, not the scores:

  | Setting | Flags scores of | Legitimate test mail flagged | Test spam caught |
  |---|---|---|---|
  | Relaxed | 0.90 and up | 0.8% | 92.5% |
  | Balanced | 0.50 and up | 6.0% | 97.7% |
  | Default | 0.11 and up | 22.8% | 99.0% |
  | Strictest | 0.07 and up | 37.8% | 99.8% |

  The default leans towards catching spam, because we judged spam getting through to be worse than a false alarm.
- A flag is a suggestion. Open a message to see the signs that made it look like spam. They are clues, not proof.
- **This is spam / This is not spam** replaces the verdict for that message only, and the app remembers it. **Undo** removes it. It does not change the model or your mailbox. **Download CSV** saves the list, including your reviews.
- **Could not check** means the app gave no verdict. Look at that message yourself.
- Spam can be written to get past the model, so **Not flagged** does not mean safe.

### Your data

- An app password gives access to your whole mailbox. The app uses it only to read, and only sends it to Gmail over a verified encrypted connection. It is kept in memory and never written to disk.
- Mail is scored on your computer and is not sent anywhere.
- `data/corrections.db` keeps a log of decisions and your corrections: scores, verdicts, the model's input numbers, and a hash of each message. No subjects, senders, or text.

### The app's code

All of it is in `src/app/`. It scores mail through `src/model_api.py`. `src/app.py` and `src/app_core.py` are an earlier prototype: don't run them. To run the tests: `.venv/bin/python -m unittest discover src/app/tests`

## What is in this bundle

- `models/spam_gb.joblib`: the trained gradient boosting model
- `models/spam_gb_meta.json`: model metadata (feature list, threshold, version, scikit-learn version)
- `models/ham_reference.json`: medians and 95th percentiles of legitimate training mail, used only by the app's explanations and warnings
- `src/model_api.py`: the scoring interface. Use it to score every message.
- `src/features.py`: feature extraction, called by `model_api.py`
- `requirements.txt`: exact package versions for the model
- `src/app/`: the spam check app, and `run.sh` to start it
- `SHA256SUMS.txt`: checksums for every file

The training data (`data/`) is not included. It contains raw email.

## Model setup (once)

These steps check the model bundle. To only run the app, use `./run.sh` above.

1. Put the bundle at the project root, so that `models/` and `src/` sit side by side.
2. Check the files:
   ```bash
   shasum -a 256 -c SHA256SUMS.txt
   ```
   Every line must say `OK`. If any file fails, don't use the bundle. Ask for a new copy.
3. Create an environment with the pinned versions:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   The model was built with Python 3.9.5 and scikit-learn 1.6.1. If `load_model()` complains about the scikit-learn version, install the version in `requirements.txt` and try again.
4. Check that the model loads:
   ```bash
   python -c "import sys; sys.path.insert(0,'src'); from model_api import load_model, score_bytes; m=load_model(); print(m.version, m.threshold, score_bytes(b'Subject: test\n\nhello', m)['status'])"
   ```
   Expected output: `gb-56b92e1f 0.11 scored`

Run every command from the project root. The model paths are relative to that folder.

## Integration bundle (for building the app)
File	                                            Why
models/spam_gb.joblib	                       the trained model
models/spam_gb_meta.json	        version, threshold, feature list, scikit-learn version
models/ham_reference.json	                percentiles for the "unusual" note
src/model_api.py	                the only scoring entry point the app should call
src/features.py	                      feature extraction used by model_api.py
requirements.txt	                         exact package versions
README.md	                             the integration guide we wrote
SHA256SUMS.txt	                           checksums for all of the above

## Results bundle (for security evaluation)
File		                                            Why
results/factsheet.txt	           every reported number, with hashes
data/processed/test_result.json	              final test metrics, scored once
data/processed/frozen_threshold.json	     threshold and the rule that chose it
data/processed/threshold_table.csv	    full validation sweep, so the tradeoff is visible
data/processed/tuning_log.csv	        the 16 configurations and their validation scores
data/processed/feature_analysis.csv	          per-feature statistics from training
data/processed/feature_cards/ (once written)	attacker cost and failure modes per feature

## Using the model in the app

### Input

The model takes **one complete email as raw bytes**, exactly as IMAP returns it: headers, a blank line, and the body, with any MIME parts intact.

- Pass `bytes`, not `str`.
- Don't strip headers, decode, or parse the message first.
- Line endings don't matter. `score_bytes` converts CRLF to LF itself.
- Don't add or remove anything, such as mbox "From " lines.

Fetch the bytes without marking the message as read:

```python
typ, data = M.fetch(num, "(BODY.PEEK[])")
raw = data[0][1]
```

### Calling the model

```python
from model_api import load_model, score_bytes

model = load_model()                 # once, when the app starts
result = score_bytes(raw, model)     # once per message
```

### Output

`score_bytes` returns a dictionary in one of two shapes.

Scored message:

```python
{
    "status": "scored",
    "score": 0.8731,                  # spam score, 0 to 1, uncalibrated
    "verdict": "suspected spam",      # or "not flagged"
    "features": {...},                # the 10 model inputs, for display
    "unusual": ["upper_ratio = 0.41 (legitimate-mail 95th percentile: 0.118)"],
}
```

Unscored message:

```python
{"status": "unscored", "reason": "message could not be parsed"}
```

For unscored messages, show "Could not check this message." Never show a verdict for them.

### Displaying the result

- **In the app.** Scores are not shown on screen (they are in the CSV download). Flagged messages list their signs of spam in plain words.
- **Verdict.** The model flags a message when `score >= model.threshold`, and the threshold is 0.11. That low cutoff is deliberate: missed spam was judged worse than false alarms. The app starts there; its slider lets the user choose another cutoff for what is flagged.
- **Score.** Show it as "spam score 0.87." Don't call it a probability or a confidence. It is not calibrated.
- **Unusual features.** These are features above the 95th percentile of legitimate training mail. Label them: "These features are unusual compared with legitimate mail. They are not the reasons the model scored this message." The list can be empty for a flagged message, and it can be non-empty for an unflagged one.
- **Never move, delete, or hide mail.** On test data, about 23% of legitimate messages were flagged. Flag only.

### Corrections

The model does not learn from corrections, and the app must not change the model. When a user corrects a verdict, store one row with:

- a hash of the raw bytes (`hashlib.sha256(raw).hexdigest()`), not the message
- `model.version`, the score, the verdict, and `model.threshold`
- the 10 values in `result["features"]`
- the user's label: "spam" or "not spam"
- a timestamp

Don't store the subject, sender, or body. A person reviews corrections before they're used. They can't serve as test data, because the test set has already been used.

### The app must not

- reimplement the features. Call `score_bytes`.
- change `KEEP`, the model's threshold, or the model file.
- retrain or refit anything.
- score messages from `data/`. Score only the user's own mail.

## Model details

The model reads 10 features computed from the raw message:

| Feature | What it measures |
|---|---|
| `body_offer_per_1k_words` | offer-related words per 1,000 body words |
| `has_html` | the message has an HTML part |
| `html_tag_density` | HTML tags per 1,000 characters of HTML |
| `upper_ratio` | share of uppercase letters in the subject and visible body |
| `n_urls` | URLs in the body |
| `n_url_hosts` | distinct URL hosts |
| `subject_offer_terms` | offer-related words in the subject |
| `url_ip_host` | a URL points to an IP address |
| `subject_exclaims` | exclamation marks in the subject |
| `obfuscated_tokens` | long tokens that mix letters and digits |

The model is a scikit-learn `HistGradientBoostingClassifier` with learning rate 0.03, 31 max leaf nodes, 100 iterations, and cell-balanced sample weights.

## Rebuild pipeline (model side)

Run from the project root, in this order:

1. `python src/parse_messages.py`
2. `python src/make_splits.py`
3. `python src/near_duplicates.py`
4. `python src/select_near_duplicates.py`
5. `python src/build_features.py`
6. `python src/train_model.py tune`
7. `python src/threshold_select.py`
8. `python src/final_eval.py`
9. `python src/make_ham_reference.py`

Checks, which read only:

- `python src/parity_test.py`: offline and app paths produce the same model inputs
- `python src/crlf_audit.py`: line-ending normalization across all kept messages
- `python src/model_factsheet.py > results/factsheet.txt`: every number in the report

**Test set and reruns.** Steps 6 to 8 score the test set and refuse to run again once `data/processed/test_result.json` exists. That's deliberate. Deleting outputs to rerun them starts a new experiment, and any new test result has to be reported as one.

## Results (test set, scored once, 4,650 messages)

From `factsheet.txt`:

- Overall: accuracy 0.937, balanced accuracy 0.881, spam precision 0.930, spam recall 0.990, spam F1 0.959
- Within SpamAssassin (100 spam, 1,024 ham): spam recall 0.960, spam precision 0.295, 22.4% of ham flagged
- Ham flagged overall: 22.8%. Apache: 27.0%.
- Per-source accuracy: Apache 0.730, SpamAssassin 0.793, untroubled 0.991

The source-majority baseline scores higher, but it reads which archive a message came from. The app can't do that, so the baseline is a ceiling that leaks, not a comparison.

## Limitations

- **False alarms are the main cost.** About one legitimate message in four is flagged. At a 5% spam share and 100 messages a day, roughly 22 legitimate messages would be flagged each day.
- **Scores are uncalibrated.** Call them spam scores.
- **The unusual list is not an explanation.**
- **Source and era are confounded.** All 2026 mail is untroubled or Apache, and all 2001–2003 mail is SpamAssassin.
- **The test set is deduplicated,** so it's harder than raw mail. The near-duplicate rule was revised after inspecting cluster structure, and the first version was rejected.
- **Short bodies (under five words) were not checked for near-duplicates.** 213 were skipped.
- **Only 100 SpamAssassin spam are in test,** so within-SpamAssassin recall has about ±4 points of uncertainty.
- **The offer-word list was written after reading spam samples.**
- **Hand-check.** 30 messages per group. The first reading disagreed on one SpamAssassin spam (3.3%). After review, none disagreed. The review was not blind.
- **Parity.** Offline and app paths match on 202 messages: 200 random training messages and both kept messages with CRLF line endings. Normalization changed `log_body_chars` in one of them, which the model does not use.

## Not part of the deployed model

- **Neural network** (`src/nn_model.py`): tuned on validation, not tested. The app doesn't use it.
- **KMeans and the earlier phishing artifacts:** from a previous assignment on different data. The app doesn't use them.

## Files not to commit or share

- `data/`: contains raw email
- `.venv*/`
- `data/corrections.db`: user corrections