# Spam check app

The app's code is in this folder (`src/app/`). It scores mail with the model through
`src/model_api.py`. `run.sh` in the project root starts it.

Checks your recent Gmail messages for spam, on your own computer. It only reads: nothing is moved,
deleted, or marked as read.

## Start it

You need Python 3.9 to 3.12. In a terminal, from the project folder:

```bash
./run.sh
```

The first run installs the packages, which takes a few minutes. The app then opens in your browser
(if it does not, open http://localhost:8501). Press Ctrl+C in the terminal to stop it.

Tested on macOS. On Windows:

```bash
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r src\app\requirements.txt
.venv\Scripts\python -m streamlit run src\app\main.py
```

## Try it without signing in

Choose **Sample emails**, or **Upload .eml files** (in Gmail: open a message, then ⋮ > Download message).

## Check your Gmail

1. Turn on [2-Step Verification](https://myaccount.google.com/signinoptions/two-step-verification).
2. Open [App passwords](https://myaccount.google.com/apppasswords), name it "Spam check", and copy the
   16-character code.
3. In the app, choose **My Gmail**, enter your address and the code, and press **Check mail**.
4. When you are done, delete the app password on the same page.

Some school and work accounts do not allow app passwords; use a personal Gmail account. Other mail
providers are not supported.

## Your data

- An app password gives access to your whole mailbox. The app uses it only to read, and only sends it
  to Gmail over a verified encrypted connection. It is kept in memory and never written to disk.
- Mail is scored on your computer and is not sent anywhere.
- `data/corrections.db` keeps a log of decisions and your corrections: scores, verdicts, the model's
  input numbers, and a hash of each message. No subjects, senders, or text.

## Reading the results

- A flag is a suggestion. In testing, about 1 in 4 legitimate messages was flagged.
- The spam score is not a probability.
- **Could not check** means the app gave no verdict. Look at that message yourself.
- Spam can be written to get past the model, so **Not flagged** does not mean safe.

## Tests

```bash
.venv/bin/python -m unittest discover src/app/tests
```
