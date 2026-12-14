"""victim.py - loads the frozen final-project spam model so every attack hits the same thing.

Run all security scripts from the project root, e.g.  python security/task1_problem_space.py
Nothing here changes models/, src/ or results/.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Project root = the folder that holds models/, src/ and security/.
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)  # model_api.py opens models/ by relative path
sys.path.insert(0, str(ROOT / "src"))

from model_api import KEEP, load_model, score_bytes  # noqa: E402

# Every task writes its result CSV here.
OUT = ROOT / "security" / "results"
OUT.mkdir(exist_ok=True)
SEED = 576  # same seed as Assignment 4, so random choices are repeatable
np.random.seed(SEED)  # ART's attacks and attack models draw from NumPy's global generator

# Load the model once. load_model() refuses to load if the feature list or scikit-learn
# version does not match, so every attack runs against the exact model the app uses.
MODEL = load_model()
THRESHOLD = MODEL.threshold  # 0.11: scores at or above this are flagged as spam


def features_table():
    """The 10 model features for every message, with split and label (results/features.csv)."""
    f = pd.read_csv(ROOT / "results" / "features.csv")
    f["y"] = (f["label"] == "spam").astype(int)  # 1 = spam, 0 = legitimate
    return f


def score_features(x):
    """Spam scores for an array or DataFrame of the 10 features."""
    # Used by the feature-space attacks, which change the 10 numbers directly instead of the text.
    x = pd.DataFrame(np.asarray(x, dtype=float), columns=KEEP)
    return MODEL.clf.predict_proba(x)[:, MODEL.spam_col]


def score_email(raw: bytes) -> dict:
    """Score one raw email through the same path the app uses."""
    return score_bytes(raw, MODEL)
