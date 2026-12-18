"""
    The two layers, the soft vote and the 3-tier verdict.
    P_final >= high -> PHISHING,  >= low -> SUSPICIOUS,  else LEGITIMATE
"""
from phishguard import features
from pathlib import Path
import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_curve
from sklearn.pipeline import Pipeline

def build_layer1():
    """Random Forest on the structural features, calibrated so its probabilities can be averaged."""
    forest = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    n_jobs=-1, random_state=SEED)
    return CalibratedClassifierCV(forest, method="isotonic", cv=3)

def build_layer2():
    """Logistic Regression on three text views:  subject words, URL characters, body TF-IDF."""
    text = ColumnTransformer([
        ("subject", CountVectorizer(ngram_range=(1, 2), min_df=2), "subject_clean"),
        ("urls", CountVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2), "url_text"),
        ("body", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100_000,
                                 sublinear_tf=True), "body_clean"),
    ])
    return Pipeline([
        ("text", text),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
    ])

def fuse(p_rf, p_lr, weight):
    """Weighted soft vote. weight of one means Random Forest only, weight of zero Logistic Regression only."""
    return weight * np.asarray(p_rf) + (1 - weight) * np.asarray(p_lr)

def verdict(score, high=default_high, low=default_low):
    if score >= high:
        return "Phishing"
    if score >= low:
        return "Suspicious"
    return "Legitimate"
