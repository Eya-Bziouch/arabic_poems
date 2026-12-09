"""Shared modelling code: data loading, vectorizers, final pipeline, metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .config import DATA_INTERIM, DATA_PROCESSED, EMOTIONS, LABEL_MAP, RANDOM_STATE

# Word TF-IDF: same settings as notebook 03 (on text_nostop)
WORD_TFIDF = dict(ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True,
                  max_features=100_000, token_pattern=r"(?u)\b\w\w+\b")
# Character TF-IDF inside word boundaries (on text_clean): robust to
# Arabic morphology (clitics, suffixes) without a stemmer
CHAR_TFIDF = dict(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                  max_features=200_000)
TEXT_COLS = ["text_nostop", "text_clean"]       # inputs of the final pipeline


def load_split(name: str) -> pd.DataFrame:
    """Prepared rows of one split, with length_bucket and the raw poem."""
    df = pd.read_csv(DATA_PROCESSED / "poems_prepared.csv", keep_default_na=False)
    df = df[df.split == name] if name != "all" else df
    raw = pd.read_csv(DATA_INTERIM / "poems_repaired.csv", usecols=["poem_id", "poem"])
    return df.merge(raw, on="poem_id", how="left").reset_index(drop=True)


def word_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(**WORD_TFIDF)


def char_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(**CHAR_TFIDF)


def final_pipeline(C: float) -> Pipeline:
    """Raw-text-ready model: word + char TF-IDF → calibrated LinearSVC.
    Input: a DataFrame with columns text_nostop and text_clean."""
    features = ColumnTransformer([
        ("word", word_vectorizer(), "text_nostop"),
        ("char", char_vectorizer(), "text_clean"),
    ])
    svc = LinearSVC(C=C, class_weight="balanced", random_state=RANDOM_STATE)
    clf = CalibratedClassifierCV(svc, method="sigmoid", ensemble=False, cv=5)
    return Pipeline([("features", features), ("clf", clf)])


def linear_svc(pipe: Pipeline) -> LinearSVC:
    """The LinearSVC fitted on all the data inside the calibrated wrapper."""
    return pipe.named_steps["clf"].calibrated_classifiers_[0].estimator


def scores(y_true, y_pred) -> dict:
    return {"accuracy": round(accuracy_score(y_true, y_pred), 4),
            "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4)}


def lexicon_rule(df: pd.DataFrame, fallback: str = "Sadness") -> np.ndarray:
    """Baseline: dominant lexicon emotion; poems without lexicon word → fallback."""
    lab = df["lex_dominant"].replace("None", fallback)
    return lab.map(LABEL_MAP).values


ID_TO_EMOTION = dict(enumerate(EMOTIONS))
