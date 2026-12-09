"""Predict the emotion of raw Arabic poems with the saved model.

    python -m src.predict "قصيدة ..."            # one or more poems
    python -m src.predict --explain "قصيدة ..."  # + top contributing words
"""
from __future__ import annotations

import argparse
import sys
from functools import lru_cache

import joblib
import pandas as pd

from .config import EMOTIONS, MODEL_PATH
from .explain import token_contributions
from .features import prepare_text
from .modeling import TEXT_COLS


@lru_cache(maxsize=1)
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found: run notebooks/05_modeling.ipynb first")
    return joblib.load(MODEL_PATH)


def _frame(texts: list[str]) -> pd.DataFrame:
    rows = [prepare_text(t) for t in texts]          # raises ValueError on empty text
    return pd.DataFrame(rows)[TEXT_COLS]


def predict(texts: str | list[str]) -> list[dict]:
    """Raw poems → [{"emotion": ..., "probabilities": {emotion: p}}]."""
    if isinstance(texts, str):
        texts = [texts]
    proba = load_model().predict_proba(_frame(texts))
    return [{"emotion": EMOTIONS[int(p.argmax())],
             "probabilities": {e: float(v) for e, v in zip(EMOTIONS, p)}} for p in proba]


def explain(text: str) -> dict:
    """Prediction + contribution of each word (reading order) to the score of
    the predicted emotion: positive = pushes towards it."""
    pred = predict(text)[0]
    row = prepare_text(text)
    k = EMOTIONS.index(pred["emotion"])
    pred["tokens"] = token_contributions(load_model(), row, k)
    return pred


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("texts", nargs="+", help="raw poem text(s)")
    ap.add_argument("--explain", action="store_true", help="show the most influential words")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for t in args.texts:
        try:
            res = explain(t) if args.explain else predict(t)[0]
        except ValueError as err:
            ap.error(f"{err!s}: {t[:40]!r}")
        probs = "  ".join(f"{e}={p:.2f}" for e, p in res["probabilities"].items())
        print(f"{res['emotion']:8} | {probs} | {t[:60]}")
        if args.explain:
            agg = pd.DataFrame(res["tokens"], columns=["word", "c"]).groupby("word")["c"].sum()
            print("  for    :", ", ".join(f"{w} ({v:+.3f})" for w, v in agg[agg > 0].nlargest(5).items()))
            print("  against:", ", ".join(f"{w} ({v:+.3f})" for w, v in agg[agg < 0].nsmallest(5).items()))


if __name__ == "__main__":
    main()
