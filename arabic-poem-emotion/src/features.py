"""Feature preparation for ONE raw poem, identical to notebook 03, plus simple
stylistic features (notebook 04).

`prepare_text(raw_poem)` is what the deployed model calls: it must give exactly
the columns stored in data/processed/poems_prepared.csv (checked in tests/).
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

from . import arabic_text as A
from .config import DATA_EXTERNAL, EMOTIONS

# Length-bucket thresholds = train n_words quantiles 1/3 and 2/3 (notebook 03)
LENGTH_Q1, LENGTH_Q2 = 50.0, 162.0
WORDS_PER_VERSE_DEFAULT = 9.5        # used by notebook 03 when `verses` is unknown

LEX_COLS = [f"lex_{e.lower()}" for e in EMOTIONS]
NUMERIC_COLS = ["n_words", "n_chars", "n_verses", "words_per_verse", "avg_word_len",
                "type_token_ratio", "tashkeel_ratio", *LEX_COLS,
                *[f"{c}_per100" for c in LEX_COLS], "lex_total"]

# Stylistic markers (looked up on normalised tokens, with an optional و/ف prefix)
STYLE_WORDS = {
    "negation": {"لا", "لم", "لن", "ليس"},
    "vocative": {"يا"},
    "wish": {"ليت", "لعل", "لو"},
    "pron_1st": {"انا", "نحن"},
    "pron_2nd": {"انت", "انتم", "انتي", "انتما", "انتن"},
}
STYLE_COLS = [f"{k}_per100" for k in STYLE_WORDS] + ["exclam_per100", "question_per100"]


# ---------------------------------------------------------------------------
# Lexicon (same construction as notebook 03)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def lexicon_map() -> dict:
    lex = pd.read_csv(DATA_EXTERNAL / "arabic_emotion_lexicon_seed.csv")
    lex["word_norm"] = lex["word"].map(A.normalize)
    lex = lex.drop_duplicates("word_norm")
    return dict(zip(lex.word_norm, lex.emotion))


def lexicon_counts(text_clean: str) -> dict:
    lex_map, c = lexicon_map(), Counter()
    for w in text_clean.split():
        for cand in A.light_stem_candidates(w):
            if cand in lex_map:
                c[lex_map[cand]] += 1
                break
    return {f"lex_{e.lower()}": c.get(e, 0) for e in EMOTIONS}


# ---------------------------------------------------------------------------
# Notebook-03 columns for one poem
# ---------------------------------------------------------------------------
def prepare_text(raw_poem: str, verses: int | None = None) -> dict:
    """Raw poem → text versions + numeric features, as in poems_prepared.csv.
    `verses` is the dataset's verse count; unknown at prediction time, so it is
    estimated from the word count exactly like notebook 03 does for missing values."""
    if not isinstance(raw_poem, str) or not raw_poem.strip():
        raise ValueError("empty text")
    text_clean = A.normalize(raw_poem)
    words = text_clean.split()
    n_words = len(words)
    if n_words == 0:
        raise ValueError("no Arabic word found in the text")

    text_nostop = A.remove_stopwords(text_clean)
    text_bert = A.light_normalize(raw_poem)
    if verses is None or pd.isna(verses):
        verses = max(1, round(n_words / WORDS_PER_VERSE_DEFAULT))
    n_verses = int(verses)

    out = {
        "text_clean": text_clean,
        "text_nostop": text_nostop,
        "text_stem": A.stem_text(text_nostop),
        "text_bert": text_bert,
        "n_words": n_words,
        "n_chars": len(text_clean),
        "n_verses": n_verses,
        "words_per_verse": n_words / n_verses,
        "avg_word_len": len(text_clean.replace(" ", "")) / n_words,
        "type_token_ratio": len(set(words)) / n_words,
        "tashkeel_ratio": A.text_profile(raw_poem)["tashkeel_ratio"],
    }
    lex = lexicon_counts(text_clean)
    out.update(lex)
    for c in LEX_COLS:
        out[f"{c}_per100"] = 100 * lex[c] / n_words
    out["lex_total"] = sum(lex.values())
    out["lex_dominant"] = ("None" if out["lex_total"] == 0
                           else EMOTIONS[int(np.argmax([lex[c] for c in LEX_COLS]))])
    out["length_bucket"] = ("short" if n_words <= LENGTH_Q1
                            else "medium" if n_words <= LENGTH_Q2 else "long")
    out["n_chunks_200w"] = len(A.chunk_words(text_bert, 200, 150))
    out.update(stylistic_features(raw_poem, text_clean))
    return out


# ---------------------------------------------------------------------------
# Stylistic features (new in notebook 04)
# ---------------------------------------------------------------------------
def _strip_conj(w: str) -> str:
    return w[1:] if len(w) > 2 and w[0] in "وف" else w


def stylistic_features(raw_poem: str, text_clean: str) -> dict:
    """Counts per 100 words of negation, vocative, wish, 1st/2nd person
    pronouns, '!' and '؟'."""
    words = text_clean.split()
    n = max(len(words), 1)
    out = {}
    for name, vocab in STYLE_WORDS.items():
        k = sum(1 for w in words if w in vocab or _strip_conj(w) in vocab)
        out[f"{name}_per100"] = 100 * k / n
    out["exclam_per100"] = 100 * raw_poem.count("!") / n
    out["question_per100"] = 100 * (raw_poem.count("؟") + raw_poem.count("?")) / n
    return out


def engineered_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric engineered features used as model inputs (df must hold the
    notebook-03 columns + STYLE_COLS). Counts are log-scaled."""
    X = df[NUMERIC_COLS + STYLE_COLS].astype(float).copy()
    for c in ["n_words", "n_chars", "n_verses", "words_per_verse", *LEX_COLS, "lex_total"]:
        X[c] = np.log1p(X[c])
    return X
