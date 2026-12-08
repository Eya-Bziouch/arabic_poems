"""Arabic text utilities: quality diagnostics, cleaning/normalisation pipeline,
tokenisation, stemming and stop-word handling.

Every cleaning step is a small, separately testable function so that the
pipeline can be run with or without a step (e.g. stop-word removal, ة→ه,
stemming), as planned in the report.
"""
from __future__ import annotations

import re
from functools import lru_cache

# ---------------------------------------------------------------------------
# Character classes
# ---------------------------------------------------------------------------
TASHKEEL = "ًٌٍَُِّْٰٕٓٔ"
TATWEEL = "ـ"
RE_TASHKEEL = re.compile(f"[{TASHKEEL}]")
RE_TATWEEL = re.compile(TATWEEL)
RE_ALEF_VARIANTS = re.compile("[آأإٱ]")      # آ أ إ ٱ
RE_URL = re.compile(r"(https?://\S+|www\.\S+)")
RE_LATIN = re.compile(r"[A-Za-z]")
RE_DIGITS = re.compile(r"[0-9٠-٩۰-۹]")
RE_ARABIC_LETTER = re.compile(r"[ء-ي]")
# anything that is not a basic Arabic letter or whitespace
RE_NON_ARABIC = re.compile(r"[^ء-ي\s]")
RE_PUNCT = re.compile(r"[!-/:-@\[-`{-~،؛؟٪-٭۔«»…“”–—]")
RE_REPEAT = re.compile(r"(.)\1{2,}")                                # 3+ identical chars
RE_SPACES = re.compile(r"\s+")
REPLACEMENT_CHAR = "�"


# ---------------------------------------------------------------------------
# 1. Diagnostics (used in Data Understanding / Data Quality)
# ---------------------------------------------------------------------------
def text_profile(text: str) -> dict:
    """Count the characters that matter for data-quality checks."""
    n = max(len(text), 1)
    n_tashkeel = len(RE_TASHKEEL.findall(text))
    n_letters = len(RE_ARABIC_LETTER.findall(text))
    return {
        "n_chars": len(text),
        "n_words": len(text.split()),
        "n_arabic_letters": n_letters,
        "n_tashkeel": n_tashkeel,
        "tashkeel_ratio": n_tashkeel / max(n_letters, 1),
        "n_tatweel": text.count(TATWEEL),
        "n_alef_variants": len(RE_ALEF_VARIANTS.findall(text)),
        "n_alef_maqsura": text.count("ى"),
        "n_taa_marbuta": text.count("ة"),
        "n_latin": len(RE_LATIN.findall(text)),
        "n_digits": len(RE_DIGITS.findall(text)),
        "n_punct": len(RE_PUNCT.findall(text)),
        "n_urls": len(RE_URL.findall(text)),
        "n_replacement_char": text.count(REPLACEMENT_CHAR),
        "n_repeated_runs": len(RE_REPEAT.findall(RE_TASHKEEL.sub("", text))),
        "non_arabic_ratio": len(RE_NON_ARABIC.findall(RE_TASHKEEL.sub("", text))) / n,
    }


# ---------------------------------------------------------------------------
# 2. Cleaning / normalisation steps
# ---------------------------------------------------------------------------
def remove_tashkeel(t: str) -> str:
    return RE_TASHKEEL.sub("", t)


def remove_tatweel(t: str) -> str:
    return RE_TATWEEL.sub("", t)


def normalize_alef(t: str) -> str:
    """أ إ آ ٱ → ا"""
    return RE_ALEF_VARIANTS.sub("ا", t)


def normalize_yaa(t: str) -> str:
    """ى → ي"""
    return t.replace("ى", "ي")


def normalize_taa(t: str) -> str:
    """ة → ه  (optional, tested experimentally)"""
    return t.replace("ة", "ه")


def remove_urls(t: str) -> str:
    return RE_URL.sub(" ", t)


def remove_non_arabic(t: str) -> str:
    """Punctuation, digits, Latin letters, symbols, stray bytes → space."""
    return RE_NON_ARABIC.sub(" ", t)


def reduce_repeated(t: str) -> str:
    """ياااااه → ياه (3+ identical characters collapse to one)."""
    return RE_REPEAT.sub(r"\1", t)


def squeeze_spaces(t: str) -> str:
    return RE_SPACES.sub(" ", t).strip()


def normalize(text: str, taa_marbuta: bool = False) -> str:
    """Full cleaning pipeline (steps 2–5 of the report)."""
    t = remove_urls(text)
    t = remove_tashkeel(t)
    t = remove_tatweel(t)
    t = normalize_alef(t)
    t = normalize_yaa(t)
    if taa_marbuta:
        t = normalize_taa(t)
    t = remove_non_arabic(t)
    t = reduce_repeated(t)
    return squeeze_spaces(t)


def light_normalize(text: str) -> str:
    """Minimal cleaning for transformer models (AraBERT has its own
    pre-processor): keep words and function words, drop only noise."""
    t = remove_urls(text)
    t = remove_tatweel(t)
    t = remove_tashkeel(t)
    t = RE_LATIN.sub(" ", t)
    t = RE_DIGITS.sub(" ", t)
    t = t.replace(REPLACEMENT_CHAR, "")
    return squeeze_spaces(t)


# ---------------------------------------------------------------------------
# 3. Stop words (careful removal)
# ---------------------------------------------------------------------------
# Function words that can carry emotional / poetic weight: negation,
# vocatives, interjections, wishing, lamentation. They are NEVER removed.
EMOTIONAL_FUNCTION_WORDS = {
    "لا", "لم", "لن", "ما", "ليس", "ليست", "غير", "بلا",       # negation
    "يا", "ايا", "اي", "وا",                                  # vocative
    "اه", "اواه", "اوه", "ويح", "ويل", "ويلي", "واها", "اف",     # interjection
    "ليت", "ياليت", "لعل", "عسي", "لو", "لولا",                   # wish / hope
    "انا", "انت", "نحن", "انتم", "انتي",                         # speaker / addressee
}


@lru_cache(maxsize=1)
def arabic_stopwords() -> frozenset:
    """Stop-word list (Arabic-Stopwords package) normalised the same way as
    the texts, minus the emotional function words above."""
    try:
        import arabicstopwords.arabicstopwords as stp
        base = stp.stopwords_list()
    except Exception:  # fallback: small built-in list
        base = ["في", "من", "على", "الى", "عن", "ان", "إن", "أن", "قد", "كان",
                "هذا", "هذه", "ذلك", "تلك", "الذي", "التي", "الذين", "هو", "هي",
                "هم", "مع", "ثم", "او", "أو", "كل", "بعد", "قبل", "حتى", "اذا",
                "إذا", "به", "بها", "له", "لها", "فيه", "فيها", "منه", "عند"]
    words = {normalize(w) for w in base}
    return frozenset(w for w in words if w and w not in EMOTIONAL_FUNCTION_WORDS)


def remove_stopwords(text: str) -> str:
    sw = arabic_stopwords()
    return " ".join(w for w in text.split() if w not in sw)


# ---------------------------------------------------------------------------
# 4. Tokenisation & stemming
# ---------------------------------------------------------------------------
def tokenize(text: str) -> list[str]:
    """Whitespace tokenisation on normalised text (punctuation already gone)."""
    return text.split()


@lru_cache(maxsize=1)
def _isri():
    from nltk.stem.isri import ISRIStemmer   # needs no corpus download
    return ISRIStemmer()


@lru_cache(maxsize=200_000)
def stem_word(w: str) -> str:
    return _isri().stem(w)


def stem_text(text: str) -> str:
    return " ".join(stem_word(w) for w in text.split())


# Light stemming used for lexicon look-up (strip clitics, keep the word)
PREFIXES = ("وبال", "وال", "فال", "بال", "كال", "لل", "ال", "و", "ف", "ب", "ل", "ك")
SUFFIXES = ("هما", "كما", "هم", "هن", "كم", "كن", "نا", "ها", "ي", "ك", "ه")


def light_stem_candidates(w: str) -> list[str]:
    """Return the word plus versions without one prefix and/or one suffix.
    Remaining stem must keep at least 2 letters."""
    cands = [w]
    for p in PREFIXES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            cands.append(w[len(p):])
            break
    for c in list(cands):
        for s in SUFFIXES:
            if c.endswith(s) and len(c) - len(s) >= 2:
                cands.append(c[: -len(s)])
                break
    return cands


# ---------------------------------------------------------------------------
# 5. Long texts (BERT is limited to 512 sub-word tokens)
# ---------------------------------------------------------------------------
def truncate_words(text: str, max_words: int) -> str:
    return " ".join(text.split()[:max_words])


def chunk_words(text: str, max_words: int = 200, stride: int = 150) -> list[str]:
    """Split a long poem into overlapping windows of `max_words` words.
    At prediction time the chunk predictions are averaged per poem."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    return [" ".join(words[i:i + max_words])
            for i in range(0, max(len(words) - max_words, 0) + stride, stride)
            if words[i:i + max_words]]
