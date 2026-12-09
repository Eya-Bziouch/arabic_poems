"""pytest -q   (run from the project root; the model must exist: notebook 05)"""
import numpy as np
import pandas as pd
import pytest

from src.config import DATA_INTERIM, DATA_PROCESSED, EMOTIONS, MODEL_PATH
from src.features import prepare_text

TEXT_COLS = ["text_clean", "text_nostop", "text_stem", "text_bert",
             "lex_joy", "lex_sadness", "lex_love", "lex_total", "lex_dominant",
             "n_words", "n_chars", "n_verses", "length_bucket", "n_chunks_200w"]
FLOAT_COLS = ["words_per_verse", "avg_word_len", "type_token_ratio", "tashkeel_ratio",
              "lex_joy_per100", "lex_sadness_per100", "lex_love_per100"]
POEM = "بكيت الدموع حذار الفراق وقبل الفراق ولا أعلم فلو قد تولى وسار الحبيب لكان مكان دموعي دم"


@pytest.fixture(scope="module")
def sample():
    prep = pd.read_csv(DATA_PROCESSED / "poems_prepared.csv", keep_default_na=False)
    raw = pd.read_csv(DATA_INTERIM / "poems_repaired.csv", usecols=["poem_id", "poem", "verses"])
    return prep.merge(raw, on="poem_id").sample(50, random_state=0)


def test_prepare_text_matches_notebook_03(sample):
    for _, row in sample.iterrows():
        out = prepare_text(row["poem"], verses=row["verses"])
        for c in TEXT_COLS:
            assert str(out[c]) == str(row[c]), (row["poem_id"], c)
        for c in FLOAT_COLS:
            assert np.isclose(out[c], float(row[c])), (row["poem_id"], c)


@pytest.mark.parametrize("bad", ["", "   ", "123 !!! abc"])
def test_empty_text_rejected(bad):
    with pytest.raises(ValueError):
        prepare_text(bad)


needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="run notebook 05 first")


@needs_model
def test_probabilities_sum_to_one():
    from src.predict import predict
    res = predict([POEM, "يا حبيبي قلبي يهواك والهوى غرام", "الحمد لله على الفرح والسرور"])
    for r in res:
        assert set(r["probabilities"]) == set(EMOTIONS)
        assert np.isclose(sum(r["probabilities"].values()), 1.0)
        assert r["emotion"] == max(r["probabilities"], key=r["probabilities"].get)


@needs_model
def test_predict_rejects_empty_text():
    from src.predict import predict
    with pytest.raises(ValueError):
        predict("")


@needs_model
def test_explanation_is_exact():
    from src.explain import word_contributions
    from src.modeling import TEXT_COLS as COLS, linear_svc
    from src.predict import load_model
    model, row = load_model(), prepare_text(POEM)
    X = model.named_steps["features"].transform(pd.DataFrame([row])[COLS])
    dec = linear_svc(model).decision_function(X)[0]
    for k in range(len(EMOTIONS)):
        res = word_contributions(model, row, k)
        assert np.isclose(res["intercept"] + sum(res["contrib"].values()), dec[k])
