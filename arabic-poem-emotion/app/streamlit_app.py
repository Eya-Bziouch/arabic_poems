"""Streamlit demo:  streamlit run app/streamlit_app.py"""
import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import EMOTION_COLORS, EMOTIONS  # noqa: E402
from src.predict import explain, load_model  # noqa: E402

EXAMPLE = ("بكيت الدموع حذار الفراق وقبل الفراق ولا أعلم فلو قد تولى وسار الحبيب "
           "لكان مكان دموعي دم")

st.set_page_config(page_title="Arabic poem emotion", layout="centered")
st.title("Emotion of an Arabic poem")
st.caption("Joy · Sadness · Love — word + char TF-IDF → calibrated LinearSVC (test macro-F1 0.63)")

load_model()        # cached: loaded once
text = st.text_area("Poem (Arabic)", EXAMPLE, height=180)

if st.button("Predict", type="primary"):
    try:
        res = explain(text)
    except ValueError as err:
        st.error(f"Cannot predict: {err}. Please enter an Arabic text.")
        st.stop()

    emo = res["emotion"]
    st.markdown(f"### Predicted emotion: <span style='color:{EMOTION_COLORS[emo]}'>{emo}</span> "
                f"({res['probabilities'][emo]:.0%})", unsafe_allow_html=True)

    probs = pd.DataFrame({"emotion": EMOTIONS, "probability": [res["probabilities"][e] for e in EMOTIONS]})
    st.bar_chart(probs, x="emotion", y="probability", color="#2a78d6", horizontal=True)

    st.markdown(f"**Why?** Words pushing **towards {emo}** in blue, **against** in orange "
                "(exact contribution to the linear score: tf-idf × coefficient).")
    vmax = max(abs(c) for _, c in res["tokens"]) or 1.0
    spans = []
    for w, c in res["tokens"]:
        a = min(abs(c) / vmax, 1.0)
        rgb = "42,120,214" if c > 0 else "214,90,42"
        spans.append(f"<span title='{c:+.3f}' style='background: rgba({rgb},{a:.2f}); "
                     f"padding:2px 3px; border-radius:3px'>{html.escape(w)}</span>")
    st.markdown("<div dir='rtl' style='font-size:1.25rem; line-height:2.2'>" + " ".join(spans) + "</div>",
                unsafe_allow_html=True)
    st.caption("Text shown after normalisation (no diacritics, unified alef/yaa).")
