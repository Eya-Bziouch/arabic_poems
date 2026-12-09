# Emotion Detection in Arabic Poetry — Data phases

Data collection, data understanding and data preparation for a 3-class emotion
classifier (Joy / Sadness / Love) on 9,452 Arabic poems
(Shahriar, Al Roken & Zualkernan, *Computers* 2023, DOI 10.3390/computers12050089).

## Project structure

```
arabic-poem-emotion/
├── data/
│   ├── raw/                 ← source files, never edited
│   │   ├── Arabic Poems dataset.csv      (original, 19.8 MB)
│   │   ├── README_source.md              (original documentation)
│   │   ├── collection_log.json           (URL, commit, date, SHA-256)
│   │   └── data_dictionary.csv
│   ├── external/            ← complementary sources
│   │   ├── arabic_emotion_lexicon_seed.csv
│   │   └── lexicon_features_by_poem.csv
│   ├── interim/
│   │   └── poems_repaired.csv            (3 broken records fixed, labels imputed)
│   └── processed/           ← ready for modelling
│       ├── poems_prepared.csv            (all text versions + features + split)
│       ├── train.csv / val.csv / test.csv
│       ├── tfidf_X_{train,val,test}.npz, y_{train,val,test}.npy, tfidf_vectorizer.joblib
│       ├── label_map.json, class_weights.json, train_oversampled_ids.csv
│       └── preparation_log.json
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_data_understanding.ipynb
│   └── 03_data_preparation.ipynb
├── src/
│   ├── config.py            (paths, labels, colours)
│   ├── arabic_text.py       (Arabic cleaning / normalisation / stemming / chunking)
│   └── viz.py               (plot style + Arabic rendering)
├── reports/
│   ├── figures/01_collection/      1 figure
│   ├── figures/02_understanding/   12 figures
│   ├── figures/03_preparation/      9 figures
│   ├── data_quality_summary.csv, data_description.csv, length_stats_by_emotion.csv
│   ├── characteristic_words_per_emotion.csv
│   └── label_review_sample_50.csv  (to annotate manually)
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
cd notebooks
jupyter notebook        # run 01 → 02 → 03 in order
```

Notebook 01 downloads the raw file from GitHub if it is not already in `data/raw/`.
Everything else is recomputed from the raw file, so the whole pipeline is reproducible.

## Key results

| | |
|---|---|
| Raw records | 9,452 poems (pandas reads 9,455 rows: 3 poems are split over 2 lines) |
| Encoding | 3 invalid UTF-8 bytes → repaired at byte level |
| Missing labels | 3 → imputed from contiguous label blocks, flagged `label_imputed` |
| Duplicates | 15 exact + 10 after normalisation → removed |
| Final dataset | **9,427 poems**: Sadness 4,050 · Love 3,435 · Joy 1,942 |
| Split (stratified) | train 6,599 · val 1,414 · test 1,414 |
| Vocabulary | 540k surface forms → 209k after normalisation → 19k after ISRI stemming |
| TF-IDF | 56,002 uni/bigram features (fitted on train only) |
| Long poems | 7.1 % > 512 words → 200-word overlapping chunks for BERT |
| Seed lexicon | covers 79 % of poems; lexicon-only accuracy 56 % vs 43 % majority baseline |

## Modeling & deployment

Notebooks 04–06 follow the CRISP-DM *Modeling* and *Evaluation* phases; reusable code lives in `src/`.

| Notebook | What it does | Outputs |
|---|---|---|
| `04_feature_engineering.ipynb` | Compares word / char_wb / word+char TF-IDF, χ² selection and engineered (length, lexicon, stylistic) features with one probe model on validation | `data/processed/features/` (word + char vectorizers and matrices, scaler, stylistic features), `reports/feature_comparison_val.csv` |
| `05_modeling.ipynb` | Baselines (majority, lexicon rule), ComplementNB / LogisticRegression / LinearSVC, 5-fold CV of C, final calibrated pipeline refit on train + val | `models/emotion_model.joblib`, `models/model_card.json`, `reports/model_comparison_val.csv` |
| `06_evaluation.ipynb` | Single use of the test set: scores, confusion matrix, errors by length, global + local explanations | `reports/metrics_test.json`, `reports/test_predictions.csv`, `reports/top_features_per_emotion.csv` |
| `07_arabert_colab.ipynb` | *Optional*, Google Colab GPU: AraBERT fine-tuning on 200-word chunks, mean of chunk logits per poem (full run not done locally) | `models/transformer_test_predictions.csv` |

Each of 04–06 runs in under ~2.5 min on a laptop CPU. Run them in order (05 needs the char matrices from 04, 06 needs the model from 05):

```bash
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 04_feature_engineering.ipynb
jupyter nbconvert --to notebook --execute --inplace 05_modeling.ipynb
jupyter nbconvert --to notebook --execute --inplace 06_evaluation.ipynb
```

### Results

| | macro-F1 | accuracy |
|---|---|---|
| Majority class (val) | 0.200 | 0.430 |
| Lexicon rule (val) | 0.508 | 0.538 |
| LinearSVC, word + char TF-IDF, C = 0.1 (val) | 0.653 | 0.662 |
| **Final calibrated pipeline — test** | **0.630** | **0.646** |
| Paper CNN / AraBERT (their split) | 0.62 / 0.77 | |

### Prediction from raw text

`src/features.prepare_text` rebuilds exactly the notebook-03 columns from a raw poem, and the saved
pipeline goes from those columns to probabilities. Explanations are exact: score = intercept + Σ (tf-idf × coefficient),
shared out among the words of the poem (`src/explain.py`).

```bash
# from the project root
python -m src.predict "بكيت الدموع حذار الفراق"            # emotion + probabilities
python -m src.predict --explain "يا حبيبي قلبي يهواك"       # + most influential words
streamlit run app/streamlit_app.py                          # web demo
pytest -q                                                   # tests
```

```python
from src.predict import predict, explain
predict(["...", "..."])   # [{"emotion": "Love", "probabilities": {"Joy": .., "Sadness": .., "Love": ..}}, ...]
explain("...")            # same + "tokens": [(word, contribution), ...] in reading order
```

### Docker

`requirements-app.txt` holds only what prediction needs (scikit-learn pinned to 1.8.0, the version that saved the model).

```bash
docker build -t poem-emotion .
docker run -p 8501:8501 poem-emotion       # → http://localhost:8501
```

### AraBERT notebook (07)

Run it on Google Colab with a GPU (Runtime → GPU; set `ROOT` to the project folder on Drive). To only check that
the code runs on a CPU, set `SMOKE=1`: 8 poems per class and split, 1 epoch, output in
`models/transformer_test_predictions_smoke.csv` (scores meaningless).

The tests (`tests/test_pipeline.py`) check that `prepare_text` reproduces `poems_prepared.csv` on 50 random poems,
that probabilities sum to 1, that empty or non-Arabic text is rejected, and that explanations add up to the model score.
