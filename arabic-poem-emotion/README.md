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
